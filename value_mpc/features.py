"""What the learned correction looks at: one row of numbers per candidate edge.

At a decision the ship is at node v. For every candidate edge e = (v -> u) MPC with persistence
computes  estimate(e) = cost_now(e) + J_now(u),  where J_now is the cost-to-go table of the present
weather map. The learned term delta(e) corrects that estimate, and it may use anything the ship
knows (simulate.ShipKnowledge): the present map, the maps of 3 and 6 hours ago, the clock and the
calendar. It never uses a later map.

Four groups of features (FEATURES lists them in order; GROUPS says which group each belongs to):
    now      what MPC already uses: the edge's cost, J_now of its head, the excess over MPC's
             favourite, distances, elapsed time
    history  how the outlook has been changing: J_now(u) - J_3h_ago(u) and the same over 6 h, the
             edge's own change of cost, whether it was closed, the same edge's excess in the older
             maps, and the change at the ship's own node
    time     hour of the day and day of the year (winds have daily and seasonal cycles)
    place    where the head of the edge is on the map (daily wind cycles differ from place to place)
Costs are divided by the voyage's reference cost, distances by the distance from the start port.
In the first hours of a voyage the "3 h ago" map is the departure map; `history_available` tells.

Only edges on the SHORTLIST get a correction and can be chosen by the learned controller: open
edges whose head can reach the port in the present map and whose estimate is within
SHORTLIST_EXCESS reference costs of the best one (at most SHORTLIST_SIZE of them, best first).
"""
from datetime import datetime, timedelta

import numpy as np

from common import CONFIG

LOOKBACKS_H = CONFIG["history"]["lookbacks_h"]            # [3.0, 6.0]
SHORTLIST_EXCESS = 0.25
SHORTLIST_SIZE = 32

FEATURES = [
    ("cost_now", "now"),                 # cost of the edge in the present map
    ("to_go_now", "now"),                # J_now(head): cost-to-go of the head if the present map persisted
    ("excess_now", "now"),               # estimate(e) minus the best estimate (0 = MPC's choice)
    ("distance_to_go", "now"),           # sailing distance from the head to the port
    ("edge_length", "now"),
    ("directness", "now"),               # distance gained towards the port / edge length (1 = straight at it)
    ("elapsed", "now"),                  # hours since departure / 48
    ("voyage_left", "now"),              # J_now(ship's node): how much of the voyage is left
    ("to_go_change_3h", "history"),      # J_now(head) - J_3h_ago(head)
    ("to_go_change_6h", "history"),
    ("cost_change_3h", "history"),       # cost_now(e) - cost_3h_ago(e)
    ("cost_change_6h", "history"),
    ("was_closed_3h", "history"),        # 1 if the edge was closed, or its head cut off from the port, 3 h ago
    ("was_closed_6h", "history"),
    ("to_go_change_3h_vs_mpc", "history"),   # to_go_change_3h minus the same for MPC's choice
    ("to_go_change_6h_vs_mpc", "history"),
    ("excess_3h", "history"),            # the edge's excess if judged with the map of 3 h ago
    ("excess_6h", "history"),
    ("own_change_3h", "history"),        # J_now(ship's node) - J_3h_ago(ship's node)
    ("own_change_6h", "history"),
    ("history_available", "history"),    # hours of history behind the "6 h ago" map / 6
    ("hour_sin", "time"), ("hour_cos", "time"),       # hour of the day (UTC)
    ("day_sin", "time"), ("day_cos", "time"),         # day of the year
    ("head_east", "place"), ("head_north", "place"),  # position of the head: -1..1 across the graph
]
NAMES = [name for name, _ in FEATURES]
GROUPS = np.array([group for _, group in FEATURES])
N_FEATURES = len(FEATURES)


def shortlist(voyage):
    """(edges, estimates) of the shortlisted candidates, best estimate first; empty if MPC has no
    reachable choice. estimate(e) = cost_now(e) + J_now(head(e))."""
    edges, can_sail, cost_now = voyage.options()
    head_to_go = voyage.knowledge.cost_to_go()[voyage.graph.head[edges]]
    estimates = cost_now + head_to_go
    keep = can_sail & np.isfinite(head_to_go)
    if not keep.any():
        return edges[:0], estimates[:0]
    keep &= estimates <= estimates[keep].min() + SHORTLIST_EXCESS * voyage.reference_cost
    order = np.flatnonzero(keep)
    order = order[np.argsort(estimates[order], kind="stable")][:SHORTLIST_SIZE]
    return edges[order], estimates[order]


def feature_table(voyage, edges, estimates):
    """Feature rows (len(edges) x N_FEATURES, float32) of shortlisted edges; edges[0] is MPC's choice."""
    knowledge, graph = voyage.knowledge, voyage.graph
    heads = graph.head[edges]
    reference = voyage.reference_cost
    distance = knowledge.distance_to_go
    distance_ref = distance[voyage.start]
    to_go_now = knowledge.cost_to_go()

    table = np.zeros((len(edges), N_FEATURES), dtype=np.float32)
    column = {name: i for i, name in enumerate(NAMES)}
    table[:, column["cost_now"]] = (estimates - to_go_now[heads]) / reference
    table[:, column["to_go_now"]] = to_go_now[heads] / reference
    table[:, column["excess_now"]] = (estimates - estimates[0]) / reference
    table[:, column["distance_to_go"]] = distance[heads] / distance_ref
    table[:, column["edge_length"]] = graph.length_nm[edges] / distance_ref
    table[:, column["directness"]] = (distance[voyage.node] - distance[heads]) / graph.length_nm[edges]
    table[:, column["elapsed"]] = voyage.elapsed_h / 48.0
    table[:, column["voyage_left"]] = min(to_go_now[voyage.node] / reference, 5.0)

    for hours in LOOKBACKS_H:
        tag = f"{hours:g}h"
        earlier = knowledge.column_before(hours)
        to_go_then = knowledge.cost_to_go(earlier)
        cost_then = knowledge.cost_of(edges, earlier)
        known = np.isfinite(cost_then) & np.isfinite(to_go_then[heads])      # the edge had an estimate then
        change = np.where(known, to_go_now[heads] - to_go_then[heads], 0.0) / reference
        table[:, column[f"to_go_change_{tag}"]] = change
        table[:, column[f"to_go_change_{tag}_vs_mpc"]] = change - change[0]
        table[:, column[f"cost_change_{tag}"]] = np.where(known, estimates - to_go_now[heads] - cost_then, 0.0) / reference
        table[:, column[f"was_closed_{tag}"]] = ~known
        estimates_then = np.where(known, cost_then + to_go_then[heads], np.inf)
        if known.any():
            excess_then = (estimates_then - estimates_then[known].min()) / reference
            table[:, column[f"excess_{tag}"]] = np.minimum(excess_then, 1.0)
        else:
            table[:, column[f"excess_{tag}"]] = 1.0
        own_then = to_go_then[voyage.node]
        if np.isfinite(own_then) and np.isfinite(to_go_now[voyage.node]):
            table[:, column[f"own_change_{tag}"]] = (to_go_now[voyage.node] - own_then) / reference
    oldest = knowledge.column_before(max(LOOKBACKS_H))
    table[:, column["history_available"]] = (knowledge.now - oldest) * knowledge.dtau_h / max(LOOKBACKS_H)

    moment = knowledge.departure_time + timedelta(hours=voyage.elapsed_h)
    hour = 2 * np.pi * (moment.hour + moment.minute / 60.0) / 24.0
    day = 2 * np.pi * moment.timetuple().tm_yday / 365.25
    table[:, column["hour_sin"]], table[:, column["hour_cos"]] = np.sin(hour), np.cos(hour)
    table[:, column["day_sin"]], table[:, column["day_cos"]] = np.sin(day), np.cos(day)

    table[:, column["head_east"]] = graph.east[heads]
    table[:, column["head_north"]] = graph.north[heads]
    return table


def parse_departure(atd):
    """ "20220610_0300" -> datetime(2022, 6, 10, 3, 0) (UTC)."""
    return datetime.strptime(atd, "%Y%m%d_%H%M")
