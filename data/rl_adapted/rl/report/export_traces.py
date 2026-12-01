"""Export decision-by-decision traces of a few test voyages for the interactive report.

    python data/rl_adapted/rl/report/export_traces.py                               # ferry
    python data/rl_adapted/rl/report/export_traces.py --config config_sailboat.yaml # sailboat
    python data/rl_adapted/rl/report/export_traces.py --visibility 0.05             # a limited visibility

For each selected voyage and each method (baseline plan, MPC, imitation network, PPO network,
oracle) the voyage is sailed in RoutingEnv and, at every decision, the script stores what the
agent saw and what each rule would do:

    candidates   navigable outgoing edges: cost now, snapshot cost-to-go of the head node
    picks        the edge MPC would take (smallest cost now + cost-to-go), the edge the oracle
                 would take from this exact state (time-dependent Dijkstra with the true future
                 weather), the probabilities of both networks, and the edge actually taken

It also stores two maps per time frame (one value per graph node):
    weather      ferry: significant wave height; sailboat: fastest boat speed over the open edges
    value        snapshot cost-to-go to the port (MPC's value function under persistence)

and, over all validation voyages, how often MPC and the networks pick the oracle's edge.
Output: report/traces_<vessel>.json (read by build_report.py).

With `--visibility v` below 1 (the ship sees the current weather only within a range, see
features.py) the SAME voyages are sailed again by the controllers and networks of that visibility
and written to report/traces_<vessel>_v<v>.json, without the maps (they are the same weather).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data/rl_adapted/rl
from common import BASE_RUNS, BASELINE, CONFIG, COST, OBJECTIVE, REPO, RUNS, VISIBILITY, add_config_argument

import argparse
import base64
import json

import numpy as np
import pandas as pd
import torch

import oracle
from env import RoutingEnv
from evaluation import episodes_for_split, load_model
from features import backward_dijkstra
from model import pad_batch
from policies import (MPCPersistencePolicy, PlannedRoutePolicy, ReplanWhenBlockedPolicy,
                      initial_condition_route, oracle_route)

HERE = os.path.dirname(os.path.abspath(__file__))
NETWORKS = {"bc_dagger": "bc_dagger.pt", "blend": "blend.pt", "ppo": "ppo_lr1e-3.pt"}   # chosen on validation
METHOD_ORDER = [BASELINE, "mpc_persistence", "blend", "ppo", "bc_dagger", "oracle"]


# ---------------------------------------------------------------- what every rule would do in a state
def oracle_next_edge(env):
    """Edge the oracle takes from the env's current (node, elapsed time); None if no route exists."""
    w = env.weights
    path, _ = oracle.tdep_dijkstra(env.graph, w["time_h"], w["co2_t"], env.node, env.target, w["Dtau_h"],
                                   objective=OBJECTIVE, start_time_h=env.elapsed_h)
    return None if path is None or len(path) < 2 else env.graph.edge_of[(path[0], path[1])]


@torch.no_grad()
def network_probabilities(model, obs):
    features, mask = pad_batch([obs["features"]], [obs["mask"]])
    logits, _ = model(features, mask)
    return torch.softmax(logits[0], dim=0).numpy()


def describe_state(env, obs, models):
    """The decision at the env's current state: navigable candidates and every rule's pick."""
    mask = obs["mask"]
    valid = np.flatnonzero(mask)
    edges = obs["edges"]
    heads = env.graph.head[edges]
    cost_ref = env.refs["cost_ref"]
    features = obs["features"]
    reachable = features[valid, 8] > 0.5
    estimate = features[valid, 4]
    expert_edge = oracle_next_edge(env)
    expert = np.flatnonzero(edges[valid] == expert_edge) if expert_edge is not None else []
    state = dict(
        node=int(env.node), t=round(env.elapsed_h, 4), cost=round(env.cost, 4), col=int(env.column()),
        head=[int(h) for h in heads[valid]],
        now=[round(float(x), 4) for x in features[valid, 0] * cost_ref],
        # cost-to-go of the head node on the weather map the ship believes; -1 = no route to the port on that map
        ctg=[round(float(x), 4) if ok else -1 for x, ok in zip(features[valid, 2] * cost_ref, reachable)],
        blocked=[int(h) for h in heads[~mask]],
        mpc=int(np.argmin(estimate)) if len(valid) else -1,
        oracle=int(expert[0]) if len(expert) else -1,
    )
    for name, model in models.items():
        if name != "blend":                    # the blend has no trained network; its route is stored, not its probabilities
            state[f"p_{name}"] = [round(float(p), 4) for p in network_probabilities(model, obs)[valid]]
    return state, valid


def sail_and_record(env, policy, atd, direction, models):
    """Sail one voyage with `policy`, recording every decision."""
    obs, info = env.reset(atd, direction)
    policy.start(env)
    steps, terminated, truncated, failure = [], False, False, ""
    while not (terminated or truncated):
        state, valid = describe_state(env, obs, models)
        replans_before = getattr(policy, "n_replans", 0)
        action = policy.act(obs, env)
        if action is None or not obs["mask"][action]:
            failure = "no navigable edge" if not obs["mask"].any() else "planned edge is blocked"
            state["chosen"] = -1
            steps.append(state)
            break
        state["chosen"] = int(np.flatnonzero(valid == action)[0])
        state["replanned"] = bool(getattr(policy, "n_replans", 0) > replans_before)
        steps.append(state)
        obs, reward, terminated, truncated, info = env.step(action)
    if truncated:
        failure = "leg or time limit"
    return dict(steps=steps, reached=bool(terminated), failure=failure,
                end=dict(node=int(env.node), t=round(env.elapsed_h, 4), cost=round(env.cost, 4)))


# ---------------------------------------------------------------- maps
def per_node_mean(graph, per_edge):
    total = np.bincount(graph.tail, weights=np.nan_to_num(per_edge), minlength=graph.n_nodes)
    count = np.bincount(graph.tail, weights=np.isfinite(per_edge), minlength=graph.n_nodes)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def per_node_max(graph, per_edge):
    out = np.full(graph.n_nodes, -np.inf)
    ok = np.isfinite(per_edge)
    np.maximum.at(out, graph.tail[ok], per_edge[ok])
    return np.where(np.isfinite(out), out, 0.0)


def to_bytes(frames, vmax):
    """float frames (n_frames x n_nodes) -> base64 of uint8 (0..254 = 0..vmax, 255 = no value)."""
    scaled = np.clip(np.round(254 * np.asarray(frames) / vmax), 0, 254)
    scaled[~np.isfinite(frames)] = 255
    return base64.b64encode(scaled.astype(np.uint8).tobytes()).decode()


def maps_for_voyage(env, atd, t_max, frame_hours):
    """Weather and value maps on a regular time grid until t_max hours after departure."""
    graph, w = env.graph, env.weights
    dtau_h = w["Dtau_h"]
    last_column = w["time_h"].shape[1] - 1
    hours = np.arange(0, t_max + frame_hours, frame_hours)
    columns = [min(int(round(h / dtau_h)), last_column) for h in hours]
    if OBJECTIVE == "co2":                                         # ferry: wave height from the exported fields
        vessel, _, forcing = CONFIG["data"]["weight_set"].split("__")
        fields = env.store.load_fields(vessel, forcing, atd)
        weather = [per_node_mean(graph, fields["Hs"][:, j].astype(float)) for j in columns]
        weather_name, weather_unit = "Significant wave height", "m"
    else:                                                          # sailboat: fastest speed over the open edges
        weather = [per_node_max(graph, graph.length_nm / w["time_h"][:, j].astype(float)) for j in columns]
        weather_name, weather_unit = "Fastest boat speed over the open headings", "kn"
    value = [backward_dijkstra(graph, w[COST][:, j].astype(float), env.target) for j in columns]   # true weather of column j
    value = [np.where(np.isfinite(v), v, np.nan) for v in value]
    weather_max = float(np.nanpercentile(np.array(weather), 99.5))
    value_max = float(np.nanmax(np.array(value)))
    return dict(hours=[round(float(h), 2) for h in hours], columns=columns,
                weather=dict(name=weather_name, unit=weather_unit, vmax=round(weather_max, 3),
                             data=to_bytes(weather, weather_max)),
                value=dict(name="Cost-to-go to the port if the current weather persisted",
                           unit="t CO2" if OBJECTIVE == "co2" else "h", vmax=round(value_max, 3),
                           data=to_bytes(value, value_max)))


# ---------------------------------------------------------------- which voyages
def choose_voyages(n_extra=2):
    """Test voyages worth looking at: the one where perfect information helps most, the one where the
    imitation network beats MPC most, and the one where re-planning (MPC) hurts most.
    They are chosen on the full-visibility results, so that every visibility shows the same voyages."""
    results = pd.read_parquet(BASE_RUNS / "test_results.parquet")
    wide = results.pivot(index=["atd", "start", "arrival"], columns="method", values=COST).dropna(
        subset=[BASELINE, "mpc_persistence", "bc_dagger", "oracle"])
    picks = [("Largest gain from perfect information", (wide[BASELINE] - wide["oracle"]).idxmax()),
             ("Imitation network beats MPC by the most", (wide["mpc_persistence"] - wide["bc_dagger"]).idxmax()),
             ("Re-planning at every node (MPC) loses to the plan by the most",
              (wide["mpc_persistence"] - wide[BASELINE]).idxmax())]
    chosen, seen = [], set()
    for why, key in picks:
        if key not in seen:
            seen.add(key)
            chosen.append(dict(why=why, atd=key[0], start=key[1], arrival=key[2]))
    return chosen


# ---------------------------------------------------------------- agreement with the oracle
def agreement_with_oracle(env, models, split="val"):
    """Along the oracle's own routes: how often does each rule pick the oracle's edge?"""
    counts = dict(states=0, mpc_persistence=0, **{name: 0 for name in models})
    for atd, direction in episodes_for_split(split):
        obs, info = env.reset(atd, direction)
        path = oracle_route(env)
        if path is None:
            continue
        for u, v in zip(path[:-1], path[1:]):
            label = int(np.flatnonzero(obs["edges"] == env.graph.edge_of[(u, v)])[0])
            counts["states"] += 1
            counts["mpc_persistence"] += int(MPCPersistencePolicy().act(obs, env) == label)
            for name, model in models.items():
                counts[name] += int(np.argmax(np.where(obs["mask"], network_probabilities(model, obs), -1)) == label)
            obs, reward, terminated, truncated, info = env.step(label)
    return counts


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.add_argument("--skip-agreement", action="store_true")
    args = parser.parse_args()
    vessel = "sailboat" if OBJECTIVE == "time" else "ferry"

    env = RoutingEnv()
    models = {}
    for name, file in NETWORKS.items():
        if (RUNS / file).exists():                 # a network that was not trained at this visibility is left out
            models[name], _ = load_model(RUNS / file)
            models[name].eval()
    methods = [m for m in METHOD_ORDER if m not in NETWORKS or m in models]

    class NetworkController:                       # greedy network policy
        def __init__(self, model):
            self.model = model

        def start(self, env):
            pass

        def act(self, obs, env):
            return int(np.argmax(np.where(obs["mask"], network_probabilities(self.model, obs), -1)))

    controllers = {
        "initial_condition": PlannedRoutePolicy("initial_condition", initial_condition_route),
        "replan_when_blocked": ReplanWhenBlockedPolicy(),
        "mpc_persistence": MPCPersistencePolicy(),
        "oracle": PlannedRoutePolicy("oracle", oracle_route),
        **{name: NetworkController(model) for name, model in models.items()},
    }
    stored = pd.read_parquet(RUNS / "test_results.parquet").set_index(["method", "atd", "start"])

    voyages = []
    for voyage in choose_voyages():
        atd, direction = voyage["atd"], (voyage["start"], voyage["arrival"])
        voyage["methods"] = {}
        for method in methods:
            trace = sail_and_record(env, controllers[method], atd, direction, models)
            expected = stored.loc[(method, atd, direction[0]), COST]       # must reproduce evaluate.py
            if trace["reached"]:
                assert abs(trace["end"]["cost"] - expected) < 1e-3, (method, atd, trace["end"]["cost"], expected)
            voyage["methods"][method] = trace
        if VISIBILITY >= 1.0:
            t_max = env.last_column * env.weights["Dtau_h"]    # whole weather record: enough for every visibility
            voyage["maps"] = maps_for_voyage(env, atd, t_max, frame_hours=0.5 if vessel == "ferry" else 1.0)
        voyage["cost_ref"] = round(env.refs["cost_ref"], 4)
        voyages.append(voyage)
        print(atd, direction, {m: (t["reached"], t["end"]["cost"], len(t["steps"])) for m, t in voyage["methods"].items()},
              flush=True)

    graph = env.graph
    out = dict(vessel=vessel, baseline=BASELINE, objective=OBJECTIVE, methods=methods,
               visibility=VISIBILITY, span_nm=round(env._span_nm, 1), range_nm=round(VISIBILITY * env._span_nm, 1),
               graph=dict(lat=[round(float(x), 4) for x in graph.lat], lon=[round(float(x), 4) for x in graph.lon],
                          n_nodes=int(graph.n_nodes), n_edges=int(graph.n_edges),
                          max_out_degree=int(max(len(o) for o in graph.out_edges)),
                          ports={code: int(graph.idx[int(node)]) for code, node in CONFIG["ports"].items()}),
               voyages=voyages)
    if not args.skip_agreement:
        out["agreement"] = agreement_with_oracle(env, models)
        print("agreement with the oracle on validation states:", out["agreement"], flush=True)
    path = os.path.join(HERE, f"traces_{vessel}.json" if VISIBILITY >= 1.0 else f"traces_{vessel}_v{VISIBILITY:.2f}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"{path}: {os.path.getsize(path) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
