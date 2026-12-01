"""How far to trust a forecast of unknown quality: candidates, evidence, controllers, the network.

At a decision the ship rates a few candidate edges e with two models of the weather ahead:

    Q_pers(e) = cost of e now + cost-to-go from its head if the weather stayed as it is   (MPC with persistence)
    Q_fc(e)   = cost of e now + cost-to-go from its head if the forecast came true         (MPC on the forecast)

and sails the edge with the smallest

    Q(e) = (1 - w) * Q_pers(e) + w * Q_fc(e),            0 <= w <= 1  the trust in the forecast.

w = 0 is MPC with persistence, w = 1 is MPC on the forecast. The controllers differ in where w comes from:

    TrustMPC(w)       one fixed number for all voyages;
    SkillTrustMPC     a rule: w = how much better than persistence the forecast has just proved to be;
    LearnedTrustMPC   w = network(evidence): a learned cost-to-go, fitted to what the rest of the
                      voyage really cost in hindsight (make_trust_dataset.py, train_trust.py).

The candidates are the `candidates` best open edges of MPC with persistence, plus the first edge of
the forecast's best route. The evidence (EVIDENCE) is what the ship has seen of the forecast's
quality during this voyage; it never contains sigma or any weather later than now.
"""
import numpy as np
import torch
from torch import nn

from common import CONFIG
from controllers import UNREACHABLE, MPCPersistence

N_CANDIDATES = int(CONFIG["forecast"]["candidates"])
LONG_CHECK_H = float(CONFIG["forecast"]["long_check_h"])
TRUST_WITHOUT_EVIDENCE = 0.5       # SkillTrustMPC at departure, before the forecast could be checked

EVIDENCE = [
    "checked",             # 1 once the forecast could be checked against a later moment (0 at departure)
    "skill_last",          # skill of the forecast held at the previous node, checked now (forecast.Forecast.skill)
    "skill_long",          # the same for the forecast held about `long_check_h` hours ago
    "lead_long",           # the lead of that check [6 h]
    "skill_mean",          # mean of skill_last over the voyage so far
    "elapsed",             # time since departure [24 h]
    "voyage_left",         # persistence cost-to-go from here / reference cost
    "pers_rates_fc_edge",  # how much worse persistence rates the forecast's edge than its own [reference costs]
    "fc_rates_pers_edge",  # how much worse the forecast rates persistence's edge than its own [reference costs]
    "since_issue",         # age of the forecast in force [6 h]
]


def rate_candidates(voyage):
    """(edges, Q_pers, Q_fc, forecast's edge or None) for the candidate edges of this decision;
    edges[0] is the choice of MPC with persistence. Empty arrays if no edge can be sailed.
    If the forecast shows no route to the port, Q_fc = Q_pers (it gives no advice)."""
    edges, can_sail, cost_now = voyage.options()
    graph, knowledge, forecast = voyage.graph, voyage.knowledge, voyage.forecast
    unreachable = UNREACHABLE * voyage.reference_cost
    heads = graph.head[edges]
    to_go = knowledge.cost_to_go()[heads]
    q_pers = cost_now + np.where(np.isfinite(to_go), to_go, unreachable)
    is_open = np.flatnonzero(can_sail)
    chosen = is_open[np.argsort(q_pers[is_open], kind="stable")][:N_CANDIDATES]
    if len(chosen) == 0:
        return edges[:0], q_pers[:0], q_pers[:0], None
    _, route = forecast.route(voyage.node, voyage.elapsed_h, knowledge.now)
    if len(route) == 0:
        return edges[chosen], q_pers[chosen], q_pers[chosen].copy(), None
    forecast_edge = route[0]
    position = int(np.flatnonzero(edges == forecast_edge)[0])
    if position not in chosen:
        chosen = np.append(chosen, position)
    arrival_h = voyage.elapsed_h + knowledge.time_of(edges[chosen])
    to_go = forecast.costs_to_go(heads[chosen], arrival_h, knowledge.now)
    q_fc = cost_now[chosen] + np.where(np.isfinite(to_go), to_go, unreachable)
    return edges[chosen], q_pers[chosen], q_fc, forecast_edge


def evidence(voyage, q_pers, q_fc):
    """The EVIDENCE values at this decision (float32)."""
    forecast, now = voyage.forecast, voyage.knowledge.now
    dtau_h, reference = voyage.knowledge.dtau_h, voyage.reference_cost
    earlier = sorted({column for column in voyage.columns if column < now})
    values = dict.fromkeys(EVIDENCE, 0.0)
    if earlier:
        long_columns = LONG_CHECK_H / dtau_h
        held_long = min(earlier, key=lambda column: (abs((now - column) - long_columns), column))
        checks = [forecast.skill(a, b) for a, b in zip(earlier, earlier[1:] + [now])]
        values.update(checked=1.0, skill_last=checks[-1], skill_long=forecast.skill(held_long, now),
                      lead_long=(now - held_long) * dtau_h / 6.0, skill_mean=float(np.mean(checks)))
    left = voyage.knowledge.cost_to_go()[voyage.node] / reference
    values.update(elapsed=min(voyage.elapsed_h / 24.0, 3.0), voyage_left=float(min(left, 3.0)),
                  pers_rates_fc_edge=float(min((q_pers[np.argmin(q_fc)] - q_pers.min()) / reference, 0.5)),
                  fc_rates_pers_edge=float(min((q_fc[np.argmin(q_pers)] - q_fc.min()) / reference, 0.5)),
                  since_issue=(now - forecast.issue_column(now)) * dtau_h / 6.0)
    return np.array([values[name] for name in EVIDENCE], dtype=np.float32)


class TrustNet(nn.Module):
    """evidence -> trust in the forecast, a number between 0 and 1.
    The last layer starts at zero: an untrained network trusts both models equally (w = 0.5)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(len(EVIDENCE), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, 1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, evidence_rows):
        return torch.sigmoid(self.body(evidence_rows).squeeze(-1))

    def trust(self, evidence_row, shift=0.0):
        """Trust for one decision; `shift` moves it on the logit scale (a validation knob, 0 = as learned)."""
        with torch.no_grad():
            logit = self.body(torch.as_tensor(evidence_row)[None]).item()
        return float(1.0 / (1.0 + np.exp(-(logit + shift))))


def save_trust_net(model, path, **notes):
    torch.save({"state": model.state_dict(), "evidence": EVIDENCE, "notes": notes}, path)


def load_trust_net(path):
    stored = torch.load(path, map_location="cpu", weights_only=False)
    if stored["evidence"] != EVIDENCE:
        raise ValueError(f"{path} was trained with other evidence values")
    model = TrustNet(stored["state"]["body.0.weight"].shape[0])
    model.load_state_dict(stored["state"])
    return model.eval()


class TrustMPC:
    """Blend of MPC with persistence and MPC on the forecast with one fixed trust w."""

    def __init__(self, trust, name=None):
        self.fixed_trust = float(trust)
        self.name = name or f"trust_{trust:g}"

    def start(self, voyage):
        self.trusts = []                                   # the trust used at every decision (for figures) ...
        self.hours = []                                    # ... and the elapsed time of that decision

    def trust(self, voyage, q_pers, q_fc):
        return self.fixed_trust

    def choose(self, voyage):
        edges, q_pers, q_fc, _ = rate_candidates(voyage)
        if len(edges) == 0:
            return None
        w = self.trust(voyage, q_pers, q_fc)
        self.trusts.append(w)
        self.hours.append(voyage.elapsed_h)
        return int(edges[np.argmin((1.0 - w) * q_pers + w * q_fc)])


class SkillTrustMPC(TrustMPC):
    """A rule without learning: trust the forecast as far as it has just proved better than persistence."""

    def __init__(self, name="trust_by_skill"):
        self.name = name

    def trust(self, voyage, q_pers, q_fc):
        values = dict(zip(EVIDENCE, evidence(voyage, q_pers, q_fc)))
        if not values["checked"]:
            return TRUST_WITHOUT_EVIDENCE
        return float(np.clip(values["skill_long"], 0.0, 1.0))


class LearnedTrustMPC(TrustMPC):
    """The trust comes from the network (TrustNet)."""

    def __init__(self, model, shift=0.0, name="learned_trust"):
        self.model, self.shift, self.name = model, shift, name

    def trust(self, voyage, q_pers, q_fc):
        return self.model.trust(evidence(voyage, q_pers, q_fc), self.shift)


class MPCOnForecast:
    """Full trust: at every node take the first edge of the best route on the forecast.
    Where the forecast shows no route, do what MPC with persistence does."""

    name = "mpc_forecast"

    def start(self, voyage):
        pass

    def choose(self, voyage):
        _, route = voyage.forecast.route(voyage.node, voyage.elapsed_h, voyage.knowledge.now)
        return route[0] if route else MPCPersistence().choose(voyage)


class ForecastPlan:
    """The operators' way with a forecast: plan the whole route in port on the departure forecast and
    sail it; plan again (on the forecast of that moment) only when the next edge cannot be sailed."""

    name = "forecast_plan"

    def start(self, voyage):
        self.replans = 0
        self._adopt_plan(voyage)

    def _adopt_plan(self, voyage):
        _, route = voyage.forecast.route(voyage.node, voyage.elapsed_h, voyage.knowledge.now)
        self.plan = list(route)

    def choose(self, voyage):
        edges, can_sail, _ = voyage.options()
        if not self.plan or not can_sail[edges == self.plan[0]].any():
            self._adopt_plan(voyage)
            self.replans += 1
        if not self.plan:                      # the forecast shows no route: one step of MPC, then plan again
            return MPCPersistence().choose(voyage)
        return self.plan.pop(0)
