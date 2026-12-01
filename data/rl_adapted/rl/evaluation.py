"""Rollouts of a policy network and the metrics used throughout (DESIGN.md, Sections 3 and 5).

    episodes_for_split("val")               -> [(atd, (start, arrival)), ...]
    rollout_network(state_dict, episodes)   -> DataFrame with cost / time per episode (parallel)
    gap_closed(results, reference)          -> pooled share of the (reference -> oracle) gap closed

"Cost" is the configured objective (common.COST): CO2 for the ferry, sailing time for the sailboat.

Gap closed (pooled over episodes, so that near-zero gaps of single departures do not dominate):

    G = sum(C_reference - C_policy) / sum(C_reference - C_oracle)

G = 0: no better than the reference; G = 1: as good as perfect information; G < 0: worse.

Failed voyages (port not reached; they occur for the sailboat only) have no cost. In pooled
comparisons they are counted with `cost_with_failures`: (1 + truncation_penalty) x the
departure-time estimate, so that not arriving is always worse than arriving late. Voyages for
which even the oracle finds no route are left out.
"""
import multiprocessing as mp

import pandas as pd
import torch

from common import BASELINE, CONFIG, COST, DIRECTIONS, RUNS
from env import RoutingEnv
from features import N_FEATURES
from model import EdgeScoringPolicy, NetworkPolicy, load_weights
from policies import run_episode
from splits import load_splits

KEYS = ["atd", "start", "arrival"]


def episodes_for_split(split):
    atds = load_splits().query("split == @split").atd.tolist()
    return [(atd, direction) for atd in atds for direction in DIRECTIONS]


def cost_with_failures(results):
    """Cost per voyage for pooled comparisons: the true cost, or a fixed penalty when the port is not reached."""
    failed_cost = (1.0 + CONFIG["episode"]["truncation_penalty"]) * results["cost_ref"]
    return results[COST].where(results["reached_port"], failed_cost)


def wide_costs(results):
    """One row per voyage, one column per method (cost with failures counted);
    voyages without an oracle route are dropped."""
    table = results.assign(cost=cost_with_failures(results))
    wide = table.pivot_table(index=KEYS, columns="method", values="cost").reset_index()
    solvable = results[(results.method == "oracle") & results.reached_port][KEYS]
    return wide.merge(solvable, on=KEYS)


def load_controllers():
    """Non-learning controllers' results (run_controllers.py), one column per method."""
    return wide_costs(pd.read_parquet(RUNS / "controllers.parquet"))


# ---------------------------------------------------------------- parallel rollouts
_worker = {}


def _init_worker(state_dict, hidden, mpc_prior=True):
    model = EdgeScoringPolicy(N_FEATURES, hidden, mpc_prior=mpc_prior)
    model.load_state_dict(state_dict)
    model.eval()
    _worker["policy"] = NetworkPolicy(model, name="network", greedy=True)
    _worker["env"] = RoutingEnv()


def _rollout_departure(task):
    atd, directions = task
    return [run_episode(_worker["env"], _worker["policy"], atd, d) for d in directions]


def rollout_network(state_dict, episodes, hidden=64, workers=3, name="network", mpc_prior=True):
    """Greedy rollouts of a network on the given episodes; grouped by departure so that each
    departure's weights are loaded once per worker."""
    by_departure = {}
    for atd, direction in episodes:
        by_departure.setdefault(atd, []).append(direction)
    tasks = sorted(by_departure.items())
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                      initargs=(state_dict, hidden, mpc_prior)) as pool:
        rows = [r for part in pool.imap_unordered(_rollout_departure, tasks) for r in part]
    out = pd.DataFrame(rows)
    out["method"] = name
    return out


def _merged(results, controllers):
    controllers = load_controllers() if controllers is None else controllers
    return results.assign(cost=cost_with_failures(results)).merge(controllers, on=KEYS)


def gap_closed(results, reference, controllers=None):
    """Pooled gap closed of `results` (one method's rows) relative to `reference` and the oracle."""
    m = _merged(results, controllers)
    return float((m[reference] - m["cost"]).sum() / (m[reference] - m["oracle"]).sum())


def summary_row(results, controllers=None):
    """Key numbers of a set of rollouts (used for logging and tables)."""
    m = _merged(results, controllers)
    arrived = m[m.reached_port]
    return dict(n=len(m), reached_port=float(m.reached_port.mean()),
                excess_vs_oracle_pct=float(100 * (arrived.cost / arrived.oracle - 1).mean()),
                gap_closed_vs_baseline=gap_closed(results, BASELINE, controllers),
                gap_closed_vs_mpc=gap_closed(results, "mpc_persistence", controllers),
                better_than_mpc_pct=float(100 * (m.cost < m.mpc_persistence - 1e-9).mean()),
                worse_than_mpc_pct=float(100 * (m.cost > m.mpc_persistence + 1e-9).mean()))


def save_model(model, path, extra=None):
    torch.save({"state_dict": model.state_dict(), "hidden": model.score.in_features,
                "mpc_prior": model.mpc_prior, "value_prior": model.value_prior, **(extra or {})}, path)


def load_model(path):
    ckpt = torch.load(path, weights_only=False)
    model = EdgeScoringPolicy(N_FEATURES, ckpt["hidden"], mpc_prior=ckpt.get("mpc_prior", True),
                              value_prior=ckpt.get("value_prior", False))
    load_weights(model, ckpt["state_dict"])
    return model, ckpt
