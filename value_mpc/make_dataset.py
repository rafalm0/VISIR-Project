"""Training data for the learned correction: states, features and targets computed by the solver.

    python value_mpc/make_dataset.py --name round0 --split train                       # states visited by MPC
    python value_mpc/make_dataset.py --name round1 --split train --model runs/models/<file>.pt --lam 1
    python value_mpc/make_dataset.py --name r0 --targets rollout                      # the other kind of target

A behaviour controller (MPC with persistence, or a learned controller) sails every voyage of the
split. At every decision the shortlisted edges and their features are recorded, and each edge e
gets a target: what the voyage really costs from here if e is sailed now, computed with the TRUE
future weather. Two answers to "and then?" give two kinds of target (--targets):

    hindsight   Q*(e)   = cost_now(e) + cost of the BEST route from head(e) to the port
                the rest is sailed with perfect foresight (planner.hindsight_costs, VISIR's
                time-dependent search). Optimistic: no controller sails that well afterwards.
    rollout     Q_MPC(e) = cost_now(e) + cost MPC with persistence really pays from head(e)
                the rest is sailed by the controller we already have (planner.mpc_rollout).
                Choosing the edge with the smallest Q_MPC is one step of policy improvement over
                MPC (the rollout algorithm): with exact values it is never worse than MPC.

The network's target is the part of Q that MPC's estimates do not already contain, relative to
MPC's choice e0, in per cent of the reference cost:

    advantage*(e) = 100 * [ (Q(e) - Q(e0)) - (estimate(e) - estimate(e0)) ] / reference cost
                    limited to +-ADVANTAGE_LIMIT

The targets use the future; the features never do (tests/test_no_future.py).

Output: runs/dataset/<name>/<departure>.npz (one file per departure; finished files are kept, so an
interrupted run continues), with arrays over the states of that departure
    tables      [state, SHORTLIST_SIZE, N_FEATURES]   feature rows, row 0 = MPC's choice
    n_edges     [state]                               number of shortlisted edges (the rest is padding)
    advantage   [state, SHORTLIST_SIZE]               the hindsight target, per cent of the reference cost
    regret      [state, SHORTLIST_SIZE]               100 * (Q*(e) - min Q*) / reference cost (for diagnostics)
    advantage_rollout, regret_rollout                 the same for the rollout target
    excess      [state, SHORTLIST_SIZE]               100 * (estimate(e) - estimate(e0)) / reference cost
    leg, direction, sailed                            leg number, 0/1 for the direction, index of the edge sailed
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIRECTIONS, RUNS

import argparse
import multiprocessing as mp

import numpy as np

import planner
from controllers import LearnedValueMPC, MPCPersistence, all_cost_to_go, mpc_totals
from data import Graph, departures
from features import N_FEATURES, SHORTLIST_SIZE, feature_table, shortlist
from model import ADVANTAGE_LIMIT, load_model
from simulate import Departure, sail

TARGET_KEYS = {"hindsight": ("advantage", "regret"), "rollout": ("advantage_rollout", "regret_rollout")}

_worker = {}


def hindsight_totals(voyage, edges):
    """Q*(e) for the given candidate edges: cost now + best cost afterwards with the true weather."""
    graph, weather = voyage.graph, voyage.weather
    cost_now = voyage.knowledge.cost_of(edges)
    arrival_h = voyage.elapsed_h + voyage.knowledge.time_of(edges)
    afterwards = planner.hindsight_costs(graph.first_out, graph.out_edge, graph.out_head, weather.time_h,
                                         weather.cost, graph.head[edges], arrival_h, voyage.target, weather.dtau_h)
    return cost_now + afterwards


def advantage_targets(totals, estimates, reference):
    """advantage*(e) as defined at the top of this file; row 0 is MPC's choice."""
    with np.errstate(invalid="ignore"):                    # inf - inf below is handled explicitly
        target = 100.0 * ((totals - totals[0]) - (estimates - estimates[0])) / reference
    target[np.isinf(totals) & np.isfinite(totals[0])] = ADVANTAGE_LIMIT        # e never arrives, e0 does
    target[np.isfinite(totals) & np.isinf(totals[0])] = -ADVANTAGE_LIMIT       # e0 never arrives, e does
    target[np.isinf(totals) & np.isinf(totals[0])] = 0.0
    return np.clip(target, -ADVANTAGE_LIMIT, ADVANTAGE_LIMIT)


def record_departure(task):
    """Sail both directions of one departure with the behaviour controller and label every decision."""
    atd, folder, model_path, lam, targets = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
        _worker["model"] = load_model(model_path) if model_path else None
    departure = Departure(_worker["graph"], atd)
    states = []

    def record(voyage):
        edges, estimates = shortlist(voyage)
        if len(edges) == 0:
            return
        state = dict(table=feature_table(voyage, edges, estimates), edges=edges,
                     excess=100.0 * (estimates - estimates[0]) / voyage.reference_cost,
                     leg=voyage.legs, direction=record.direction)
        for kind in targets:
            totals = hindsight_totals(voyage, edges) if kind == "hindsight" else mpc_totals(voyage, edges, record.tables)
            best = totals.min()
            with np.errstate(invalid="ignore"):
                regret = 100.0 * (totals - best) / voyage.reference_cost if np.isfinite(best) else np.zeros(len(edges))
            advantage_key, regret_key = TARGET_KEYS[kind]
            state[advantage_key] = advantage_targets(totals, estimates, voyage.reference_cost)
            state[regret_key] = np.minimum(regret, 100.0)
        states.append(state)

    for index, direction in enumerate(DIRECTIONS):
        record.direction = index
        first = len(states)
        controller = MPCPersistence() if _worker["model"] is None else LearnedValueMPC(_worker["model"], lam)
        voyage = departure.voyage(direction)
        if "rollout" in targets:
            record.tables = all_cost_to_go(voyage.graph, voyage.weather, voyage.target)
        sail(controller, voyage, on_decision=record)
        for state, edge in zip(states[first:], voyage.edges_sailed):          # which candidate was sailed
            hit = np.flatnonzero(state["edges"] == edge)
            state["sailed"] = int(hit[0]) if len(hit) else -1

    n = len(states)
    tables = np.zeros((n, SHORTLIST_SIZE, N_FEATURES), dtype=np.float32)
    padded = {key: np.zeros((n, SHORTLIST_SIZE), dtype=np.float32)
              for key in ["excess"] + [key for kind in targets for key in TARGET_KEYS[kind]]}
    for i, state in enumerate(states):
        k = len(state["edges"])
        tables[i, :k] = state["table"]
        for key in padded:
            padded[key][i, :k] = state[key]
    np.savez(folder / f"{atd}.tmp.npz", tables=tables, n_edges=np.array([len(s["edges"]) for s in states]),
             leg=np.array([s["leg"] for s in states]), direction=np.array([s["direction"] for s in states]),
             sailed=np.array([s.get("sailed", -1) for s in states]), **padded)
    os.replace(folder / f"{atd}.tmp.npz", folder / f"{atd}.npz")
    return atd, n


def load_dataset(names, without=()):
    """Concatenate the states of one or more datasets (folders in runs/dataset/), leaving out the
    departures listed in `without`."""
    parts = {}
    for name in names:
        for file in sorted((RUNS / "dataset" / name).glob("*.npz")):
            if file.stem in without:
                continue
            with np.load(file) as archive:
                for key in archive.files:
                    parts.setdefault(key, []).append(archive[key])
    return {key: np.concatenate(values) for key, values in parts.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="folder name in runs/dataset/")
    parser.add_argument("--split", default="train")
    parser.add_argument("--model", help="checkpoint of the behaviour controller (default: MPC with persistence)")
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--targets", nargs="+", default=["hindsight"], choices=list(TARGET_KEYS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, help="only about this many departures (quick test)")
    args = parser.parse_args()
    folder = RUNS / "dataset" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    atds = departures(args.split)
    if args.limit:
        atds = atds[::max(1, len(atds) // args.limit)]
    todo = [(atd, folder, args.model, args.lam, args.targets) for atd in atds if not (folder / f"{atd}.npz").exists()]
    print(f"{len(atds) - len(todo)} departures already recorded, {len(todo)} to do", flush=True)
    total = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (atd, n_states) in enumerate(pool.imap_unordered(record_departure, todo), start=1):
            total += n_states
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} departures, {total} states", flush=True)
    data = load_dataset([args.name])
    mask = np.arange(SHORTLIST_SIZE)[None, :] < data["n_edges"][:, None]
    print(f"{len(data['n_edges'])} states, {data['n_edges'].mean():.1f} shortlisted edges per state")
    for kind in args.targets:
        advantage_key, regret_key = TARGET_KEYS[kind]
        mpc_regret = data[regret_key][:, 0]
        print(f"{kind} targets: regret of MPC's choice: mean {mpc_regret.mean():.3f} % of the reference cost per decision, "
              f"zero in {100 * (mpc_regret < 1e-6).mean():.1f} % of the states; "
              f"target spread (std over shortlisted edges) {data[advantage_key][mask].std():.2f} %")


if __name__ == "__main__":
    main()
