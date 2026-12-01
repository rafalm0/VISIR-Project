"""Record decisions under a forecast, labelled with what the rest of the voyage really cost.

    python value_mpc/make_trust_dataset.py --name round0                               # the first states
    python value_mpc/make_trust_dataset.py --name round1 --model runs/models/trust_r0.pt   # states the learned controller visits

Every training voyage is sailed once with every error level sigma of the configuration. At every
decision the candidate edges are stored with their two ratings and with the hindsight cost:

    q_pers, q_fc   what MPC with persistence and MPC on the forecast expect (trust.rate_candidates)
    q_true         cost of the edge now + cost of the best route from its head under the TRUE weather
    evidence       what the ship knows about the forecast's quality (trust.EVIDENCE)

all costs in per cent of the voyage's reference cost and relative to q_pers of the first candidate
(the choice of MPC with persistence). Without --model the voyages are sailed, in turn, by fixed
trusts 0, 0.5, 1 and by the skill rule, so that the states cover what different trusts lead to.

Output: runs/trust_dataset/<name>/<departure>.npz (one file per departure; finished ones are kept).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, DIRECTIONS, RUNS

import argparse
import multiprocessing as mp

import numpy as np

from controllers import UNREACHABLE
from data import Graph, departures
from simulate import Departure, sail
from trust import N_CANDIDATES, LearnedTrustMPC, SkillTrustMPC, TrustMPC, evidence, load_trust_net, rate_candidates

NOISES = CONFIG["forecast"]["noises"]
WIDTH = N_CANDIDATES + 1               # candidates per state (padded)
_worker = {}


def behaviours(model_path):
    if model_path:
        return [LearnedTrustMPC(_worker["model"])]
    return [TrustMPC(0.0), TrustMPC(0.5), TrustMPC(1.0), SkillTrustMPC()]


def record_departure(task):
    atd, model_path = task
    if "graph" not in _worker:
        _worker["graph"] = Graph()
        _worker["model"] = load_trust_net(model_path) if model_path else None
    graph = _worker["graph"]
    departure = Departure(graph, atd)
    rows = {key: [] for key in ("evidence", "q_pers", "q_fc", "q_true", "n", "noise", "direction", "leg", "trust")}
    turn = 0
    for d, direction in enumerate(DIRECTIONS):
        for noise in NOISES:
            controllers = behaviours(model_path)
            controller = controllers[turn % len(controllers)]
            turn += 1
            voyage = departure.voyage(direction, noise)

            def on_decision(voyage):
                edges, q_pers, q_fc, _ = rate_candidates(voyage)
                if len(edges) < 2:
                    return
                reference = voyage.reference_cost
                arrival_h = voyage.elapsed_h + voyage.knowledge.time_of(edges)
                to_go = voyage.forecast.hindsight_costs(graph.head[edges], arrival_h)
                q_true = voyage.knowledge.cost_of(edges) + np.where(np.isfinite(to_go), to_go, UNREACHABLE * reference)
                for key, values in (("q_pers", q_pers), ("q_fc", q_fc), ("q_true", q_true)):
                    padded = np.full(WIDTH, np.nan, np.float32)
                    padded[:len(edges)] = 100.0 * (values - q_pers[0]) / reference
                    rows[key].append(padded)
                rows["evidence"].append(evidence(voyage, q_pers, q_fc))
                rows["n"].append(len(edges))
                rows["noise"].append(noise)
                rows["direction"].append(d)
                rows["leg"].append(voyage.legs)

            sail(controller, voyage, on_decision)
            rows["trust"].extend(controller.trusts[i] for i in range(len(controller.trusts)))
            del rows["trust"][len(rows["n"]):]             # decisions with a single candidate are not stored
    return atd, {key: np.array(values) for key, values in rows.items() if key != "trust"}


def load_trust_dataset(names, split_atds=None):
    """All states of the named dataset folders as one dict of arrays (plus `atd`, the departure of each state)."""
    parts = []
    for name in names:
        for file in sorted((RUNS / "trust_dataset" / name).glob("*.npz")):
            if split_atds is not None and file.stem not in split_atds:
                continue
            with np.load(file) as archive:
                part = {key: archive[key] for key in archive.files}
            part["atd"] = np.full(len(part["n"]), file.stem)
            parts.append(part)
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only the first departures (for a trial run)")
    args = parser.parse_args()
    folder = RUNS / "trust_dataset" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(atd, args.model) for atd in departures(args.split)[:args.limit] if not (folder / f"{atd}.npz").exists()]
    np.random.default_rng(0).shuffle(todo)      # all seasons from the start: a run stopped early is still usable
    print(f"{args.name}: {len(todo)} departures to record", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (atd, arrays) in enumerate(pool.imap_unordered(record_departure, todo)):
            np.savez_compressed(folder / f"{atd}.tmp.npz", **arrays)
            os.replace(folder / f"{atd}.tmp.npz", folder / f"{atd}.npz")
            if i % 20 == 0:
                print(f"  {i + 1}/{len(todo)}  {atd}  {len(arrays['n'])} states", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
