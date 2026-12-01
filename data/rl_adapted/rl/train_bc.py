"""Behaviour cloning from the oracle, then DAgger (DESIGN.md, Section 4).

    python data/rl_adapted/rl/train_bc.py [--config config_sailboat.yaml] --rounds 4 --workers 3

1. Behaviour cloning (BC): sail the oracle's least-cost route of every training episode and
   record, at each visited state, the agent's observation (snapshot features only) and the
   oracle's next edge. Train the network to predict that edge (cross-entropy over the
   masked candidates). The oracle sees the future, the network does not: it learns what a
   perfect-information captain would do in situations that look like this one.
2. DAgger: BC only sees states on the oracle's routes. When the network deviates, it reaches
   states it was never trained on (covariate shift). Each DAgger round sails the CURRENT
   network, asks the oracle for the best next edge from every state actually reached
   (time-dependent Dijkstra from node v at elapsed time t), adds those labelled states to
   the data set and retrains on everything collected so far.
After every round the network is evaluated greedily on the validation weeks; the checkpoint
with the best gap closed vs MPC is kept (runs/bc_dagger.pt).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import OBJECTIVE, RUNS, add_config_argument

import argparse
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import oracle
from env import RoutingEnv
from evaluation import episodes_for_split, load_controllers, rollout_network, save_model, summary_row
from features import N_FEATURES
from model import EdgeScoringPolicy, NetworkPolicy, pad_batch
from policies import oracle_route


# ---------------------------------------------------------------- data collection
def oracle_next_edge(env):
    """Best next edge from the env's current (node, elapsed time), with perfect information."""
    w = env.weights
    path, _ = oracle.tdep_dijkstra(env.graph, w["time_h"], w["co2_t"], env.node, env.target, w["Dtau_h"],
                                   objective=OBJECTIVE, start_time_h=env.elapsed_h)
    if path is None or len(path) < 2:
        return None
    return env.graph.edge_of[(path[0], path[1])]


def label_index(obs, edge):
    """Index of `edge` among the candidates, or None if it is not a valid candidate."""
    hits = np.flatnonzero(obs["edges"] == edge)
    if len(hits) == 0 or not obs["mask"][hits[0]]:
        return None
    return int(hits[0])


_worker = {}


def _init_worker(state_dict, hidden, mpc_prior=True):
    _worker["env"] = RoutingEnv()
    if state_dict is not None:
        model = EdgeScoringPolicy(N_FEATURES, hidden, mpc_prior=mpc_prior)
        model.load_state_dict(state_dict)
        model.eval()
        _worker["policy"] = NetworkPolicy(model, greedy=True)


def _collect_oracle_states(task):
    """BC data: states along the oracle's route of each episode of one departure."""
    atd, directions = task
    env, samples = _worker["env"], []
    for direction in directions:
        obs, info = env.reset(atd, direction)
        path = oracle_route(env)
        if path is None:                          # no route exists for this voyage (sailboat only)
            continue
        for u, v in zip(path[:-1], path[1:]):
            edge = env.graph.edge_of[(u, v)]
            label = label_index(obs, edge)
            if label is not None:                 # (always the case: the oracle only uses navigable edges)
                samples.append((obs["features"], obs["mask"], label))
            obs, reward, terminated, truncated, info = env.step(int(np.flatnonzero(obs["edges"] == edge)[0]))
    return samples


def _collect_dagger_states(task):
    """DAgger data: states reached by the CURRENT network, labelled by the oracle."""
    atd, directions = task
    env, policy, samples = _worker["env"], _worker["policy"], []
    for direction in directions:
        obs, info = env.reset(atd, direction)
        terminated = truncated = not obs["mask"].any()   # no navigable edge at departure: no voyage
        while not (terminated or truncated):
            expert_edge = oracle_next_edge(env)
            label = label_index(obs, expert_edge) if expert_edge is not None else None
            if label is not None:
                samples.append((obs["features"], obs["mask"], label))
            obs, reward, terminated, truncated, info = env.step(policy.act(obs, env))
    return samples


def collect(function, episodes, state_dict, hidden, workers, mpc_prior=True):
    by_departure = {}
    for atd, direction in episodes:
        by_departure.setdefault(atd, []).append(direction)
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                      initargs=(state_dict, hidden, mpc_prior)) as pool:
        return [s for part in pool.imap_unordered(function, sorted(by_departure.items())) for s in part]


# ---------------------------------------------------------------- supervised training
def train_supervised(model, samples, epochs, lr, batch_size, seed):
    """Cross-entropy of the oracle's edge under the masked softmax policy."""
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    total, correct = 0.0, 0
    for epoch in range(epochs):
        order = rng.permutation(len(samples))
        total, correct = 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = [samples[i] for i in order[start:start + batch_size]]
            features, mask = pad_batch([b[0] for b in batch], [b[1] for b in batch])
            labels = torch.tensor([b[2] for b in batch])
            logits, _ = model(features, mask)
            loss = F.cross_entropy(logits, labels)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            model.project()                    # keeps plan_trust in [0, 1]
            total += float(loss.detach()) * len(batch)
            correct += int((logits.argmax(1) == labels).sum())
    model.eval()
    return total / len(samples), correct / len(samples)


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--rounds", type=int, default=4, help="DAgger rounds after the BC round")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--no-mpc-prior", action="store_true", help="plain network without the residual MPC term")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-train", type=int, help="use only the first N training episodes (quick tests)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    train_eps, val_eps = episodes_for_split("train"), episodes_for_split("val")
    if args.max_train:
        train_eps = train_eps[:args.max_train]
    controllers = load_controllers()
    model = EdgeScoringPolicy(N_FEATURES, args.hidden, mpc_prior=not args.no_mpc_prior)
    log, best = [], -np.inf

    t0 = time.time()
    samples = collect(_collect_oracle_states, train_eps, None, args.hidden, args.workers)
    print(f"BC data: {len(samples)} oracle states from {len(train_eps)} training episodes "
          f"({time.time() - t0:.0f} s)", flush=True)

    for round_ in range(args.rounds + 1):
        if round_ > 0:                                   # DAgger: label the states the network reaches
            t0 = time.time()
            new = collect(_collect_dagger_states, train_eps, model.state_dict(), args.hidden, args.workers,
                          mpc_prior=model.mpc_prior)
            samples += new
            print(f"DAgger round {round_}: +{len(new)} states (total {len(samples)}, {time.time() - t0:.0f} s)",
                  flush=True)
        loss, accuracy = train_supervised(model, samples, args.epochs, args.lr, args.batch_size, args.seed + round_)
        val = rollout_network(model.state_dict(), val_eps, args.hidden, args.workers, mpc_prior=model.mpc_prior)
        row = dict(round=round_, n_states=len(samples), train_loss=loss, train_accuracy=accuracy,
                   **{f"val_{k}": v for k, v in summary_row(val, controllers).items()})
        log.append(row)
        print("  " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        if row["val_gap_closed_vs_mpc"] > best:
            best = row["val_gap_closed_vs_mpc"]
            save_model(model, RUNS / "bc_dagger.pt", {"round": round_, "val": row})
        pd.DataFrame(log).to_csv(RUNS / "bc_dagger_log.csv", index=False)
    print(f"best validation gap closed vs MPC: {best:.4f} -> {RUNS / 'bc_dagger.pt'}")


if __name__ == "__main__":
    main()
