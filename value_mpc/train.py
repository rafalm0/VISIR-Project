"""Fit the advantage network (model.py) to the solver's targets (make_dataset.py; --target chooses
the hindsight or the rollout target).

    python value_mpc/train.py --data round0 --name r0
    python value_mpc/train.py --data round0 round1 --name r1_no_history --groups now time

Supervised regression: for every recorded state and every shortlisted edge e other than MPC's
choice, the network's advantage(e) should match advantage*(e). Loss: Huber (linear beyond 1 % of
the reference cost, so that a few extreme targets do not dominate), with weight 1 / (1 + excess(e))
so that edges MPC rates close to its favourite, the ones that can actually change the decision,
count most. Adam, mini-batches of whole states.

Which checkpoint is used is NOT decided here: checkpoints are saved every --save-every epochs
(runs/models/<name>_e<epoch>.pt) and compared by sailing the validation weeks (validate.py).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import argparse

import numpy as np
import pandas as pd
import torch

from features import SHORTLIST_SIZE
from make_dataset import TARGET_KEYS, load_dataset
from model import ALL_GROUPS, ValueCorrection, save_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help="dataset folders in runs/dataset/")
    parser.add_argument("--name", required=True, help="checkpoints are runs/models/<name>_e<epoch>.pt")
    parser.add_argument("--groups", nargs="+", default=list(ALL_GROUPS), help="feature groups the network sees")
    parser.add_argument("--target", default="hindsight", choices=list(TARGET_KEYS), help="which solver target to fit")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256, help="states per mini-batch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--without-fold", type=int, help="leave out the departures of this group of "
                        "runs/crossfit_folds.csv (crossfit_learned.py)")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)

    without = set()
    if args.without_fold is not None:
        folds = pd.read_csv(RUNS / "crossfit_folds.csv")
        without = set(folds.atd[folds.fold == args.without_fold])
    data = load_dataset(args.data, without)
    tables = torch.as_tensor(data["tables"])
    target = torch.as_tensor(data[TARGET_KEYS[args.target][0]])
    excess = torch.as_tensor(data["excess"])
    is_edge = torch.arange(SHORTLIST_SIZE)[None, :] < torch.as_tensor(data["n_edges"])[:, None]
    weight = is_edge.float() / (1.0 + excess)
    weight[:, 0] = 0.0                                     # MPC's choice has advantage 0 by construction
    n_states = len(tables)
    print(f"{n_states} states from {args.data}, {int(is_edge.sum())} edges; target {args.target}; "
          f"feature groups {args.groups}", flush=True)

    model = ValueCorrection(args.groups)
    model.set_scaling(tables, is_edge)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    huber = torch.nn.HuberLoss(reduction="none", delta=1.0)
    (RUNS / "models").mkdir(exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = generator.permutation(n_states)
        total, total_weight = 0.0, 0.0
        for start in range(0, n_states, args.batch):
            rows = torch.as_tensor(order[start:start + args.batch])
            loss_per_edge = huber(model(tables[rows]), target[rows]) * weight[rows]
            loss = loss_per_edge.sum() / weight[rows].sum()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss_per_edge.sum())
            total_weight += float(weight[rows].sum())
        if epoch % args.save_every == 0 or epoch == args.epochs:
            model.eval()
            save_model(model, RUNS / "models" / f"{args.name}_e{epoch}.pt", data=args.data, epoch=epoch, target=args.target)
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch}: weighted Huber loss {total / total_weight:.4f}", flush=True)


if __name__ == "__main__":
    main()
