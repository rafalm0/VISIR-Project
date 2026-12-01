"""Fit the trust network to hindsight costs.

    python value_mpc/train_trust.py --name trust_r0 --data round0
    python value_mpc/train_trust.py --name trust_r1 --data round0 round1 --loss regret

The network maps the evidence about the forecast to a trust w; the learned cost-to-go of a candidate is

    Q(e) = (1 - w) * Q_pers(e) + w * Q_fc(e).

Two ways to fit it to the hindsight cost Q_true(e) (the rest of the voyage on the best route under the true weather):

    --loss value    Q should predict Q_true: Huber loss between the two, each taken relative to its
                    mean over the candidates of the state (only differences between edges matter);
    --loss regret   the edge chosen with Q should be cheap in hindsight: the choice is softened to
                    p(e) ~ exp(-Q(e) / TEMPERATURE) and the expected hindsight regret
                    sum_e p(e) * (Q_true(e) - min Q_true) is minimised.

All costs are in per cent of the voyage's reference cost. Every eighth training departure is held
out to print how the fit generalises; which network is used is decided later by sailing the
validation weeks (run_forecast.py). The table printed at the end is computed on the held-out states:
the mean hindsight regret of the edge each rule would choose, and the mean trust, per sigma.

Output: runs/models/<name>.pt
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import argparse

import numpy as np
import pandas as pd
import torch

from data import departures
from make_trust_dataset import load_trust_dataset
from trust import EVIDENCE, TRUST_WITHOUT_EVIDENCE, TrustNet, save_trust_net

LIMIT = 30.0          # costs are cut at +-30 % of the reference cost (unreachable heads are far beyond)
TEMPERATURE = 0.2     # softness of the choice in the regret loss [% of the reference cost]


def tensors(data):
    mask = torch.as_tensor(~np.isnan(data["q_pers"]))
    clean = lambda key: torch.as_tensor(np.clip(np.nan_to_num(data[key], nan=0.0), -LIMIT, LIMIT))
    return torch.as_tensor(data["evidence"]), clean("q_pers"), clean("q_fc"), clean("q_true"), mask


def blended(trust, q_pers, q_fc):
    return (1.0 - trust)[:, None] * q_pers + trust[:, None] * q_fc


def loss_value(q, q_true, mask):
    centre = lambda x: x - (x * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    error = torch.nn.functional.huber_loss(centre(q), centre(q_true), reduction="none", delta=1.0)
    return ((error * mask).sum(1) / mask.sum(1)).mean()


def regret_of(q_true, mask):
    return q_true - torch.where(mask, q_true, torch.full_like(q_true, np.inf)).min(1, keepdim=True).values


def loss_regret(q, q_true, mask):
    chosen = torch.softmax(torch.where(mask, -q / TEMPERATURE, torch.full_like(q, -np.inf)), dim=1)
    return (chosen * torch.where(mask, regret_of(q_true, mask), torch.zeros_like(q))).sum(1).mean()


def hard_regret(trust, q_pers, q_fc, q_true, mask):
    """Hindsight regret of the edge chosen with the given trust per state [% of the reference cost]."""
    q = torch.where(mask, blended(trust, q_pers, q_fc), torch.full_like(q_pers, np.inf))
    return regret_of(q_true, mask).gather(1, q.argmin(1, keepdim=True)).squeeze(1)


def report(model, data):
    evidence, q_pers, q_fc, q_true, mask = tensors(data)
    with torch.no_grad():
        learned = model(evidence)
    skill = torch.where(evidence[:, EVIDENCE.index("checked")] > 0,
                        evidence[:, EVIDENCE.index("skill_long")].clamp(0, 1), torch.tensor(TRUST_WITHOUT_EVIDENCE))
    rules = {"trust 0": torch.zeros_like(learned), "trust 0.5": torch.full_like(learned, 0.5),
             "trust 1": torch.ones_like(learned), "skill rule": skill, "learned": learned}
    table = pd.DataFrame({name: hard_regret(trust, q_pers, q_fc, q_true, mask).numpy() for name, trust in rules.items()})
    table["learned trust"] = learned.numpy()
    table["noise"] = data["noise"]
    out = table.groupby("noise").mean()
    out.loc["all"] = table.drop(columns="noise").mean()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--loss", choices=["value", "regret"], default="value")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--without-fold", type=int, default=None, help="leave out one fifth of the weeks (cross-fitting)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    train_atds = departures("train")
    if args.without_fold is not None:
        folds = pd.read_csv(RUNS / "crossfit_folds.csv")           # written by climatology.py --folds 5
        left_out = set(folds.atd[folds.fold == args.without_fold])
        train_atds = [atd for atd in train_atds if atd not in left_out]
    held_out = set(train_atds[7::8])
    fit = load_trust_dataset(args.data, set(train_atds) - held_out)
    check = load_trust_dataset(args.data, held_out)
    print(f"{len(fit['n'])} states to fit, {len(check['n'])} held out", flush=True)

    model = TrustNet()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = {"value": loss_value, "regret": loss_regret}[args.loss]
    evidence, q_pers, q_fc, q_true, mask = tensors(fit)
    held = tensors(check)
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(evidence))
        for start in range(0, len(order), 512):
            rows = order[start:start + 512]
            loss = loss_function(blended(model(evidence[rows]), q_pers[rows], q_fc[rows]), q_true[rows], mask[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            with torch.no_grad():
                fit_loss = loss_function(blended(model(evidence), q_pers, q_fc), q_true, mask).item()
                held_loss = loss_function(blended(model(held[0]), held[1], held[2]), held[3], held[4]).item()
            print(f"epoch {epoch:3d}  loss {fit_loss:.4f}  held out {held_loss:.4f}", flush=True)

    (RUNS / "models").mkdir(exist_ok=True)
    save_trust_net(model, RUNS / "models" / f"{args.name}.pt", loss=args.loss, data=args.data, epochs=args.epochs)
    table = report(model.eval(), check)
    table.to_csv(RUNS / "models" / f"{args.name}_held_out.csv")
    pd.set_option("display.width", 200)
    print("held-out states: hindsight regret of the chosen edge [% of the reference cost] and learned trust, per sigma")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
