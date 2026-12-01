"""Choose how much the policy's prior trusts the plan, or the forecast, by a line search (model.py).

    python data/rl_adapted/rl/tune_trust.py --trust plan     [--config config_sailboat.yaml] --visibility 0.05
    python data/rl_adapted/rl/tune_trust.py --trust forecast [--config config_sailboat.yaml] --forecast-noise 0.25

Before any training, the network's policy is a blend of model-based controllers: it takes the edge
that minimises

    (1 - alpha) * est_excess_cost  +  alpha * other_excess_cost

    alpha = 0   MPC with persistence: rate the edges with the weather the ship sees now
    alpha = 1   --trust plan:     the baseline plan (plan_excess_cost: the weather of the plan)
                --trust forecast: MPC on the forecast (forecast_excess_cost: the forecast weather)

Which of the two is better depends on how much the ship sees and on how good the forecast is. This
script sails every candidate alpha greedily on the VALIDATION weeks and keeps the one with the lowest
total cost (ties: the smaller alpha). It is a one-parameter policy search without gradients; PPO
then starts from its result.

Outputs (runs directory of the configuration, visibility and forecast noise):
    trust_search.csv   one row per alpha: gap closed vs MPC and vs the baseline, cost above the oracle
    blend.pt           the untrained network with the chosen alpha (start of train_ppo.py --init .../blend.pt;
                       evaluate.py reports it as the method "blend")
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import RUNS, add_config_argument

import argparse

import pandas as pd
import torch

from evaluation import episodes_for_split, load_controllers, rollout_network, save_model, summary_row
from features import N_FEATURES
from model import EdgeScoringPolicy


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--trust", choices=["plan", "forecast"], required=True, help="which weight of the blend to search")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--beta", type=float, default=2000.0, help="sharpness of the prior stored in blend.pt")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    episodes, controllers = episodes_for_split("val"), load_controllers()
    rows, best = [], None
    for alpha in sorted(args.alphas):
        model = EdgeScoringPolicy(N_FEATURES, args.hidden, mpc_prior=True, beta_init=args.beta, value_prior=True)
        with torch.no_grad():
            getattr(model, f"{args.trust}_trust").fill_(alpha)
        result = summary_row(rollout_network(model.state_dict(), episodes, args.hidden, args.workers), controllers)
        rows.append(dict(trust=args.trust, alpha=alpha, **result))
        print(f"{args.trust} trust {alpha:.2f}: gap closed vs MPC {result['gap_closed_vs_mpc']:+.4f}, vs baseline "
              f"{result['gap_closed_vs_baseline']:+.4f}, above the oracle {result['excess_vs_oracle_pct']:.3f} %, "
              f"reaches the port {result['reached_port']:.3f}", flush=True)
        if best is None or result["gap_closed_vs_mpc"] > best[1] + 1e-9:
            best = (alpha, result["gap_closed_vs_mpc"], model)
    pd.DataFrame(rows).to_csv(RUNS / "trust_search.csv", index=False)
    save_model(best[2], RUNS / "blend.pt", {f"{args.trust}_trust": best[0], "val_gap_closed_vs_mpc": best[1]})
    print(f"chosen {args.trust} trust {best[0]:.2f} (validation gap closed vs MPC {best[1]:+.4f}) -> {RUNS / 'blend.pt'}")


if __name__ == "__main__":
    main()
