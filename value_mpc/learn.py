"""The whole learning procedure: targets, training, aggregation rounds, choice on the validation weeks.

    python value_mpc/learn.py --rounds 3 --workers 3

Round 0   states visited by MPC with persistence on the training weeks, labelled by the solver
          (make_dataset.py); the network is trained on them (train.py); its checkpoints and several
          values of lam sail the validation weeks (validate.py).
Round r   the best controller so far (lowest mean cost above the oracle on the validation weeks)
          sails the training weeks; the states IT visits are labelled and added to the data; the
          network is trained again on everything and validated again. A learned controller leaves
          the states MPC visits, so it must also be trained where it actually sails (the idea of
          DAgger, Ross et al. 2011).
At the end the best (round, checkpoint, lam) on the validation weeks is written to
runs/selected.json. The test weeks are not touched here (final_test.py).

Ablations: `--tag no_history --groups now time place --states-from full` runs the same procedure
without the history features. It reuses the states recorded by the main run (tag "full") and only
trains and validates.
Every stage skips work whose output exists, so the script can be started again after an interruption.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, RUNS

import argparse
import json
import subprocess

import pandas as pd

import validate

LAMS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def python(script, *arguments):
    command = [sys.executable, str(HERE / script)] + [str(a) for a in arguments]
    print("$", " ".join(command[1:]), flush=True)
    subprocess.run(command, check=True)


def best_row(summary):
    """The learned controller with the lowest mean cost above the oracle (name "<checkpoint>@<lam>")."""
    learned = summary[summary.method.str.contains("@")]
    return learned.loc[learned.above_oracle_pct.idxmin()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3, help="aggregation rounds after round 0")
    parser.add_argument("--tag", default="full", help="name of this run (prefix of its models and tables)")
    parser.add_argument("--groups", nargs="+", default=["now", "history", "time", "place"])
    parser.add_argument("--states-from", help="tag of another run whose recorded states are reused (no new sailing)")
    parser.add_argument("--target", default="hindsight", choices=["hindsight", "rollout"],
                        help="solver target the network is fitted to (make_dataset.py)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    data_tag = args.states_from or args.tag
    history, best = [], None
    for r in range(args.rounds + 1):
        dataset = f"{data_tag}_round{r}"
        if not args.states_from:
            behaviour = [] if r == 0 else ["--model", RUNS / "models" / f"{best['checkpoint']}.pt", "--lam", best["lam"]]
            python("make_dataset.py", "--name", dataset, "--split", "train", "--workers", args.workers,
                   "--targets", args.target, *behaviour)
        name = f"{args.tag}_r{r}"
        epochs = list(range(20, args.epochs + 1, 20))
        checkpoints = [RUNS / "models" / f"{name}_e{e}.pt" for e in epochs]
        if not all(c.exists() for c in checkpoints):
            python("train.py", "--data", *[f"{data_tag}_round{i}" for i in range(r + 1)], "--name", name,
                   "--groups", *args.groups, "--target", args.target, "--epochs", args.epochs, "--save-every", 20)
        summary = validate.run(f"val_{name}", [str(c) for c in checkpoints], LAMS, "val", args.workers)
        row = best_row(summary)
        checkpoint, lam = row.method.split("@")
        mpc = summary.set_index("method").loc["mpc_persistence"]
        entry = dict(round=r, checkpoint=checkpoint, lam=float(lam), val_above_oracle_pct=float(row.above_oracle_pct),
                     val_ahead_of_mpc_pp=float(row.ahead_of_mpc_pp), val_ahead_lo=float(row.ahead_of_mpc_pp_lo),
                     val_ahead_hi=float(row.ahead_of_mpc_pp_hi), val_mpc_above_oracle_pct=float(mpc.above_oracle_pct))
        history.append(entry)
        print(f"round {r}: best on validation {row.method}: {row.above_oracle_pct:.3f} % above the oracle "
              f"(MPC {mpc.above_oracle_pct:.3f} %), ahead of MPC {row.ahead_of_mpc_pp:+.3f} "
              f"[{row.ahead_of_mpc_pp_lo:.3f}, {row.ahead_of_mpc_pp_hi:.3f}]", flush=True)
        if best is None or entry["val_above_oracle_pct"] < best["val_above_oracle_pct"]:
            best = entry
    pd.DataFrame(history).to_csv(RUNS / f"learning_{args.tag}.csv", index=False)
    selected_file = RUNS / ("selected.json" if args.tag == "full" else f"selected_{args.tag}.json")
    selected_file.write_text(json.dumps(best, indent=2))
    print(f"selected: {best} -> {selected_file}")


if __name__ == "__main__":
    main()
