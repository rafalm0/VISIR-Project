"""Choose, on the validation weeks, what is then sailed once on the test weeks.

    python value_mpc/select_trust.py --runs val_fixed val_learned

From the voyages of the validation weeks (run_forecast.py) it picks, by the mean sailing time above
the oracle over all error levels sigma (each equally likely, the ship not knowing which):

    fixed      the best fixed trust (one number for every voyage);
    learned    the best learned-trust controller among those sailed (network and shift);
    told       per sigma, the best fixed trust for that sigma: the reference that knows sigma.

Output: runs/forecast_selected.json, and the validation table runs/forecast_validation.csv.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import argparse
import json

import pandas as pd

from forecast_tables import by_noise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    results = pd.concat([pd.read_parquet(RUNS / "forecast" / f"{name}.parquet") for name in args.runs])
    results = results.drop_duplicates(["method", "atd", "start", "arrival", "noise"])
    table = by_noise(results)
    table.to_csv(RUNS / "forecast_validation.csv")
    pd.set_option("display.width", 220)
    print(table.round(2).to_string())

    noises = [column for column in table.columns if column not in ("all", "reached")]
    fixed = table[[name.startswith("trust_") and name[6:].replace(".", "").isdigit() for name in table.index]].copy()
    fixed.loc["trust_0"] = table.loc["mpc_persistence"]          # trust 0 is MPC with persistence
    fixed.loc["trust_1"] = table.loc["mpc_forecast"]             # full trust (the same up to rare ties)
    learned = table[[name.startswith("learned:") for name in table.index]]
    selected = {"fixed": fixed["all"].idxmin(),
                "trust_told_sigma": {f"{noise:g}": float(fixed[noise].idxmin()[6:]) for noise in noises},
                "learned": learned["all"].idxmin() if len(learned) else None,
                "validation_above_oracle_pct": {name: round(float(table.loc[name, "all"]), 3) for name in table.index}}
    (RUNS / "forecast_selected.json").write_text(json.dumps(selected, indent=1))
    print(json.dumps({key: selected[key] for key in ("fixed", "trust_told_sigma", "learned")}, indent=1))


if __name__ == "__main__":
    main()
