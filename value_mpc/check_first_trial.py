"""Regression check: this folder's code must reproduce the first trial's sailboat results.

    python value_mpc/check_first_trial.py           (after run_controllers.py)

The first trial (data/rl_adapted/rl/, not imported here) sailed the same voyages with its own
environment. For the three controllers both have (departure plan re-planned when blocked, MPC with
persistence, oracle) the cost of every voyage is compared, and the summary numbers quoted in the
first trial's report are recomputed. Output: runs/regression_first_trial.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COST_KEY, REPO, RUNS

import numpy as np
import pandas as pd

from data import load_split
from evaluate import VOYAGE, summary_table

FIRST_TRIAL = REPO / "data/rl_adapted/rl/runs_sailboat/controllers.parquet"
SHARED = ["replan_when_blocked", "mpc_persistence", "oracle"]
QUOTED = {("all", "replan_when_blocked"): 8.85, ("all", "mpc_persistence"): 4.66,       # % above the oracle
          ("test", "replan_when_blocked"): 7.04, ("test", "mpc_persistence"): 3.88}


def main():
    new = pd.read_parquet(RUNS / "controllers.parquet")
    old = pd.read_parquet(FIRST_TRIAL)
    rows = []
    for method in SHARED:
        both = new[new.method == method].merge(old[old.method == method], on=VOYAGE, suffixes=("", "_first"))
        difference = (both[COST_KEY] - both[f"{COST_KEY}_first"]).abs()
        rows.append(dict(check="per voyage", method=method, voyages=len(both),
                         same_outcome=bool((both.failure == both.failure_first).all()),
                         same_route=int((both.path_visir_ids == both.path_visir_ids_first).sum()),
                         largest_cost_difference=float(np.nanmax(difference)),
                         voyages_differing=int((difference > 1e-9).sum())))
    split = load_split()
    test_days = set(split.atd[split.split == "test"])
    for name, part in [("all", new), ("test", new[new.atd.isin(test_days)])]:
        table = summary_table(part[part.method.isin(SHARED)]).set_index("method")
        for method in SHARED[:2]:
            value = table.loc[method, "above_oracle_pct"]
            rows.append(dict(check=f"above the oracle, {name} voyages (%)", method=method, voyages=int(table.loc[method, "n"]),
                             value=round(float(value), 4), first_trial=QUOTED[(name, method)],
                             agrees=bool(abs(value - QUOTED[(name, method)]) < 0.005)))
    report = pd.DataFrame(rows)
    report.to_csv(RUNS / "regression_first_trial.csv", index=False)
    pd.set_option("display.width", 200)
    print(report.to_string(index=False))
    ok = report.same_outcome.dropna().all() and report.agrees.dropna().all()
    print("REGRESSION CHECK PASSED" if ok else "REGRESSION CHECK FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
