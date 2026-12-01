"""How much does the learned correction gain, on all voyages it has not been trained on?

    python value_mpc/summarise_learning.py      (after final_test.py and the crossfit_*.py runs)

For each learned controller two sets of out-of-sample voyages exist:
    test weeks      110 voyages, sailed once by final_test.py with the network chosen on validation
    training weeks  502 voyages, each sailed by a network trained without its group of weeks
                    (crossfit_learned.py, crossfit_forecast.py), with the settings chosen on validation
They are reported separately and pooled (612 voyages). The validation weeks are left out: they
were used to choose.

Outputs (runs/):
    out_of_sample.csv     gain over MPC with persistence (per cent of the oracle's cost) with 95 %
                          bootstrap intervals, and the number of voyages better / worse than MPC
    where_it_helps.csv    the pooled gain of each controller by season, direction and length of the voyage
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COST_KEY, RUNS

import numpy as np
import pandas as pd

from data import load_split
from evaluate import MPC, ORACLE, VOYAGE, bootstrap_interval

# controller: (name in test_results.parquet, cross-fit file)
CONTROLLERS = {"learned correction, rollout targets": ("learned_value_rollout", "crossfit_rollout.parquet"),
               "learned correction, hindsight targets": ("learned_value", "crossfit_hindsight.parquet"),
               "learned correction, hindsight targets, no history": ("learned_value_no_history", "crossfit_no_history.parquet"),
               "MPC on the forecast from the usual weather": ("forecast_mpc", "crossfit_forecast.parquet")}


def gains(results, method):
    """Per voyage: 100 * (MPC cost - cost) / oracle cost, for the voyages on which all three arrive."""
    name = [m for m in results.method.unique() if m == method or (method == "forecast_mpc" and m.startswith(method))][0]
    wide = results.pivot(index=VOYAGE, columns="method", values=COST_KEY).dropna(subset=[ORACLE, MPC, name])
    return (100 * (wide[MPC] - wide[name]) / wide[ORACLE]).rename("gain").reset_index()


def row(label, part, gain):
    low, high = bootstrap_interval(gain.gain.values, gain.atd.values)
    return dict(controller=label, voyages=part, n=len(gain), ahead_of_mpc_pp=gain.gain.mean(), lo=low, hi=high,
                better=int((gain.gain > 1e-9).sum()), worse=int((gain.gain < -1e-9).sum()),
                same=int((gain.gain.abs() <= 1e-9).sum()))


def main():
    test = pd.read_parquet(RUNS / "test_results.parquet")
    split = load_split().set_index("atd")
    rows, strata = [], []
    for label, (method, crossfit_file) in CONTROLLERS.items():
        if not (RUNS / crossfit_file).exists():
            continue
        on_test = gains(test, method)
        on_train = gains(pd.read_parquet(RUNS / crossfit_file), "learned_value" if "learned" in label else method)
        pooled = pd.concat([on_test, on_train], ignore_index=True)
        rows += [row(label, "test weeks", on_test), row(label, "training weeks, cross-fitted", on_train),
                 row(label, "pooled", pooled)]
        pooled["season"] = pooled.atd.map(split.season)
        references = pd.concat([test, pd.read_parquet(RUNS / crossfit_file)])
        oracle = references[references.method == ORACLE].set_index(VOYAGE)[COST_KEY]
        pooled["oracle_h"] = oracle.reindex(pd.MultiIndex.from_frame(pooled[VOYAGE])).values
        pooled["length"] = pd.qcut(pooled.oracle_h, 3, labels=["short third", "middle third", "long third"])
        for column in ["season", "start", "length"]:
            for value, part in pooled.groupby(column, observed=True):
                strata.append(dict(row(label, f"{column} = {value}", part), stratum=column))
    table, where = pd.DataFrame(rows), pd.DataFrame(strata)
    table.to_csv(RUNS / "out_of_sample.csv", index=False)
    where.to_csv(RUNS / "where_it_helps.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(where[where.controller == list(CONTROLLERS)[0]].drop(columns="controller").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
