"""Tables that compare controllers on a set of voyages.

A voyage is one (departure, start port, arrival port). The measures, per controller:

    reached            share of the voyages that have an oracle route on which the controller arrives
    above_oracle_pct   mean over voyages of 100 * (cost / oracle cost - 1)
    saving_pct         mean over voyages of 100 * (baseline cost - cost) / baseline cost
    ahead_of_mpc_pp    mean over voyages of 100 * (MPC cost - cost) / oracle cost: by how many
                       percentage points of the oracle's cost the controller beats MPC with persistence
    *_lo, *_hi         95 % bootstrap interval: departure days are resampled with replacement
                       (both directions of a day stay together, they share the weather), 2,000 times

Means are taken over the voyages on which the oracle, the baseline, MPC with persistence and the
controller itself all reach the port, so that every controller is averaged over comparable voyages.
"""
import numpy as np
import pandas as pd

from common import COST_KEY

VOYAGE = ["atd", "start", "arrival"]
BASELINE, MPC, ORACLE = "replan_when_blocked", "mpc_persistence", "oracle"


def wide_costs(results):
    """One row per voyage, one cost column per controller (NaN = did not arrive)."""
    return results.pivot(index=VOYAGE, columns="method", values=COST_KEY)


def bootstrap_interval(values, departures, n_resamples=2000, seed=0):
    """95 % interval of the mean of `values` when departure days are resampled."""
    groups = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(departures))
    sums, counts = groups.sum().values, groups.count().values
    picks = np.random.default_rng(seed).integers(0, len(sums), size=(n_resamples, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


def summary_table(results, methods=None):
    """One row per controller with the measures described at the top of this file."""
    wide = wide_costs(results)
    wide = wide[wide[ORACLE].notna()]
    rows = []
    for method in methods or [m for m in wide.columns if m != ORACLE]:
        d = wide.dropna(subset=[BASELINE, MPC, method])
        row = dict(method=method, n=len(wide), reached=wide[method].notna().mean(), n_compared=len(d),
                   mean_cost=d[method].mean())
        measures = {"above_oracle_pct": 100 * (d[method] / d[ORACLE] - 1),
                    "saving_pct": 100 * (d[BASELINE] - d[method]) / d[BASELINE],
                    "ahead_of_mpc_pp": 100 * (d[MPC] - d[method]) / d[ORACLE]}
        for name, values in measures.items():
            low, high = bootstrap_interval(values.values, d.index.get_level_values("atd"))
            row.update({name: values.mean(), f"{name}_lo": low, f"{name}_hi": high})
        row.update(better_than_mpc=int((d[method] < d[MPC] - 1e-9).sum()),
                   worse_than_mpc=int((d[method] > d[MPC] + 1e-9).sum()))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(results, method, other):
    """Mean of 100 * (cost of `other` - cost of `method`) / oracle cost with its bootstrap interval:
    positive = `method` is better. Voyages on which both arrive."""
    wide = wide_costs(results).dropna(subset=[ORACLE, method, other])
    values = 100 * (wide[other] - wide[method]) / wide[ORACLE]
    low, high = bootstrap_interval(values.values, wide.index.get_level_values("atd"))
    return dict(method=method, other=other, n=len(wide), mean=values.mean(), lo=low, hi=high)
