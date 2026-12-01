"""Tables of the forecast experiment (from the rows written by run_forecast.py).

    by_noise(results)            mean sailing time above the oracle [%] per controller (rows) and sigma (columns),
                                 and over all sigmas ("all": every sigma equally likely, the ship not knowing which)
    difference(results, a, b)    how far controller a is ahead of controller b [points of the oracle's time],
                                 per sigma and over all, with a 95 % interval (departures resampled)
"""
import numpy as np
import pandas as pd

from common import COST_KEY

VOYAGE = ["atd", "start", "arrival", "noise"]


def excess_table(results):
    """One row per voyage and sigma, one column per controller: cost above the oracle [%].
    Voyages that a controller does not finish are NaN; voyages without an oracle route are dropped."""
    wide = results.pivot_table(index=VOYAGE, columns="method", values=COST_KEY, dropna=False)
    wide = wide[wide["oracle"].notna()]
    return 100.0 * wide.div(wide["oracle"], axis=0) - 100.0


def by_noise(results):
    excess = excess_table(results)
    complete = excess.dropna()                                 # voyages every controller finished
    table = complete.groupby(level="noise").mean().T
    table["all"] = complete.mean()
    table["reached"] = excess.notna().mean()
    return table.sort_values("all")


def difference(results, method, other, n_resamples=2000, seed=0):
    excess = excess_table(results)[[method, other]].dropna()
    gain = (excess[other] - excess[method]).rename("gain").reset_index()
    rng = np.random.default_rng(seed)
    rows = []
    for label, part in [(noise, gain[gain.noise == noise]) for noise in sorted(gain.noise.unique())] + [("all", gain)]:
        per_departure = part.groupby("atd").gain.agg(["sum", "count"])
        picks = rng.integers(0, len(per_departure), size=(n_resamples, len(per_departure)))
        means = per_departure["sum"].values[picks].sum(axis=1) / per_departure["count"].values[picks].sum(axis=1)
        rows.append({"noise": label, "n": len(part), "ahead_pp": part.gain.mean(),
                     "lo": np.percentile(means, 2.5), "hi": np.percentile(means, 97.5),
                     "better": int((part.gain > 1e-9).sum()), "worse": int((part.gain < -1e-9).sum())})
    return pd.DataFrame(rows)
