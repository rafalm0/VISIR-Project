"""A statistical model of the weather, learned from the training days: the usual speed on every
edge at every time of the day, per season.

    python value_mpc/climatology.py              # about 10 min, reads the training days once

For each season (DJF, MAM, JJA, SON) and each of the 48 half-hour slots of the day (UTC):

    usual_speed[season, e, slot] = mean over the training days of  length(e) / time_h[e, column]   [knots]

where an edge that cannot be sailed counts as speed 0. Only the first 24 hours of each training
day's record are used, so that no weather of a validation or test day enters (a record covers
60 hours and therefore reaches into the following days).

This is what the forecasting controller (controllers.ForecastMPC) blends with the present weather:
the further ahead it looks, the less it trusts that the present weather persists and the more it
expects the usual weather of that hour.

Output: runs/climatology.npz with usual_speed [4, n_edges, 48] (float32), days [4] and the season names.

With --folds K the training weeks are also divided into K groups, and for each group a climatology
WITHOUT that group's days is written (runs/climatology_fold<k>.npz, runs/crossfit_folds.csv). The
forecasting controller can then be evaluated on the training days as well, each day with a
climatology that has not seen it (crossfit_forecast.py): more voyages, tighter intervals.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import argparse

import numpy as np

from data import Graph, Weather, load_split

SEASONS = ["DJF", "MAM", "JJA", "SON"]
SLOTS_PER_DAY = 48


def first_slot(atd):
    """Half-hour slot of the day (UTC) of weather column 0: "20220610_0300" -> 6."""
    return int(atd[9:11]) * 2 + int(atd[11:13]) // 30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=0, help="also write K leave-one-group-out climatologies")
    args = parser.parse_args()
    graph = Graph()
    split = load_split()
    train = split[split.split == "train"].copy()
    if args.folds:                                          # whole weeks stay together, as in the data split
        weeks = sorted(train.week.unique())
        order = np.random.default_rng(2022).permutation(len(weeks))
        fold_of_week = {weeks[i]: k % args.folds for k, i in enumerate(order)}
        train["fold"] = train.week.map(fold_of_week)
        train[["atd", "week", "season", "fold"]].to_csv(RUNS / "crossfit_folds.csv", index=False)
        fold_total = np.zeros((args.folds, len(SEASONS), graph.n_edges, SLOTS_PER_DAY), dtype=np.float32)
        fold_days = np.zeros((args.folds, len(SEASONS)), dtype=np.int64)
    total = np.zeros((len(SEASONS), graph.n_edges, SLOTS_PER_DAY), dtype=np.float32)
    days = np.zeros(len(SEASONS), dtype=np.int64)
    for n, row in enumerate(train.itertuples(), start=1):
        weather = Weather(row.atd)
        if weather.dtau_min != 30.0:
            raise ValueError("the climatology assumes half-hourly weather columns")
        with np.errstate(divide="ignore"):
            speed = graph.length_nm[:, None].astype(np.float32) / weather.time_h[:, :SLOTS_PER_DAY]
        speed[~np.isfinite(speed)] = 0.0                     # closed edges
        slots = (first_slot(row.atd) + np.arange(SLOTS_PER_DAY)) % SLOTS_PER_DAY
        season = SEASONS.index(row.season)
        total[season][:, slots] += speed
        days[season] += 1
        if args.folds:
            fold_total[row.fold, season][:, slots] += speed
            fold_days[row.fold, season] += 1
        if n % 25 == 0 or n == len(train):
            print(f"  {n}/{len(train)} training days read", flush=True)
    usual_speed = total / days[:, None, None]
    np.savez(RUNS / "climatology.npz", usual_speed=usual_speed, days=days, seasons=np.array(SEASONS))
    for k in range(args.folds):                             # everything except group k
        without = (total - fold_total[k]) / (days - fold_days[k])[:, None, None]
        np.savez(RUNS / f"climatology_fold{k}.npz", usual_speed=without, days=days - fold_days[k], seasons=np.array(SEASONS))
    print(f"training days per season: {dict(zip(SEASONS, days.tolist()))}; "
          f"mean usual speed {usual_speed.mean():.2f} kn; -> {RUNS / 'climatology.npz'}")


if __name__ == "__main__":
    main()
