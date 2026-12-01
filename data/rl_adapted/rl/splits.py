"""Train / validation / test split of the departures by whole ISO weeks.

Why weeks: weather is correlated over several days, so neighbouring departures are not
independent. Assigning whole weeks to one split keeps near-duplicate days out of the test
set. Why per season: storms are much more frequent in winter, so the weeks of each
meteorological season (DJF, MAM, JJA, SON) are shuffled and divided separately; every
split then contains every season.

    python data/rl_adapted/rl/splits.py [--config config_sailboat.yaml]   # writes splits.csv, prints a summary
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import BASE_RUNS, CONFIG, add_config_argument, load_graph_and_weights

import argparse

import numpy as np
import pandas as pd

SEASON_OF_MONTH = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                   6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def make_splits(departures, seed, fractions):
    """departures: list of 'YYYYMMDD_HHMM' strings. Returns a DataFrame with one row each."""
    table = pd.DataFrame({"atd": departures})
    dates = pd.to_datetime(table["atd"], format="%Y%m%d_%H%M")
    iso = dates.dt.isocalendar()
    table["week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
    table["season"] = dates.dt.month.map(SEASON_OF_MONTH)

    # A week belongs to the season of its first departure (weeks rarely straddle seasons).
    week_season = table.groupby("week")["season"].first()

    rng = np.random.default_rng(seed)
    week_split = {}
    for season in ["DJF", "MAM", "JJA", "SON"]:
        weeks = sorted(week_season[week_season == season].index)
        rng.shuffle(weeks)
        n_val = round(fractions["val"] * len(weeks))
        n_test = round(fractions["test"] * len(weeks))
        for i, week in enumerate(weeks):
            if i < n_test:
                week_split[week] = "test"
            elif i < n_test + n_val:
                week_split[week] = "val"
            else:
                week_split[week] = "train"
    table["split"] = table["week"].map(week_split)
    return table


def load_splits():
    """Read runs/splits.csv (create it with this script first)."""
    return pd.read_csv(BASE_RUNS / "splits.csv", dtype={"atd": str})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.parse_args()
    graph, weights = load_graph_and_weights()
    departures = weights.departures(CONFIG["data"]["weight_set"])
    table = make_splits(departures, CONFIG["split"]["seed"], CONFIG["split"]["fractions"])
    table.to_csv(BASE_RUNS / "splits.csv", index=False)

    print(f"{len(table)} departures, {table['week'].nunique()} ISO weeks -> {BASE_RUNS / 'splits.csv'}")
    summary = pd.crosstab(table["season"], table["split"], margins=True).loc[["DJF", "MAM", "JJA", "SON", "All"]]
    print("departures per season and split:")
    print(summary[["train", "val", "test", "All"]].to_string())
    print("weeks per split:", table.groupby("split")["week"].nunique().to_dict())
