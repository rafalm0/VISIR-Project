"""Integrity check of EVERY exported edge-weight file of one graph directory.

verify_edge_weights.py compares a few departures with VISIR reference products; this script instead
opens all files and checks that each one is complete and plausible:

  * the file loads fully (reading an .npz verifies the CRC of every stored array);
  * arrays, shape, dtype, time axis and metadata agree with the file's path and the graph;
  * finite values are positive, there is no all-blocked time column, and no two files are identical;
  * continuity: the weights 24 h (and 48 h) into departure d must equal the weights at the start of
    departure d+1 (d+2), because both describe the same valid time. This detects a wrong field folder.

Usage:  python check_weight_files.py --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06 --workers 4
Output: <graph-dir>/check_weight_files.csv  (one row per file) and a printed summary.
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd


def check_one_set(args):
    set_dir, n_edges = args
    rows = []
    previous = {}                      # departure datetime -> {column index: weights} kept for the continuity test
    for path in sorted(glob.glob(os.path.join(set_dir, "*.npz"))):
        row = dict(set=os.path.basename(set_dir), file=os.path.basename(path), ok=False, problem="")
        try:
            with np.load(path) as z:
                keys = set(z.files)
                time_h = z["time_h"]
                times = z["times"]
                meta = json.loads(str(z["meta"]))
                co2_t = z["co2_t"] if "co2_t" in keys else None
        except Exception as error:                      # unreadable / truncated / CRC error
            row["problem"] = f"cannot read: {type(error).__name__}: {error}"
            rows.append(row)
            continue

        problems = []
        atd = datetime.strptime(os.path.basename(path)[:13], "%Y%m%d_%H%M").replace(tzinfo=timezone.utc)
        dtau = timedelta(minutes=float(meta["Dtau_min"]))
        n_cols = int(meta["Ntau"]) + 1
        if time_h.shape != (n_edges, n_cols):
            problems.append(f"shape {time_h.shape} != {(n_edges, n_cols)}")
        if time_h.dtype != np.float32:
            problems.append(f"dtype {time_h.dtype}")
        expected_times = [(atd + k * dtau).strftime("%Y-%m-%dT%H:%M:%SZ") for k in range(n_cols)]
        if list(times) != expected_times:
            problems.append("time axis does not match the departure in the file name")
        if meta["atd"] != expected_times[0]:
            problems.append(f"meta atd {meta['atd']}")
        set_name = f"{meta['vessel']}__{meta['tag']}__F{meta['forcing']}".replace("__FF", "__F")
        if set_name != row["set"]:
            problems.append(f"meta says set {set_name}")

        finite = np.isfinite(time_h)
        values = time_h[finite]
        column_finite = finite.mean(axis=0)
        row.update(
            atd=expected_times[0], size_mb=os.path.getsize(path) / 1e6, campi_folder=meta.get("campi_folder"),
            finite_frac=float(finite.mean()), nan_frac=float(np.isnan(time_h).mean()),
            inf_frac=float(np.isinf(time_h).mean()),
            min_col_finite_frac=float(column_finite.min()), max_col_finite_frac=float(column_finite.max()),
            edges_never_open=int((~finite.any(axis=1)).sum()),
            time_min=float(values.min()), time_median=float(np.median(values)), time_max=float(values.max()),
            checksum=float(values.sum(dtype=np.float64)),
        )
        if values.min() <= 0:
            problems.append(f"non-positive sailing time {values.min()}")
        if column_finite.min() < 0.05:
            problems.append(f"a time column is almost fully blocked ({column_finite.min():.3f} open)")
        if co2_t is not None:
            if co2_t.shape != time_h.shape:
                problems.append("co2_t shape differs from time_h")
            co2_finite = np.isfinite(co2_t)
            if not np.array_equal(co2_finite, finite):
                problems.append("co2_t and time_h have different blocked entries")
            if co2_finite.any() and co2_t[co2_finite].min() < 0:
                problems.append("negative CO2")
            row["co2_checksum"] = float(co2_t[co2_finite].sum(dtype=np.float64))

        # continuity with earlier departures at the same valid time
        for lag_days in (1, 2):
            column = int(round(lag_days * 24 * 60 / float(meta["Dtau_min"])))
            earlier = previous.get(atd - timedelta(days=lag_days), {}).get(column)
            if earlier is None:
                continue
            now = time_h[:, 0]
            both = np.isfinite(earlier) & np.isfinite(now)
            mask_equal = float((np.isfinite(earlier) == np.isfinite(now)).mean())
            rel = np.abs(earlier[both] - now[both]) / now[both]
            row[f"cont{lag_days}d_mask_equal"] = mask_equal
            row[f"cont{lag_days}d_median_rel"] = float(np.median(rel)) if rel.size else np.nan
            row[f"cont{lag_days}d_p99_rel"] = float(np.percentile(rel, 99)) if rel.size else np.nan
        previous[atd] = {c: time_h[:, c].copy() for c in (48, 96) if c < time_h.shape[1]}
        previous.pop(atd - timedelta(days=3), None)

        row["problem"] = "; ".join(problems)
        row["ok"] = not problems
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    n_edges = len(np.load(os.path.join(args.graph_dir, "graph", "edges.npy")))
    set_dirs = sorted(d for d in glob.glob(os.path.join(args.graph_dir, "weights", "*")) if os.path.isdir(d))
    with Pool(min(args.workers, len(set_dirs))) as pool:
        rows = [r for part in pool.map(check_one_set, [(d, n_edges) for d in set_dirs]) for r in part]
    table = pd.DataFrame(rows)
    out = os.path.join(args.graph_dir, "check_weight_files.csv")
    table.to_csv(out, index=False)

    print(f"{len(table)} files in {len(set_dirs)} sets; ok: {int(table.ok.sum())}; with problems: {int((~table.ok).sum())}")
    print(table.groupby("set").agg(files=("file", "size"), ok=("ok", "sum"), first=("file", "min"), last=("file", "max"),
                                   finite_frac_min=("finite_frac", "min"), finite_frac_max=("finite_frac", "max")).to_string())
    if (~table.ok).any():
        print(table.loc[~table.ok, ["set", "file", "problem"]].to_string())
    duplicated = table[table.duplicated("checksum", keep=False)]
    print(f"files sharing an identical checksum with another file: {len(duplicated)}")
    print("report:", out)
    sys.exit(0 if table.ok.all() and duplicated.empty else 1)


if __name__ == "__main__":
    main()
