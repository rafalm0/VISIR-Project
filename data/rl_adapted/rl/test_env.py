"""Consistency test: routes replayed in RoutingEnv must reproduce the baseline table.

For random (departure, direction) pairs, the oracle, initial-condition and least-distance
routes stored in baselines/routes.parquet (computed with oracle.py, itself validated against
VISIR) are sailed step by step in the environment. Checks:
  * a route that is feasible in the table: every edge is a valid (unmasked) action when it is
    taken, the episode ends exactly at the arrival port, and the accumulated cost and time
    equal the stored values (to 1e-6);
  * a route that is infeasible in the table (the sailboat's open-loop plans often are): the
    environment must also find at least one edge that is masked when it is reached.

    python data/rl_adapted/rl/test_env.py [--config config_sailboat.yaml] [--cases 20]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import CONFIG, COST, OBJECTIVE, REPO, add_config_argument

import argparse
import time
import numpy as np
import pandas as pd

from env import RoutingEnv


def sail_path(env, atd, direction, visir_ids):
    """Follow a given node path in the env; returns (cost, hours, n_masked_steps, terminated)."""
    path = [env.graph.idx[int(n)] for n in visir_ids.split()]
    obs, info = env.reset(atd, direction)
    assert path[0] == env.start, "route does not start at the start port"
    masked_steps, terminated = 0, False
    for u, v in zip(path[:-1], path[1:]):
        edge = env.graph.edge_of[(u, v)]
        action = int(np.flatnonzero(obs["edges"] == edge)[0])
        if not obs["mask"][action]:
            masked_steps += 1
            break                              # the route cannot be continued
        obs, reward, terminated, truncated, info = env.step(action)
    return info["cost"], info["elapsed_h"], masked_steps, terminated


def main():
    parser = argparse.ArgumentParser()
    add_config_argument(parser)
    parser.add_argument("--cases", type=int, default=20)
    n_cases = parser.parse_args().cases

    routes = pd.read_parquet(REPO / CONFIG["data"]["baselines"])
    routes = routes[routes["set"] == CONFIG["data"]["weight_set"]]
    cases = routes[["atd", "start", "arrival"]].drop_duplicates().sample(n_cases, random_state=1)
    methods = [f"oracle_{OBJECTIVE}", f"ic_{OBJECTIVE}", "dist"]

    env = RoutingEnv()
    rows, t0, steps = [], time.time(), 0
    for _, case in cases.iterrows():
        same = routes[(routes.atd == case.atd) & (routes.start == case.start) & (routes.arrival == case.arrival)]
        for _, r in same[same.method.isin(methods) & (same.n_legs > 0)].iterrows():
            cost, hours, masked, done = sail_path(env, r.atd, (r.start, r.arrival), r.path_visir_ids)
            steps += r.n_legs
            feasible = bool(np.isfinite(r.time_h))
            if feasible:
                ok = abs(cost - r[COST]) < 1e-6 and abs(hours - r.time_h) < 1e-6 and masked == 0 and done
            else:
                ok = masked > 0
            rows.append(dict(atd=r.atd, direction=f"{r.start}->{r.arrival}", method=r.method, feasible=feasible,
                             cost_diff=abs(cost - r[COST]) if feasible else np.nan,
                             hours_diff=abs(hours - r.time_h) if feasible else np.nan,
                             masked_steps=masked, terminated=done, ok=ok))
    df = pd.DataFrame(rows)
    elapsed = time.time() - t0
    print(f"{len(df)} routes replayed ({n_cases} departure/direction pairs), {steps} steps, "
          f"{elapsed:.1f} s ({1000 * elapsed / steps:.1f} ms per step incl. weight loading)")
    print(f"feasible routes: {int(df.feasible.sum())}, max |cost diff| {df.cost_diff.max():.2e}, "
          f"max |time diff| {df.hours_diff.max():.2e} h; infeasible routes: {int((~df.feasible).sum())}, "
          f"all found blocked in the env: {bool(df[~df.feasible].ok.all())}")
    print("TEST PASSED" if df.ok.all() else "TEST FAILED")
    if not df.ok.all():
        print(df[~df.ok].to_string())


if __name__ == "__main__":
    main()
