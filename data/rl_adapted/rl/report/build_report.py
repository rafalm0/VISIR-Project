"""Build the interactive results page (one self-contained HTML file, no internet needed).

    python data/rl_adapted/rl/report/export_traces.py                               # once per vessel
    python data/rl_adapted/rl/report/export_traces.py --config config_sailboat.yaml
    python data/rl_adapted/rl/report/build_report.py                                # -> visir_rl_report.html

Every number shown on the page is read here from the result files of both experiments
(runs/ = ferry, runs_sailboat/ = sailboat) and embedded as JSON; the page's text refers to
those values, so re-running the experiments and this script updates the page.
Parts: template.html (text and layout), report.css, report.js (tables, charts, route player).
"""
import os

os.environ["KMP_AFFINITY"] = "disabled"      # Intel OpenMP must not pin threads (see common.py)
os.environ["OMP_NUM_THREADS"] = "1"

import datetime
import json
import math
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RL_DIR = os.path.dirname(HERE)
sys.path.insert(0, RL_DIR)
from features import FEATURE_NAMES          # noqa: E402  (no configuration needed)

EXPERIMENTS = {"ferry": "config.yaml", "sailboat": "config_sailboat.yaml"}
REPO = os.path.abspath(os.path.join(RL_DIR, "..", "..", ".."))
PPO_RUNS = [("ppo_lr1e-3", "PPO from MPC, learning rate 1e-3"), ("ppo", "PPO from MPC, learning rate 1e-4"),
            ("ppo_from_bc", "PPO from the imitation network, learning rate 1e-4")]


def clean(obj):
    """Make an object JSON-safe: NaN/inf -> None, NumPy scalars -> Python numbers."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def records(frame):
    return clean(frame.to_dict(orient="records"))


def visibility_data(runs, name, traces):
    """Results as a function of the visibility (visibility_summary.py), and the route player's voyages sailed
    again at every limited visibility for which networks were trained (export_traces.py --visibility v).

    A visibility is referred to by its percentage as a string ("0", "5", "100"), so that it can be part of
    a data path in the page text, e.g. ferry.vis.T.5.mpc_persistence.above_oracle_pct."""
    def key(v):
        return str(int(round(100 * v)))

    def by_method(frame):
        return {key(v): {r["method"]: r for r in records(part)} for v, part in frame.groupby("visibility")}

    year = pd.read_csv(os.path.join(runs, "visibility_year.csv"))
    test = pd.read_csv(os.path.join(runs, "visibility_test.csv"))
    span_nm = traces["span_nm"]
    levels = []
    for v in sorted(test.visibility.unique()):
        counts = traces["agreement"]
        if v < 1.0:
            with open(os.path.join(HERE, f"traces_{name}_v{v:.2f}.json")) as fh:
                limited = json.load(fh)
            for voyage, same in zip(traces["voyages"], limited["voyages"]):
                assert (voyage["atd"], voyage["start"]) == (same["atd"], same["start"]), "different voyages"
                voyage.setdefault("by_visibility", {})[key(v)] = same["methods"]
            counts = limited["agreement"]
        agreement = {k: (n if k == "states" else 100.0 * n / counts["states"]) for k, n in counts.items()}
        level = dict(key=key(v), visibility=float(v), range_nm=float(v) * span_nm, agreement=agreement)
        # trust in the departure plan: the line search (tune_trust.py) and the value after PPO
        folder = runs if v >= 1.0 else os.path.join(runs, f"visibility_{v:.2f}")
        search = [os.path.join(folder, file) for file in ["trust_search.csv", "plan_trust_search.csv"]]   # new, old name
        search = [file for file in search if os.path.exists(file)]
        if search:
            level["search"] = records(pd.read_csv(search[0]).rename(columns={"plan_trust": "alpha"}))
            level["plan_trust"] = {}
            for method, file in [("blend", "blend.pt"), ("ppo", "ppo_lr1e-3.pt")]:
                ckpt = torch.load(os.path.join(folder, file), weights_only=False)
                level["plan_trust"][method] = float(ckpt["state_dict"]["plan_trust"])
                level[f"{method}_picked_at"] = ckpt.get("iteration", 0)
            log = pd.read_csv(os.path.join(folder, "ppo_lr1e-3_log.csv"))
            level["ppo_val"] = [[int(i), float(g)] for i, g in log[log.kind == "val"][["iteration", "val_gap_closed_vs_mpc"]].values]
        levels.append(level)
    return dict(span_nm=span_nm, levels=levels, L={level["key"]: level for level in levels},
                year=records(year), test=records(test), Y=by_method(year), T=by_method(test))


def forecast_data(runs, cost):
    """Results as a function of the forecast noise (forecast_summary.py).

    A noise level is referred to by 100 x its value as a string ("0", "25", "800"), so that it can be part
    of a data path in the page text, e.g. ferry.fc.T.200.mpc_forecast.above_oracle_pct."""
    def key(noise):
        return str(int(round(100 * noise)))

    def by_method(frame):
        return {key(noise): {r["method"]: r for r in records(part)} for noise, part in frame.groupby("forecast_noise")}

    year = pd.read_csv(os.path.join(runs, "forecast_year.csv"))
    test = pd.read_csv(os.path.join(runs, "forecast_test.csv"))
    search = pd.read_csv(os.path.join(runs, "forecast_trust_search.csv"))
    levels = []
    for row in records(pd.read_csv(os.path.join(runs, "forecast_trust.csv"))):
        noise = row["forecast_noise"]
        level = dict(key=key(noise), forecast_noise=noise, search=records(search[search.forecast_noise == noise]),
                     trust=dict(blend=row.get("forecast_trust_blend"), ppo=row.get("forecast_trust_ppo")))
        checkpoint = os.path.join(runs, f"forecast_{noise:.2f}", "ppo_lr1e-3.pt")
        if os.path.exists(checkpoint):
            level["ppo_picked_at"] = torch.load(checkpoint, weights_only=False).get("iteration", 0)
        levels.append(level)
    # by how much each learned method ends behind the better of the two MPCs on the test weeks, at worst
    wide = test.pivot(index="forecast_noise", columns="method", values="above_oracle_pct")
    better_mpc = wide[["mpc_persistence", "mpc_forecast"]].min(axis=1)
    behind = {}
    for method in ["blend", "ppo"]:
        gap = (wide[method] - better_mpc).dropna()
        behind[method] = dict(worst=float(gap.max()), at=float(gap.idxmax()), ahead_best=float(-gap.min()), at_best=float(gap.idxmin()))
    # the voyage on which the blend loses most against MPC on the forecast, at the noise where the blend is furthest behind
    results = pd.read_parquet(os.path.join(runs, f"forecast_{behind['blend']['at']:.2f}", "test_results.parquet"))
    costs = results.pivot(index=["atd", "start"], columns="method", values=cost)
    legs = results.pivot(index=["atd", "start"], columns="method", values="n_legs")
    loss = (costs["blend"] - costs["mpc_forecast"]).dropna()
    worst = loss.idxmax()
    behind["voyage"] = dict(atd=worst[0], start=worst[1], n_voyages=len(loss), n_differ=int((loss.abs() > 1e-9).sum()),
                            blend=costs.loc[worst, "blend"], mpc_forecast=costs.loc[worst, "mpc_forecast"],
                            mpc_persistence=costs.loc[worst, "mpc_persistence"], oracle=costs.loc[worst, "oracle"],
                            blend_legs=legs.loc[worst, "blend"], mpc_forecast_legs=legs.loc[worst, "mpc_forecast"],
                            mpc_persistence_legs=legs.loc[worst, "mpc_persistence"])
    return dict(levels=levels, L={level["key"]: level for level in levels}, behind=behind,
                year=records(year), test=records(test), Y=by_method(year), T=by_method(test))


def vessel_data(name, config_file):
    with open(os.path.join(RL_DIR, config_file), encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    runs = os.path.join(REPO, config["output_dir"])
    cost = "co2_t" if config["objective"] == "co2" else "time_h"
    baseline = config["baseline"]

    test = pd.read_parquet(os.path.join(runs, "test_results.parquet"))
    year = pd.read_parquet(os.path.join(runs, "controllers.parquet"))
    splits = pd.read_csv(os.path.join(runs, "splits.csv"), dtype={"atd": str})

    def per_voyage(results):
        wide = results.pivot(index=["atd", "start", "arrival"], columns="method", values=cost).reset_index()
        return records(wide)

    # whole-year table of the non-learning controllers
    wide = year.pivot(index=["atd", "start"], columns="method", values=cost)
    savings = pd.read_csv(os.path.join(runs, "savings_vs_departure_plan.csv"))
    year_rows = []
    for method in [m for m in ["dist", "initial_condition", "replan_when_blocked", "mpc_persistence", "oracle"]
                   if m in wide.columns]:
        own = wide[wide[method].notna() & wide["oracle"].notna()]
        row = dict(method=method, n_voyages=len(wide), reached=int(wide[method].notna().sum()),
                   mean_cost=own[method].mean(), above_oracle_pct=100 * (own[method] / own["oracle"] - 1).mean())
        s = savings[(savings["set"] == "year") & (savings["method"] == method)]
        if len(s) and s["n"].iloc[0] >= 0.9 * s["n_plan_arrived"].iloc[0]:
            row.update(saving_pct=s["mean_saving_pct"].iloc[0], saving_lo=s["ci_lo"].iloc[0],
                       saving_hi=s["ci_hi"].iloc[0], saving_total=s["saving_total"].iloc[0],
                       pct_better=s["pct_better"].iloc[0], pct_worse=s["pct_worse"].iloc[0])
        year_rows.append(row)

    # training logs
    bc = pd.read_csv(os.path.join(runs, "bc_dagger_log.csv"))
    bc = bc.rename(columns={"val_gap_closed_vs_ic": "val_gap_closed_vs_baseline"})
    ppo = []
    for file, label in PPO_RUNS:
        path = os.path.join(runs, f"{file}_log.csv")
        if not os.path.exists(path):
            continue
        log = pd.read_csv(path)
        val, train = log[log.kind == "val"], log[log.kind == "train"]
        ppo.append(dict(key=file, label=label, val=[[int(i), float(g)] for i, g in
                                                    zip(val.iteration, val.val_gap_closed_vs_mpc)],
                        best=float(val.val_gap_closed_vs_mpc.max()),
                        best_iteration=int(val.iteration.iloc[val.val_gap_closed_vs_mpc.values.argmax()]),
                        beta_first=float(train.beta.iloc[0]), beta_last=float(train.beta.iloc[-1]),
                        entropy_mean=float(train.entropy.mean()), steps_mean=float(train.n_steps.mean()),
                        minutes=float(train.minutes.max()), iterations=int(train.iteration.max())))
    checkpoints = {}
    for key, file in [("bc_dagger", "bc_dagger.pt"), ("ppo", "ppo_lr1e-3.pt")]:
        ckpt = torch.load(os.path.join(runs, file), weights_only=False)
        checkpoints[key] = dict(file=file, beta=float(torch.exp(ckpt["state_dict"]["log_beta"])),
                                picked_at=ckpt.get("round", ckpt.get("iteration")))

    with open(os.path.join(HERE, f"traces_{name}.json")) as fh:
        traces = json.load(fh)
    summary = pd.read_csv(os.path.join(runs, "test_summary.csv"))
    visibility = visibility_data(runs, name, traces)
    forecast = forecast_data(runs, cost)

    # derived numbers quoted in the text
    counts = traces["agreement"]                       # how often each rule picks the oracle's edge (validation)
    agreement = {k: (v if k == "states" else 100.0 * v / counts["states"]) for k, v in counts.items()}
    pair = test.pivot(index=["atd", "start"], columns="method", values=cost).dropna(subset=["mpc_persistence", "bc_dagger"])
    diff = pair["mpc_persistence"] - pair["bc_dagger"]              # > 0: the imitation network is better than MPC
    compare = dict(n=len(diff), mean_diff=diff.mean(), n_better=int((diff > 1e-9).sum()), n_worse=int((diff < -1e-9).sum()),
                   n_equal=int((diff.abs() <= 1e-9).sum()),
                   p_ttest=float(stats.ttest_rel(pair["mpc_persistence"], pair["bc_dagger"]).pvalue),
                   p_wilcoxon=float(stats.wilcoxon(pair["mpc_persistence"], pair["bc_dagger"]).pvalue))
    gaps = bc["val_gap_closed_vs_mpc"]
    test_savings = savings[savings["set"] == "test"]
    return dict(
        name=name, objective=config["objective"], cost=cost, baseline=baseline,
        unit="t" if cost == "co2_t" else "h", cost_name="CO2" if cost == "co2_t" else "sailing time",
        ports=config["ports"], directions=config["directions"], episode=config["episode"],
        weight_set=config["data"]["weight_set"],
        split=dict(departures=splits.split.value_counts().to_dict(), weeks=splits.groupby("split").week.nunique().to_dict(),
                   test_atds=sorted(splits.loc[splits.split == "test", "atd"])),
        test_summary=records(summary), test_savings=records(test_savings),
        T={r["method"]: r for r in records(summary[summary.direction == "both"])},
        S={r["method"]: r for r in records(test_savings)},
        Y={r["method"]: r for r in clean(year_rows)},
        test_voyages=per_voyage(test), year_voyages=per_voyage(year),
        year_failures=clean(year[year.failure != ""].groupby(["method", "failure"]).size().rename("n").reset_index()
                            .to_dict(orient="records")),
        bc=records(bc), ppo=ppo, P={r["key"]: r for r in ppo}, checkpoints=checkpoints, traces=traces,
        A=agreement, cmp=compare, vis=visibility, fc=forecast, bc0=float(gaps.iloc[0]), bcmin=float(gaps.min()), bclast=float(gaps.iloc[-1]),
    )


def main():
    from model import EdgeScoringPolicy      # imported late: needs no configuration either
    model = EdgeScoringPolicy(len(FEATURE_NAMES), 64)
    data = dict(
        built=datetime.date.today().isoformat(),
        vessels={name: vessel_data(name, cfg) for name, cfg in EXPERIMENTS.items()},
        model=dict(n_parameters=sum(p.numel() for p in model.parameters()), hidden=64, n_features=len(FEATURE_NAMES),
                   feature_names=FEATURE_NAMES,
                   shapes={n: list(p.shape) for n, p in model.named_parameters()}),
    )
    parts = {key: open(os.path.join(HERE, file), encoding="utf-8").read()
             for key, file in [("html", "template.html"), ("css", "report.css"), ("js", "report.js")]}
    payload = json.dumps(clean(data), separators=(",", ":")).replace("</", "<\\/")
    page = parts["html"].replace("/*__CSS__*/", parts["css"]).replace("/*__JS__*/", parts["js"]) \
                        .replace("__DATA_JSON__", payload)
    out = os.path.join(HERE, "visir_rl_report.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"{out}: {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
