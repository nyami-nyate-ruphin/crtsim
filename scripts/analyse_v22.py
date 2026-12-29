"""Analysis of v2.2 (ANALYSIS_PLAN_v2.2.md). Written before the runs it reads.

    python scripts/analyse_v22.py results [--out figures/v22]

A  replication of H1 on seeds 300-369, alone (n = 70), same tests as v2.1
A' gaps around a change on the same seeds: level before the change, peak after it
B  bandit against the current channel rule, seeds 300-329; levels of every policy
C  one-at-a-time sensitivity in S2, seeds 400-419: estimates and intervals, no test
Pooled estimate over seeds 200-229 and 300-369: description only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analyse_v21 as v21

S = ["S0", "S1", "S2", "S3", "S4"]
BANDIT, XGB = "bandit~fair", "xgboost~dual"


def load(exp_dir: Path) -> pd.DataFrame:
    rows = []
    for path in exp_dir.glob("*/*/cap=*/seed=*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        rec = [r for r in s.get("recovery", []) if r.get("measurable", True)]
        rows.append({
            "scenario": path.parents[3].name, "agent": path.parents[2].name,
            "seed": int(path.parents[0].name.split("=")[1]),
            "regret": 100 * s["regret_share_of_oracle"],
            "reference_gap": 100 * np.mean([r["reference_gap"] for r in rec]) if rec else np.nan,
            "peak_gap": 100 * np.mean([r["peak_gap"] for r in rec]) if rec else np.nan,
            "censored": sum(r["censored"] for r in rec), "ruptures": len(rec),
            "release_days": s["release_days_mean"], "coverage": 100 * s["coverage_importers_mean"],
            "hidden_green": 100 * s["hidden_green_share_of_fraud"],
            "recovered_share": 100 * s["recovered_agent_total"] / s["fraud_value_total"],
        })
    return pd.DataFrame(rows)


def interval(x: pd.Series) -> tuple[float, float, float]:
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def diff(d: pd.DataFrame, metric: str = "regret") -> pd.Series:
    w = d.pivot(index="seed", columns="agent", values=metric)
    return (w[BANDIT] - w[XGB]).dropna()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/v22"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    rep = load(a.results / "exp08_replication")
    A = v21.paired(rep, BANDIT, XGB, "regret", S, "A", tost=True)
    ref = v21.paired(rep, BANDIT, XGB, "reference_gap", S[1:], "A-before")
    peak = v21.paired(rep, BANDIT, XGB, "peak_gap", S[1:], "A-peak")
    practice = load(a.results / "exp09_current_practice")
    both = pd.concat([rep[rep.seed < 330], practice], ignore_index=True)
    B = v21.paired(both, BANDIT, "rule_tree", "regret", S, "B")
    tests = pd.concat([A, ref, peak, B], ignore_index=True)
    tests.to_csv(a.out / "tests_v22.csv", index=False)
    cols = ["family", "scenario", "n", "diff", "ci95_low", "ci95_high", "p", "p_holm", "p_tost_holm",
            "p_tost_3_holm", "p_tost_10_holm", "conclusion", "mde_80"]
    print(tests[cols].round(4).to_string(index=False))

    rows = []
    for sc in S[1:]:
        if rep[rep.scenario == sc].empty:
            continue
        g = rep[rep.scenario == sc].groupby("agent")[["censored", "ruptures"]].sum()
        rows.append({"scenario": sc, **{f"{k} not recovered": f"{g.censored[k]}/{g.ruptures[k]}" for k in (BANDIT, XGB)}})
    pd.DataFrame(rows).to_csv(a.out / "recovery_v22.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    levels = both.groupby(["scenario", "agent"])[["regret", "recovered_share", "release_days", "coverage",
                                                  "hidden_green"]].mean()
    levels.to_csv(a.out / "levels_v22.csv")
    print(levels.round(2).to_string())

    first = a.results / "exp06_fair_comparison"
    if any(first.glob("*/*/cap=*/seed=*/summary.json")):
        old = load(first)
    else:                                              # summaries kept in runs.csv only
        r = pd.read_csv(first / "runs.csv")
        r["agent"] = r.run_dir.str.split("/").str[-3]
        old = r.assign(regret=100 * r.regret_share_of_oracle)
    rows = []
    for sc in S:
        x1 = diff(old[(old.scenario == sc) & old.agent.isin([BANDIT, XGB])])
        if rep[rep.scenario == sc].empty:
            continue
        x2 = diff(rep[rep.scenario == sc])
        for name, x in (("seeds 200-229", x1), ("seeds 300-369", x2), ("pooled", pd.concat([x1, x2]))):
            m, lo, hi = interval(x)
            rows.append({"scenario": sc, "sample": name, "n": len(x), "diff": m, "ci95_low": lo, "ci95_high": hi})
    pooled = pd.DataFrame(rows)
    pooled.to_csv(a.out / "replication_v22.csv", index=False)
    print(pooled.round(2).to_string(index=False))

    root = a.results / "exp10_sensitivity"
    if root.exists():
        rows = []
        for setting in sorted(p.name for p in root.iterdir() if p.is_dir()):
            d = load(root / setting)
            if d.empty:
                continue
            m, lo, hi = interval(diff(d))
            lev = d.groupby("agent").regret.mean()
            rows.append({"setting": setting, "n": d.seed.nunique(), "diff": m, "ci95_low": lo, "ci95_high": hi,
                         "regret_bandit": lev[BANDIT], "regret_xgb_dual": lev[XGB]})
        sens = pd.DataFrame(rows)
        sens.to_csv(a.out / "sensitivity_v22.csv", index=False)
        print(sens.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
