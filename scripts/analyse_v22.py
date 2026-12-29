"""Analysis of v2.2 (ANALYSIS_PLAN_v2.2.md). Written before the runs it reads.

    python scripts/analyse_v22.py results [--out figures/v22]

E  equal memory (primary, amendment A1): bandit against XGBoost-dual with the same memory
M  effect of memory within each policy, S0 and S2
P  value of the prices, T  prices against thresholds (amendment A2)
B2 learning policies against the simulated selectivity followed as it is (amendment A3)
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
XGBM = "xgboost_memory~dual_memory"
B0, X0 = "bandit~fair_nomemory", "xgboost_memory~dual_nomemory"


ALL_RUNS = Path(__file__).resolve().parents[1] / "figures/v22/all_runs.csv"


def load(exp_dir: Path) -> pd.DataFrame:
    """One row per run, from the run folders or, without them, from all_runs.csv."""
    if not any(exp_dir.glob("*/*/cap=*/seed=*/summary.json")) and ALL_RUNS.exists():
        name = "/".join(exp_dir.parts[-2:] if exp_dir.parent.name == "exp10_sensitivity" else exp_dir.parts[-1:])
        d = pd.read_csv(ALL_RUNS)
        return d[d.experiment == name].drop(columns="experiment").reset_index(drop=True)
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


def diff(d: pd.DataFrame, metric: str = "regret", b: str = XGB) -> pd.Series:
    w = d.pivot(index="seed", columns="agent", values=metric)
    return (w[BANDIT] - w[b]).dropna()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/v22"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    rep = load(a.results / "exp08_replication")
    mem = pd.concat([rep, load(a.results / "exp11_equal_memory"), load(a.results / "exp12_no_memory")],
                    ignore_index=True)
    E = v21.paired(mem, BANDIT, XGBM, "regret", S, "E", tost=True)
    Eref = v21.paired(mem, BANDIT, XGBM, "reference_gap", S[1:], "E-before")
    Epeak = v21.paired(mem, BANDIT, XGBM, "peak_gap", S[1:], "E-peak")
    M = pd.concat([v21.paired(mem, BANDIT, B0, "regret", ["S0", "S2"], "M-bandit"),
                   v21.paired(mem, XGBM, X0, "regret", ["S0", "S2"], "M-xgboost"),
                   v21.paired(mem, B0, X0, "regret", ["S0", "S2"], "M-none")], ignore_index=True)
    A = v21.paired(rep, BANDIT, XGB, "regret", S, "A", tost=True)
    practice = load(a.results / "exp09_current_practice")
    both = pd.concat([mem[mem.seed < 330], practice], ignore_index=True)
    B = v21.paired(both, BANDIT, "rule_tree", "regret", S, "B")
    follow = load(a.results / "exp15_follow_channel")
    both = pd.concat([both, follow, load(a.results / "exp14_thresholds")], ignore_index=True)
    B2 = pd.concat([v21.paired(both, x, "follow_channel", "regret", S, f) for x, f in
                    ((BANDIT, "B2-bandit"), (XGBM, "B2-xgboost"))], ignore_index=True)
    noprice = load(a.results / "exp13_no_prices")
    noprice["agent"] = noprice.agent.map({"bandit~price_smoothing=0.0": BANDIT + "/no_prices",
                                          "xgboost_memory~price_smoothing=0.0": XGBM + "/no_prices"})
    pr = pd.concat([mem[mem.seed < 330], noprice], ignore_index=True)
    P = pd.concat([v21.paired(pr, x, x + "/no_prices", "regret", ["S0", "S2"], "P") for x in (BANDIT, XGBM)],
                  ignore_index=True)
    P["p_holm"] = v21.holm(P.p)                        # one family of four tests
    T = v21.paired(both, X0, "xgboost", "regret", ["S0", "S2"], "T")
    print(pr[pr.scenario.isin(["S0", "S2"])].groupby(["scenario", "agent"]).regret.mean().round(1).to_string())
    tests = pd.concat([E, Eref, Epeak, M, P, T, A, B, B2], ignore_index=True)
    tests.to_csv(a.out / "tests_v22.csv", index=False)
    cols = ["family", "scenario", "n", "diff", "ci95_low", "ci95_high", "p", "p_holm", "p_tost_holm",
            "p_tost_3_holm", "p_tost_10_holm", "conclusion", "mde_80"]
    print(tests[cols].round(4).to_string(index=False))

    rows = []
    for sc in S[1:]:
        if mem[mem.scenario == sc].empty:
            continue
        g = mem[mem.scenario == sc].groupby("agent")[["censored", "ruptures"]].sum()
        rows.append({"scenario": sc, **{f"{k} not recovered": f"{g.censored[k]}/{g.ruptures[k]}" for k in (BANDIT, XGBM)}})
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
    from run_sensitivity import SETTINGS
    rows = []
    for setting in SETTINGS:
        d = load(root / setting)
        if d.empty:
            continue
        m, lo, hi = interval(diff(d, b=XGBM))
        lev = d.groupby("agent").regret.mean()
        rows.append({"setting": setting, "n": d.seed.nunique(), "diff": m, "ci95_low": lo, "ci95_high": hi,
                     "regret_bandit": lev[BANDIT], "regret_xgb_memory": lev[XGBM]})
    sens = pd.DataFrame(rows)
    sens.to_csv(a.out / "sensitivity_v22.csv", index=False)
    print(sens.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
