"""Pre-registered analysis of v2.1 (ANALYSIS_PLAN_v2.1.md). Written before the
confirmatory runs; do not change after seeing their results.

    python scripts/analyse_v21.py results [--out figures/v21]

Families (Holm correction inside each family, alpha = 0.05):
    H1  regret, bandit~fair vs xgboost~dual, S0-S4 (primary) + equivalence (TOST, margin 5)
    H2  regret, xgboost~dual vs xgboost (allocation rule), S0-S4
    H3  regret, xgboost~dual_context vs xgboost~dual (information), S0-S4
    H4  loss at the change (peak - reference gap), bandit~fair vs xgboost~dual, S1-S4
    H5  random controls (exp07): slope in epsilon of regret, direct cost per control,
        naive and IPW estimation error, loss at the change; per scenario
Exploratory (no correction, reported as such): recovery censoring (Fisher),
detection delays. Each test also reports the smallest difference the design
detects with 80 % power (`mde_80`), not post hoc power.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MARGIN = 5.0          # equivalence margin, points of the oracle value (H1)
SENSITIVITY_MARGINS = (3.0, 10.0)   # pre-registered sensitivity analysis (plan, 9.3)
ALPHA = 0.05


def load(exp_dir: Path) -> pd.DataFrame:
    rows = []
    for path in exp_dir.glob("*/*/cap=*/seed=*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        rec = [r for r in s.get("recovery", []) if r.get("measurable", True)]
        rows.append({
            "scenario": path.parents[3].name,
            "agent": path.parents[2].name,
            "seed": int(path.parents[0].name.split("=")[1]),
            "regret": 100 * s["regret_share_of_oracle"],
            "shock_loss": 100 * np.mean([r["peak_gap"] - r["reference_gap"] for r in rec]) if rec else np.nan,
            "censored": sum(r["censored"] for r in rec),
            "ruptures": len(rec),
            "bias_naive": s.get("selection_bias_mean", np.nan),
            "bias_ipw": s.get("selection_bias_ipw_mean", np.nan),
            "random_controls": s.get("random_controls", 0),
            "random_cost_per_control": s.get("random_cost_per_control", np.nan),
            "random_cost_share": 100 * s.get("random_cost_share_of_oracle", np.nan),
            "detection_delay": s.get("detection_delay_mean", np.nan),
        })
    return pd.DataFrame(rows)


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m = len(p)
    adj = np.maximum.accumulate([min(1.0, (m - i) * p[k]) for i, k in enumerate(order)])
    return pd.Series(adj, index=order).reindex(p.index)


def power_paired(dz: float, n: int, alpha: float) -> float:
    df, tc = n - 1, stats.t.ppf(1 - alpha / 2, n - 1)
    nc = abs(dz) * np.sqrt(n)
    return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))


def min_detectable(sd: float, n: int, alpha: float, power: float = 0.8) -> float:
    if not sd > 0:
        return np.nan
    lo, hi = 0.0, 10.0
    for _ in range(60):                       # bisection on the standardised effect
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_paired(mid, n, alpha) < power else (lo, mid)
    return hi * sd


def paired(d: pd.DataFrame, a: str, b: str, metric: str, scenarios, family: str,
           tost: bool = False) -> pd.DataFrame:
    rows = []
    for sc in scenarios:
        x = (d[(d.scenario == sc) & (d.agent == a)].set_index("seed")[metric]
             - d[(d.scenario == sc) & (d.agent == b)].set_index("seed")[metric]).dropna()
        n = len(x)
        if n < 3:
            continue
        mean, sd = x.mean(), x.std(ddof=1)
        se = sd / np.sqrt(n)
        h95 = stats.t.ppf(0.975, n - 1) * se
        row = {"family": family, "metric": metric, "scenario": sc, "a": a, "b": b, "n": n,
               "diff": mean, "ci95_low": mean - h95, "ci95_high": mean + h95,
               "dz": mean / sd if sd > 0 else np.nan,
               "p": stats.ttest_1samp(x, 0).pvalue,
               "p_wilcoxon": stats.wilcoxon(x).pvalue if (x != 0).any() else 1.0,
               "a_better_seeds": int((x < 0).sum()),
               # smallest difference this design detects with 80 % power (not post hoc power)
               "mde_80": min_detectable(sd, n, ALPHA)}
        if tost:
            p_low = stats.t.sf((mean + MARGIN) / se, n - 1)       # H0: diff <= -margin
            p_high = stats.t.cdf((mean - MARGIN) / se, n - 1)     # H0: diff >= +margin
            row["p_tost"] = max(p_low, p_high)
            for m in SENSITIVITY_MARGINS:
                row[f"p_tost_{m:g}"] = max(stats.t.sf((mean + m) / se, n - 1),
                                           stats.t.cdf((mean - m) / se, n - 1))
            h90 = stats.t.ppf(0.95, n - 1) * se
            row["ci90_low"], row["ci90_high"] = mean - h90, mean + h90
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p"])
        if tost:
            out["p_tost_holm"] = holm(out["p_tost"])
            for m in SENSITIVITY_MARGINS:
                out[f"p_tost_{m:g}_holm"] = holm(out[f"p_tost_{m:g}"])
            out["conclusion"] = np.where(out["p_holm"] < ALPHA, "difference",
                                         np.where(out["p_tost_holm"] < ALPHA, "equivalent",
                                                  "indeterminate"))
    return out


def epsilon_trends(d: pd.DataFrame) -> pd.DataFrame:
    """H5: slope of each outcome in epsilon, seeds as fixed effects (paired)."""
    d = d.copy()
    d["epsilon"] = d["agent"].str.extract(r"epsilon=([0-9.]+)").astype(float)
    rows = []
    for metric in ("regret", "random_cost_per_control", "bias_naive", "bias_ipw", "shock_loss"):
        for sc, g in d.groupby("scenario"):
            g = g.dropna(subset=[metric])
            if metric == "random_cost_per_control":
                g = g[g.epsilon > 0]
            if g.epsilon.nunique() < 2:
                continue
            y = g[metric] - g.groupby("seed")[metric].transform("mean")     # seed fixed effect
            x = g["epsilon"] - g.groupby("seed")["epsilon"].transform("mean")
            res = stats.linregress(x, y)
            means = g.groupby("epsilon")[metric].mean()
            rows.append({"family": "H5", "metric": metric, "scenario": sc,
                         "slope_per_unit_eps": res.slope, "p": res.pvalue,
                         **{f"mean_eps={e:g}": v for e, v in means.items()}})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = out.groupby("metric")["p"].transform(lambda p: holm(p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures/v21"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    fair = load(args.results / "exp06_fair_comparison")
    if fair.empty:
        sys.exit("exp06_fair_comparison not found")
    S = ["S0", "S1", "S2", "S3", "S4"]
    tables = [
        paired(fair, "bandit~fair", "xgboost~dual", "regret", S, "H1", tost=True),
        paired(fair, "xgboost~dual", "xgboost", "regret", S, "H2"),
        paired(fair, "xgboost~dual_context", "xgboost~dual", "regret", S, "H3"),
        paired(fair, "bandit~fair", "xgboost~dual", "shock_loss", S[1:], "H4"),
    ]
    confirm = pd.concat(tables, ignore_index=True)
    confirm.to_csv(args.out / "confirmatory_tests.csv", index=False)

    # exploratory: recovery censoring and detection
    rows = []
    for sc in S[1:]:
        g = fair[fair.scenario == sc]
        a, b = g[g.agent == "bandit~fair"], g[g.agent == "xgboost~dual"]
        ca, na, cb, nb = a.censored.sum(), a.ruptures.sum(), b.censored.sum(), b.ruptures.sum()
        rows.append({"scenario": sc, "bandit_censored": f"{ca}/{na}", "xgb_dual_censored": f"{cb}/{nb}",
                     "fisher_p": stats.fisher_exact([[ca, na - ca], [cb, nb - cb]]).pvalue
                     if na and nb else np.nan})
    pd.DataFrame(rows).to_csv(args.out / "exploratory_recovery.csv", index=False)

    means = fair.groupby(["scenario", "agent"])[["regret", "shock_loss"]].agg(["mean", "std", "count"])
    means.to_csv(args.out / "means_exp06.csv")

    expl = args.results / "exp07_exploration"
    if expl.exists():
        trends = epsilon_trends(load(expl))
        trends.to_csv(args.out / "exploration_trends.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["family", "metric", "scenario", "diff", "ci95_low", "ci95_high", "dz", "p", "p_holm",
            "a_better_seeds"]
    extra = [c for c in ("p_tost_holm", "p_tost_3_holm", "p_tost_10_holm", "conclusion") if c in confirm]
    print(confirm[cols + extra].round(3).to_string(index=False))
    print("written to", args.out)


if __name__ == "__main__":
    main()
