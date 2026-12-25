"""Extract the data behind Figures 3-5 from crtsim results (v2.1).

    python paper/figures/make_figure_data.py [results folder]

Writes CSV files to ./data. The plotting script (plot_figures.py) reads only
these CSV files, so the figures can be redrawn without the simulator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "results"
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
SCENARIOS = ["S0", "S1", "S2", "S3", "S4"]


def load_summaries(exp: str) -> pd.DataFrame:
    rows = []
    for p in (RESULTS / exp).glob("*/*/cap=*/seed=*/summary.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"scenario": p.parents[3].name, "agent": p.parents[2].name,
                     "seed": int(p.parents[0].name.split("=")[1]),
                     "regret_pct": 100 * s["regret_share_of_oracle"],
                     "dynamic_regret": s["dynamic_regret"], "oracle_total": s["oracle_total"],
                     "random_controls": s.get("random_controls", 0),
                     "random_cost_total": s.get("random_cost_total", np.nan),
                     "bias_naive": s.get("selection_bias_mean", np.nan),
                     "bias_ipw": s.get("selection_bias_ipw_mean", np.nan)})
    return pd.DataFrame(rows)


def paired_rows(d, a, b, comparison):
    rows = []
    for sc in SCENARIOS:
        x = (d[(d.scenario == sc) & (d.agent == a)].set_index("seed").regret_pct
             - d[(d.scenario == sc) & (d.agent == b)].set_index("seed").regret_pct).dropna()
        n, m, sd = len(x), x.mean(), x.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        rows.append({"comparison": comparison, "scenario": sc, "n": n, "diff": m,
                     "ci95_low": m - h, "ci95_high": m + h, "p": stats.ttest_1samp(x, 0).pvalue})
    out = pd.DataFrame(rows)
    order = out.p.sort_values().index                         # Holm within the comparison
    m = len(out)
    out.loc[order, "p_holm"] = np.maximum.accumulate([min(1, (m - i) * out.p[k]) for i, k in enumerate(order)])
    return out


# Figure 3: paired differences (H1-H3)
fair = load_summaries("exp06_fair_comparison")
fig3 = pd.concat([
    paired_rows(fair, "bandit~fair", "xgboost~dual", "H1: bandit - XGBoost (dual prices)"),
    paired_rows(fair, "xgboost~dual", "xgboost", "H2: XGBoost dual prices - thresholds"),
    paired_rows(fair, "xgboost~dual_context", "xgboost~dual", "H3: XGBoost bandit context - full"),
])
fig3.to_csv(OUT / "fig3_paired_differences.csv", index=False)

# Figure 4: weekly gap to the oracle around a change (event study)
rows = []
for agent in ("bandit~fair", "xgboost~dual"):
    for sc in ("S1", "S2", "S4"):
        for p in (RESULTS / "exp06_fair_comparison" / sc / agent).glob("cap=*/seed=*/weekly.csv"):
            w = pd.read_csv(p)
            changes = json.loads((p.parent / "summary.json").read_text())["change_weeks"]
            gap = (w.regret / w.oracle).to_numpy()
            for c in changes:
                for k in range(-8, 13):
                    if 0 <= c + k < len(gap):
                        rows.append({"scenario": sc, "agent": agent, "seed": int(p.parent.name.split("=")[1]),
                                     "change_week": c, "relative_week": k, "gap_pct": 100 * gap[c + k]})
ev = pd.DataFrame(rows)
fig4 = (ev.groupby(["scenario", "agent", "relative_week"]).gap_pct
        .agg(["mean", "std", "count"]).reset_index())
fig4["ci95_half"] = 1.96 * fig4["std"] / np.sqrt(fig4["count"])
fig4.to_csv(OUT / "fig4_event_study.csv", index=False)

# Figure 5: random controls (exp07)
ex = load_summaries("exp07_exploration")
ex["epsilon"] = ex.agent.str.extract(r"epsilon=([0-9.]+)").astype(float)
base = ex[ex.epsilon == 0].set_index(["scenario", "seed"])
rows = []
for (sc, eps), g in ex.groupby(["scenario", "epsilon"]):
    g = g.set_index(["scenario", "seed"])
    d = g.regret_pct - base.loc[g.index, "regret_pct"]
    total = (g.dynamic_regret - base.loc[g.index, "dynamic_regret"]).sum() / max(1, g.random_controls.sum())
    rows.append({"scenario": sc, "epsilon": eps, "regret_pct": g.regret_pct.mean(),
                 "regret_increase_pts": d.mean(),
                 "regret_increase_ci95": 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if eps > 0 else 0.0,
                 "random_controls_per_run": g.random_controls.mean(),
                 "direct_cost_per_control": (g.random_cost_total / g.random_controls).mean() if eps > 0 else np.nan,
                 "total_cost_per_control": total if eps > 0 else np.nan,
                 "error_naive": g.bias_naive.mean(), "error_ipw": g.bias_ipw.mean()})
pd.DataFrame(rows).to_csv(OUT / "fig5_exploration.csv", index=False)
print("written:", sorted(p.name for p in OUT.glob("*.csv")))
