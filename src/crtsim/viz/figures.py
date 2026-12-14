"""Figures built from saved results only (principle P5).

Every figure is written together with the exact table it plots (CSV), so it
can be redrawn in another tool without rerunning anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colour follows the agent, whatever the figure (fixed categorical order).
# The first three slots are kept for the thesis agents (v2), so the
# reference policies keep the same colour in every later figure.
# The informed agent is a benchmark, drawn as a dashed neutral line.
AGENT_STYLE = {
    "bandit": {"color": "#257de0", "ls": "-", "label": "Contextual bandit"},
    "dqn": {"color": "#f47230", "ls": "-", "label": "DQN"},
    "ppo": {"color": "#00b894", "ls": "-", "label": "PPO-Lagrangian"},
    "xgboost": {"color": "#f2a600", "ls": "-", "label": "XGBoost"},
    "rule_tree": {"color": "#ee7fac", "ls": "-", "label": "Channel rule (tree)"},
    "random": {"color": "#6a4ce2", "ls": "-", "label": "Random"},
    "static": {"color": "#999999", "ls": ":", "label": "Static rule"},
    "informed": {"color": "#666666", "ls": "--", "label": "Informed (benchmark)"},
}

# v2 measures averaged over seeds when present (alarms, eq. 24; bias, eq. 23; cost)
V2_COLUMNS = ("alarms", "false_alarms", "false_alarms_per_52_quiet_weeks",
              "detection_delay_mean", "detection_censored", "selection_bias_mean",
              "selection_bias_ipw_mean", "random_controls", "duration_s")

# Operational metrics shown next to regret (spec v2.0, section 7).
OPERATIONAL = [
    ("detection_rate", "Hit rate of controls", 100, "%"),
    ("hidden_green_share_of_fraud", "Fraud value left in green", 100, "%"),
    ("fugitive_fraud_share_recovered", "Fugitive fraud recovered", 100, "%"),
    ("release_days_mean", "Mean added release time", 1, "days"),
    ("coverage_importers_mean", "Importer coverage (13 wk)", 100, "%"),
]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def _style(agent: str) -> dict:
    return AGENT_STYLE.get(agent, {"color": "#999999", "ls": "-", "label": agent})


def _apply_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _ids(seed_dir: Path) -> dict:
    return {
        "scenario": seed_dir.parent.parent.parent.name,
        "agent": seed_dir.parent.parent.name,
        "cap": seed_dir.parent.name.split("=", 1)[1],
        "seed": int(seed_dir.name.split("=")[1]),
    }


def _agent_order(agents) -> list[str]:
    present = set(agents)
    return [a for a in AGENT_STYLE if a in present] + sorted(present - set(AGENT_STYLE))


def _save(fig, data: pd.DataFrame, out_stem: str | Path) -> Path:
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    # Suffixes are appended, not substituted: "cap=0.120-0.060-0.010" contains dots.
    png, pdf, csv = (out_stem.parent / f"{out_stem.name}{ext}" for ext in (".png", ".pdf", ".csv"))
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(csv, index=False)
    return png


def load_weekly(experiment_dir: str | Path) -> pd.DataFrame:
    """All weekly.csv files of an experiment, in long format."""
    rows = []
    for path in Path(experiment_dir).glob("*/*/cap=*/seed=*/weekly.csv"):
        frame = pd.read_csv(path)
        for k, v in _ids(path.parent).items():
            frame[k] = v
        rows.append(frame)
    if not rows:
        raise FileNotFoundError(f"No weekly.csv under {experiment_dir}")
    return pd.concat(rows, ignore_index=True)


def load_summaries(experiment_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in Path(experiment_dir).glob("*/*/cap=*/seed=*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        row = {**_ids(path.parent),
               **{k: v for k, v in s.items() if not isinstance(v, (list, dict))}}
        meta = path.parent / "meta.json"
        if meta.exists():
            row["duration_s"] = json.loads(meta.read_text(encoding="utf-8")).get("duration_s")
        rows.append(row)
    return pd.DataFrame(rows)


def load_recovery(experiment_dir: str | Path) -> pd.DataFrame:
    """One row per rupture and run: reference gap, peak gap, recovery time, eq. (19b)."""
    rows = []
    for path in Path(experiment_dir).glob("*/*/cap=*/seed=*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        for r in s.get("recovery", []):
            rows.append({**_ids(path.parent), **r})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def summary_table(summaries: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95 % normal interval over seeds, per scenario, agent and capacity."""
    def agg(g):
        x = g["regret_share_of_oracle"].to_numpy(float) * 100
        half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        return pd.Series({
            "n_seeds": len(x),
            "regret_pct_of_oracle": x.mean(),
            "ci95_half_width": half,
            "delta_T": g["delta_T"].mean(),
            "recovery_mean_weeks": g["recovery_mean"].mean(),
            "censored_recoveries": g["recovery_censored"].sum(),
            "forced_reorientations": g["forced_reorientations"].sum(),
            **{f"{key}": g[key].mean() for key, *_ in OPERATIONAL},
            **{key: g[key].mean() for key in V2_COLUMNS if key in g},
        })
    return (summaries.groupby(["scenario", "agent", "cap"]).apply(agg, include_groups=False)
            .reset_index())


def recovery_table(recovery: pd.DataFrame) -> pd.DataFrame:
    """Per scenario, agent and capacity: measurable ruptures, censored share,
    recovery time (recovered ruptures only) and cost of the rupture (peak minus
    reference gap). Changes that end with the horizon are left out."""
    if recovery.empty:
        return pd.DataFrame()
    d = recovery.assign(excess_gap=recovery["peak_gap"] - recovery["reference_gap"])
    if "measurable" in d:
        d = d[d["measurable"].astype(bool)]
    out = d.groupby(["scenario", "agent", "cap"]).agg(
        ruptures=("tau", "size"),
        censored=("censored", "sum"),
        after_censored=("previous_censored", "sum"),
        recovery_weeks_mean=("tau", "mean"),
        recovery_weeks_max=("tau", "max"),
        reference_gap_pct=("reference_gap", "mean"),
        peak_gap_pct=("peak_gap", "mean"),
        excess_gap_pct=("excess_gap", "mean"),
    ).reset_index()
    for col in ("reference_gap_pct", "peak_gap_pct", "excess_gap_pct"):
        out[col] *= 100
    out["censored_pct"] = 100 * out["censored"] / out["ruptures"]
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def cumulative_regret_data(weekly: pd.DataFrame, cap: str) -> pd.DataFrame:
    """Mean cumulative regret per week with a 95 % normal band over seeds."""
    sub = weekly[weekly["cap"] == cap]
    g = sub.groupby(["scenario", "agent", "week"])["cum_regret"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    half = 1.96 * out["std"].fillna(0) / np.sqrt(out["count"])
    out["low"], out["high"] = out["mean"] - half, out["mean"] + half
    return out


def plot_cumulative_regret(
    weekly: pd.DataFrame,
    cap: str,
    out_stem: str | Path,
    change_weeks: dict | None = None,
) -> Path:
    """Small multiples: one panel per scenario, cumulative dynamic regret."""
    _apply_rc()
    data = cumulative_regret_data(weekly, cap)
    scenarios = sorted(data["scenario"].unique())
    agents = _agent_order(data["agent"])

    fig, axes = plt.subplots(1, len(scenarios), figsize=(2.3 * len(scenarios) + 0.6, 2.9),
                             sharey=True, squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        for w in (change_weeks or {}).get(scenario, []):
            ax.axvline(w, color=TEXT_2, lw=0.6, ls=":", zorder=0)
        for agent in agents:
            d = data[(data["scenario"] == scenario) & (data["agent"] == agent)]
            if d.empty:
                continue
            st = _style(agent)
            ax.fill_between(d["week"], d["low"], d["high"], color=st["color"], alpha=0.18, lw=0)
            ax.plot(d["week"], d["mean"], color=st["color"], ls=st["ls"], lw=1.5, label=st["label"])
        ax.set_title(scenario, color=TEXT, fontsize=9, loc="left")
        ax.set_xlabel("Week")
    axes[0][0].set_ylabel("Cumulative dynamic regret")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.02))
    doc, vis, pca = cap.split("-")
    fig.text(0.01, -0.02, f"Capacities doc/vis/PCA = {float(doc):g}/{float(vis):g}/{float(pca):g} "
             "of the weekly flow. Mean over seeds, band = 95 % interval. "
             "Dotted lines: regime changes.", color=TEXT_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, data, out_stem)


def operational_data(summaries: pd.DataFrame, cap: str) -> pd.DataFrame:
    """Per scenario and agent: mean and 95 % half-width of each operational metric."""
    sub = summaries[summaries["cap"] == cap]
    rows = []
    for (scenario, agent), g in sub.groupby(["scenario", "agent"]):
        for key, label, scale, unit in OPERATIONAL:
            x = g[key].to_numpy(float) * scale
            half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
            rows.append({"scenario": scenario, "agent": agent, "metric": key, "label": label,
                         "unit": unit, "mean": x.mean(), "ci95_half_width": half,
                         "n_seeds": len(x)})
    return pd.DataFrame(rows)


def plot_operational(summaries: pd.DataFrame, cap: str, out_stem: str | Path,
                     scenario: str = "S0") -> Path:
    """One panel per operational metric, one row per agent, for one scenario.

    The CSV written next to the figure holds every scenario.
    """
    _apply_rc()
    data = operational_data(summaries, cap)
    d0 = data[data["scenario"] == scenario]
    agents = _agent_order(d0["agent"])[::-1]          # first agent at the top
    fig, axes = plt.subplots(1, len(OPERATIONAL), figsize=(2.3 * len(OPERATIONAL), 0.42 * len(agents) + 1.3),
                             sharey=True, squeeze=False)
    for ax, (key, label, _scale, unit) in zip(axes[0], OPERATIONAL):
        for y, agent in enumerate(agents):
            r = d0[(d0["agent"] == agent) & (d0["metric"] == key)]
            if r.empty:
                continue
            st = _style(agent)
            m, h = float(r["mean"].iloc[0]), float(r["ci95_half_width"].iloc[0])
            ax.hlines(y, m - h, m + h, color=st["color"], lw=2)
            ax.plot(m, y, "o", ms=8, color=st["color"], mec="white", mew=2)
        ax.set_title(f"{label}\n({unit})", color=TEXT, fontsize=8.5, loc="left")
        ax.set_ylim(-0.6, len(agents) - 0.4)
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(agents)), [_style(a)["label"] for a in agents])
    fig.text(0.01, -0.04, f"Scenario {scenario}. Dot = mean over seeds, bar = 95 % interval.",
             color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    return _save(fig, data, out_stem)


def ablation_data(summaries: pd.DataFrame) -> pd.DataFrame:
    """Per scenario and variant (agent~label): regret, detection delay, false
    alarms and selection bias, mean and 95 % half-width over seeds."""
    rows = []
    for (scenario, agent), g in summaries.groupby(["scenario", "agent"]):
        base, variant = agent.split("~", 1) if "~" in agent else (agent, "default")
        row = {"scenario": scenario, "agent": base, "variant": variant, "n_seeds": len(g)}
        for key, scale in (("regret_share_of_oracle", 100), ("detection_delay_mean", 1),
                           ("false_alarms_per_52_quiet_weeks", 1), ("selection_bias_mean", 1),
                           ("selection_bias_ipw_mean", 1), ("recovery_mean", 1)):
            if key not in g:
                continue
            x = g[key].to_numpy(float) * scale
            ok = np.isfinite(x)
            row[key] = x[ok].mean() if ok.any() else np.nan
            row[key + "_ci95"] = 1.96 * x[ok].std(ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _variant_label(variant: str) -> str:
    """'memory=True,alarm=False,exploration=True' -> 'memory + exploration'."""
    if "=" not in variant:
        return variant
    pairs = [kv.split("=", 1) for kv in variant.split(",")]
    if not all(v in ("True", "False", "true", "false") for _k, v in pairs):
        return variant.replace(",", ", ")
    on = [k for k, v in pairs if v in ("True", "true")]
    return " + ".join(on) if on else "none"


def plot_ablation(summaries: pd.DataFrame, out_stem: str | Path) -> Path:
    """Regret per variant of the adaptation mechanisms, one panel per scenario."""
    _apply_rc()
    data = ablation_data(summaries)
    data["label"] = data["variant"].map(_variant_label)
    if data["agent"].nunique() > 1:
        data["label"] = data["agent"] + ": " + data["label"]
    order = (data.groupby("label")["regret_share_of_oracle"].mean().sort_values().index.tolist())
    scenarios = sorted(data["scenario"].unique())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(2.6 * len(scenarios) + 1.4, 0.36 * len(order) + 1.2),
                             sharey=True, squeeze=False)
    for ax, sc in zip(axes[0], scenarios):
        d = data[data["scenario"] == sc].set_index("label")
        for y, lab in enumerate(order):
            if lab not in d.index:
                continue
            colour = _style(str(d.loc[lab, "agent"]))["color"]
            m = float(d.loc[lab, "regret_share_of_oracle"])
            h = float(d.loc[lab, "regret_share_of_oracle_ci95"])
            full = lab.endswith("memory + alarm + exploration") or lab.endswith("price_smoothing=0.5")
            ax.hlines(y, m - h, m + h, color=colour, lw=2, alpha=1.0 if full else 0.55)
            ax.plot(m, y, "o", ms=8, color=colour if full else "white", mec=colour, mew=2)
        ax.set_title(sc, color=TEXT, fontsize=9, loc="left")
        ax.set_xlabel("Regret, % of oracle")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(order) - 0.4)
    axes[0][0].set_yticks(range(len(order)), order)
    fig.text(0.01, -0.03, "Variants of the learning agents (mechanisms switched on, or parameter "
             "value). Filled dot: default configuration. Mean over seeds, bar = 95 % interval.",
             color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    return _save(fig, data, out_stem)
