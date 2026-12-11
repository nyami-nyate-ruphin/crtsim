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
# The informed agent is a benchmark, drawn as a dashed neutral line.
AGENT_STYLE = {
    "nsnac": {"color": "#257de0", "ls": "-", "label": "NS-NAC + λ"},
    "sw_ts": {"color": "#f47230", "ls": "-", "label": "SW Thompson"},
    "sw_ucb": {"color": "#00b894", "ls": "-", "label": "SW-UCB"},
    "eps_greedy": {"color": "#f2a600", "ls": "-", "label": "ε-greedy"},
    "channel_rule": {"color": "#ee7fac", "ls": "-", "label": "Channel rule"},
    "random": {"color": "#6a4ce2", "ls": "-", "label": "Random"},
    "informed": {"color": "#666666", "ls": "--", "label": "Informed (benchmark)"},
}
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
def load_weekly(experiment_dir: str | Path) -> pd.DataFrame:
    """All weekly.csv files of an experiment, in long format."""
    rows = []
    for path in Path(experiment_dir).glob("*/*/beta=*/seed=*/weekly.csv"):
        seed_dir = path.parent
        frame = pd.read_csv(path)
        frame["seed"] = int(seed_dir.name.split("=")[1])
        frame["beta"] = float(seed_dir.parent.name.split("=")[1])
        frame["agent"] = seed_dir.parent.parent.name
        frame["scenario"] = seed_dir.parent.parent.parent.name
        rows.append(frame)
    if not rows:
        raise FileNotFoundError(f"No weekly.csv under {experiment_dir}")
    return pd.concat(rows, ignore_index=True)


def load_summaries(experiment_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in Path(experiment_dir).glob("*/*/beta=*/seed=*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        seed_dir = path.parent
        rows.append({
            "scenario": seed_dir.parent.parent.parent.name,
            "agent": seed_dir.parent.parent.name,
            "beta": float(seed_dir.parent.name.split("=")[1]),
            "seed": int(seed_dir.name.split("=")[1]),
            **{k: v for k, v in s.items() if not isinstance(v, (list, dict))},
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def summary_table(summaries: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95 % normal interval over seeds, per scenario, agent and budget."""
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
            "forced_releases": g["forced_releases"].sum(),
            "coverage_mean": g["coverage_mean"].mean(),
        })
    return (summaries.groupby(["scenario", "agent", "beta"]).apply(agg, include_groups=False)
            .reset_index())


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def cumulative_regret_data(weekly: pd.DataFrame, beta: float) -> pd.DataFrame:
    """Mean cumulative regret per week with a 95 % normal band over seeds."""
    sub = weekly[np.isclose(weekly["beta"], beta)]
    g = sub.groupby(["scenario", "agent", "week"])["cum_regret"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    half = 1.96 * out["std"].fillna(0) / np.sqrt(out["count"])
    out["low"], out["high"] = out["mean"] - half, out["mean"] + half
    return out


def plot_cumulative_regret(
    weekly: pd.DataFrame,
    beta: float,
    out_stem: str | Path,
    change_weeks: dict | None = None,
) -> Path:
    """Small multiples: one panel per scenario, cumulative dynamic regret."""
    _apply_rc()
    data = cumulative_regret_data(weekly, beta)
    scenarios = sorted(data["scenario"].unique())
    agents = [a for a in AGENT_STYLE if a in set(data["agent"])] + \
             sorted(set(data["agent"]) - set(AGENT_STYLE))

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
    fig.text(0.01, -0.02, f"β = {beta:g}. Mean over seeds, band = 95 % interval. "
             "Dotted lines: regime changes.", color=TEXT_2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    # Suffixes are appended, not substituted: "beta=0.05" contains a dot.
    png, pdf, csv = (out_stem.parent / f"{out_stem.name}{ext}" for ext in (".png", ".pdf", ".csv"))
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    data.to_csv(csv, index=False)
    return png
