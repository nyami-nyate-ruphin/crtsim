"""Draw Figures 3-5 of the article from the CSV files in ./data.

    python plot_figures.py

Outputs fig3_paired_differences, fig4_event_study and fig5_exploration
as PNG (300 dpi) and PDF next to this script.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BANDIT, XGB = "#257de0", "#f2a600"
SCEN_COLOURS = {"S0": "#6a4ce2", "S1": "#257de0", "S2": "#f47230", "S4": "#00b894"}
SCEN_NAMES = {"S0": "S0 stable", "S1": "S1 one break", "S2": "S2 frequent breaks",
              "S3": "S3 drift", "S4": "S4 recurrent"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3():
    d = pd.read_csv(DATA / "fig3_paired_differences.csv")
    comps = list(dict.fromkeys(d.comparison))
    titles = ["H1  Bandit − XGBoost\n(same allocation rule, information, budget)",
              "H2  XGBoost: dual prices − thresholds",
              "H3  XGBoost: bandit context − full information"]
    scen = ["S0", "S1", "S2", "S3", "S4"][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for ax, comp, title in zip(axes, comps, titles):
        g = d[d.comparison == comp].set_index("scenario")
        if comp.startswith("H1"):
            ax.axvspan(-5, 5, color="#eef3fb", zorder=0, lw=0)
            ax.text(0, len(scen) - 0.35, "equivalence margin ±5", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT_2)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        for y, sc in enumerate(scen):
            r = g.loc[sc]
            sig = r.p_holm < 0.05
            col = TEXT if sig else "#8a8a8a"
            ax.hlines(y, r.ci95_low, r.ci95_high, color=col, lw=2)
            ax.plot(r["diff"], y, "o", ms=7, color=col if sig else "white", mec=col, mew=1.8)
        ax.set_title(title, loc="left", fontsize=8.5, color=TEXT)
        ax.set_xlabel("Difference in regret (points of the oracle value)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(scen)), [SCEN_NAMES[s] for s in scen])
    axes[0].set_ylim(-0.6, len(scen) + 0.2)
    fig.text(0.01, -0.06, "Mean of paired differences over 30 seeds (200–229), bar = 95% CI. "
             "Filled: significant after Holm correction within the family. Negative = first policy better.",
             color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig3_paired_differences")


def fig4():
    d = pd.read_csv(DATA / "fig4_event_study.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for ax, sc in zip(axes, ["S1", "S2", "S4"]):
        for agent, col, lab in (("bandit~fair", BANDIT, "Contextual bandit"),
                                ("xgboost~dual", XGB, "XGBoost (dual prices)")):
            g = d[(d.scenario == sc) & (d.agent == agent)].sort_values("relative_week")
            ax.fill_between(g.relative_week, g["mean"] - g.ci95_half, g["mean"] + g.ci95_half,
                            color=col, alpha=0.18, lw=0)
            ax.plot(g.relative_week, g["mean"], color=col, lw=2, label=lab)
        ax.axvline(0, color=TEXT_2, lw=0.8, ls=":")
        n_changes = {"S1": "1 change", "S2": "7 changes", "S4": "3 changes"}[sc]
        ax.set_title(f"{SCEN_NAMES[sc]} ({n_changes} per run)", loc="left", fontsize=8.5, color=TEXT)
        ax.set_xlabel("Weeks relative to the change")
    axes[0].set_ylabel("Weekly gap to the oracle (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.06, "Mean over seeds and changes, band = 95% CI. The bandit starts lower before the change; "
             "its larger relative loss (H4) comes from that lower starting point.", color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig4_event_study")


def fig5():
    d = pd.read_csv(DATA / "fig5_exploration.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    ax = axes[0]
    for sc, col in SCEN_COLOURS.items():
        g = d[d.scenario == sc].sort_values("epsilon")
        x = 100 * g.epsilon
        ax.fill_between(x, g.regret_increase_pts - g.regret_increase_ci95,
                        g.regret_increase_pts + g.regret_increase_ci95, color=col, alpha=0.12, lw=0)
        ax.plot(x, g.regret_increase_pts, "o-", color=col, lw=1.8, ms=4, label=SCEN_NAMES[sc])
    ax.axhline(0, color=TEXT_2, lw=0.8)
    ax.set_title("(a) Regret increase vs. no random controls", loc="left", fontsize=8.5)
    ax.set_xlabel("Random controls ε (% of each capacity)")
    ax.set_ylabel("Points of the oracle value")
    ax.legend(fontsize=7, loc="upper left")

    ax = axes[1]
    pos = d[d.epsilon >= 0.05].copy()          # at 1-2 % the total cost is too noisy to read
    pos["total_units"] = pos.total_cost_per_control * pos.random_controls_per_run
    pooled = pos.groupby("epsilon").apply(lambda g: pd.Series({
        "direct": g.direct_cost_per_control.mean(),
        "total": g.total_units.sum() / g.random_controls_per_run.sum()}), include_groups=False)
    x = np.arange(len(pooled))
    ax.bar(x - 0.18, pooled.direct, width=0.34, color="#b9b9b9", label="direct (choice replaced)")
    ax.bar(x + 0.18, pooled.total, width=0.34, color=TEXT, label="total (incl. capacity used)")
    ax.set_xticks(x, [f"ε = {100 * e:g}%" for e in pooled.index])
    ax.set_title("(b) Cost per random control (pooled)", loc="left", fontsize=8.5)
    ax.set_ylabel("Units of recovered value")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper left")

    ax = axes[2]
    pooled = d.groupby("epsilon")[["error_naive", "error_ipw"]].mean()
    x = 100 * pooled.index.to_numpy()
    ax.plot(x, pooled.error_naive, "o-", color=BANDIT, lw=1.8, ms=4, label="naive (all controls)")
    ax.plot(x[1:], pooled.error_ipw.to_numpy()[1:], "o-", color="#f47230", lw=1.8, ms=4,
            label="inverse-probability (random only)")
    ax.set_ylim(0, None)
    ax.set_title("(c) Error of the fraud-rate estimates", loc="left", fontsize=8.5)
    ax.set_xlabel("Random controls ε (%)")
    ax.set_ylabel("L1 error over profiles")
    ax.legend(fontsize=7)
    fig.text(0.01, -0.06, "Contextual bandit, alarm off, 30 seeds (200–229). Low-ε cost estimates are noisy "
             "(few random controls) and are not shown in (b).", color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig5_exploration")


if __name__ == "__main__":
    fig3()
    fig4()
    fig5()
    print("figures written to", HERE)
