"""Draw the v2.2 figures of the article: differences, change, sensitivity.

    python plot_figures_v22.py             # from the CSV files in ./data
    python plot_figures_v22.py --rebuild   # rebuild the event-study data from ../../results first

The other inputs (tests_v22, replication_v22, sensitivity_v22) come from
scripts/analyse_v22.py. PNG (300 dpi) and PDF are written next to this script.
"""

import sys

import numpy as np
import pandas as pd

from plot_figures import BANDIT, DATA, HERE, SCEN_NAMES, TEXT, TEXT_2, XGB, plt, save

S = ["S0", "S1", "S2", "S3", "S4"]
AGENTS = {"bandit~fair": ("Contextual bandit", BANDIT, "exp08_replication"),
          "xgboost_memory~dual_memory": ("XGBoost, dual prices, same memory", XGB, "exp11_equal_memory")}
CHANGES = {"S1": [52], "S2": list(range(13, 92, 13)), "S4": [26, 52, 78]}


def rebuild_event_study():
    rows = []
    for agent, (_, _, exp) in AGENTS.items():
        for sc, weeks in CHANGES.items():
            per_seed = []
            for path in sorted((HERE.parents[1] / "results" / exp / sc / agent).glob("cap=*/seed=*/weekly.csv")):
                w = pd.read_csv(path, usecols=["oracle", "regret"])
                gap = (100 * w.regret / w.oracle).to_numpy()
                per_seed.append(np.mean([[gap[c + r] if c + r < len(gap) else np.nan for r in range(-8, 13)]
                                         for c in weeks], axis=0))
            x = np.array(per_seed)
            for r, m, s in zip(range(-8, 13), x.mean(0), x.std(0, ddof=1)):
                rows.append({"scenario": sc, "agent": agent, "relative_week": r, "mean": m,
                             "ci95_half": 1.995 * s / np.sqrt(len(x)), "seeds": len(x)})
    pd.DataFrame(rows).to_csv(DATA / "event_study_v22.csv", index=False)


def interval_row(ax, y, r, filled, colour=TEXT, off=0.0):
    ax.hlines(y + off, r.ci95_low, r.ci95_high, color=colour, lw=2)
    ax.plot(r["diff"], y + off, "o", ms=6.5, color=colour if filled else "white", mec=colour, mew=1.7)


def differences():
    t = pd.read_csv(DATA / "tests_v22.csv")
    rep = pd.read_csv(DATA / "replication_v22.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1), sharey=True, sharex=True)
    scen = S[::-1]
    for ax in axes:
        ax.axvspan(-5, 5, color="#eef3fb", zorder=0, lw=0)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Bandit − XGBoost: difference in regret (points of the oracle value)")
    e = t[t.family == "E"].set_index("scenario")
    for y, sc in enumerate(scen):
        interval_row(axes[0], y, e.loc[sc], e.loc[sc].p_holm < 0.05)
        axes[0].text(6.0, y, e.loc[sc].conclusion.replace("indeterminate", "indet."), va="center", fontsize=7.5, color=TEXT_2)
    axes[0].text(0, len(scen) - 0.4, "equivalence margin ±5", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
    axes[0].set_title("(a) Same memory (Study 2, 70 seeds)", loc="left", fontsize=8.5, color=TEXT)
    for name, col, off, lab in (("seeds 200-229", "#8a8a8a", 0.15, "Study 1 (30 seeds)"),
                                ("seeds 300-369", TEXT, -0.15, "Study 2 (70 seeds)")):
        g = rep[rep["sample"] == name].set_index("scenario")
        for y, sc in enumerate(scen):
            filled = name == "seeds 200-229" and sc == "S2"
            interval_row(axes[1], y, g.loc[sc], filled, col, off)
        axes[1].plot([], [], "-", color=col, lw=2, label=lab)
    axes[1].legend(fontsize=7.5, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
    axes[1].set_title("(b) XGBoost without memory: first result and replication", loc="left", fontsize=8.5, color=TEXT)
    axes[0].set_yticks(range(len(scen)), [SCEN_NAMES[s] for s in scen])
    axes[0].set_ylim(-0.6, len(scen) + 0.25)
    fig.text(0.01, -0.04, "Mean paired difference, bar = 95% CI. Filled: significant after Holm correction. "
             "Negative = bandit better.", color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "v22_differences")


def event_study():
    d = pd.read_csv(DATA / "event_study_v22.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
    for ax, sc in zip(axes, CHANGES):
        for agent, (lab, col, _) in AGENTS.items():
            g = d[(d.scenario == sc) & (d.agent == agent)].sort_values("relative_week")
            ax.fill_between(g.relative_week, g["mean"] - g.ci95_half, g["mean"] + g.ci95_half, color=col, alpha=0.18, lw=0)
            ax.plot(g.relative_week, g["mean"], color=col, lw=2, label=lab)
        ax.axvline(0, color=TEXT_2, lw=0.8, ls=":")
        n = len(CHANGES[sc])
        ax.set_title(f"{SCEN_NAMES[sc]} ({n} change{'s' if n > 1 else ''} per run)", loc="left", fontsize=8.5, color=TEXT)
        ax.set_xlabel("Weeks relative to the change")
    axes[0].set_ylabel("Weekly gap to the oracle (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.01, -0.04, "Mean over 70 seeds, changes averaged within a seed; band = 95% CI.", color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "v22_event_study")


SETTINGS = [("base", "Default values"), ("capacity_x0.5", "Capacities × 0.5"), ("capacity_x1.5", "Capacities × 1.5"),
            ("fraud_rate_2pct", "Fraud rate 2%"), ("fraud_rate_8pct", "Fraud rate 8%"),
            ("detection_x0.7", "Detection × 0.7"), ("detection_x1.3", "Detection × 1.3"),
            ("audit_delay_13w", "Audit delay 13 weeks"), ("audit_delay_52w", "Audit delay 52 weeks"),
            ("costs_x0.5", "Costs × 0.5"), ("costs_x2", "Costs × 2"),
            ("change_size_0.25", "A quarter of profiles change"), ("change_size_1.0", "All profiles change")]


def sensitivity():
    d = pd.read_csv(DATA / "sensitivity_v22.csv").set_index("setting")
    rows = [(k, n) for k, n in SETTINGS if k in d.index][::-1]
    assert len(rows) == len(d), sorted(set(d.index) - {k for k, _ in SETTINGS})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    axes[0].axvspan(-5, 5, color="#eef3fb", zorder=0, lw=0)
    axes[0].axvline(0, color=TEXT_2, lw=0.8)
    for y, (k, _) in enumerate(rows):
        interval_row(axes[0], y, d.loc[k], True, TEXT if k == "base" else "#8a8a8a")
        axes[1].hlines(y, *sorted((d.loc[k].regret_bandit, d.loc[k].regret_xgb_memory)), color="#cfcfcf", lw=2, zorder=1)
        axes[1].plot(d.loc[k].regret_bandit, y, "o", ms=6.5, color=BANDIT, label="Contextual bandit" if y == 0 else None)
        axes[1].plot(d.loc[k].regret_xgb_memory, y, "s", ms=6, color=XGB, label="XGBoost, same memory" if y == 0 else None)
    axes[0].set_yticks(range(len(rows)), [n for _, n in rows])
    axes[0].set_xlabel("Bandit − XGBoost (points of the oracle value)")
    axes[1].set_xlabel("Regret (% of the oracle value)")
    axes[0].set_title("(a) Difference, 95% CI", loc="left", fontsize=8.5)
    axes[1].set_title("(b) Level of each policy", loc="left", fontsize=8.5)
    axes[1].legend(fontsize=7.5, loc="best")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.03, "Scenario S2, 20 seeds (400–419), one parameter group changed at a time, policies not retuned. No test. "
             "Shaded: equivalence margin ±5.", color=TEXT_2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "v22_sensitivity")


if __name__ == "__main__":
    if "--rebuild" in sys.argv:
        rebuild_event_study()
    which = [a for a in sys.argv[1:] if not a.startswith("-")]
    for f in (differences, event_study, sensitivity):
        if not which or f.__name__ in which:
            f()
