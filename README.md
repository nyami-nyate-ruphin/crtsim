# crtsim

crtsim simulates how a customs office targets import declarations. Each week
the office routes declarations to four control channels under fixed capacities.
Fraud shifts over time, and inspection results arrive late, and only for the
declarations that were inspected. Because the simulator knows all fraud, it
computes the best feasible targeting of each week by linear programming and
measures how far any policy falls from it.

The code accompanies the article *Customs risk targeting as a constrained
sequential decision: formulation, open simulator and evaluation under fraud
shifts* (Nyami Nyate, under review) and the author's PhD research at the
University of Zambia. No customs administration data are used: every number
comes from the simulator.

## What is modelled

- Four channels, as in ASYCUDA (SYDONIA): green (release), blue (release, then
  post-clearance audit), yellow (documentary check), red (documentary check and
  physical examination).
- Legal routing by HS code: some declarations are green or red by rule.
- Three weekly capacities: documentary checks, examinations and audits.
  Mandatory reds are served first.
- Importers (regular, occasional, fugitive) and customs brokers, some of them
  complicit. Customs keeps a record of each.
- Delayed, selective labels: yellow and red results at the end of the week,
  audit results after 26 weeks, nothing for green.
- Five fraud scenarios over 104 weeks: stable (S0), one break (S1), a break
  every quarter (S2), gradual drift (S3), recurrent breaks (S4).
- Policies: random, a decision tree that reproduces the current channel rule,
  XGBoost, a contextual bandit, DQN and maskable PPO. The learning agents can
  use dual resource prices, a short memory, a drift alarm and random controls.

Agents only see what customs would see. A test checks that they import nothing
from the simulator except its interface definitions.

## Install

Python 3.11. With Anaconda:

```
conda env create -f environment.yml
conda activate crtsim
```

With pip:

```
pip install -e ".[rl,test]"
```

PyTorch and Stable-Baselines3 (the `rl` extra) are needed only for DQN and PPO.

## Check the installation

```
pytest
```

71 tests, a few minutes. They cover legal routing, capacities, party records,
the delay of audit results, the absence of any result before its reveal date,
common random numbers, the oracle against exhaustive enumeration, determinism,
the random-control estimate and the dependency rules
between layers.

## Reproduce the article

```
python scripts/run.py --experiment configs/experiments/tune01_xgboost.yaml --workers 2
python scripts/run.py --experiment configs/experiments/tune02_bandit.yaml --workers 2
python scripts/run.py --experiment configs/experiments/exp06_fair_comparison.yaml --workers 2
python scripts/run.py --experiment configs/experiments/exp07_exploration.yaml --workers 2
python scripts/analyse_v21.py results
python paper/figures/make_figure_data.py results
python paper/figures/plot_figures.py
```

The commands above are Study 1 (v2.1): 1,296 runs, about two and a half hours on
two cores. Study 2 (v2.2) is the main study of the article: 2,480 runs, about five hours.

```
for e in exp08_replication exp09_current_practice exp11_equal_memory exp12_no_memory \
         exp13_no_prices exp14_thresholds exp15_follow_channel; do
  python scripts/run.py --experiment configs/experiments/$e.yaml --workers 2
done
python scripts/run_sensitivity.py --workers 2
python scripts/reference_levels.py --start 300 --count 70 --workers 2
python scripts/analyse_v22.py results
python paper/figures/plot_figures_v22.py
```

Without the run folders, `analyse_v22.py` reads `figures/v22/all_runs.csv` (one
row per run) and gives the same tables. Runs are
deterministic: the same configuration, seed and code give the same results.
All runs reported in the article carry the code fingerprint `0a9436c24eef`,
which `meta.json` records for each run. The package version string stays at 2.0.0: changing it would
change that fingerprint.

The full run folders are not stored here. The summary of every run is in
`results/<experiment>/runs.csv`, the statistical tables of the article are in
`figures/v21/`, and the data behind Figures 3 to 5 are in `paper/figures/data/`,
so the numbers can be checked without running the simulator.
`plot_figures.py` redraws Figures 3 to 5 from these files alone. Figures 1 and
2 are drawn with Graphviz from the `.dot` files.

Names in the article and in the configuration files:

| Article | Configuration |
|---|---|
| Bandit (fair comparison) | `bandit_fair` |
| XGBoost (thresholds) | `xgboost` |
| XGBoost-dual | `xgboost_dual` |
| XGBoost-context | `xgboost_dual_context` |
| Bandit with random controls (H5) | `bandit`, alarm off |
| XGBoost-dual with memory | `xgboost_dual_memory` (`scripts/memory_agents.py`) |
| Reconstructed rule | `rule_tree` |
| Simulated channel, as is | `follow_channel` (`scripts/practice_agent.py`) |

Seeds: 1 to 4 for tuning, 100 to 119 for the exploratory runs (exp02 to exp05),
200 to 229 for Study 1 (exp06, exp07), 300 to 369 for Study 2 and 400 to 419 for
its sensitivity analysis.

## Analysis plans

`ANALYSIS_PLAN_v2.2.md` and `RESULTS_v2.2.md` cover Study 2. It corrects a flaw
of Study 1: the bandit discounted old results and XGBoost-dual did not. The
difference found in Study 1 was not replicated.

`ANALYSIS_PLAN_v2.1.md` fixed the hypotheses, tests, corrections and seeds
before the confirmatory runs. It is in French and dated by its commits:
`cdfbf7f` (initial version), `54d91f9` (revision before launch) and `6a58906`
(amendment A1, which fixed the equivalence margin at ±5 points).
`ANALYSIS_PLAN_v2.1_EN.md` is an English translation added for this release;
the French file is the reference. `TUNING_v2.1.md` and `RESULTS_v2.1.md`
record the tuning and the results, also in French. `NOTES_v0.md` to
`NOTES_v2.md` record design choices version by version.

## Layout

```
configs/      base.yaml, scenarios/, agents/, experiments/
src/crtsim/   world/ (ground truth), env/ (what customs sees), agents/,
              evaluation/ (oracle, metrics), audit/ (decision log),
              experiments/ (runner, sweeps), viz/
scripts/      run.py, analyse_v21.py, figures.py
tests/
results/      one runs.csv per experiment
figures/      tables and figures produced from the runs
paper/        scripts and data for the figures of the article
```

A run writes its resolved configuration, a code fingerprint, weekly measures,
the ground truth and a decision log to
`results/<experiment>/<scenario>/<agent>/cap=<doc>-<vis>-<pca>/seed=<seed>/`.

## Licence and citation

MIT licence (see `LICENSE`). To cite crtsim, use `CITATION.cff` or the DOI of
the archived release.
