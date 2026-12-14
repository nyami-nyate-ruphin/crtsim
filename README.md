# crtsim — non-stationary customs risk targeting simulator

Simulator for the PhD thesis *Clustering-Guided Reinforcement Learning for
Adaptive and Auditable Customs Risk Targeting* (Nyami Nyate, University of
Zambia). It follows *Spécification du simulateur v2.0*; equation numbers in
the code refer to *Formulation du problème v2.4*.

**Version 2.0 (v2):** the proposal's learning agents — a contextual bandit
(linear, Thompson sampling), DQN (Stable-Baselines3) and maskable PPO
(sb3-contrib) — with resource prices (eq. 17) and the three adaptation
mechanisms of the formulation: short memory (eq. 20), drift alarm (eq. 21),
minimum random controls with an inverse-probability estimate (eqs. 22-23);
detection delay and false alarms (eq. 24); results that arrive late (yellow
and red at week end, blue after `pca_delay_weeks`) are handled without
leaking the future. Results and choices are in `NOTES_v2.md`.

**v1 (unchanged):** DGDA routing rules and the four SYDONIA circuits
(green V, blue B = post-clearance audit, yellow J = documentary, red R =
documentary + visit); three weekly capacities (documentary, visit, PCA) with
mandatory reds served first; importers (regular, occasional, fugitive) and
customs brokers with collusion; operator records kept by customs and a
reserve for presumed fugitives; delayed results (yellow and red at week end,
blue after `pca_delay_weeks`); weekly LP oracle; reference policies
(reconstructed channel rule, XGBoost, random, informed floor). No DGDA data
is used. Differences from the specification are listed in `NOTES_v1.md`.

## Install (Windows, Anaconda)

```
conda env create -f environment.yml
conda activate crtsim
```

To update an existing v0 environment: `conda env update -f environment.yml --prune`.

In PyCharm: *Settings → Project → Python Interpreter → Add → Conda
Environment → Existing → crtsim*. The environment installs the package in
editable mode, so `import crtsim` works from any script.

## Check the installation

```
pytest
```

66 tests, about two minutes. They cover legal routing, capacities and the
fugitive reserve, operator records, the label queue (blue results after
exactly δ_B weeks, nothing revealed early), no recovery after release from
fugitives, common random numbers in detection, the LP oracle against brute
force, the relative recovery time, determinism, the Gymnasium wrapper, the
dependency rules between layers, source tags, sanity checks with known
answers, and for v2: the inverse-probability estimate (unbiased over 2 000
draws), the PSI (flat when stationary, high after a change), the dual
prices, detection delays, the ablation switches, and that the learning
agents only learn from results already revealed.

## Run

One configuration:

```
python scripts/run.py --scenario S1 --agent xgboost --seed 100 --set capacities.vis=0.04
```

A full experiment (grid × seeds), then its figures:

```
python scripts/run.py --experiment configs/experiments/exp01_v1_checks.yaml --workers 4
python scripts/figures.py results/exp01_v1_checks
```

v2 experiments:

```
python scripts/run.py --experiment configs/experiments/exp02_v2_agents.yaml --workers 4
python scripts/run.py --experiment configs/experiments/exp03_v2_ablation.yaml --workers 4
python scripts/run.py --experiment configs/experiments/exp04_v2_prices.yaml --workers 4
python scripts/figures.py results/exp02_v2_agents      # and the same for exp03, exp04
```

`exp02` is 350 runs (5 scenarios × 7 agents × 10 seeds, about 45 minutes on
2 cores), `exp03` 320 runs (the bandit with each adaptation mechanism on or
off, 4 scenarios), `exp04` 80 runs (with and without resource prices). Runs
already on disk are skipped, so an interrupted sweep resumes where it
stopped. Use `--overwrite` to recompute.

## Layout

```
configs/        base.yaml, scenarios/S0-S4, agents/, experiments/
src/crtsim/
  config.py     YAML -> typed, validated dataclasses; hash; source tags (P7)
  seeding.py    independent random streams (common random numbers)
  interfaces.py contracts between layers (the only module agents may import)
  world/        ground truth: declarations, operators, fraud, outcomes, World
  profiles/     fixed profiles (v1-v3); clustering comes in v4
  env/          legal rules, capacities, operator registry, label queue,
                CustomsEnv, Gymnasium wrapper, factory
  agents/       random, informed (tests only), static, rule_tree, xgboost,
                bandit, dqn, ppo; adaptation.py (prices, memory, alarm,
                random controls) shared by the three learning agents
  evaluation/   weekly LP oracle, metrics, statistics
  audit/        decision log, eq. (26)
  experiments/  runner (one run) and sweep (grids)
  viz/          figures, from saved results only
scripts/        run.py, figures.py
tests/
```

Dependency rules (checked by `tests/test_architecture.py`): agents import
nothing from `crtsim` except `interfaces`, so they cannot reach the ground
truth; the operator registry does not import the world, so it only holds
what customs knows.

## What a run writes

```
results/<experiment>/<scenario>/<agent>[~<variant>]/cap=<doc>-<vis>-<pca>/seed=<seed>/
  config_resolved.yaml  full configuration after merging
  meta.json             config hash, code fingerprint, versions, date, duration
  sources.csv           every parameter with its source tag
  weekly.csv            one row per week: oracle, regret, channels, recoveries,
                        fraud left in green, release time, coverage...
  summary.json          totals, variation budget, recovery times
  truth.npz             fraud trajectories; ruptures; operator types
  decisions.parquet     decision log l_t, eq. (26)
  agent_final.npz       final policy table (agents that have one)
```

Same configuration, same seed and same code give identical files.

## Reproducibility contract

- No number in the code: every parameter is in `configs/`, with a source tag
  (`dgda_procedure`, `dgda_staff`, `wto_tfa`, `proposal`, `assumption`).
- One master seed per run; separate streams for design, regimes, arrivals,
  features, outcomes, agent and operators. New streams are appended, never
  inserted.
- Evaluation seeds start at 100; tuning seeds are 0-9.
- Figures are drawn from `results/` only, and each figure is saved with the
  CSV table it plots.
