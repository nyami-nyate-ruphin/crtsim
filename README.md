# crtsim — non-stationary customs risk targeting simulator

Simulator for the PhD thesis *Clustering-Guided Reinforcement Learning for
Adaptive and Auditable Customs Risk Targeting* (Nyami Nyate, University of
Zambia). It follows *Spécification du simulateur v2.0*; equation numbers in
the code refer to *Formulation du problème v2.4*.

**Version 1.1 (v1):** DGDA routing rules and the four SYDONIA circuits
(green V, blue B = post-clearance audit, yellow J = documentary, red R =
documentary + visit); three weekly capacities (documentary, visit, PCA) with
mandatory reds served first; importers (regular, occasional, fugitive) and
customs brokers with collusion; operator records kept by customs and a
reserve for presumed fugitives; delayed results (yellow and red at week end,
blue after `pca_delay_weeks`); weekly LP oracle; reference policies
(reconstructed channel rule, XGBoost, random, informed floor). Learning
agents and adaptation come in v2. No DGDA data is used. Differences from the
specification are listed in `NOTES_v1.md`.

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

56 tests, about two minutes. They cover legal routing, capacities and the
fugitive reserve, operator records, the label queue (blue results after
exactly δ_B weeks, nothing revealed early), no recovery after release from
fugitives, common random numbers in detection, the LP oracle against brute
force, the relative recovery time, determinism, the Gymnasium wrapper, the dependency rules between
layers, source tags, and sanity checks with known answers.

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

`exp01_v1_checks` is 200 runs (5 scenarios × 4 agents × 10 seeds). Runs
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
  agents/       random, informed (tests only), static, rule_tree, xgboost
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
results/<experiment>/<scenario>/<agent>/cap=<doc>-<vis>-<pca>/seed=<seed>/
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
