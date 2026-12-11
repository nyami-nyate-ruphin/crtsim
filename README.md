# crtsim — non-stationary customs risk targeting simulator

Simulator for the PhD thesis *Clustering-Guided Reinforcement Learning for
Adaptive and Auditable Customs Risk Targeting* (Nyami Nyate, University of
Zambia). It follows the document *Spécification du simulateur* (December 2026);
equation numbers in the code refer to *Formulation du problème*.

**Version 0.1 (v0):** synthetic world with exogenous fraud regimes, fixed
profiles, weekly budget, environment, knapsack oracle, dynamic regret,
decision log, runner and sweeps, plus two reference agents used for checks
(random and informed). Learning agents start in v1. No DGDA data is used.

## Install (Windows, Anaconda)

```
conda env create -f environment.yml
conda activate crtsim
```

In PyCharm: *Settings → Project → Python Interpreter → Add → Conda
Environment → Existing → crtsim*. The environment installs the package in
editable mode, so `import crtsim` works from any script.

## Check the installation

```
pytest
```

33 tests, a few seconds. They cover the oracle (against a linear programme),
the budget, selective labels, the variation budget, common random numbers,
determinism, the Gymnasium wrapper, the dependency rules between layers and
sanity checks with known answers.

## Run

One configuration:

```
python scripts/run.py --scenario S1 --agent random --seed 100 --set budget.beta=0.01
```

A full experiment (grid × seeds), then its figures:

```
python scripts/run.py --experiment configs/experiments/exp00_v0_checks.yaml --workers 4
python scripts/figures.py results/exp00_v0_checks
```

`exp00_v0_checks` is 600 runs (5 scenarios × 2 agents × 3 budgets × 20 seeds),
about 1.5 minutes with 4 workers. Runs already on disk are skipped, so an
interrupted sweep resumes where it stopped. Use `--overwrite` to recompute.

## Layout

```
configs/        base.yaml, scenarios/S0-S4, agents/, experiments/
src/crtsim/
  config.py     YAML -> typed, validated dataclasses; configuration hash
  seeding.py    independent random streams (common random numbers)
  interfaces.py contracts between layers (the only module agents may import)
  world/        ground truth: generator, exogenous fraud, outcomes, World
  profiles/     fixed profiles (v0-v3); clustering comes in v4
  env/          weekly budget, CustomsEnv, Gymnasium wrapper
  agents/       random, informed (tests only), table (fixed policy)
  evaluation/   oracle, metrics, statistics
  audit/        decision log, eq. (21)
  experiments/  runner (one run) and sweep (grids)
  viz/          figures, from saved results only
scripts/        run.py, figures.py
tests/
```

Dependency rule (checked by `tests/test_architecture.py`): agents import
nothing from `crtsim` except `interfaces`, so they cannot reach the ground
truth.

## What a run writes

```
results/<experiment>/<scenario>/<agent>/beta=<beta>/seed=<seed>/
  config_resolved.yaml  full configuration after merging
  meta.json             config hash, code fingerprint, versions, date, duration
  weekly.csv            one row per week: oracle, regret, inspections, coverage...
  summary.json          totals, variation budget, recovery times
  truth.npz             q, phi, p, mu trajectories; ruptures; counts per profile
  decisions.parquet     decision log l_t, eq. (21)
  agent_final.npz       final policy table
```

Same configuration, same seed and same code give identical files.

## Reproducibility contract

- No number in the code: every parameter is in `configs/`.
- One master seed per run; separate streams for design, regimes, arrivals,
  features, outcomes and agent. New streams are appended, never inserted.
- Evaluation seeds start at 100; tuning seeds are 0-9.
- Figures are drawn from `results/` only, and each figure is saved with the
  CSV table it plots.
