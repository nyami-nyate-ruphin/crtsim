# Analysis plan, crtsim v2.1 (English translation)

This is a translation of `ANALYSIS_PLAN_v2.1.md`, made on 25 December 2026 for
the public release. The French file, dated by its commits, is the reference.
Nothing was added to or removed from the plan.

The plan fixes the hypotheses, measures, tests and decisions before the
confirmatory runs. It is dated by its git commit. Anything not in it is reported
as exploratory.

- **Initial version:** commit `cdfbf7fc9d628533280a82f26dfbc6621e89e15c`,
  14 December 2026, 10:32 (UTC+3).
- **Revision before launch:** see section 9. No confirmatory run had taken
  place at that date.

## 1. Why this plan

The v2 analysis (exp02, seeds 100 to 109) was used to formulate the hypotheses,
so it cannot confirm them. Two observations follow:

- **Results that hold.**
  - XGBoost does better than the bandit in the stable scenario: +10.7 points of
    regret, corrected p = 0.014.
  - Dual prices reduce regret by 17 to 19 points.
- **Results that do not hold after correction.** The smaller loss of the bandit
  at a break (p = 0.02 in S1 and S2) is no longer significant after Holm
  correction over the four scenarios (p = 0.08). Immediate resilience therefore
  remains a hypothesis.

## 2. Hypotheses

| Family | Hypothesis | Comparison | Measure | Scenarios |
|---|---|---|---|---|
| **H1 (primary)** | With equal information, budget and allocation rule, the regret of the bandit differs from that of XGBoost. Their equivalence is also tested. | bandit~fair − xgboost~dual | regret (% of the oracle) | S0 to S4 |
| **H2** | The allocation rule changes the regret of XGBoost. | xgboost~dual − xgboost (thresholds) | regret | S0 to S4 |
| **H3** | Restricting XGBoost to the bandit's information changes its regret. | xgboost~dual_context − xgboost~dual | regret | S0 to S4 |
| **H4** | The bandit loses less than XGBoost at a break. | bandit~fair − xgboost~dual | loss at the shock: peak of the gap after the break − gap before the break (eqs. 19a and 19b) | S1 to S4 |
| **H5** | Random controls have a cost and an information value that vary with ε. | bandit, ε ∈ {0; 1; 2; 5; 10%} | see section 5 | S0, S1, S2, S4 |

## 3. Conditions of comparison (the four asymmetries of v2, plus a fifth)

| Asymmetry | Treatment in v2.1 |
|---|---|
| Allocation rule | XGBoost receives the same rule as the bandit: expected gain per channel (predicted irregularity probability × detection ratio × mean amount of the cell − cost), then the dual prices. The threshold variant of v1 stays as a reference (H2). |
| Inspection budget | No random controls in the main comparison (bandit~fair: ε = 0). Same capacities, same mandatory reds and same oracle for all, seed by seed; this is checked in exp02. |
| Tuning | Same tuning budget for both: 6 settings each, on tuning seeds 1 to 4, in S0 and S1. The setting with the lowest mean regret is retained before exp06. XGBoost: depth {3, 4, 6} × number of trees {100, 300}. Bandit: Thompson scale {0.02; 0.05; 0.1} × price smoothing {0.5; 1}. |
| Information | XGBoost receives either all attributes (xgboost~dual) or exactly the bandit's context (xgboost~dual_context: profile, importer class, broker class, regime, SYDONIA channel). This is the object of H3. |
| Results of mandatory reds (asymmetry found while preparing this plan) | The v1 XGBoost also learns from the results of mandatory reds, about 35 extra labels per week, which the bandit does not. xgboost~dual keeps them (same information as v1); xgboost~dual_context drops them. |

## 4. Seeds, size and power

- **New seeds: 200 to 229, n = 30 paired.** They have never been used, which is
  checked before launch:
  - no `seed=2xx` folder in `results/`;
  - no occurrence in the git history of the configurations, tests and scripts;
  - the v2 tuning trials used seeds 1 to 4;
  - one-off diagnostics used seeds 1, 3, 4 and 100;
  - the tests use seeds 0 to 11.

  Seeds 100 to 119 were used in v0 to v2 and served to formulate the
  hypotheses. Each seed generates its random streams through
  `SeedSequence(seed).spawn`, which makes them independent from one seed to
  another.
- **Same seeds for all.** The 30 seeds are the same for the four agents, the
  five scenarios and the five values of ε. All comparisons are paired.
- **Expected power.** Projected from the paired standard deviations of exp02,
  n = 30 detects with 80% power (α = 0.05) a regret difference of about:
  - 2.2 points in S2;
  - 3.8 points in S4 and 4.4 points in S0;
  - 5.4 points in S1 and 5.5 points in S3.
- **Loss at the shock.** For the difference observed in S1 and S2 (dz ≈ 0.9),
  about 18 seeds are needed with a Bonferroni correction over 4 tests. n = 30 is
  enough.
- **Choice of n.** n = 30 is a compromise with computation, which takes about
  2 h 30 on 2 cores. In S1 and S3 the equivalence margin (5 points) is at the
  limit of what the plan can establish. Each test reports the smallest
  difference the plan detects with 80% power (`mde_80`), not power computed
  after the fact.

## 5. Measures

- **Regret:** loss as a % of the oracle's return over 104 weeks.
- **Loss at the shock:** mean, over the measurable breaks of a run, of the peak
  relative gap minus the gap over the 8 preceding weeks (eqs. 19a and 19b).
- **H5, random controls:**
  - **direct cost**, logged for each random control: expected gain of the
    channel the agent would have chosen minus expected gain of the randomly
    drawn control. Reported per control and as a % of the oracle;
  - **total cost:** difference in regret from ε = 0 on the same seeds. It
    includes effects on capacities and on learning;
  - **information value:** error of the naive and of the weighted estimate (sum
    of absolute deviations over profiles), and loss at the shock.

## 6. Tests and decisions

- **Tests.** Paired t-test per scenario, Wilcoxon as a check. Reported: mean
  difference, 95% confidence interval, effect size dz, p, Holm-corrected p
  within the family, `mde_80`.
- **Equivalence (H1).** TOST with a margin of ±5 points of regret. Equivalence
  is concluded in a scenario if the 90% interval lies within [−5; +5] after
  Holm correction of the TOST p-values over the 5 scenarios.
- **H5.** Slope of each measure as a function of ε, with a fixed effect per
  seed; Holm over the 4 scenarios, for each measure.
- **Exploratory (flagged as such, no correction):** recovery rates (Fisher),
  detection delays.
- **Writing rules.**
  - "No difference detected" is never written "equivalent" without a successful
    TOST.
  - A difference that is not significant after correction is not presented as
    a result.

## 7. Order of execution

1. Tuning: `tune01_xgboost`, `tune02_bandit` (96 runs). The retained settings
   are written to `configs/agents/` and committed before step 2.
2. `exp06_fair_comparison`: 5 scenarios × 4 agents × 30 seeds = 600 runs.
3. `exp07_exploration`: 4 scenarios × 5 values of ε × 30 seeds = 600 runs.
4. `python scripts/analyse_v21.py results`: the script is frozen in this same
   commit.

## 8. Outside this plan

- Clustering of profiles (v4, article 3).
- PPO started by imitation of the channel rule.
- The v3 adversary.

## 9. Revision before launch (no confirmatory data seen)

### 9.1 Correspondence of hypotheses

The numbering of the plan prevails. The analysis note of 14 December numbers
them differently: its questions "Allocation", "Information", "Adaptation" and
"Exploration" correspond here to H2, H3, H1 and H4, and H5.

### 9.2 Justification of the equivalence margin

±5 points remains the working hypothesis. It must be validated by the
supervisor before equivalence conclusions are written. Available elements,
measured on exp02 (oracle, 104 weeks, 1,000 declarations per week for one
office):

| Element | Value |
|---|---|
| Oracle return | 7.3 units per week |
| Mean value of a detected fraud | 0.80 unit |
| **5 points of regret** | 0.36 unit per week, about **24 recoveries of average amount per year and per office**, or 0.8% of the total value of fraud |
| Variability of one agent from seed to seed (standard deviation of regret) | 7 to 14 points |
| Differences already observed | 10.7 points (XGBoost against bandit in S0); 17 to 19 points (effect of prices) |

- **Conversion into currency.** It requires the average amount recovered per
  irregularity at the DGDA. This amount is not available before NASREC
  clearance.
- **Point to settle with the supervisor:** are 24 recoveries of average amount
  per year and per office a negligible difference?

### 9.3 Sensitivity analysis (registered)

- The TOST is also computed with margins of ±3 and ±10 points. These results
  are reported as sensitivity analyses.
- Three conclusions are possible per scenario:
  - significant difference (corrected p < 0.05);
  - equivalence shown (corrected TOST < 0.05 for the main margin);
  - indeterminate.
- In S1 and S3 the main margin is at the limit of power: an indeterminate
  result is expected there and will be written as such.

### 9.4 Fairness of tuning

| Condition | Bandit | XGBoost |
|---|---|---|
| Search budget | 6 settings | 6 settings |
| Tuning seeds | 1 to 4 | 1 to 4 |
| Scenarios | S0, S1 | S0, S1 |
| Selection criterion | lowest mean regret | lowest mean regret |

- Seeds 200 to 229 are used at no stage of tuning.
- The retained setting is written to `configs/agents/` and committed before
  exp06.

### 9.5 Exclusion criteria

- No run is excluded.
- A run that fails is restarted with the same seed and the same code, and the
  incident is recorded.
- All runs of one experiment carry the same code fingerprint (`meta.json`).
  Otherwise the experiment is rerun in full.

### 9.6 Amendments

Any change after launch is added here, dated, with its reason and commit.
Results obtained before the amendment remain published.

#### Amendment A1: decision on the equivalence margin (14 December 2026, before any run on seeds 200 to 229)

- **Main margin:** ±5 points of regret for the comparison between the
  contextual bandit and XGBoost (H1: bandit~fair against xgboost~dual).
  According to the exp02 calibration, this threshold corresponds to about 24
  recoveries of average amount per year, for an office that clears 1,000
  declarations a week.
- **Reason for the choice:** a compromise between operational relevance and
  what 30 paired seeds can settle.
  - ±3 points would leave mostly indeterminate results.
  - ±10 points would accept as negligible a difference of about 48 recoveries
    per year and per office.
- **Sensitivities:** margins of ±3 and ±10 points will be reported as
  sensitivity analyses.
- **Equivalence criterion:** equivalence will be concluded only if the TOST is
  significant after Holm correction. An absence of significant difference will
  not be read as evidence of equivalence.
- **Reservation:** the conversion into recoveries rests on the normalised units
  of the simulator, not on real financial amounts. The ±5 margin is therefore a
  provisional operational margin, not a demonstrated institutional tolerance.
- **Validation:** decision taken by the author; validation by the supervisor is
  under way. It may be reconsidered only on a documented institutional or
  methodological justification, never on the basis of the results obtained.
- **Effect on the plan:** none. ±5 points was already the working margin
  (section 6, `MARGIN = 5.0` in `scripts/analyse_v21.py`).

### 9.7 Duration

- Computation: about 2 h 30 (1,296 runs on 2 cores).
- Selection of the setting, analysis and figures: about 15 more minutes.
