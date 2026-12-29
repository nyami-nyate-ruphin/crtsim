# Analysis plan, crtsim v2.2

Written on 29 December 2026, after the results of v2.1 were known and before any run on seeds 300-369 or 400-419. Dated by its git commit. The simulator code and the settings of the policies are those of v2.1 (code fingerprint `0a9436c24eef`).

## Why a second plan

The v2.1 results left three questions that an outside reader will ask.

1. Only one of five scenarios (S2) gave a difference between the bandit and XGBoost-dual. Does it replicate? Can the other four be settled with more seeds?
2. The article compares two learning policies. How far are they from the current channel rule, and how much of their regret can any policy avoid?
3. The parameters are assumptions. Does the S2 result depend on them?

Adding seeds to the first sample and testing again would inflate the error rate, because the first result is known. The new seeds are therefore analysed **alone**, as an independent replication. The pooled estimate over both samples is given for description, without a test.

## A. Replication of H1 (exp08)

- Seeds 300 to 369 (n = 70), never used. S0 to S4. Bandit (fair) and XGBoost-dual.
- Regret, paired t-test, Holm over the five scenarios. TOST with the margin of ±5 points fixed in amendment A1 of v2.1, Holm over the five scenarios; margins ±3 and ±10 as sensitivity. Conclusions: difference, equivalence, or indeterminate. If both tests are significant, the difference is reported and its size described as within the margin.
- The S2 difference is called replicated if it has the same sign and Holm-adjusted p < 0.05.

**Around a change.** The v2.1 measure (peak minus level before the change) penalised the policy that was better before the change. On the new seeds the two parts are tested separately, S1 to S4, Holm within each: (i) gap over the eight weeks before the change; (ii) peak gap after it. Expected from the exploratory analysis of v2.1: bandit lower on (i), no higher on (ii). Changes without recovery are counted, without a test.

## B. Current practice and scale (exp09)

- Seeds 300 to 329. Reconstructed channel rule and random selection.
- Test: regret of the bandit against the channel rule, Holm over five scenarios.
- Description: regret, share of fraud value recovered, release time, importer coverage and fraud value left in the green-by-rule flow, for every policy.
- Profile reference (`scripts/reference_levels.py`, seeds 300 to 369): regret of a weekly programme that knows the true mean gain of each profile and channel but nothing about the parties. The script was tried on tuning seeds 1 to 4 before this plan.

## C. Sensitivity (exp10)

- S2 only, the scenario of the positive result. Seeds 400 to 419 (n = 20). Bandit and XGBoost-dual, settings not tuned again.
- One parameter group at a time: capacities x0.5 and x1.5; fraud rate 2% and 8%; detection x0.7 and x1.3 (capped at 1); audit delay 13 and 52 weeks; inspection and delay costs x0.5 and x2; share of profiles that change 0.25 and 1.
- Mean difference and 95% interval. No test and no claim of significance: the question is whether the sign and order of magnitude hold.

## Rules

No run is excluded. All settings are reported, whatever the sign. DQN and PPO are not rerun.

## Amendment A1: equal memory (29 December 2026)

**What was known.** The replication runs (exp08) had started, but no result had been opened. The change comes from reading the code, not from a result.

**Flaw found in v2.1.** The v2.1 comparison was presented as equal in allocation rule, information and inspection budget. It was not equal in two respects that the plan and the article did not state.

1. *Memory.* The bandit forgets (gamma = 0.97 a week, 0.80 for four weeks after an alarm). XGBoost-dual gives every past result the same weight. The only difference found in v2.1 is in S2, where fraud moves most often, and that is where forgetting should pay. The S2 result can therefore not be attributed to the bandit.
2. *Price smoothing.* The bandit's was tuned (1.0). XGBoost-dual kept the default (0.5).

XGBoost-dual also had more information than the bandit (all attributes, and the results of mandatory reds), as stated in H3.

**Change.** XGBoost-dual receives the bandit's memory and alarm: the same weekly decay, applied as sample weights (`scripts/memory_agents.py`; with memory off it reproduces the v2.1 agent exactly). Its price smoothing was tuned on the tuning seeds and scenarios of v2.1 (`tuning/tuning_smoothing_v2.2.csv`): 50.1% regret with 1.0, 52.4% with 0.5; 1.0 is kept. The outcome of this tuning favours XGBoost and was seen before this amendment.

**Primary comparison (E).** Bandit against XGBoost-dual with memory, seeds 300 to 369, S0 to S4: same tests, margin and conclusions as part A. The gaps before a change and at the peak are tested on this pair instead of the pair of part A.

**Effect of memory (M).** Both policies without memory or alarm, S0 and S2, same seeds. Tests: memory in the bandit, memory in XGBoost, bandit against XGBoost without memory; Holm over the two scenarios within each.

**Part A** is kept: it says whether the published v2.1 contrast replicates, whatever its cause.

**Part C** uses the primary comparison.

## Amendment A2: what the prices are worth (29 December 2026)

**What was known.** The regret results of parts E and A had been opened: equal memory makes the two policies equivalent in four scenarios of five, and the S2 difference of v2.1 did not replicate. Nothing had been run without prices, or with XGBoost's own thresholds, on these seeds.

**Why.** If the estimator matters little, the question becomes what the allocation rule is worth. The only evidence was exploratory (v2, ten seeds, bandit and DQN). H2 of v2.1 compared dual prices with thresholds for XGBoost, but with a price smoothing that had not been tuned.

**Runs.** S0 and S2, seeds 300 to 329. The two policies of part E with every price held at zero (exp13); XGBoost with quantile thresholds (exp14).

**Tests on regret.** (P) with prices minus without, bandit and XGBoost, Holm over the four tests. (T) XGBoost without memory: dual prices (smoothing 1.0, exp12) minus thresholds, Holm over the two scenarios. Difference between the two price effects: described, not tested.

## Amendment A3: a stronger stand-in for current practice (29 December 2026)

**What was known.** Part B had been opened: the bandit's regret is 17 to 27 points below that of the reconstructed channel rule.

**Problem.** That rule is a weak comparator. The decision tree learns channels in which controls are rare, so it proposes about 20 controls a week where the learning policies make about 80, and uses a quarter of the documentary capacity. The gap measures idle capacity as much as targeting.

**Runs.** The channel proposed by the simulated ASYCUDA selectivity, followed as it is (exp15), S0 to S4, seeds 300 to 329. This stand-in is generous: its score is the true current risk of each declaration, hidden traits included, blurred by noise. It therefore follows changes in fraud without delay, which no real selectivity can do.

**Tests (B2).** Regret of the bandit and of XGBoost with memory against this rule, Holm over the five scenarios for each policy.
