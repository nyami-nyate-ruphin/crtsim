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
