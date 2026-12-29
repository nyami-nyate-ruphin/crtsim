# Results v2.2

Plan: `ANALYSIS_PLAN_v2.2.md` (commit `7f7c54d`), amendments A1 (`e5a6616`), A2 (`924eefe`) and A3 (`579e0aa`). 2,480 runs, code fingerprint `0a9436c24eef`, no exclusion. Tables: `figures/v22/`. Regret in points of the oracle value; negative favours the first policy.

- **E, equal memory (primary, 70 seeds).** Bandit minus XGBoost-dual with the bandit's memory: S0 1.7, S1 0.8, S2 0.3, S3 2.6, S4 1.1. Equivalent within ±5 points in S0, S1, S2 and S4; indeterminate in S3.
- **A, replication of v2.1 H1 (70 seeds).** The S2 difference of v2.1 (-7.0 points) is not replicated: -2.1 [-4.5, 0.4], Holm p = 0.46. Equivalent within ±5 points in all five scenarios.
- **M, memory and alarm.** S2: -5.8 for the bandit, -3.5 for XGBoost, both significant. S0: no significant effect.
- **P, prices.** Bandit -5.8 (S0) and -8.6 (S2); XGBoost -6.0 (S0) and -2.9 (S2); all significant. **T:** dual prices and thresholds do not differ for XGBoost.
- **B, current practice.** The bandit is 17 to 27 points below the reconstructed rule, which leaves three quarters of the documentary capacity unused. The simulated selectivity followed as it is, which sees true risk blurred by noise, is not distinguishable from the learning policies in S0 and beats both by 9 points in S2.
- **C, sensitivity (S2, 20 seeds, no test).** The difference ranges from -9.4 to 6.7 points and changes sign with a 2% fraud rate, doubled costs or detection reduced by 30%.
