# Phase 8 — Provenance-Aware Selective Evidence Acquisition Report

- **Generated (UTC):** 2026-12-07T05:01:19.229753+00:00
- **Model Assessed:** `gat` (threshold `0.8206`)
- **Primary Candidate Objective:** `a* = argmax E[ΔQ(a)] / C(a)` (with submodular diminishing-returns comparison)
- **Baseline State:** Mean Reliability=`0.78408`, Coverage=`0.80629`, High-Risk/Low-Rel Alerts=`7,652`, Test Brier=`0.12859`

## Mathematical Formulation & Assumptions

- Candidates are generated strictly from `ObservedGraphView` and public provenance ledger states (`missing`, `delayed`, `unverified`) without using hidden test labels (`y_true`) or unretrieved `ReferenceGraphOracle` edges.
- Costs reflect simulated operational feeds (`delayed=0.95`, `unverified=1.20`, `missing=2.50`, plus `+0.15` when touching cross-group alerts).
- Every retrieved edge passes a simulated verification protocol (`pass_rate=0.96`) before updating `ObservedGraphView`.
- No claims of live bank integration or private external record access are made.

## Strategy Comparison Across Budgets

| Budget | Strategy | Requests | Verified | Total Cost | Cum Rel Gain | Touched Rel Gain | HR/LR Resolved | Gain / Cost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 50.0 | `selective_reliability_aware` | 52 | 48 | 49.55 | 5751.8506 | 0.3561 | 126 | 116.08175 |
| 50.0 | `highest_risk_region` | 27 | 24 | 49.1 | 5698.6923 | 0.32247 | 71 | 116.06298 |
| 50.0 | `fixed_priority` | 41 | 37 | 49.2 | 5729.1875 | 0.30197 | 73 | 116.4469 |
| 50.0 | `random` | 34 | 30 | 49.25 | 5734.2276 | 0.28199 | 75 | 116.43102 |
| 125.0 | `selective_reliability_aware` | 131 | 120 | 124.75 | 5767.3049 | 0.35865 | 260 | 46.2309 |
| 125.0 | `highest_risk_region` | 74 | 69 | 124.75 | 5734.3107 | 0.3312 | 137 | 45.96642 |
| 125.0 | `fixed_priority` | 104 | 97 | 124.85 | 5806.1215 | 0.29051 | 125 | 46.50478 |
| 125.0 | `random` | 87 | 81 | 124.9 | 5735.2128 | 0.27954 | 116 | 45.91844 |
| 250.0 | `selective_reliability_aware` | 261 | 246 | 249.3 | 5878.1575 | 0.354 | 368 | 23.57865 |
| 250.0 | `highest_risk_region` | 147 | 134 | 249.95 | 5803.1334 | 0.32771 | 164 | 23.21718 |
| 250.0 | `fixed_priority` | 208 | 193 | 249.9 | 5864.6777 | 0.29096 | 195 | 23.4681 |
| 250.0 | `random` | 179 | 165 | 249.15 | 5828.4642 | 0.27971 | 163 | 23.39339 |
| 500.0 | `selective_reliability_aware` | 523 | 499 | 499.4 | 6057.2321 | 0.34414 | 614 | 12.12902 |
| 500.0 | `highest_risk_region` | 290 | 273 | 499.9 | 5879.332 | 0.31058 | 222 | 11.76102 |
| 500.0 | `fixed_priority` | 416 | 396 | 499.95 | 5983.8124 | 0.28576 | 377 | 11.96882 |
| 500.0 | `random` | 353 | 334 | 499.1 | 5907.3624 | 0.26701 | 239 | 11.83603 |

## Ablations & Alternative Formulations (Budget = 150.0)

| Variant | Requests | Verified | Cost | Cum Rel Gain | Gain / Request | Gain / Cost |
|---|---:|---:|---:|---:|---:|---:|
| Proposed Submodular Ratio (E[dQ]*exp(-decay)/C) | 157 | 144 | 149.75 | 5833.4856 | 37.15596 | 38.95483 |
| Initial Candidate Formula (E[dQ]/C without submodularity) | 157 | 144 | 149.75 | 5811.9095 | 37.01853 | 38.81075 |
| Lagrangian Objective (E[dQ] - lambda*C) | 143 | 130 | 149.2 | 5799.5768 | 40.55648 | 38.87116 |
| Reliability-Only Ratio (No Fraud Risk Focus) | 157 | 144 | 149.3 | 5848.1142 | 37.24913 | 39.17022 |
| Ablation: Uniform Cost (C(a) = 1.0) | 149 | 136 | 149.15 | 5754.348 | 38.61979 | 38.58095 |
| Ablation: No Stability Term (w_S = 0) | 156 | 143 | 149.4 | 5868.3055 | 37.61734 | 39.27915 |
| Ablation: No Suspicious Group Impact (w_G = 0) | 157 | 144 | 149.15 | 5840.8917 | 37.20313 | 39.16119 |

Pipeline completed in `202.73s`.
