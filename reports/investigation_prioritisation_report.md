# Phase 11 — Evidence-Aware Investigation Prioritisation Report

- **Generated (UTC):** 2026-12-07T05:14:50.663562+00:00
- **Disclaimer:** DECISION-SUPPORT NOTICE: This prioritisation queue ranks suspicious cases solely to assist human analysts under limited review capacity. Model risk scores and heuristic priority scores are NOT proof of fraud or grounds for automatic enforcement. Unverified predictions with low evidence reliability require additional evidence acquisition or human corroboration.
- **Financial Exposure Supported:** `False` — The Elliptic dataset provides 165 anonymized node features without explicit currency amounts or monetary exposure fields (`exposure_supported = False`). Financial exposure is omitted (weight = 0.0) rather than fabricated from anonymized features; exposure ranking activates only when verified transaction amount data is explicitly provided.

## Ranking Quality Comparison Across Review Capacities (Held-Out Test)

| Capacity K | Ranker | Precision@K | Recall@K | NDCG@K | MAP@K | Mean Rel@K | Well-Evidenced@K | Improvable@K |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 25 | `evidence_aware_priority` | 0.04 | 0.0059 | 0.0476 | 0.008 | 0.7489 | 0.76 | 0.24 |
| 25 | `fraud_score_only` | 0.04 | 0.0059 | 0.123 | 0.04 | 0.5409 | 0.32 | 0.68 |
| 25 | `random_capacity` | 0.0 | 0.0 | 0.0 | 0.0 | 0.783 | 0.8 | 0.2 |
| 50 | `evidence_aware_priority` | 0.06 | 0.0178 | 0.0592 | 0.0065 | 0.7098 | 0.68 | 0.32 |
| 50 | `fraud_score_only` | 0.02 | 0.0059 | 0.0775 | 0.02 | 0.6116 | 0.52 | 0.48 |
| 50 | `random_capacity` | 0.02 | 0.0059 | 0.014 | 0.0004 | 0.8099 | 0.84 | 0.16 |
| 100 | `evidence_aware_priority` | 0.05 | 0.0296 | 0.0513 | 0.0043 | 0.7381 | 0.78 | 0.22 |
| 100 | `fraud_score_only` | 0.03 | 0.0178 | 0.0628 | 0.0106 | 0.6089 | 0.51 | 0.49 |
| 100 | `random_capacity` | 0.03 | 0.0178 | 0.0246 | 0.001 | 0.796 | 0.81 | 0.18 |
| 250 | `evidence_aware_priority` | 0.028 | 0.0414 | 0.0443 | 0.0032 | 0.7249 | 0.752 | 0.248 |
| 250 | `fraud_score_only` | 0.032 | 0.0473 | 0.0656 | 0.0075 | 0.6801 | 0.656 | 0.344 |
| 250 | `random_capacity` | 0.02 | 0.0296 | 0.025 | 0.0008 | 0.8093 | 0.856 | 0.132 |
| 500 | `evidence_aware_priority` | 0.038 | 0.1124 | 0.0896 | 0.0055 | 0.7176 | 0.746 | 0.254 |
| 500 | `fraud_score_only` | 0.042 | 0.1243 | 0.1144 | 0.0102 | 0.7029 | 0.714 | 0.286 |
| 500 | `random_capacity` | 0.016 | 0.0473 | 0.0369 | 0.0012 | 0.7921 | 0.828 | 0.158 |

## Controlled Validated Investigator Feedback Experiment

- Feedback Pool: `150` (Validated Accepted: `100`, Unvalidated/Deferred Excluded: `50`)

| Condition | Feedback Used | Test PR-AUC | Test F1 | Test Brier | Precision@100 | NDCG@100 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (No Feedback Updates) | 0 | 0.0487 | 0.0497 | 0.12859 | 0.03 | 0.0628 |
| Controlled Update (Validated Feedback Only) | 100 | 0.0496 | 0.0401 | 0.09364 | 0.03 | 0.0633 |
| Negative Control (Includes Unvalidated Noisy Feedback) | 125 | 0.0497 | 0.0441 | 0.097 | 0.03 | 0.0633 |

Pipeline completed in `105.68s`.
