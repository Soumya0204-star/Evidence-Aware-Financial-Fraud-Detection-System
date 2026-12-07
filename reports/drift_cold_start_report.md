# Phase 10 — Temporal Drift Monitoring & Cold-Start Fraud Assessment Report

- **Generated (UTC):** 2026-12-07T05:12:32.314390+00:00
- **ADWIN Feature Alerts (Timesteps):** `[]`
- **Page-Hinkley Feature Alerts:** `[9, 27, 35]`
- **ADWIN Graph Structure Alerts:** `[]`
- **ADWIN Delayed Concept Alerts:** `[]`

## Drift Signal Limitations (Covariate != Concept Drift)

- Covariate shift (P(X) or graph degree change) does NOT automatically prove fraud patterns (P(Y|X) concept drift) changed.
- Real ground-truth fraud labels arrive with significant operational delay, so unsupervised detectors cannot distinguish adversarial evasion from benign market spikes without delayed label validation.
- Sequential tests (ADWIN, Page-Hinkley) trade false-alarm rate against detection latency; short-lived seasonal bursts can trigger unnecessary retraining.
- Elliptic lacks persistent cross-time user/account IDs (nodes are transactions within timesteps), so graph cold-start reflects sparse neighborhood links at transaction time rather than multi-month account tenure.

## Controlled Drift Comparison (Clean vs Covariate vs Concept Shift)

| Scenario | Feature PSI (L2) | PR-AUC | ROC-AUC | F1 |
|---|---:|---:|---:|---:|
| Held-Out Test (t43–t49 Baseline) | 0.0 | 0.0487 | 0.7181 | 0.0497 |
| Controlled Covariate Shift (Benign Scale Shift) | 5.7171 | 0.0688 | 0.7819 | 0.0118 |
| Controlled Concept Drift (Adversarial Feature Inversion) | 3.7953 | 0.0156 | 0.2532 | 0.0021 |

## Adaptation Strategy Comparison (Held-Out Test t43–t49)

| Strategy | Adaptations | Overhead (s) | Test PR-AUC | Test F1 | Test Brier |
|---|---:|---:|---:|---:|---:|
| Static Model (No Adaptation) | 0 | 0.0 | 0.0487 | 0.0497 | 0.12859 |
| Periodic Retraining (Every 4 Steps) | 3 | 172.709 | 0.0553 | 0.0256 | 0.05618 |
| Drift-Triggered Adaptation (ADWIN / Page-Hinkley) | 1 | 59.305 | 0.0553 | 0.039 | 0.08234 |
| Sliding-Window Fine-Tuning (W=12) | 5 | 317.941 | 0.0902 | 0.1074 | 0.0502 |

## Cold-Start Fraud Assessment (Without Fabricating History)

- **Limitation Note:** All cold-start assessments use ONLY observed node features and verified observed links (<=1 observed edge for zero/low-history tiers). Synthetic transaction histories, synthetic edges, or imputed user tenures are NEVER generated. Predictions with low Evidence Availability are flagged as evidence-bounded rather than misclassified as confirmed low fraud risk.
- **Cold-Start Nodes (Zero + Low History):** 101,221 (49.67%)

| History Tier | Test Labeled | Model | PR-AUC | ROC-AUC | F1 | Brier |
|---|---:|---|---:|---:|---:|---:|
| `zero_history` | 658 | `gat` | 0.0564 | 0.6976 | 0.0606 | 0.21712 |
| `zero_history` | 658 | `graphsage` | 0.0493 | 0.6579 | 0.0421 | 0.19073 |
| `zero_history` | 658 | `xgboost` | 0.0522 | 0.6837 | 0.0 | 0.04244 |
| `zero_history` | 658 | `cold_start_hybrid` | 0.0542 | 0.6913 | 0.0 | 0.04742 |
| `low_history` | 2,922 | `gat` | 0.0547 | 0.7101 | 0.0475 | 0.13361 |
| `low_history` | 2,922 | `graphsage` | 0.0544 | 0.7008 | 0.0615 | 0.14605 |
| `low_history` | 2,922 | `xgboost` | 0.0486 | 0.6824 | 0.0 | 0.04018 |
| `low_history` | 2,922 | `cold_start_hybrid` | 0.053 | 0.7037 | 0.0 | 0.05231 |
| `established` | 3,107 | `gat` | 0.05 | 0.7187 | 0.0452 | 0.10513 |
| `established` | 3,107 | `graphsage` | 0.0742 | 0.7377 | 0.0341 | 0.11988 |
| `established` | 3,107 | `xgboost` | 0.0509 | 0.725 | 0.1034 | 0.02049 |
| `established` | 3,107 | `cold_start_hybrid` | 0.0697 | 0.719 | 0.0338 | 0.06788 |

Pipeline completed in `583.08s`.
