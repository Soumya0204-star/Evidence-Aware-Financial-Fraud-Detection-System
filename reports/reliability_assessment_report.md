# Phase 7 — Evidence Reliability Assessment Report

- **Generated (UTC):** 2026-12-07T04:57:25.230343+00:00
- **Model Assessed:** `GAT` (`gat`, decision threshold `0.8206`)
- **Perturbations:** `8` alternative graph observations (`drop_rate=0.2`)

## Mathematical Definitions & Assumptions

- **`fraud_probability_p`:** p_i = sigmoid(f_GNN(X, G_obs)_i). Measures model-estimated illicit risk ONLY; explicitly decoupled from evidence reliability.
- **`evidence_coverage_C`:** C_i = 0.70 * c1_i + 0.30 * c2_i, where c1_i = n_obs(i) / max(1, n_obs(i) + n_missing(i) + n_delayed(i) + n_unverified(i)) from public ledger slot states and c2_i is the mean c1 across observed 1-hop neighbors.
- **`prediction_stability_S`:** Across K controlled alternative observations G^(k) (edge-dropout perturbations of G_obs at rate delta), S_i = max(0, 1 - (2.0 * sigma_i + 0.50 * range_i + 0.35 * flip_rate_i)).
- **`structural_support_V`:** V_i = min(1.0, deg_obs(i) / 3.0), penalizing nodes forced into graph isolation by missing/unverified links where perturbation variance appears artificially zero.
- **`composite_reliability_R`:** R_i = clip(w_C * C_i + w_S * S_i + w_V * V_i, 0, 1), default weights (0.45, 0.40, 0.15). High p_i with low R_i cleanly separates uncertain alerts from well-evidenced fraud alerts.
- **`calibration_metrics`:** ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)| over B uniform bins; Brier = (1/N) * sum_i (p_i - y_i)^2 on labeled test transactions.
- **`explanation_stability_J`:** Top-k neighbor Jaccard similarity J_k(i) = |TopK(G_obs) ∩ TopK(G_alt)| / |TopK(G_obs) ∪ TopK(G_alt)| computed from GAT attention / SAGE gradient neighbor attributions.

## Summary Across All Transactions

- **Transactions Assessed:** 203,769
- **Mean Fraud Probability (p):** `0.3339`
- **Mean Evidence Reliability (R):** `0.7841` (Coverage `0.8063`, Stability `0.8585`)
- **High Risk / High Reliability Alerts:** 28,485
- **High Risk / Low Reliability Alerts (Verify First):** 7,652
- **Dependent on Missing/Delayed/Unverified Edges:** 62,052

## Model Calibration & Label Validation (Test Split)

- **Overall Test Calibration:** Brier=`0.12859`, ECE=`0.17201`, MCE=`0.91066` (N=6,687)
- **Explanation Top-3 Jaccard Stability:** `0.8354` (N=80)

| Reliability Tier | Test Count | PR-AUC | F1 | Error Rate | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| `high_reliability` | 4,856 | 0.0553 | 0.0429 | 0.06425 | 0.09465 | 0.12497 |
| `medium_reliability` | 1,112 | 0.0314 | 0.0567 | 0.1196 | 0.22121 | 0.3214 |
| `low_reliability` | 719 | 0.0556 | 0.0584 | 0.17942 | 0.21456 | 0.25868 |

## Controlled Missingness Rate Comparison

| Missing (%) | Mean Reliability | Mean Coverage | Mean Stability | Low-Rel Share (%) | Brier | ECE |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0.8653 | 0.9505 | 0.8712 | 2.38% | 0.11743 | 0.16009 |
| 10% | 0.8407 | 0.9009 | 0.876 | 4.85% | 0.12142 | 0.165 |
| 20% | 0.7908 | 0.8011 | 0.8849 | 10.39% | 0.12718 | 0.17173 |
| 40% | 0.6905 | 0.5987 | 0.9059 | 24.43% | 0.14344 | 0.18734 |

Pipeline completed in `98.71s`.
