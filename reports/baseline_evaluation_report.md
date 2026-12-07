# Phase 3 Conventional Fraud Detection Baselines — Evaluation Report

- **Generated At (UTC):** 2026-12-07T04:41:32.125472+00:00
- **Random Seed:** `42`
- **Features Used:** `165` (no graph topology; conventional tabular baselines)
- **Train Split (t1–t34):** 29,894 labeled (3,462 illicit, 26,432 licit)
- **Validation Split (t35–t42):** 9,983 labeled (914 illicit, 9,069 licit)
- **Held-Out Test Split (t43–t49):** 6,687 labeled (169 illicit, 6,518 licit)

## Why Accuracy Alone Is Insufficient

In the held-out test set, only 2.53% (169 / 6,687) of labeled transactions are illicit. A trivial classifier that predicts every transaction as licit achieves 97.47% accuracy while achieving 0.00% fraud recall and missing 100% of illicit activity. Therefore, Precision, Recall, F1-score, PR-AUC, and ROC-AUC must be used instead of accuracy alone.

## Held-Out Test Model Comparison

| Model | Val PR-AUC | Tuned Thr | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC | Test Accuracy | Train Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5545 | 0.9469 | 0.0277 | 0.1124 | 0.0444 | 0.0553 | 0.7428 | 0.8778 | 8.27 |
| Random Forest | 0.9186 | 0.5511 | 0.1304 | 0.0178 | 0.0312 | 0.0457 | 0.7163 | 0.9722 | 15.43 |
| XGBoost | 0.9228 | 0.7975 | 0.1579 | 0.0178 | 0.0319 | 0.0429 | 0.6981 | 0.9728 | 16.53 |

## Confusion Matrices (Held-Out Test)

- **Logistic Regression**: TN=5,851, FP=667, FN=150, TP=19
- **Random Forest**: TN=6,498, FP=20, FN=166, TP=3
- **XGBoost**: TN=6,502, FP=16, FN=166, TP=3
