# Phase 4 Graph Neural Network Fraud Detection — Evaluation Report

- **Generated At (UTC):** 2026-12-07T04:51:56.658115+00:00
- **Random Seed:** `42`
- **Message Passing Direction:** `Bidirectional (to_undirected)`
- **Class Imbalance Weight (`pos_weight` from train):** `7.6349`
- **Train Labeled Nodes:** 29,894 (3,462 illicit, 26,432 licit)
- **Validation Labeled Nodes:** 9,983 (914 illicit, 9,069 licit)
- **Held-Out Test Labeled Nodes:** 6,687 (169 illicit, 6,518 licit)

## Comparison Summary (Measured Held-Out Test Results)

On the chronological held-out test set, GraphSAGE achieved PR-AUC=0.0560 (F1=0.0490, ROC-AUC=0.7164), outperforming the strongest tabular baseline (Logistic Regression, PR-AUC=0.0553) by +0.0007 PR-AUC.

## Model Comparison Table (GNNs vs. Conventional Baselines)

| Model | Family | Val PR-AUC | Thr (Val) | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC | Test Accuracy | Train (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | Conventional Tabular ML | 0.5545 | 0.9469 | 0.0277 | 0.1124 | 0.0444 | 0.0553 | 0.7428 | 0.8778 | 8.27 |
| Random Forest | Conventional Tabular ML | 0.9186 | 0.5511 | 0.1304 | 0.0178 | 0.0312 | 0.0457 | 0.7163 | 0.9722 | 15.43 |
| XGBoost | Conventional Tabular ML | 0.9228 | 0.7975 | 0.1579 | 0.0178 | 0.0319 | 0.0429 | 0.6981 | 0.9728 | 16.53 |
| GraphSAGE | Graph Neural Network | 0.6856 | 0.8585 | 0.0374 | 0.0710 | 0.0490 | 0.0560 | 0.7164 | 0.9303 | 185.91 |
| GAT | Graph Neural Network | 0.6446 | 0.8206 | 0.0379 | 0.0651 | 0.0479 | 0.0485 | 0.7131 | 0.9346 | 402.77 |

## GNN Confusion Matrices (Held-Out Test)

- **GraphSAGE**: TN=6,209, FP=309, FN=157, TP=12
- **GAT**: TN=6,239, FP=279, FN=158, TP=11

## Message Passing & Reliability Separation

Each GNN layer updates a transaction's embedding by aggregating transformed features from its connected neighbor transactions in the payment graph. GraphSAGE uses uniform mean neighborhood aggregation paired with a skip projection, whereas GAT computes learned edge attention coefficients (alpha_ij) to weight which neighboring transactions matter most. Note: predicted fraud probability measures model risk score only; evidence reliability under partial observability is assessed separately in Phase 5.
