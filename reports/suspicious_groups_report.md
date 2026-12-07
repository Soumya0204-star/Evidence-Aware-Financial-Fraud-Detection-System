# Phase 5 Suspicious Group & Fraud-Ring Analysis Report

- **Generated At (UTC):** 2026-12-07T04:52:30.087020+00:00
- **Explicit Group / Fraud-Ring Labels Available:** `False`
- **Seed Risk Threshold:** `0.7`

## Dataset Limitation & Non-Guilt Principle

The Elliptic dataset provides transaction-level labels (`illicit`, `licit`, `unknown`) only and does not provide explicit fraud-ring or coordinated-group ground-truth labels, nor account/merchant/device entities. Group evaluation therefore uses post-hoc labeled illicit purity, enrichment lift over the background illicit rate, and separation from low-risk connected control regions. Not all connected components are assumed fraudulent.

## Suspicious Subgraphs vs. Control Connected Regions

| Collection | Groups | Member Nodes | Edges | Mean Risk Score | Known Illicit | Known Licit | Unknown | Labeled Illicit Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suspicious Subgraphs | 150 | 1,807 | 1,670 | 0.9177 | 275 | 108 | 1,424 | 0.718 |
| Control Connected Regions | 30 | 750 | 749 | 0.0367 | 0 | 310 | 440 | 0.0 |

## Group-Level vs. Transaction-Level Comparison

- Background Labeled Illicit Rate: `0.0976`
- Transaction-Level Flagged Precision (at seed threshold): `0.5356`
- Group-Level Labeled Illicit Purity: `0.718`
- Group Enrichment Lift vs. Background: `7.36x`
- Unlabeled (`unknown`) Nodes Surfaced Inside Suspicious Groups: `1,424`

## Top 10 Ranked Suspicious Groups

| Group ID | Split | Timesteps | Nodes | Edges | Risk Score | Tier | HR Pair Edges | Longest Path | Cycles | Known Illicit / Labeled |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `SG-0940` | `train` | t13–t13 | 5 | 5 | 0.9483 | high | 5 | 4 | 0 | 0/0 |
| `SG-0541` | `train` | t24–t24 | 7 | 6 | 0.9360 | high | 6 | 6 | 0 | 7/7 |
| `SG-0186` | `train` | t26–t26 | 10 | 9 | 0.9346 | high | 9 | 9 | 0 | 10/10 |
| `SG-0685` | `train` | t31–t31 | 9 | 8 | 0.9340 | high | 8 | 8 | 0 | 0/0 |
| `SG-0328` | `train` | t29–t29 | 6 | 5 | 0.9332 | high | 5 | 5 | 0 | 6/6 |
| `SG-0817` | `train` | t24–t24 | 7 | 6 | 0.9324 | high | 6 | 6 | 0 | 7/7 |
| `SG-0198` | `train` | t29–t29 | 60 | 59 | 0.9320 | high | 59 | 55 | 0 | 56/60 |
| `SG-0216` | `train` | t32–t32 | 9 | 8 | 0.9317 | high | 8 | 8 | 0 | 0/0 |
| `SG-0588` | `train` | t29–t29 | 6 | 5 | 0.9317 | high | 5 | 5 | 0 | 0/0 |
| `SG-1001` | `test` | t46–t46 | 3 | 3 | 0.9317 | high | 3 | 2 | 0 | 0/0 |
