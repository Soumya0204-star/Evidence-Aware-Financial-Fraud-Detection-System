# Phase 1 Dataset Audit Report — Elliptic Bitcoin Transaction Dataset

- **Generated At (UTC):** 2026-12-07T04:38:19.646520+00:00
- **Clean Transactions:** 203,769
- **Labeled Transactions:** 46,564 (Illicit: 4,545, Licit: 42,019)
- **Unknown / Unlabeled Transactions:** 157,205 *(kept strictly separate from licit)*
- **Clean Directed Edges:** 234,355
- **Observed Feature Columns:** 165
- **Timestep Range:** 1 to 49 (49 unique timesteps)

## Raw File Schemas

### `elliptic_txs_features.csv` (features)
- Header Detected: `False`
- Rows: `203,769` | Columns: `167`
- Missing Values: `0` | Exact Duplicate Rows: `0`

### `elliptic_txs_classes.csv` (classes)
- Header Detected: `True`
- Rows: `203,769` | Columns: `2`
- Missing Values: `0` | Exact Duplicate Rows: `0`

### `elliptic_txs_edgelist.csv` (edgelist)
- Header Detected: `True`
- Rows: `234,355` | Columns: `2`
- Missing Values: `0` | Exact Duplicate Rows: `0`

## Data Quality & Relationship Integrity

- Duplicate `tx_id` in features: `0` (conflicting: `0`)
- Duplicate `tx_id` in classes: `0`
- Duplicate directed edges: `0`
- Orphan edges removed/flagged: `0`
- Self-loop edges: `0`
- Unexpected label values: `{}`

## Chronological Splits & Temporal Leakage Verification

| Split | Total | Illicit | Licit | Unknown | Timestep Range |
| --- | ---: | ---: | ---: | ---: | --- |
| `train` | 136,265 | 3,462 | 26,432 | 106,371 | 1–34 |
| `val` | 37,820 | 914 | 9,069 | 27,837 | 35–42 |
| `test` | 29,684 | 169 | 6,518 | 22,997 | 43–49 |

- Chronological Ordering Verified: `True`
- Disjoint Timesteps Verified: `True`
- Train-Only Imputation Verified: `True`
- Cross-Timestep Edges: `0` | Cross-Split Edges: `0`

## Unavailable Fields (Not Present in Elliptic)

- **`account_id / sender_account / receiver_account`** (`NOT_PRESENT_IN_DATASET`): Elliptic models Bitcoin transaction-to-transaction flows (UTXO graph), not bank account entities. Do not invent synthetic account nodes unless explicitly modeled later.
- **`merchant_id / device_id / ip_address`** (`NOT_PRESENT_IN_DATASET`): Elliptic contains no merchant, POS, or device telemetry attributes.
- **`evidence_provenance / observability_state`** (`NOT_PRESENT_IN_DATASET`): Real-world provenance (Observed, Missing, Delayed, Unverified) is absent and will be introduced transparently via controlled simulation in later phases.
- **`arrival_delay / verification_history / investigation_feedback`** (`NOT_PRESENT_IN_DATASET`): No delayed arrival timestamps, verification logs, or analyst investigation outcomes exist in the raw Elliptic CSVs.
