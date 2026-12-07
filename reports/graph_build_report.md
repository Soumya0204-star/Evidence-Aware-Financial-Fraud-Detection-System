# Phase 2 Temporal Transaction Graph Report

- **Generated At (UTC):** 2026-12-07T04:39:59.199638+00:00
- **Graph Type:** `Directed Temporal Transaction Graph (nx.DiGraph -> PyG Data)`
- **Node Types:** `transaction`
- **Edge Types:** `transaction_flow`
- **Total Nodes:** 203,769
- **Total Directed Edges:** 234,355
- **Graph Density:** 0.00000564
- **Weakly Connected Components:** 49 (largest: 7,880)
- **Mean / Max Total Degree:** 2.3002 / 473
- **PyG Snapshots Saved:** 49

## Chronological Split Subgraphs

| Split | Nodes | Edges | Density | WCC Count | Max Total Degree |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 136,265 | 156,843 | 0.00000845 | 34 | 473 |
| `val_cumulative` | 174,085 | 200,696 | 0.00000662 | 42 | 473 |
| `full` | 203,769 | 234,355 | 0.00000564 | 49 | 473 |

## Unsupported Entities (Not Invented)

- **Account / Wallet** (`NOT_SUPPORTED`): Elliptic contains transaction-to-transaction edges only; no account IDs exist.
- **Merchant** (`NOT_SUPPORTED`): No merchant identifiers or merchant categories exist in Elliptic.
- **Device / IP** (`NOT_SUPPORTED`): No device fingerprints or network session metadata exist in Elliptic.
