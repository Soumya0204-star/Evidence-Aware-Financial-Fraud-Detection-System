# Phase 6 — Partial Observability & Provenance Simulation Report

- **Generated (UTC):** 2026-12-07T04:55:16.221583+00:00
- **Simulation Tag (`is_simulated`):** `True`
- **Disclosure:** All edge observability states (Observed, Missing, Delayed, Unverified), arrival delays, sources, and verification flags are controlled experimental simulations. The Elliptic dataset does not contain real bank evidence provenance.
- **Reference Graph Path:** `C:\Users\asus\OneDrive\Desktop\Graph Project Data Engineering\data\reference\reference_graph.pt`
- **Active Observed Graph Path:** `C:\Users\asus\OneDrive\Desktop\Graph Project Data Engineering\data\processed\provenance\observed_graph.pt`
- **Active Scenario:** `selective_regional` at `20%` simulated missingness

## Active Scenario State Breakdown

| State | Edge Count | Share (%) |
|---|---:|---:|
| `observed` | 187,484 | 80.00% |
| `missing` | 23,360 | 9.97% |
| `delayed` | 9,328 | 3.98% |
| `unverified` | 14,183 | 6.05% |

## Observability Benchmark Across Mechanisms & Missingness Rates

| Mechanism | Missing (%) | Observed Edges | WCC Count | Isolated Nodes | GAT PR-AUC | GAT Flip Rate | GraphSAGE PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random` | 0% | 234,355 | 49 | 0 | 0.0485 | 0.0% | 0.056 |
| `random` | 5% | 222,637 | 7,418 | 3,844 | 0.0488 | 0.57% | 0.056 |
| `random` | 10% | 210,919 | 15,336 | 8,079 | 0.0496 | 1.03% | 0.0532 |
| `random` | 20% | 187,484 | 32,417 | 18,144 | 0.0518 | 2.02% | 0.0521 |
| `random` | 40% | 140,613 | 70,684 | 44,753 | 0.0508 | 3.69% | 0.0496 |
| `temporal_delay` | 0% | 234,355 | 49 | 0 | 0.0485 | 0.0% | 0.056 |
| `temporal_delay` | 5% | 222,637 | 7,878 | 4,307 | 0.0502 | 1.18% | 0.0514 |
| `temporal_delay` | 10% | 210,919 | 16,513 | 9,361 | 0.0479 | 2.0% | 0.0513 |
| `temporal_delay` | 20% | 187,484 | 34,825 | 21,844 | 0.0502 | 4.23% | 0.0496 |
| `temporal_delay` | 40% | 140,613 | 75,297 | 55,718 | 0.0482 | 7.49% | 0.0465 |
| `selective_regional` | 0% | 234,355 | 49 | 0 | 0.0485 | 0.0% | 0.056 |
| `selective_regional` | 5% | 222,637 | 7,295 | 3,911 | 0.0476 | 0.67% | 0.0552 |
| `selective_regional` | 10% | 210,919 | 15,051 | 8,108 | 0.0484 | 1.09% | 0.0532 |
| `selective_regional` | 20% | 187,484 | 31,812 | 18,110 | 0.0493 | 2.53% | 0.0519 |
| `selective_regional` | 40% | 140,613 | 69,052 | 44,786 | 0.0486 | 5.2% | 0.0478 |

Pipeline completed in `123.3s`.
