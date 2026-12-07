# Phase 9 — Verified Incremental Graph Updating Report

- **Generated (UTC):** 2026-12-07T05:02:16.665081+00:00
- **Model Benchmarked:** `GAT` (`gat`)
- **Architecture Note:** Phase 4 GraphSAGE and GAT models are 2-layer message-passing networks (L=2) with feature-wise LayerNorm and local softmax attention (zero global graph-wide normalization). Thus newly verified edges only affect predictions within the 1-hop neighborhood N_1(U_0) of updated endpoints, and extracting the 3-hop enclosing subgraph N_3(U_0) guarantees mathematically exact representations matching full-graph inference. Limitation: on large batches or dense hub neighborhoods where N_3(U_0) exceeds ~35-50% of all nodes, subgraph extraction overhead approaches full-graph forward-pass latency.

## Incremental k-Hop vs. Full Graph Recomputation Benchmarks

| Graph Nodes | Update Edges | Affected Targets | Recomputed Subgraph | Subgraph (%) | Inc Latency (ms) | Full Latency (ms) | Speedup | Max \|Δ vs Full\| |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1 | 214 | 1,021 | 10.21% | 44.59 | 120.68 | 2.71x | 0.0 |
| 10,000 | 10 | 238 | 1,067 | 10.67% | 26.64 | 92.05 | 3.46x | 0.0 |
| 10,000 | 50 | 361 | 1,504 | 15.04% | 38.02 | 92.01 | 2.42x | 0.0 |
| 10,000 | 200 | 1,438 | 3,561 | 35.61% | 47.85 | 90.53 | 1.89x | 0.0 |
| 50,000 | 1 | 214 | 1,021 | 2.04% | 29.31 | 467.19 | 15.94x | 0.0 |
| 50,000 | 10 | 238 | 1,067 | 2.13% | 30.45 | 472.69 | 15.52x | 0.0 |
| 50,000 | 50 | 361 | 1,504 | 3.01% | 28.6 | 454.94 | 15.91x | 0.0 |
| 50,000 | 200 | 1,438 | 3,561 | 7.12% | 39.49 | 402.94 | 10.2x | 0.0 |
| 203,769 | 1 | 214 | 1,021 | 0.50% | 46.63 | 2126.4 | 45.6x | 0.0 |
| 203,769 | 10 | 238 | 1,067 | 0.52% | 216.27 | 2033.01 | 9.4x | 0.0 |
| 203,769 | 50 | 361 | 1,504 | 0.74% | 44.31 | 1872.23 | 42.25x | 0.0 |
| 203,769 | 200 | 1,438 | 3,561 | 1.75% | 74.22 | 1924.12 | 25.92x | 0.0 |

Pipeline completed in `23.16s`.
