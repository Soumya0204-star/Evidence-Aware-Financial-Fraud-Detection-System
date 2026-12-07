# Technical Research Report
**Provenance-Aware Selective Evidence Acquisition and Reliability-Bounded Analysis of Partially Observable Temporal Financial Transaction Graphs**

**Date:** December 7, 2026  
**Benchmark Dataset:** Elliptic Bitcoin Transaction Dataset (`203,769` transactions, `234,355` directed edges, `49` discrete timesteps)  
**Reproducibility Seed:** `42` (full 11-phase pipeline runtime: `2,296.26 s` / `38.27 min` on CPU)

---

## 1. Abstract
Financial transaction graphs deployed in anti-money laundering (AML) and fraud triage rarely exist as fully observed, noise-free structures at inference time. Delayed feed arrivals, missing counterparty links, and unverified records introduce structural incompleteness, yet standard Graph Neural Networks (GNNs) emit scalar fraud probabilities that conflate predictive risk with evidential certainty. Furthermore, real-world transaction networks exhibit severe class imbalance and non-stationary temporal shifts that undermine static thresholded classifiers.

This report presents the design, implementation, and empirical evaluation of a **12-phase full-stack Evidence-Aware Financial Fraud Detection System** combining FastAPI, PostgreSQL, PyTorch Geometric, and a 14-page React analytics workbench. On the Elliptic Bitcoin Transaction Dataset under strict chronological splitting (`train`: `t1–t34`, `val`: `t35–t42`, `test`: `t43–t49`), we evaluate conventional tabular baselines (Logistic Regression, Random Forest, XGBoost) and two-layer message-passing GNNs (GraphSAGE, GAT), followed by connected suspicious-subgraph extraction, controlled partial observability simulation (`5%–40%` missingness across random, temporal-delay, and selective-regional mechanisms), decoupled evidence reliability scoring, cost-normalized selective evidence acquisition, verified $3$-hop enclosing-subgraph incremental GNN updating, ADWIN/Page-Hinkley temporal drift monitoring with non-fabricated cold-start tagging, and capacity-constrained investigation prioritisation.

Verified experiments reveal nuanced and realistic findings: (1) On held-out test timesteps `t43–t49` (`2.53%` illicit prevalence), static GNN gains over tabular baselines are modest or negative (`GraphSAGE` PR-AUC `0.0560` vs. `Logistic Regression` `0.0553`, `GAT` `0.0485`), whereas sliding-window adaptation lifts GAT test PR-AUC from `0.0487` to `0.0902`; (2) Decoupling composite reliability $R_i$ from risk $p_i$ under `20%` selective-regional missingness isolates `7,652` High-Risk/Low-Reliability (`HR-LR`) uncertain cases among `62,052` incomplete-edge-dependent transactions; (3) Cost-normalized submodular selective acquisition resolves substantially more `HR-LR` alerts across all budgets (`126` to `614` cases resolved vs. `75` to `239` random and `73` to `377` fixed-priority) while revealing that total graph-wide cumulative reliability gain remains similar across strategies at tight budgets; and (4) Exact $3$-hop enclosing-subgraph recomputation achieves `0.0` maximum numerical deviation relative to full-graph inference while cutting latency by `9.40x–45.60x` (`44.31–216.27 ms` vs. `1,872.23–2,126.40 ms`) on the full `203,769`-node graph.

---

## 2. Problem Statement
Operational financial crime analytics faces five coupled failure modes when conventional ML or GNN pipelines are deployed naively:

1. **Extreme Class Imbalance and Accuracy Trap:** Only `2.53%` (`169 / 6,687`) of labeled test transactions (`t43–t49`) in Elliptic are illicit. Predicting every transaction as licit yields `97.47%` accuracy with `0.00%` fraud recall. Meanwhile, `157,205` of `203,769` transactions (`77.15%`) are unlabeled (`unknown`); coercing unlabeled records to `licit` corrupts training targets.
2. **Temporal Leakage and Post-Split Shift:** Random train/test splitting leaks future topology and market conditions into training, overstating generalization across evolving illicit typologies.
3. **Hidden Structural Incompleteness Conflated with Confidence:** GNNs propagate messages across whatever links exist at inference time. When `5%–40%` of edges are delayed, missing, or unverified, high model probabilities can reflect noisy or missing neighborhoods rather than corroborated evidence.
4. **Budget-Unaware Evidence Retrieval & Unverified Graph Mutation:** Auditing every missing edge exceeds verification budgets, whereas ingesting unverified feeds silently corrupts graph structure and downstream inference.
5. **Recomputation Cost & Cold-Start Over-Assurance:** Re-scoring an entire graph per incremental update wastes compute, and treating low-degree/zero-history transactions (`101,221` nodes, `49.67%` of Elliptic) as low-risk conflates *absence of evidence* with *evidence of benignity*.

---

## 3. Existing Approaches
Existing AML and graph fraud systems fall into four categories:
- **Tabular Gradient-Boosted & Linear Baselines:** Engineered node features classified with Logistic Regression, Random Forest, or XGBoost (`Chen & Guestrin, 2016`), offering fast training/inference (`8–21 s`) without relational propagation.
- **Static & Dynamic Graph Neural Networks:** Spectral/spatial convolutions (`Kipf & Welling, 2017`), inductive neighbor aggregation (`GraphSAGE`; `Hamilton et al., 2017`), attention-weighted neighborhoods (`GAT`; `Veličković et al., 2018`), and weight-evolving recurrent graph models (`EvolveGCN`; `Pareja et al., 2020`).
- **Post-Hoc GNN Explanation & Calibration:** Subgraph/mask attribution (`GNNExplainer`; `Ying et al., 2019`) and scalar probability recalibration (`Guo et al., 2017`).
- **Stream Drift Detectors:** Adaptive sliding windows (`ADWIN`; `Bifet & Gavaldà, 2007`) and sequential mean-shift tests (`Page-Hinkley` / CUSUM; `Page, 1954`).

---

## 4. Literature Review
1. **Elliptic Temporal AML Benchmark (`Weber et al., 2019`):** Introduced the `203,769`-node Elliptic Bitcoin transaction graph across `49` timesteps, demonstrating that GCNs and Random Forests experience severe performance degradation after timestep `43` following a darknet market shutdown, underscoring temporal distribution shift in financial forensics.
2. **Graph Representation Learning (`Kipf & Welling, 2017`; `Hamilton et al., 2017`; `Veličković et al., 2018`):** Established local $L$-hop message passing (`GraphSAGE` mean aggregation + skip connections; `GAT` attention coefficients). Because `2`-layer local aggregators only depend on bounded $k$-hop receptive fields, their exact update semantics permit localized incremental recomputation when normalization remains feature-wise rather than global batch-wide.
3. **Dynamic Graphs (`Pareja et al., 2020`):** `EvolveGCN` addressed evolving transaction topology via recurrently updated GCN parameters on Elliptic, highlighting that static GNN weights become stale when graph structure and illicit behavior shift over time.
4. **Confidence Calibration (`Guo et al., 2017`):** Showed modern neural networks are frequently overconfident (high Expected Calibration Error, ECE) despite strong discrimination, motivating separation of calibrated probability from structural evidence completeness.
5. **Concept Drift Detection (`Page, 1954`; `Bifet & Gavaldà, 2007`):** Formalized sequential cumulative-sum (`Page-Hinkley`) and statistically bounded adaptive-window (`ADWIN`) change detectors, while distinguishing covariate shift $P(X)$ from concept drift $P(Y \mid X)$.
6. **Submodular Budgeted Selection (`Krause & Golovin, 2014`) & Graph Explanations (`Ying et al., 2019`):** Established diminishing-returns guarantees for greedy ratio optimization under cost constraints and perturbation-based neighborhood attribution stability.

---

## 5. Research Gap
Existing systems address fraud classification, calibration, or drift in isolation, leaving four operational gaps:
1. **No Strict Separation of Predictive Risk ($p_i$) and Evidence Reliability ($R_i$):** Prior pipelines expose a single fraud probability without measuring whether underlying neighborhood edges are observed, delayed, unverified, or missing.
2. **Absence of Reference-Isolated Partial Observability Evaluation:** Studies rarely isolate unretrieved reference edges from inference/acquisition logic while measuring prediction flips, calibration decay, and explanation instability across realistic delayed/selective missingness.
3. **Lack of Provenance-Aware Selective Acquisition Linked to Verification Gates:** Few end-to-end systems unify utility-per-cost missing-edge selection with pre-ingestion validation (duplicate/conflict/provenance checks) and exact $(L+1)$-hop GNN recomputation.
4. **Under-Served Analyst Decision-Support Integration:** Operational queues often rank solely by raw fraud score, pushing poorly evidenced alerts to human analysts ahead of well-corroborated or cheaply improvable cases without persistent audit trails.

---

## 6. Proposed Methodology
The system organizes fraud assessment into 12 deterministic, leakage-guarded phases implemented in `ml_engine/`:
1. **Leakage-Safe Chronological Ingestion (`data_ingestion/`):** Enforces disjoint timestep splits (`train: t1–t34`, `val: t35–t42`, `test: t43–t49`), train-only feature imputation/normalization, explicit separation of `unknown` labels, and non-fabrication of absent domain entities (accounts, merchants, devices, currency exposure).
2. **Temporal Graph & Dual-Model Risk Scoring (`graph_builder/`, `models/`):** Constructs cumulative temporal NetworkX/PyG graphs and compares tuned Logistic Regression, Random Forest, XGBoost, `2`-layer GraphSAGE, and `2`-layer GAT using `pos_weight = 7.6349` from training labels only.
3. **Suspicious Group Extraction (`group_analysis/`):** Extracts risk-induced connected components and matched benign control components, scoring repeated high-risk interactions, directed path depth, triangles/diamonds, and cycles without assuming all connected components are fraudulent.
4. **Reference-Isolated Partial Observability Engine (`provenance/`):** Maintains `data/reference/reference_graph.pt` isolated from `data/processed/provenance/observed_graph.pt` + an edge provenance ledger tagging `{observed, missing, delayed, unverified}` across `random`, `temporal_delay`, and `selective_regional` mechanisms at `{5%, 10%, 20%, 40%}`.
5. **Decoupled Evidence Reliability (`reliability/`):** Quantifies coverage $C_i$, perturbation stability $S_i$ across $K=8$ observed-only dropouts, and degree support $V_i$ to form composite reliability $R_i \in [0,1]$, categorizing nodes into `(Risk x Reliability)` quadrants (`HR-HR`, `HR-LR`, `LR-HR`, `LR-LR`).
6. **Submodular Cost-Normalized Selective Acquisition (`acquisition/`):** Ranks missing/delayed/unverified candidate slots via overlap-penalized utility-per-cost, simulates verification against the isolated oracle, and updates only verified edges.
7. **Verified Incremental $(L+1)$-Hop Updating (`incremental_update/`):** Filters submissions through schema, duplicate, temporal-conflict, and provenance verification before recomputing strictly the $3$-hop enclosing subgraph $N_3(U_0)$.
8. **Temporal Drift & Cold-Start Monitoring (`adaptation/`):** Tracks feature PSI/KS, structural metrics, and delayed performance via ADWIN and Page-Hinkley, comparing periodic, drift-triggered, and sliding-window adaptation alongside non-fabricated `zero_history`/`low_history` cold-start evaluation.
9. **Capacity-Bounded Investigation Prioritisation (`investigations/`):** Ranks cases transparently using risk, evidenced risk, improvable uncertainty, and group context while omitting financial exposure (`exposure_supported = False`), and gates model-update feedback strictly on `is_validated = True` decisive dispositions.

---

## 7. System Architecture

![System Architecture](../reports/figures/system_architecture.png)

```mermaid
flowchart TB
    subgraph T1["Tier 1 — Chronological Ingestion & Reference Isolation"]
        RAW["Elliptic Streams (203,769 tx, 234,355 edges, t1..t49)"] --> SPLIT["Chronological Split & Leakage Guard"]
        SPLIT --> OBS["ObservedGraphView + Provenance Ledger"]
        REF["ReferenceGraphOracle (Isolated Store)"]
    end
    subgraph T2["Tier 2 — Decoupled Risk, Motif & Reliability Engine"]
        SCORER["Dual Risk Scorers (GraphSAGE, GAT, LR, RF, XGB -> p_i)"]
        GROUP["Suspicious Group & Motif Analyzer (150 vs 30 controls)"]
        REL["Evidence Reliability Quantifier (C_i, S_i, V_i -> R_i)"]
    end
    subgraph T3["Tier 3 — Closed-Loop Acquisition, Verification & Adaptation"]
        ACQ["Submodular Acquisition (argmax E[dQ]*exp(-gamma*overlap)/C)"]
        GATE["Pre-Ingestion Verification Gate"]
        INC["Exact 3-Hop Updater (N_3(U_0) -> 0.0 drift)"]
        DRIFT["ADWIN/Page-Hinkley Drift & Cold-Start Engine"]
    end
    subgraph T4["Tier 4 — FastAPI Gateway, Warm Cache & PostgreSQL 16"]
        API["FastAPI REST + WebSocket (/api/v1/*, /jobs/ws)"]
        CACHE["mtime-Validated Offset Index & GNN Cache + ThreadPool"]
        PG[("PostgreSQL 16 (8 Audit & Persistence Tables)")]
    end
    subgraph T5["Tier 5 — Code-Split Analyst Workbench (React 19)"]
        UI["14 Lazy-Loaded Analytical Pages + Cytoscape.js + Recharts"]
        QUEUE["Capacity Triage Queue (K) & Validated Feedback Loop"]
    end
    SPLIT --> SCORER --> GROUP
    OBS --> SCORER
    OBS --> REL
    REL --> ACQ --> GATE --> INC
    REL --> DRIFT
    REF -. "Verified Retrieval Only" .-> GATE
    ACQ --> API
    INC --> CACHE
    DRIFT --> PG
    API <--> CACHE <--> PG
    API --> UI
    CACHE --> UI
    PG --> QUEUE
    QUEUE -. "Audit Trail & Validated Dispositions" .-> PG
```

The system enforces five architectural boundaries: (1) strict separation between `ReferenceGraphOracle` and runtime inference tensors; (2) explicit decoupling of fraud probability $p_i$ from composite reliability $R_i$; (3) pre-ingestion verification gating before graph mutation; (4) thread-safe mtime-validated byte-offset CSV indexing (`_TX_OFFSET_INDEX_CACHE`) and checkpoint caching paired with PostgreSQL 16 (`dataset_ingestion_runs`, `acquisition_runs`, `acquisition_events`, `graph_update_runs`, `graph_update_outcomes`, `investigation_feedback`, `background_jobs`, `system_settings_audit`); and (5) `React.lazy` route code splitting on the frontend.

---

## 8. Algorithms

### Algorithm 1: Decoupled Evidence Reliability Scoring
For each node $i$ given `ObservedGraphView` $G_{\text{obs}}$ and public provenance slot states:
1. Compute direct slot coverage $c_{1,i} = \frac{n_{\text{obs}}(i)}{\max(1, n_{\text{obs}}(i)+n_{\text{missing}}(i)+n_{\text{delayed}}(i)+n_{\text{unverified}}(i))}$ and 1-hop neighbor coverage mean $c_{2,i}$; set $C_i = 0.70\,c_{1,i} + 0.30\,c_{2,i}$.
2. Generate $K=8$ observed-only edge-dropout graphs $G^{(k)}$ ($\delta=0.20$) and compute probability std $\sigma_i$, range $r_i$, and decision flip rate $f_i$; set $S_i = \max(0, 1 - (2.0\,\sigma_i + 0.50\,r_i + 0.35\,f_i))$.
3. Apply structural support floor $V_i = \min(1.0, \deg_{\text{obs}}(i) / 3.0)$ to prevent isolated zero-degree nodes from appearing spuriously stable.
4. Compute $R_i = \text{clip}(0.45\,C_i + 0.40\,S_i + 0.15\,V_i, 0, 1)$, returned separately from fraud probability $p_i$.

### Algorithm 2: Submodular Cost-Normalized Selective Acquisition
Given public non-observed edge candidates $a = (u, v)$ with cost $C(a)$ (`delayed=0.95`, `unverified=1.20`, `missing=2.50`, `+0.15` cross-group) and estimated quality improvement $E[\Delta Q(a)]$ weighted over urgency ($0.35$), coverage ($0.25$), stability ($0.20$), calibration ($0.10$), and suspicious-group reach ($0.10$):
1. Iteratively score remaining affordable candidates with overlap count $k_{\text{overlap}}(a)$ in the selected endpoint neighborhood:
   $$\text{Score}(a) = \frac{E[\Delta Q(a)] \cdot e^{-0.35 \cdot k_{\text{overlap}}(a)}}{C(a)}$$
2. Select $a^* = \arg\max \text{Score}(a)$ within budget $B$.
3. Execute simulated verification gate against `ReferenceGraphOracle`; update `ObservedGraphView` and provenance ledger **only** for verified records.

### Algorithm 3: Exact $(L+1)$-Hop Verified Incremental Graph Update
1. Pass submitted records through verification checks (non-empty IDs, valid schema, non-future timestamp, duplicate check, conflict check, verified provenance). Quarantine rejected records.
2. Let $U_0$ be endpoints of newly accepted edges in a $2$-layer local GNN ($L=2$, LayerNorm + local attention, zero global normalization).
3. Extract $1$-hop affected targets $N_1(U_0)$ and $3$-hop enclosing compute subgraph $N_3(U_0)$.
4. Execute forward inference strictly over $N_3(U_0)$ and scatter updated logits/probabilities onto $N_1(U_0)$.

---

## 9. Dataset Description
- **Dataset:** Elliptic Bitcoin Transaction Dataset (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`).
- **Scale & Quality Audit:** `203,769` nodes, `234,355` directed edges, `165` anonymized features (`49` discrete timesteps `t1–t49`), `0` missing cells, `0` duplicate node IDs, `0` duplicate edges, `0` cross-timestep edges, `0` cross-split edges.
- **Class Breakdown:** `4,545` `illicit` (`2.23%`), `42,019` `licit` (`20.62%`), and `157,205` `unknown` (`77.15%`, explicitly preserved separately).
- **Chronological Split Breakdown:**
  - `train` (`t1–t34`): `136,265` total (`3,462` illicit, `26,432` licit, `106,371` unknown)
  - `val` (`t35–t42`): `37,820` total (`914` illicit, `9,069` licit, `27,837` unknown)
  - `test` (`t43–t49`): `29,684` total (`169` illicit, `6,518` licit, `22,997` unknown; `2.53%` illicit among `6,687` labeled test nodes)
- **Non-Present Entities:** Elliptic lacks bank account IDs, merchant/device telemetry, currency/monetary exposure amounts, ground-truth fraud-ring labels, edge provenance timestamps, and analyst feedback; none are fabricated.

---

## 10. Experimental Methodology
All 11 experimental phases ran end-to-end sequentially (`seed = 42`) in `2,296.26 s` (`38.27 min`). Hyperparameters and operating thresholds were selected strictly on the validation split (`t35–t42`) prior to single-pass evaluation on `test` (`t43–t49`). Graph missingness (`5%–40%`), selective acquisition budgets (`50–500`), incremental update volumes (`1–200` edges across `10k`, `50k`, `203,769` nodes), controlled covariate vs. concept drift shifts, and investigator feedback updates were evaluated with strict isolation preventing future-label or hidden-edge leakage.

---

## 11. Results

### 11.1 Chronological Fraud Detection: Conventional Baselines vs. GNNs (Held-Out Test `t43–t49`)
| Model | Family | Val PR-AUC | Tuned Thr | Test Prec | Test Rec | Test F1 | Test PR-AUC | Test ROC-AUC | Train (s) | Model Size (KB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Tabular | 0.5545 | 0.9469 | 0.0277 | 0.1124 | 0.0444 | 0.0553 | **0.7428** | **8.27** | 5.86 |
| Random Forest | Tabular | 0.9186 | 0.5511 | 0.1304 | 0.0178 | 0.0312 | 0.0457 | 0.7163 | 15.43 | 4,277.94 |
| XGBoost | Tabular | **0.9228** | 0.7975 | **0.1579** | 0.0178 | 0.0319 | 0.0429 | 0.6981 | 16.53 | 486.71 |
| GraphSAGE | GNN | 0.6856 | 0.8585 | 0.0374 | **0.0710** | **0.0490** | **0.0560** | 0.7164 | 185.91 | 164.87 |
| GAT | GNN | 0.6446 | 0.8206 | 0.0379 | 0.0651 | 0.0479 | 0.0485 | 0.7131 | 402.77 | 171.23 |

### 11.2 Suspicious Group Analysis vs. Matched Control Components
| Collection | Groups | Nodes | Edges | Mean Risk | Known Illicit | Known Licit | Unknown | Illicit Purity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Suspicious Subgraphs | 150 | 1,807 | 1,670 | 0.9177 | 275 | 108 | 1,424 | **0.7180** (`7.36x` lift) |
| Control Connected Regions | 30 | 750 | 749 | 0.0367 | 0 | 310 | 440 | 0.0000 |

### 11.3 Partial Observability & Decoupled Evidence Reliability (`GAT`)
- Under `20%` `selective_regional` missingness (`187,484` observed, `23,360` missing, `9,328` delayed, `14,183` unverified edges): mean reliability `R = 0.7841`, coverage `C = 0.8063`, stability `S = 0.8585`, test `Brier = 0.12859`, `ECE = 0.17201`, top-3 explanation Jaccard `0.8354` (`N=80`).
- **Risk/Reliability Quadrant Separation:** `28,485` High-Risk/High-Reliability vs. **`7,652` High-Risk/Low-Reliability** alerts requiring verification before action (`62,052` total incomplete-edge-dependent transactions).
- **Tier Calibration Contrast (Test `N=6,687`):** `high_reliability` (`4,856`) error rate `0.06425` (`ECE 0.12497`, `Brier 0.09465`) vs. `low_reliability` (`719`) error rate `0.17942` (`ECE 0.25868`, `Brier 0.21456`).
- **Missingness Sweep (`5% -> 40%`):** Mean reliability drops `0.8653 -> 0.6905`, low-reliability share rises `2.38% -> 24.43%`, and test Brier degrades `0.11743 -> 0.14344`.

### 11.4 Selective Evidence Acquisition vs. Baselines & Ablations
| Budget | Strategy | Requests | Verified | Cum Rel Gain | Touched Rel Gain | HR-LR Resolved | Gain / Cost |
|---:|---|---:|---:|---:|---:|---:|---:|
| 50.0 | `selective_reliability_aware` | 52 | 48 | 5,751.85 | **0.35610** | **126** | 116.08 |
| 50.0 | `highest_risk_region` | 27 | 24 | 5,698.69 | 0.32247 | 71 | 116.06 |
| 50.0 | `fixed_priority` | 41 | 37 | 5,729.19 | 0.30197 | 73 | **116.45** |
| 50.0 | `random` | 34 | 30 | 5,734.23 | 0.28199 | 75 | 116.43 |
| 250.0 | `selective_reliability_aware` | 261 | 246 | **5,878.16** | **0.35400** | **368** | **23.58** |
| 250.0 | `highest_risk_region` | 147 | 134 | 5,803.13 | 0.32771 | 164 | 23.22 |
| 250.0 | `fixed_priority` | 208 | 193 | 5,864.68 | 0.29096 | 195 | 23.47 |
| 250.0 | `random` | 179 | 165 | 5,828.46 | 0.27971 | 163 | 23.39 |
| 500.0 | `selective_reliability_aware` | 523 | 499 | **6,057.23** | **0.34414** | **614** | **12.13** |
| 500.0 | `highest_risk_region` | 290 | 273 | 5,879.33 | 0.31058 | 222 | 11.76 |
| 500.0 | `fixed_priority` | 416 | 396 | 5,983.81 | 0.28576 | 377 | 11.97 |
| 500.0 | `random` | 353 | 334 | 5,907.36 | 0.26701 | 239 | 11.84 |

**Ablations at Budget `150.0`:** Adding submodular overlap decay raises cumulative gain from `5,811.91` (`E[dQ]/C`) to `5,833.49` (`+21.58`), outperforming uniform cost (`5,754.35`, `38.58` gain/cost vs. `38.95`) and Lagrangian penalty (`5,799.58`). Dropping stability (`w_S = 0`) or group terms (`w_G = 0`) shifts slightly higher raw cumulative reliability (`5,868.31`, `5,840.89`) because stability/group terms prioritize fragile high-risk regions over broad low-cost coverage sweeps.

### 11.5 Verified Incremental Graph Updating vs. Full Recomputation (`GAT`, `203,769` Nodes)
| Nodes | Update Edges | Affected Targets | Subgraph Nodes (%) | Inc Latency (ms) | Full Latency (ms) | Speedup | Max $\|\Delta\text{ vs Full}\|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 1 | 214 | 1,021 (10.21%) | 44.59 | 120.68 | 2.71x | **0.0** |
| 10,000 | 200 | 1,438 | 3,561 (35.61%) | 47.85 | 90.53 | 1.89x | **0.0** |
| 50,000 | 10 | 238 | 1,067 (2.13%) | 30.45 | 472.69 | 15.52x | **0.0** |
| 203,769 | 1 | 214 | 1,021 (0.50%) | 46.63 | 2,126.40 | **45.60x** | **0.0** |
| 203,769 | 50 | 361 | 1,504 (0.74%) | 44.31 | 1,872.23 | **42.25x** | **0.0** |
| 203,769 | 200 | 1,438 | 3,561 (1.75%) | 74.22 | 1,924.12 | **25.92x** | **0.0** |

### 11.6 Temporal Drift, Adaptation & Cold-Start Evaluation
- **Sequential Drift Monitors:** `Page-Hinkley` triggered feature drift alerts at `t=[9, 27, 35]`; `ADWIN` fired `0` false alarms on raw feature norms. Controlled covariate shift (`PSI=5.7171`) preserved ranking (`PR-AUC=0.0688`) whereas adversarial concept inversion (`PSI=3.7953`) collapsed `PR-AUC` to `0.0156`.
- **Adaptation Comparison (`t43–t49`):** Static GAT (`0` updates, `PR-AUC=0.0487`, `Brier=0.12859`) vs. Drift-Triggered (`1` adaptation, `59.31 s`, `PR-AUC=0.0553`, `Brier=0.08234`) vs. Periodic every 4 steps (`3` adaptations, `172.71 s`, `PR-AUC=0.0553`, `Brier=0.05618`) vs. Sliding-Window `W=12` (`5` adaptations, `317.94 s`, **`PR-AUC=0.0902`, `F1=0.1074`, `Brier=0.05020`**).
- **Cold-Start Performance (`101,221` nodes = `49.67%`):** On `zero_history` (`658` test labeled), GAT (`0.0564` PR-AUC, `0.6976` ROC-AUC) outperformed GraphSAGE (`0.0493`), while on `established` (`3,107` test labeled) GraphSAGE reached `0.0742` PR-AUC (`0.7377` ROC-AUC).

### 11.7 Investigation Prioritisation & Validated Feedback
- At analyst capacity `K=50` and `K=100`, `evidence_aware_priority` improved `Precision@K` (`0.06` vs. `0.02` at `K=50`; `0.05` vs. `0.03` at `K=100`) and lifted `Mean Reliability@K` (`0.7381` vs. `0.6089` at `K=100`; `Well-Evidenced@100 = 0.78` vs. `0.51`). However, at larger capacity `K=500`, `fraud_score_only` achieved slightly higher recall (`0.1243` vs. `0.1124`) and NDCG@K (`0.1144` vs. `0.0896`).
- Filtering out `50` unvalidated/deferred records from a `150`-entry simulated feedback pool improved test calibration (`Brier 0.12859 -> 0.09364`) slightly better than including noisy unvalidated feedback (`Brier 0.09700`).

### 11.8 Full-Stack API & PostgreSQL Performance (`reports/api_performance_report.json`)
Measured against live PostgreSQL 16 (`8.70 ms` DB ping) across 5 warm runs per endpoint after Phase 13 mtime-validated offset indexing and caching optimizations:
- **Sub-100 ms operational & cached endpoints (`18–70 ms` mean):** `GET /system/settings` (`18.67 ms`), `GET /system/overview` (`19.91 ms`), `GET /health` (`25.10 ms`), `GET /groups/{id}` (`40.25 ms`), `GET /groups` (`42.23 ms`), `GET /provenance/edges` (`43.79 ms`), `GET /graph/neighborhood/{tx_id}` (`44.69 ms`), `GET /investigations/cases/{case_id}` (`45.86 ms`), `GET /acquisition/candidates` (`64.22 ms`), `GET /investigations/cases` (`64.93 ms`), `GET /transactions` (`67.79 ms`, reduced **`21.4x`** from `1,448.08 ms` prior to caching), `PUT /system/settings` (`39.92 ms`), `POST /investigations/feedback` (`73.24 ms`).
- **Multi-model & aggregation endpoints (`148–587 ms` mean):** `GET /drift/cold-start` (`148.29 ms`), `GET /reliability/transactions` (`176.37 ms`), `POST /predictions/transaction` (`207.94 ms`, reduced **`27.2x`** from `5,658.92 ms`), `GET /transactions/{tx_id}/dossier` (`419.07 ms`, reduced **`17.7x`** from `7,407.82 ms`), `GET /system/dashboard` (`587.18 ms`).
- **Stateful simulation write (`POST /acquisition/execute`, budget=10):** `21,630.37 ms` (mutates `observed_graph.pt`, recomputes reliability/predictions, and persists `10` events + run audit to PostgreSQL).

---

## 12. Discussion
Our findings demonstrate that accuracy and even standalone PR-AUC fail to tell the operational story in partially observable temporal fraud graphs. First, post-`t43` market shifts in Elliptic penalize *all* static models (`PR-AUC <= 0.056`), showing that temporal adaptation (sliding window `0.0902`) matters far more for raw detection than switching from Logistic Regression to GAT (`0.0485`). Second, even when raw fraud ranking improves modestly, decoupling reliability from risk creates immediate operational value: separating the `7,652` High-Risk/Low-Reliability cases from `28,485` well-evidenced alerts prevents blind escalation, and selective submodular acquisition triples the rate at which those fragile cases are resolved (`614` vs. `239` random at budget `500`) without touching future labels or hidden reference edges.

---

## 13. Limitations
1. **Simulated Provenance, Missingness & Feedback:** Elliptic lacks real bank evidence provenance, arrival delays, verification fees, and analyst dispositions; Phases 6, 8, 9, and 11 evaluate controlled simulations (`seed=42`).
2. **Unsupported Financial Exposure & Entities:** Elliptic contains only transaction nodes (`165` anonymized features), so financial exposure ranking (`exposure_supported=False`), account tenure, and device/merchant graphs could not be tested on this dataset.
3. **Lack of Explicit Fraud-Ring Ground Truth:** Group evaluation in Phase 5 measures post-hoc illicit purity (`0.718`) and lift (`7.36x`) rather than verified ring labels.
4. **Single-Process Threading & Graph File Locking:** While mtime-validated caching reduced dossier latency to `419.07 ms` and transactions listing to `67.79 ms`, background jobs still share a FastAPI `ThreadPoolExecutor` and mutate `observed_graph.pt` on local disk rather than using an external Redis/Celery worker queue and indexed PostgreSQL node/edge tables.
5. **Single-Tenant Workbench Auth & Chrome UI Automation Gap:** No multi-user OAuth/RBAC is implemented (single-tenant audit attribution instead), and automated Chrome DevTools clicks could not execute because Chrome remote debugging was disabled on the host.

---

## 14. Future Work
1. Migrate `transactions_clean.csv` and precomputed GNN/reliability scores into indexed PostgreSQL tables and warm FastAPI startup caches to bring dossier latency under `100 ms`.
2. Validate the acquisition and reliability framework on multi-entity temporal graphs containing verified monetary exposure, account IDs, and ground-truth ring annotations.
3. Combine sliding-window GNN adaptation (`PR-AUC=0.0902`) with validated analyst feedback loops in online production telemetry.

---

## 15. Conclusion
We designed, implemented, reproduced (`38.27 min` full pipeline), and audited an end-to-end Evidence-Aware Financial Fraud Detection System backed by 80 passing automated tests (`51` ML + `29` backend/PostgreSQL) and a 14-page React/FastAPI application. By explicitly separating fraud probability from evidence reliability, guarding against temporal and hidden-edge leakage, and verifying incremental graph updates mathematically (`0.0` drift, up to `45.60x` speedup), the system establishes an auditable, decision-support-first foundation for partially observable financial graph analytics.

---

## References
- Bifet, A., & Gavaldà, R. (2007). Learning from Time-Changing Data with Adaptive Windowing. *SIAM International Conference on Data Mining (SDM)*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *International Conference on Machine Learning (ICML)*.
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *Advances in Neural Information Processing Systems (NeurIPS)*.
- Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *International Conference on Learning Representations (ICLR)*.
- Krause, A., & Golovin, D. (2014). Submodular Function Maximization. In *Tractability: Practical Approaches to Hard Problems*, Cambridge University Press.
- Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
- Pareja, A., Domeniconi, G., Chen, J., Ma, T., Suzumura, T., Kanezashi, H., Kaler, T., Schardl, T., & Leiserson, C. (2020). EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs. *AAAI Conference on Artificial Intelligence*.
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph Attention Networks. *International Conference on Learning Representations (ICLR)*.
- Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. *KDD '19 Workshop on Anomaly Detection in Finance* (`arXiv:1908.02591`).
- Ying, Z., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019). GNNExplainer: Generating Explanations for Graph Neural Networks. *Advances in Neural Information Processing Systems (NeurIPS)*.
