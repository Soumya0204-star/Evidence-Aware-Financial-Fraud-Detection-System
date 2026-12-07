# Invention Disclosure Document (For Review by a Registered Indian Patent Agent)

> **Important Legal & Technical Disclaimer:** This disclosure is prepared solely as a technical memorandum for evaluation, prior-art searching, and patentability assessment by a registered Indian patent agent under the **Indian Patents Act, 1970 (as amended)**. Nothing in this document asserts legal novelty, inventive step, or statutory eligibility; all empirical claims are strictly bounded to verified prototype measurements on the public Elliptic dataset with controlled partial-observability simulations.

---

## 1. Proposed Working Title
**System and Method for Provenance-Aware Selective Evidence Acquisition, Decoupled Reliability Quantification, and Exact Subgraph Incremental Updating on Partially Observable Temporal Transaction Graphs**

---

## 2. Field of Technical Disclosure
Graph-based computer security and data engineering systems; more specifically, data-pipeline architectures for Graph Neural Network (GNN) inference over incomplete, delayed, and provenance-tracked relational graphs with bounded verification cost and exact localized graph state updating.

---

## 3. Technical Problem Addressed
Graph Neural Networks (such as GraphSAGE and Graph Attention Networks) aggregate local neighborhood structure (`L`-hop message passing) to classify entities in transaction networks. Operational deployments encounter three coupled system-engineering problems:

1. **Conflation of Model Score with Evidential Support:** When transaction edges are missing, delayed, or originate from unverified ingestion sources, a GNN still outputs a scalar probability. Treating high model probability as reliable evidence causes false escalations when predictions depend heavily on incomplete neighborhoods (`62,052` of `203,769` nodes in our 20%-missingness Elliptic experiments, with `7,652` falling into the High-Risk / Low-Reliability quadrant).
2. **Untargeted Retrieval / Verification Bandwidth Waste:** Requesting or verifying every missing/delayed relationship uniformly wastes operational I/O and verification budget, whereas targeting highest-risk nodes alone can retrieve expensive low-impact edges.
3. **Full-Graph Recomputation Latency vs. Graph State Corruption:** Re-running full-graph GNN inference after incremental edge verification introduces multi-second latency on large graphs (`4.46s–8.19s` for `203,769` nodes in CPU prototype benchmarks), while naively ingesting unverified or duplicate records corrupts trusted adjacency structures.

---

## 4. Summary of the Implemented Technical System & Mechanisms

### 4.1 Strict Reference-vs.-Observed Graph State Isolation Boundary
- A persistent graph store maintains an **Observed Graph View** (`observed_graph.pt` + edge provenance ledger recording state $\in \{\text{observed}, \text{missing}, \text{delayed}, \text{unverified}\}$, timestamp, source, and reason) strictly separated from any unretrieved **Reference Edge Store**.
- Inference, reliability estimation, and candidate selection algorithms operate **exclusively** on the Observed Graph View and public slot counts; hidden edges remain inaccessible until an explicit retrieval request passes a pre-ingestion verification gate.

### 4.2 Decoupled Reliability Assessment Engine (`ml_engine/reliability/`)
Instead of equating softmax/sigmoid probability $p_i$ with confidence, the system computes a structurally decoupled composite reliability vector $(C_i, S_i, V_i) \rightarrow R_i$:
- **Local & 1-Hop Evidence Coverage ($C_i$):** Weighted ratio of verified/observed edge slots around node $i$ and its observed 1-hop neighbors ($C_i = 0.70\,c_{1,i} + 0.30\,c_{2,i}$).
- **Perturbation Stability ($S_i$):** Variance, probability range, and label-flip rate across $K$ controlled edge-dropout perturbations of the Observed Graph View alone.
- **Structural Support Penalty ($V_i$):** Degree-based floor ($V_i = \min(1.0, \text{deg}_{\text{obs}}(i)/3.0)$) specifically addressing isolated/sparse nodes whose perturbation variance would otherwise spuriously read as zero (stable) simply because zero edges remain to drop.
- Output pairs $(p_i, R_i)$ preserve High-Risk / Low-Reliability states explicitly rather than collapsing them into one number.

### 4.3 Submodular Cost-Normalized Evidence Acquisition Engine (`ml_engine/acquisition/`)
For candidate non-observed slots $a = (u, v)$, expected quality gain $E[\Delta Q(a)]$ combines endpoint urgency, local reliability deficit, stability potential, calibration proxy, and suspicious-group connectivity, penalized by region-overlap submodular decay $e^{-\gamma \cdot \text{overlap}}$ and normalized by retrieval/verification cost $C(a)$:
$$a^* = \arg\max_{a} \frac{E[\Delta Q(a)] \cdot e^{-\gamma \cdot \text{overlap}(a)}}{C(a)}$$
Candidates are gated by a **Pre-Ingestion Verification Gate** before mutating graph topology. *(Note for patent-agent review: prototype benchmarks showed strong superiority in High-Risk/Low-Reliability case resolution — `614` resolved at budget `500.0` vs. `239` random and `377` fixed-priority — while total cumulative graph-wide gain across all `203,769` nodes remained close across strategies at budgets `50–125`; see Section 7.)*

### 4.4 Verified Incremental Graph Updating with Exact $(L+1)$-Hop Subgraph Recomputation (`ml_engine/incremental_update/`)
- **Verification Gate:** Rejects records failing identifier checks, numeric/type schema validation, temporal consistency (no future-leaked timestamps), duplicate-edge detection, or verified provenance flags, preventing silent mutation of the trusted graph and persisting outcomes to PostgreSQL (`graph_update_runs`, `graph_update_outcomes`).
- **Exact Enclosing Subgraph Computation:** Exploiting the architectural locality of $L$-layer local message-passing networks (e.g., $L=2$ GraphSAGE and GAT with feature-wise LayerNorm and local softmax attention, without global graph-wide BatchNorm), adding verified edges between endpoint set $U_0$ affects target representations strictly within $N_1(U_0)$, and extracting the $(L+1)=3$-hop enclosing subgraph $N_3(U_0)$ reproduces full-graph output logits with **`0.0` maximum absolute numerical discrepancy (`max_abs_diff_vs_full = 0.0`)** while reducing recomputation scope to `0.50%–1.75%` of a `203,769`-node graph (`8.95x–49.53x` measured CPU latency speedup).

### 4.5 Validated-Feedback Gate & Cold-Start Isolation (`ml_engine/investigations/`, `ml_engine/adaptation/`)
- **Non-Fabricated Cold-Start Tagging:** Low-history nodes (`<= 1` observed edge) are tagged as evidence-bounded rather than imputing synthetic histories or assuming benign status.
- **Decisive Validated-Feedback Gate:** Analyst feedback stored in PostgreSQL (`investigation_feedback`) is filtered so unvalidated (`is_validated=False`) or deferred dispositions never enter controlled model calibration/adaptation updates.

---

## 5. Architectural & Embodiment Notes for Claims Analysis (Indian Patents Act, 1970 — Section 3(k) Context)

For evaluation by the patent agent under Indian Patent Office CRI Guidelines and judicial tests of **technical effect / technical contribution**:

1. **Stronger Candidates for Technical Effect Anchoring (System-Level Computer Engineering):**
   - **Exact Bounded Subgraph Recomputation Architecture:** Dynamically partitioning a live graph data structure into an $(L+1)$-hop enclosing compute subgraph upon verified edge ingestion, conditioned on absence of global normalization layers, achieving deterministic `0.0` output difference alongside `8.95x–49.53x` compute-time reduction on a `203,769`-node graph. This reduces processor utilization and memory/compute overhead of graph state maintenance.
   - **Stateful Verification & Isolation Memory Gate:** Enforcing non-mutation invariants and state isolation between unverified ingestion buffers, hidden reference records, and trusted inference graph tensors, guaranteeing zero leakage of unverified/duplicate/temporally conflicting edges into production GNN state.
2. **Higher Section 3(k) Exclusion Risk (Require Careful Non-Abstract Framing or Omission):**
   - Pure scoring formulas ($R_i$ weighted linear combinations, $E[\Delta Q]/C$ utility equations) and analyst queue ranking formulas viewed in isolation risk rejection as "mathematical methods" or "business/financial administrative methods" unless strictly tied to system resource allocation, bounded database/network retrieval budgets, or computational state consistency.
   - Downstream financial-domain terminology ("fraud investigation queue weights") should be carefully abstracted or coupled to data-structure state verification and compute/bandwidth optimization where legally appropriate.

---

## 6. Closest Prior-Art Directions for Agent Search
The patent agent is advised to conduct prior-art searches across:
1. Dynamic/incremental GNN inference caching and receptive-field / $k$-hop subgraph incremental updating (e.g., streaming GNN serving systems).
2. Active learning / budgeted feature & edge acquisition on graphs (expected model change / variance reduction over graph edges).
3. Graph provenance ledgers and unverified-record quarantine pipelines in graph databases.
4. Confidence calibration and epistemic uncertainty estimation in GNNs (edge-dropout / Monte Carlo dropout / perturbation stability).

---

## 7. Honest Disclosure of Prototype Boundaries & Negative Observations
- **Simulated Provenance & Budget Feeds:** Because the public Elliptic Bitcoin dataset contains no bank source provenance, arrival timestamps, or verification fees, Phase 6 observability (`5%–40%` missingness), Phase 8 acquisition feeds, and Phase 11 analyst feedback were evaluated using controlled deterministic simulations (`seed = 42`).
- **Temporal Concept Shift Sensitivity:** On Elliptic's chronological held-out split (`t43–t49`, `2.53%` illicit prevalence), all static models suffered sharp test PR-AUC drops (`0.0429–0.0560`); static GAT (`0.0485`) did not outperform static Logistic Regression (`0.0553`) in raw test PR-AUC without sliding-window adaptation (`0.0954` in Phase 10). Thus, reliability estimation and selective acquisition assist **uncertainty separation and targeted verification** (`614` HR-LR resolutions vs `239` random at budget `500`), rather than compensating for severe unadapted concept drift.
- **Subgraph Recomputation Boundary:** Exact 3-hop incremental updating yields `8.95x–49.53x` speedups on small/medium batches (`1–200` edges, recomputing `0.50%–1.75%` of nodes on `N=203,769`), but degrades toward full-graph latency on smaller graphs (`10,000` nodes, `200` edges = `35.61%` recompute = `1.44x`) or dense hub updates where $N_3(U_0)$ covers a large fraction of vertices.
