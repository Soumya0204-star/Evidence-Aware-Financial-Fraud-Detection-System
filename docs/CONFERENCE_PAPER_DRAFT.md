# Provenance-Aware Selective Evidence Acquisition and Reliability-Bounded Graph Learning for Partially Observable Financial Transaction Graphs

*Conference Paper Draft — Strictly Grounded in Reproducible Elliptic Experiments (Seed = 42)*

---

## Abstract
Transaction-graph fraud detection models routinely operate on incomplete, delayed, and unverified relational feeds, yet output single probability scores that fail to distinguish low evidential support from low fraud probability. Under severe chronological shift (`2.53%` held-out illicit prevalence on the Elliptic Bitcoin dataset, timesteps `43–49`), static tabular and Graph Neural Network (GNN) classifiers suffer steep precision-recall collapse (`PR-AUC 0.0429–0.0560`). We present a unified **reliability-bounded evidence-aware graph analytics framework** that: (1) decouples scalar fraud probability $p_i$ from composite evidence reliability $R_i$ built over provenance slot coverage, observed-only perturbation stability, and structural support; (2) prioritizes missing, delayed, and unverified edge retrievals under limited verification budgets using an overlap-penalized utility-per-cost objective without touching hidden test labels or unretrieved edges; and (3) restricts incremental GNN state updates to verified records over exact $(L+1)$-hop enclosing subgraphs. In controlled `20%` selective-regional observability experiments on `203,769` Elliptic transactions, the reliability engine isolates `7,652` High-Risk/Low-Reliability alerts (`ECE 0.2587` on low-reliability test nodes vs. `0.1250` on high-reliability nodes), submodular selective acquisition resolves up to `2.57x` more uncertain high-risk cases than random selection at budget `500` (`614` vs. `239`), and $3$-hop incremental recomputation reduces inference latency by `9.40x–45.60x` with `0.0` numerical discrepancy. We also report negative results candidly: static GAT (`0.0485` PR-AUC) trails Logistic Regression (`0.0553`) under unadapted post-`t43` shift, and sliding-window adaptation (`0.0902` PR-AUC) remains essential for temporal recovery.

**Index Terms—** Graph Neural Networks, Partial Observability, Evidence Reliability, Selective Evidence Acquisition, Incremental Graph Updating, Concept Drift, Financial Forensics.

---

## 1. Introduction
Graph Neural Networks (GNNs) such as GraphSAGE [Hamilton et al., 2017] and Graph Attention Networks (GAT) [Veličković et al., 2018] have gained wide adoption in anti-money laundering (AML) over Bitcoin transaction graphs [Weber et al., 2019]. However, real-world production pipelines differ from clean offline benchmarks in three respects: (i) upstream transaction feeds arrive asynchronously or remain missing (`missing`, `delayed`, `unverified`), causing inference on partial neighborhoods; (ii) verifying missing links consumes scarce operational bandwidth or investigation budget; and (iii) post-split market changes shift feature distributions and illicit prevalence over time [Pareja et al., 2020].

Rather than treating GNN probability as sufficient for escalation, this paper decouples **fraud risk** ($p_i$) from **evidence reliability** ($R_i$) and links reliability deficits directly to budget-constrained **selective evidence acquisition** and **verified exact incremental updating**. Crucially, we enforce strict separation between the hidden reference graph and the runtime observed view, keep `unknown` labels distinct from `licit`, and report both positive structural findings and negative predictive baselines without overclaiming.

---

## 2. Related Work
- **Financial Forensics & Dynamic Transaction Graphs:** Weber et al. [2019] introduced the Elliptic dataset and observed post-`t43` market contraction affecting static classifiers; Pareja et al. [2020] proposed EvolveGCN to adapt weights temporally across dynamic graph snapshots.
- **Message-Passing & Calibration:** Kipf & Welling [2017], Hamilton et al. [2017], and Veličković et al. [2018] formalized $L$-hop local neighborhood aggregation. Guo et al. [2017] demonstrated miscalibration in deep neural networks, motivating ECE/Brier auditing.
- **Sequential Drift & Budgeted Selection:** Page [1954] and Bifet & Gavaldà [2007] introduced sequential change detectors (Page-Hinkley, ADWIN); Krause & Golovin [2014] established greedy ratio guarantees for cost-constrained submodular optimization; Ying et al. [2019] formalized perturbation stability of local explanations.

---

## 3. Methodology

![Figure 1: Five-tier system architecture illustrating reference-vs.-observed isolation, decoupled scoring and reliability quantification, verified 3-hop incremental updating, and PostgreSQL-backed analyst triage.](../reports/figures/system_architecture.png)

### 3.1 Chronological & Provenance Isolation
We partition Elliptic dynamically by sorted timesteps (`train`: `t1–t34`, `136,265` nodes; `val`: `t35–t42`, `37,820` nodes; `test`: `t43–t49`, `29,684` nodes) with `0` cross-split edges and train-only feature imputation/scaling. Unlabeled transactions (`157,205`) remain explicitly marked `unknown`. Reference topology (`234,355` edges) is isolated in an unqueried store while controlled missingness (`5%–40%` under `random`, `temporal_delay`, and `selective_regional` mechanisms) yields an **Observed Graph View** and per-edge provenance states (`observed`, `missing`, `delayed`, `unverified`).

### 3.2 Decoupled Reliability Assessment
For node $i$, we measure:
- **Evidence Coverage ($C_i$):** Weighted observed-slot ratio across node $i$ and its observed 1-hop neighborhood ($C_i = 0.70\,c_{1,i} + 0.30\,c_{2,i}$).
- **Perturbation Stability ($S_i$):** Across $K=8$ observed-only dropout graphs ($\delta=0.20$), $S_i = \max(0, 1 - (2.0\,\sigma_i + 0.50\,r_i + 0.35\,f_i))$.
- **Structural Support ($V_i$):** Degree floor $V_i = \min(1.0, \deg_{\text{obs}}(i)/3.0)$ to prevent isolated zero-degree vertices from appearing artificially invariant under perturbation.
- **Composite Reliability ($R_i$):** $R_i = \text{clip}(0.45\,C_i + 0.40\,S_i + 0.15\,V_i, 0, 1)$, paired explicitly with $p_i$ without conflation.

### 3.3 Submodular Cost-Normalized Evidence Acquisition
Non-observed candidates $a=(u,v)$ with simulated cost $C(a)$ (`delayed=0.95`, `unverified=1.20`, `missing=2.50`, `+0.15` cross-group) are greedily selected via:
$$a^* = \arg\max_a \frac{E[\Delta Q(a)] \cdot \exp(-0.35 \cdot \text{overlap}(a))}{C(a)}$$
where $E[\Delta Q(a)]$ combines urgency, coverage gain, stability deficit, calibration proxy, and suspicious-group connectivity (`weights = 0.35, 0.25, 0.20, 0.10, 0.10`). Retrieved records must pass a verification gate (`pass_rate=0.96`) before updating the observed graph.

### 3.4 Exact $(L+1)$-Hop Incremental Recomputation
Submitted updates first clear schema, duplicate, temporal-consistency, and provenance checks. Because our $2$-layer GraphSAGE and GAT architectures employ feature-wise normalization and local softmax attention without global graph normalization, updating edges on endpoints $U_0$ affects representations strictly within $N_1(U_0)$ and requires forward inference solely on the $3$-hop enclosing subgraph $N_3(U_0)$.

---

## 4. Experimental Setup
Experiments run deterministically (`seed=42`) on the Elliptic dataset (`4,545` illicit, `42,019` licit, `157,205` unknown). Hyperparameters and operating thresholds are tuned strictly on `val` (`t35–t42`). Baselines include Logistic Regression, Random Forest, and XGBoost [Chen & Guestrin, 2016]. GNNs use `pos_weight=7.6349` from training labels only. Acquisition compares `selective_reliability_aware`, `highest_risk_region`, `fixed_priority`, and `random` across budgets $\{50, 125, 250, 500\}$, alongside 6 ablations at budget `150.0`.

---

## 5. Results & Ablations

### 5.1 Chronological Detection & Negative Baseline Findings
On `test` (`t43–t49`, `169 / 6,687 = 2.53%` illicit):
- Validation PR-AUC reached `0.9228` (XGBoost), `0.9186` (Random Forest), `0.6856` (GraphSAGE), and `0.6446` (GAT).
- Under severe post-`t43` distribution shift, test PR-AUC dropped across **every** static model: GraphSAGE `0.0560` (`ROC-AUC 0.7164`, `F1 0.0490`), Logistic Regression `0.0553` (`ROC-AUC 0.7428`, `8.27 s` train), GAT `0.0485` (`402.77 s` train), Random Forest `0.0457`, and XGBoost `0.0429`.
- **Adaptation Effect:** Sliding-window GAT fine-tuning (`W=12`, `317.94 s`) recovered test `PR-AUC` to `0.0902` (`F1=0.1074`, `Brier=0.05020`), vs. drift-triggered (`0.0553`, `59.31 s`) and static (`0.0487`).

### 5.2 Observability, Reliability Separation & Group Enrichment
- Extracting `150` risk-induced suspicious subgraphs yields `0.7180` labeled illicit purity (`7.36x` lift over `0.0976` background) vs. `0.0000` across `30` matched control regions (note: Elliptic lacks ground-truth fraud-ring labels).
- Under `20%` `selective_regional` missingness (`62,052` incomplete-edge-dependent nodes), mean $R=0.7841$, `test ECE=0.17201`, and `7,652` nodes are flagged **High-Risk / Low-Reliability**. Test error rate increases from `0.06425` (`high_reliability`, `N=4,856`) to `0.17942` (`low_reliability`, `N=719`), confirming empirical separation of fragile predictions.

### 5.3 Selective Acquisition vs. Baselines (Budgets 50–500)
| Budget | `selective_reliability_aware` HR-LR Resolved / Cum Gain | `highest_risk_region` | `fixed_priority` | `random` |
|---:|---:|---:|---:|---:|
| 50.0 | **126** / 5,751.85 | 71 / 5,698.69 | 73 / 5,729.19 | 75 / 5,734.23 |
| 125.0 | **260** / 5,767.30 | 137 / 5,734.31 | 125 / **5,806.12** | 116 / 5,735.21 |
| 250.0 | **368** / **5,878.16** | 164 / 5,803.13 | 195 / 5,864.68 | 163 / 5,828.46 |
| 500.0 | **614** / **6,057.23** | 222 / 5,879.33 | 377 / 5,983.81 | 239 / 5,907.36 |

**Ablations (`Budget=150.0`):** Removing submodular overlap decay reduces cumulative gain from `5,833.49` to `5,811.91`; replacing differential costs with uniform cost `1.0` lowers gain to `5,754.35` (`38.58` vs. `38.95` gain/cost).

### 5.4 Incremental Updating Speedup & Capacity Prioritisation
- On the `203,769`-node graph, $3$-hop enclosing-subgraph GAT inference executes in `46.63 ms` (`1` edge, `45.60x` speedup over `2,126.40 ms` full pass), `44.31 ms` (`50` edges, `42.25x`), and `74.22 ms` (`200` edges, `25.92x`), always with `max |Δ vs Full| = 0.0`.
- At capacity `K=100`, evidence-aware queue ranking improves `Precision@100` (`0.05` vs. `0.03` fraud-score-only) and raises `Well-Evidenced@100` (`0.78` vs. `0.51`), while trading away recall at `K=500` (`0.1124` vs. `0.1243`).

---

## 6. Discussion & Limitations
Our results clarify where selective acquisition and decoupled reliability help—and where they do not. Selective acquisition excels at resolving fragile high-risk cases (`614` vs. `239` random at budget `500`) and improving calibration/well-evidenced triage precision under tight analyst capacity (`K <= 100`). Conversely, static missingness recovery alone does not fix severe concept drift (`t43–t49`), where periodic or sliding-window retraining (`0.0902` PR-AUC) is required. Principal limitations are that Elliptic edge missingness, verification fees, and analyst feedback were evaluated via deterministic simulations, and Elliptic lacks explicit fraud-ring labels and monetary exposure fields (`exposure_supported = False`).

---

## 7. Conclusion
Decoupling evidence reliability from fraud probability, gating unverified inputs before localized exact $(L+1)$-hop GNN recomputation, and pairing drift-aware adaptation with capacity-bounded triage yields an auditable human-in-the-loop architecture validated across 80 automated tests and full end-to-end Elliptic experiments.

---

## References
1. Bifet, A., & Gavaldà, R. (2007). Learning from Time-Changing Data with Adaptive Windowing. *SIAM SDM*.
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *ACM SIGKDD*.
3. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
4. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive Representation Learning on Large Graphs. *NeurIPS*.
5. Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR*.
6. Krause, A., & Golovin, D. (2014). Submodular Function Maximization. *Tractability*, Cambridge Univ. Press.
7. Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
8. Pareja, A., et al. (2020). EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs. *AAAI*.
9. Veličković, P., et al. (2018). Graph Attention Networks. *ICLR*.
10. Weber, M., et al. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. *KDD '19 Workshop on Anomaly Detection in Finance* (`arXiv:1908.02591`).
11. Ying, Z., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019). GNNExplainer: Generating Explanations for Graph Neural Networks. *NeurIPS*.
