# Evidence-Aware Financial Fraud Detection System

> **Provenance-Aware Selective Evidence Acquisition and Reliability-Bounded Analysis of Partially Observable Temporal Financial Transaction Graphs**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch_Geometric-2.5+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch-geometric.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19_%2B_TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![ML Tests](https://img.shields.io/badge/ML_Tests-51_Passing-16A34A)](docs/TEST_AND_AUDIT_REPORT.md)
[![Backend Tests](https://img.shields.io/badge/Backend_%2B_Postgres_Tests-29_Passing-16A34A)](docs/TEST_AND_AUDIT_REPORT.md)

An end-to-end **full-stack research and decision-support platform** for temporal transaction graph fraud analytics under **partial observability**, **label scarcity**, **concept drift**, and **bounded verification budgets**. Built across 13 structured engineering and research phases using the **Elliptic Bitcoin Transaction Dataset** (`203,769` nodes, `234,355` directed edges, `49` timesteps).

---

## Key Contributions & Capabilities

1. **Leakage-Guarded Temporal & Graph Pipeline:** Strict chronological splitting (`train: t1–t34`, `val: t35–t42`, `test: t43–t49`, `0` cross-split edges), train-only imputation/normalization, explicit separation of `157,205` `unknown` nodes from `licit`, and zero fabrication of unsupported domain entities (accounts, merchants, devices, or currency exposure).
2. **Decoupled Risk vs. Evidence Reliability:** Evaluates conventional tabular baselines (Logistic Regression, Random Forest, XGBoost) and 2-layer GNNs (`GraphSAGE`, `GAT`) alongside an independent composite **Evidence Reliability ($R_i$)** score combining provenance coverage ($C_i$), observed-only perturbation stability ($S_i$), and structural degree support ($V_i$). High fraud probability and low reliability remain explicitly distinguishable.
3. **Reference-Isolated Partial Observability & Submodular Selective Acquisition:** Isolates `reference_graph.pt` from `observed_graph.pt` across simulated missingness (`5%–40%` under `random`, `temporal_delay`, and `selective_regional` mechanisms). Ranks non-observed links via overlap-penalized utility-per-cost:
   $$a^* = \arg\max_a \frac{E[\Delta Q(a)] \cdot e^{-0.35 \cdot \text{overlap}(a)}}{C(a)}$$
4. **Verified Exact $(L+1)$-Hop Incremental Graph Updating:** Validates incoming records (schema, duplicates, temporal conflicts, provenance) before recomputing strictly the $3$-hop enclosing subgraph $N_3(U_0)$, achieving **`0.0` maximum numerical discrepancy** vs. full-graph GAT inference with **`9.40x–45.60x` CPU speedup** on `203,769` nodes.
5. **Temporal Drift, Cold-Start & Capacity-Bounded Triage:** Combines `ADWIN` and `Page-Hinkley` drift tracking, periodic/drift-triggered/sliding-window adaptation benchmarks, non-fabricated cold-start tagging (`49.67%` low-history nodes), and validated-feedback investigation queues.
6. **14-Page Full-Stack Workbench:** React 19 + TypeScript + Tailwind + Shadcn/UI + Cytoscape.js + Recharts frontend backed by FastAPI, PostgreSQL 16 (8 persistent audit tables), asynchronous `ThreadPoolExecutor` jobs, and WebSocket live updates (`/api/v1/jobs/ws`).

---

## System Architecture

![Evidence-Aware Temporal Graph Fraud Analytics — End-to-End System Architecture](reports/figures/system_architecture.png)

<details>
<summary><strong>Interactive Mermaid Architecture Diagram (for Markdown / Research Papers)</strong></summary>

```mermaid
flowchart TB
    subgraph T1["Tier 1 — Chronological Ingestion & Reference Isolation"]
        RAW["Elliptic Streams (203,769 tx, 234,355 edges, t1..t49)"] --> SPLIT["Chronological Split & Leakage Guard (train t1-t34 | val t35-t42 | test t43-t49)"]
        SPLIT --> OBS["ObservedGraphView + Provenance Ledger ({Observed, Missing, Delayed, Unverified})"]
        REF["ReferenceGraphOracle (data/reference/reference_graph.pt — Isolated from Scoring)"]
    end

    subgraph T2["Tier 2 — Decoupled Risk, Motif & Reliability Engine (ml_engine/)"]
        SCORER["Dual-Family Risk Scorers (GraphSAGE, GAT L=2, LR, RF, XGBoost -> p_i)"]
        GROUP["Suspicious Group & Motif Analyzer (150 clusters vs 30 benign controls)"]
        REL["Evidence Reliability Quantifier (Coverage C_i + Stability S_i + Degree V_i -> R_i)"]
        SCORER --> GROUP
    end

    subgraph T3["Tier 3 — Closed-Loop Acquisition, Verification & Adaptation"]
        ACQ["Submodular Selective Acquisition (argmax E[dQ]*exp(-gamma*overlap)/C)"]
        GATE["Pre-Ingestion Verification Gate (Schema, Duplicate, Temporal & Provenance Checks)"]
        INC["Exact 3-Hop Subgraph Updater (N_3(U_0) -> 0.0 drift, 9.4x-45.6x speedup)"]
        DRIFT["Drift & Cold-Start Monitor (ADWIN, Page-Hinkley, Non-Fabricated Low-History)"]
    end

    subgraph T4["Tier 4 — API Service Layer, Warm Cache & Persistence"]
        API["FastAPI REST + WebSocket Gateway (/api/v1/*, /api/v1/jobs/ws)"]
        CACHE["Thread-Safe mtime-Keyed CSV Offset Index, GNN Cache & ThreadPoolExecutor"]
        PG[("PostgreSQL 16 (8 Audit & Persistence Tables via SQLAlchemy 2.0)")]
        API <--> CACHE <--> PG
    end

    subgraph T5["Tier 5 — Code-Split Analyst Workbench (React 19 + TypeScript)"]
        UI["14 Lazy-Loaded Analytical Views + Cytoscape.js Subgraphs + Recharts"]
        QUEUE["Capacity Triage Queue (K) & Validated Feedback Gate (is_validated=True)"]
    end

    SPLIT --> SCORER
    OBS --> SCORER
    OBS --> REL
    REL --> ACQ
    REL --> DRIFT
    REF -. "Verified Retrieval Only" .-> GATE
    ACQ --> GATE --> INC
    ACQ --> API
    INC --> CACHE
    DRIFT --> PG
    API --> UI
    CACHE --> UI
    PG --> QUEUE
    QUEUE -. "Audit Trail & Validated Dispositions" .-> PG
```

</details>

---

## Key Verified Results (Elliptic Dataset, Seed = 42)

> All reported figures are reproducible via `scripts/run_phase1_pipeline.py`–`scripts/run_phase11_investigations.py` (full end-to-end reproduction: `2,296.26 s` / `38.27 min`). Both positive and negative findings are reported transparently.

### 1. Chronological Fraud Detection (`Test t43–t49`, `2.53%` Illicit Prevalence)
| Model | Family | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test ROC-AUC | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Tabular ML | 0.5545 | 0.0277 | **0.1124** | 0.0444 | 0.0553 | **0.7428** | **8.27** |
| Random Forest | Tabular ML | 0.9186 | 0.1304 | 0.0178 | 0.0312 | 0.0457 | 0.7163 | 15.43 |
| XGBoost | Tabular ML | **0.9228** | **0.1579** | 0.0178 | 0.0319 | 0.0429 | 0.6981 | 16.53 |
| GraphSAGE | 2-Layer GNN | 0.6856 | 0.0374 | 0.0710 | **0.0490** | **0.0560** | 0.7164 | 185.91 |
| GAT | 2-Layer GNN | 0.6446 | 0.0379 | 0.0651 | 0.0479 | 0.0485 | 0.7131 | 402.77 |

*Honest Negative Finding:* Under severe post-`t43` market contraction in Elliptic, static `GAT` (`0.0485` PR-AUC) trailed `Logistic Regression` (`0.0553`), while **Phase 10 sliding-window adaptation (`W=12`)** lifted GAT test PR-AUC to **`0.0902`** (`F1 = 0.1074`, `Brier = 0.05020`).

### 2. Reliability Separation, Selective Acquisition & Incremental Updates
- **Suspicious Subgraphs (Phase 5):** `150` extracted high-risk clusters reached **`0.7180` labeled illicit purity** (`7.36x` lift over background `0.0976`) vs. `0.0000` across `30` matched control regions.
- **Evidence Reliability (Phase 7, `20%` selective missingness):** Isolated **`7,652` High-Risk/Low-Reliability** alerts (`ECE = 0.25868` on low-reliability test nodes vs. `0.12497` on high-reliability nodes).
- **Selective Acquisition (Phase 8):** Across budgets `50–500`, `selective_reliability_aware` resolved **`126–614` HR-LR uncertain cases** (vs. `75–239` random and `73–377` fixed-priority).
- **Exact Incremental Updates (Phase 9, `N = 203,769`):** Recomputing strictly the $3$-hop enclosing subgraph (`0.50%–1.75%` of nodes for `1–200` edges) achieved **`0.0` maximum prediction difference** vs. full-graph GAT inference with **`9.40x–45.60x` speedup** (`44.31–216.27 ms` vs. `1,872.23–2,126.40 ms`).
- **Warm API Serving & Code-Split UI (Phase 12/13):** mtime-validated CSV byte-offset indexing and model caching cut transaction search (`1,448 ms -> 67.79 ms`), scoring (`5,659 ms -> 207.94 ms`), and unified dossier latency (`7,408 ms -> 419.07 ms`) by **`17.7x–27.2x`**, while React route-level code splitting cut initial bundle size by `72.6%` (`1,567 kB -> 429.89 kB`).
- **Investigation Queue (Phase 11):** At capacity `K=100`, evidence-aware ranking lifted `Precision@100` (`0.05` vs. `0.03` fraud-score-only) and well-evidenced triage share (`0.78` vs. `0.51`).

<details>
<summary><strong>Preview Generated Evaluation Plots (Included in <code>reports/figures/</code>)</strong></summary>

| Model Comparison | Acquisition Strategy Efficiency | Incremental Update Speedup |
|:---:|:---:|:---:|
| ![GNN vs Baselines](reports/figures/gnn_vs_baselines_comparison.png) | ![Acquisition Comparison](reports/figures/acquisition_budget_comparison.png) | ![Incremental Update Speedup](reports/figures/incremental_update_benchmark.png) |

</details>

---

## Integrated 14-Page Web Application

| # | Page | Route | Capabilities |
|---:|---|---|---|
| 1 | **Overview Dashboard** | `/` | Live FastAPI/PostgreSQL health, cross-phase KPIs, DB row counts, actual-vs-simulated badges |
| 2 | **Dataset Management** | `/dataset-management` | Raw CSV discovery, schema & leakage validation, async ingestion, 168-col data dictionary |
| 3 | **Transaction Investigation** | `/transactions` | Search, sort & filter cleaned transactions; unified multi-phase risk/reliability/priority dossier |
| 4 | **Graph Explorer** | `/graph-explorer` | Interactive Cytoscape.js temporal neighborhood & snapshot inspection |
| 5 | **Fraud Detection** | `/fraud-detection` | GraphSAGE & GAT scoring with local attention/gradient neighborhood explanations |
| 6 | **Suspicious Groups** | `/suspicious-groups` | Connected cluster motif analysis vs. matched benign control components |
| 7 | **Provenance & Observability** | `/provenance` | Simulated `Observed / Missing / Delayed / Unverified` states & degradation benchmarks |
| 8 | **Evidence Reliability** | `/evidence-reliability` | Coverage, perturbation stability, calibration (ECE/Brier), and quadrant scatter inspection |
| 9 | **Selective Evidence Acquisition** | `/evidence-acquisition` | Budget-constrained retrieval execution (`argmax E[ΔQ]/C`) with PostgreSQL audit logs |
| 10 | **Incremental Graph Updates** | `/graph-updates` | Pre-ingestion verification gate, 3-hop update simulation, and speedup benchmarks |
| 11 | **Drift & Cold-Start Monitoring** | `/drift-monitoring` | ADWIN / Page-Hinkley temporal timelines, adaptation trade-offs, and cold-start tiers |
| 12 | **Investigation Queue** | `/investigation-queue` | Capacity-bounded ranking, transparent reasons, and validated feedback persistence |
| 13 | **Model Evaluation** | `/model-evaluation` | Chronological LR / RF / XGBoost evaluation curves, thresholds, and confusion matrices |
| 14 | **Settings & Job Monitoring** | `/system-settings` | Async pipeline launcher, WebSocket `/api/v1/jobs/ws` stream, and PostgreSQL settings |

---

## Quick Start & Setup Instructions

### Prerequisites
- **Docker Desktop** (recommended for PostgreSQL 16 or full 3-container orchestration)
- **Python 3.11+** and **Node.js 20+** (for local development)
- **Elliptic Dataset CSVs** (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`) placed in `data/raw/` *(excluded from Git due to GitHub's 100 MB file limit)*

### Option 1: Docker Compose (Recommended Full Stack)
```powershell
Copy-Item .env.example .env
docker compose up --build
```
- **Frontend (React + Vite):** `http://localhost:5173`
- **Backend Swagger Docs:** `http://localhost:8000/docs`
- **Health Endpoint:** `http://localhost:8000/api/v1/health`

### Option 2: Local Dev with Docker PostgreSQL
1. **Start PostgreSQL:**
   ```powershell
   Copy-Item .env.example .env
   Copy-Item frontend\.env.example frontend\.env
   docker compose up -d postgres
   ```
2. **Backend Setup & Launch:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
   Set-Location backend
   ..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. **Frontend Setup & Launch (New Terminal):**
   ```powershell
   Set-Location frontend
   npm install
   npm run dev
   ```

---

## Reproducing Experiments & Running Tests

### Run the 11-Phase Elliptic Pipeline
Once the three Elliptic CSV files are in `data/raw/`, execute Phases 1–11 sequentially (`seed = 42`) or launch any stage from `/system-settings`:
```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_pipeline.py
.\.venv\Scripts\python.exe scripts\run_phase2_graph_builder.py
.\.venv\Scripts\python.exe scripts\run_phase3_baselines.py
.\.venv\Scripts\python.exe scripts\run_phase4_gnn.py
.\.venv\Scripts\python.exe scripts\run_phase5_groups.py
.\.venv\Scripts\python.exe scripts\run_phase6_provenance.py
.\.venv\Scripts\python.exe scripts\run_phase7_reliability.py
.\.venv\Scripts\python.exe scripts\run_phase8_acquisition.py
.\.venv\Scripts\python.exe scripts\run_phase9_updates.py
.\.venv\Scripts\python.exe scripts\run_phase10_drift.py
.\.venv\Scripts\python.exe scripts\run_phase11_investigations.py
```

### Verification Suites (`80` Automated Tests + Frontend Build)
```powershell
# 1. ML engine unit & leakage tests (51 tests)
.\.venv\Scripts\python.exe -m pytest ml_engine\tests -v

# 2. Backend API, ORM persistence, WebSocket & live PostgreSQL tests (29 tests)
$env:TEST_POSTGRES_URL="postgresql+psycopg://fraud_user:change_me_local_dev_password@localhost:5432/fraud_detection"
.\.venv\Scripts\python.exe -m pytest -c backend\pytest.ini backend\tests -v

# 3. Frontend TypeScript & Vite production build check
Set-Location frontend
npm run build
```

---

## Documentation & Research Artifacts

| Document | Scope |
|---|---|
| **[API Reference](docs/API_REFERENCE.md)** | Complete REST & WebSocket endpoint catalog, schemas, error envelope, and auth notes |
| **[Final Technical Report](docs/FINAL_TECHNICAL_REPORT.md)** | Full 15-section engineering & research report with verified citations and ablations |
| **[Conference Paper Draft](docs/CONFERENCE_PAPER_DRAFT.md)** | Publication-structured paper grounded strictly in verified metrics and negative findings |
| **[Invention Disclosure (India)](docs/INVENTION_DISCLOSURE_INDIA.md)** | Technical disclosure formatted for review by a registered Indian patent agent (Sec. 3(k) notes) |
| **[Test & Audit Report](docs/TEST_AND_AUDIT_REPORT.md)** | Static audit, leakage verification, full pipeline timings, and live API latency benchmarks |
| **[Reproducibility Guide](docs/REPRODUCIBILITY_GUIDE.md)** | Exact step-by-step commands, seeds, environment specs, and test instructions |

---

## Repository Structure

```text
.
├── .env.example                 # Root environment template (PostgreSQL, FastAPI, CORS)
├── .gitignore                   # Excludes secrets (.env), .venv, node_modules, and >100MB raw/pt data
├── docker-compose.yml           # PostgreSQL 16 + FastAPI + React full-stack orchestration
├── backend/                     # FastAPI app, SQLAlchemy ORM (8 tables), JobManager, 29 pytest tests
├── ml_engine/                   # 11 modular ML/graph packages + 51 pytest unit & leakage tests
├── frontend/                    # React 19 + TypeScript + Vite + Tailwind + Cytoscape.js + Recharts UI
├── scripts/                     # Sequential Phase 1–11 CLI runners (run_phase*.py)
├── docs/                        # API Reference, Technical Report, Paper Draft, Patent Disclosure, Audit
├── reports/                     # Verified JSON/MD experiment reports + 28 PNG plots
└── data/                        # Directory placeholders for raw/, processed/, and reference/ graphs
```

---

## Ethical & Data Provenance Notice
- **Decision Support Only:** Priority scores and fraud probabilities assist human review under capacity constraints; they are never autonomous proof of fraud or enforcement grounds.
- **Simulated vs. Actual Data:** Provenance states (`Observed / Missing / Delayed / Unverified`), arrival delays, retrieval costs, and hypothetical investigator feedback are controlled simulations layered atop the public Elliptic transaction graph, and are labeled explicitly throughout the backend and UI.
