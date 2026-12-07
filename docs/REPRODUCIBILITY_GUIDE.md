# Reproducibility Guide

This guide describes the deterministic procedure to reproduce every data artifact, machine learning model, graph experiment, full-stack service, and verification test in the **Evidence-Aware Financial Fraud Detection System**.

## 1. Environment & Software Versions
- **Operating System Verified:** Windows 11 (x64) + Docker Desktop Linux Engine (`postgres:16-alpine`)
- **Python Environment:** Python `3.11.9` (`.venv`)
- **Backend / ML Dependencies:** Defined in [backend/requirements.txt](../backend/requirements.txt) and [backend/requirements-dev.txt](../backend/requirements-dev.txt) (`fastapi`, `uvicorn`, `sqlalchemy`, `psycopg`, `pydantic-settings`, `torch`, `torch-geometric`, `scikit-learn`, `xgboost`, `networkx`, `pandas`, `numpy`, `matplotlib`, `psutil`, `pytest`, `httpx`)
- **Frontend Environment:** Node.js + npm (`frontend/package.json`: React `19`, TypeScript `~5.7.2`, Vite `^6.1.0`, Tailwind CSS `^3.4.17`, TanStack Query `^5.66.0`, Axios `^1.7.9`, Recharts `^2.15.1`, Cytoscape.js `^3.31.2`)
- **Global Random Seed & Configuration:** Fixed in [ml_engine/configs/default.yaml](../ml_engine/configs/default.yaml) (`project.seed: 42`, `models.random_seed: 42`)

---

## 2. Raw Dataset Placement (Elliptic Bitcoin Transaction Dataset)
Place the three original Elliptic CSV files inside `data/raw/`:
1. `data/raw/elliptic_txs_features.csv` (`203,769` rows × `167` columns, headerless)
2. `data/raw/elliptic_txs_classes.csv` (`203,769` rows × `2` columns: `txId,class`)
3. `data/raw/elliptic_txs_edgelist.csv` (`234,355` rows × `2` columns: `txId1,txId2`)

Verify raw discovery before running pipelines:
```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_pipeline.py --status-only
```

---

## 3. Sequential Experiment Reproduction (Phases 1–11)
Each script is deterministic (`seed = 42`) and outputs versioned processed artifacts under `data/processed/`, hidden reference graph isolation under `data/reference/`, JSON/Markdown reports under `reports/`, and PNG plots under `reports/figures/`.

Run in exact dependency order:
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

Alternatively, every stage can also be launched asynchronously through the React UI on **`/system-settings`** or `POST /api/v1/jobs`.

---

## 4. Full-Stack Application Launch
### Option A — Docker Compose (PostgreSQL + FastAPI + React)
1. Start Docker Desktop (`Engine running`).
2. Ensure `.env` exists (`Copy-Item .env.example .env`).
3. Start all three services:
   ```powershell
   docker compose up --build
   ```
4. Open `http://localhost:5173` (Frontend) and `http://localhost:8000/docs` (Swagger OpenAPI).

### Option B — Local Development with Docker PostgreSQL
1. Start PostgreSQL only:
   ```powershell
   docker compose up -d postgres
   ```
2. Start FastAPI backend:
   ```powershell
   Set-Location backend
   ..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
3. Start React + Vite frontend in a second terminal:
   ```powershell
   Set-Location frontend
   npm run dev
   ```

---

## 5. Automated Verification Suites
1. **ML Engine Unit & Leakage Tests (`ml_engine/tests/`):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest ml_engine\tests -v
   ```
2. **Backend API, ORM Persistence & WebSocket Integration Tests (`backend/tests/`):**
   ```powershell
   $env:TEST_POSTGRES_URL="postgresql+psycopg://fraud_user:change_me_local_dev_password@localhost:5432/fraud_detection"
   .\.venv\Scripts\python.exe -m pytest -c backend\pytest.ini backend\tests -v
   ```
3. **Frontend TypeScript & Vite Production Build Check:**
   ```powershell
   Set-Location frontend
   npm run build
   ```
