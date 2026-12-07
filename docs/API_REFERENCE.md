# Evidence-Aware Financial Fraud Detection System — API Reference

**Base URL:** `http://localhost:8000/api/v1` (OpenAPI Swagger UI at `http://localhost:8000/docs`, ReDoc at `http://localhost:8000/redoc`)

## Error Envelope & Validation
All HTTP errors return a structured JSON error payload:
```json
{
  "error": {
    "code": "HTTP_404",
    "message": "Human-readable description",
    "details": "Optional validation or diagnostic context"
  }
}
```
Validation errors (`RequestValidationError`) return HTTP `422` with `"code": "VALIDATION_ERROR"`.

## Authentication & Access Model
The current system operates as a **single-tenant research and analyst workbench** without user-account authentication. Stateful actions (`POST /api/v1/acquisition/execute`, `POST /api/v1/graph-updates/submit`, `POST /api/v1/investigations/feedback`, `POST /api/v1/jobs`, `PUT /api/v1/system/settings`) attribute actions via actor/analyst metadata and persist immutable audit trails in PostgreSQL.

---

## 1. System Health, Dashboard, Settings & Background Jobs
| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/health` | `GET` | Overall FastAPI, SQLAlchemy/PostgreSQL latency, and `ml_engine` boundary status |
| `/api/v1/health/live` | `GET` | Lightweight process liveness check |
| `/api/v1/health/db` | `GET` | Strict database readiness check (`503` if disconnected) |
| `/api/v1/system/overview` | `GET` | System diagnostics, masked DB URL, CORS origins, and 14 registered modules |
| `/api/v1/system/dashboard` | `GET` | Cross-phase aggregated KPIs, DB persistence counts, and real-vs-simulated boundaries |
| `/api/v1/system/settings` | `GET` | Runtime config, auth notice, persisted analyst settings, and change history |
| `/api/v1/system/settings` | `PUT` | Update and persist workbench settings (`system_settings_audit` table) |
| `/api/v1/jobs/catalog` | `GET` | Catalog of 10 supported asynchronous ML/graph pipeline jobs |
| `/api/v1/jobs` | `POST` | Enqueue an asynchronous pipeline job (`202 Accepted`) |
| `/api/v1/jobs` | `GET` | List persisted background jobs (`background_jobs` table), filterable by `status` / `job_type` |
| `/api/v1/jobs/{job_id}` | `GET` | Poll status, stage, result summary, or error of a single background job |
| `/api/v1/jobs/ws` | `WS` | WebSocket real-time push stream for `job_queued`, `job_updated`, `job_completed`, `job_failed` |

## 2. Dataset Management & Transaction Dossiers
| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/datasets/status` | `GET` | Raw Elliptic CSV presence and processed artifact readiness |
| `/api/v1/datasets/ingest` | `POST` | Run Phase 1 ingestion, validation, chronological splitting, and audit |
| `/api/v1/datasets/audit` | `GET` | Retrieve persisted dataset audit metrics, splits, and leakage checks |
| `/api/v1/datasets/dictionary` | `GET` | Authoritative 168-column data dictionary |
| `/api/v1/datasets/figures/{figure_name}` | `GET` | Serve Phase 1 PNG charts |
| `/api/v1/transactions` | `GET` | Search/filter cleaned transactions (`tx_id`, `split`, `label`, `timestep`, `limit`, `offset`) |
| `/api/v1/transactions/{tx_id}/dossier` | `GET` | Unified dossier combining Elliptic attributes, GNN/baseline scores, reliability, cold-start status, and priority |

## 3. Temporal Graph Construction & Explorer (`/api/v1/graph/*`)
- `GET /status`, `POST /build`, `GET /statistics`, `GET /sample-nodes`, `GET /neighborhood/{tx_id}`, `GET /snapshots/{timestep}`, `GET /figures/{figure_name}`.

## 4. Conventional Baselines & GNN Fraud Detection (`/api/v1/models/*`, `/api/v1/predictions/*`)
- Baselines: `GET /baselines/status`, `POST /baselines/train`, `GET /baselines/evaluation`, `GET /baselines/predictions`, `POST /baselines/predict`, `GET /baselines/figures/{figure_name}`.
- GNNs (GraphSAGE & GAT): `GET /gnn/status`, `POST /gnn/train`, `GET /gnn/evaluation`, `GET /gnn/predictions`, `GET /gnn/figures/{figure_name}`.
- Explanations: `POST /api/v1/predictions/transaction`, `GET /api/v1/predictions/transaction/{tx_id}/explanation`.

## 5. Suspicious Group Analysis (`/api/v1/groups/*`)
- `GET /status`, `POST /analyze`, `GET /report`, `GET ""` (list groups), `GET /{group_id}`, `GET /figures/{figure_name}`.

## 6. Provenance & Observability (`/api/v1/provenance/*`)
- `GET /status`, `POST /simulate` (`random`, `temporal_delay`, `selective_regional`), `GET /report`, `GET /edges`, `GET /edges/{edge_id}`, `GET /figures/{figure_name}`.

## 7. Evidence Reliability (`/api/v1/reliability/*`)
- `GET /status`, `POST /assess`, `GET /report`, `GET /transactions`, `GET /transactions/{tx_id}`, `GET /figures/{figure_name}`.

## 8. Selective Evidence Acquisition (`/api/v1/acquisition/*`)
- `GET /status`, `POST /benchmark`, `GET /report`, `GET /candidates`, `POST /execute` (persists to `acquisition_runs` & `acquisition_events`), `GET /history`, `POST /reset`, `GET /figures/{figure_name}`.

## 9. Incremental Graph Updates (`/api/v1/graph-updates/*`)
- `GET /status`, `POST /benchmark`, `POST /benchmark/start`, `GET /jobs/{job_id}`, `GET /report`, `POST /submit` (persists to `graph_update_runs` & `graph_update_outcomes`), `GET /history`, `POST /reset`, `GET /figures/{figure_name}`.

## 10. Drift & Cold-Start Monitoring (`/api/v1/drift/*`)
- `GET /status`, `POST /analyze`, `GET /report`, `GET /cold-start`, `GET /figures/{figure_name}`.

## 11. Investigation Queue & Feedback (`/api/v1/investigations/*`)
- `GET /status`, `POST /prioritise`, `GET /report`, `GET /cases`, `GET /cases/{case_id}`, `POST /feedback` (persists to `investigation_feedback`), `GET /history`, `GET /figures/{figure_name}`.
