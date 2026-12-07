"""Phase 6 partial observability simulation, persistence, reporting, and query pipeline."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import pandas as pd
import torch
from torch_geometric.data import Data
import yaml

from ml_engine.provenance.benchmark import run_partial_observability_benchmark
from ml_engine.provenance.exceptions import ProvenanceDataNotReadyError
from ml_engine.provenance.ledger import (
    PROVENANCE_STATES,
    MissingnessMechanism,
    ProvenanceMetadataDisclosure,
    assert_no_hidden_edge_leakage,
    build_observed_view_from_ledger,
)
from ml_engine.provenance.simulator import simulate_provenance_ledger, summarize_ledger_states
from ml_engine.provenance.visualizer import generate_provenance_figures

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE2_MANIFEST = "_phase2_manifest.json"
PHASE6_MANIFEST = "_phase6_manifest.json"

_LEDGER_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


@dataclass(slots=True)
class Phase6Config:
    """Filesystem paths and parameters for Phase 6 provenance simulation."""

    graphs_splits_dir: Path
    gnn_dir: Path
    provenance_dir: Path
    reference_graph_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    missing_rates: list[float]
    mechanisms: list[MissingnessMechanism]
    default_active_mechanism: MissingnessMechanism
    default_active_rate: float


def load_phase6_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase6Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    prov_cfg = raw_cfg.get("provenance", {})

    graphs_dir = root / paths_cfg.get("graphs_dir", "data/processed/graphs")
    models_dir = root / paths_cfg.get("models_dir", "data/processed/models")
    provenance_dir = root / paths_cfg.get("provenance_dir", "data/processed/provenance")
    reference_graph_dir = root / paths_cfg.get("reference_graph_dir", "data/reference")
    reports_dir = root / paths_cfg.get("reports_dir", "reports")
    figures_dir = root / paths_cfg.get("figures_dir", "reports/figures")

    raw_rates = prov_cfg.get("missing_rates", [0.05, 0.10, 0.20, 0.40])
    raw_mechs = prov_cfg.get("mechanisms", ["random", "temporal_delay", "selective_regional"])

    return Phase6Config(
        graphs_splits_dir=graphs_dir / "splits",
        gnn_dir=models_dir / "gnn",
        provenance_dir=provenance_dir,
        reference_graph_dir=reference_graph_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        seed=int(raw_cfg.get("project", {}).get("seed", 42)),
        missing_rates=[float(r) for r in raw_rates],
        mechanisms=[str(m) for m in raw_mechs],  # type: ignore[misc]
        default_active_mechanism=str(
            prov_cfg.get("default_active_mechanism", "selective_regional")
        ),  # type: ignore[arg-type]
        default_active_rate=float(prov_cfg.get("default_active_rate", 0.20)),
    )


def _write_text_atomically(text: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def _save_torch_atomically(payload: Any, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _is_phase2_ready(cfg: Phase6Config) -> bool:
    return (cfg.graphs_splits_dir / "full_graph.pt").exists()


def _is_phase4_ready(cfg: Phase6Config) -> bool:
    return (cfg.gnn_dir / "gat.pt").exists() and (cfg.gnn_dir / "graphsage.pt").exists()


def _is_phase6_ready(cfg: Phase6Config) -> bool:
    manifest = cfg.provenance_dir / PHASE6_MANIFEST
    report = cfg.reports_dir / "provenance_observability_report.json"
    ledger = cfg.provenance_dir / "provenance_ledger.csv"
    observed = cfg.provenance_dir / "observed_graph.pt"
    reference = cfg.reference_graph_dir / "reference_graph.pt"
    if not (
        manifest.exists()
        and report.exists()
        and ledger.exists()
        and observed.exists()
        and reference.exists()
    ):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_provenance_status(config: Phase6Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase6_config()
    phase2_ready = _is_phase2_ready(cfg)
    phase4_ready = _is_phase4_ready(cfg)
    provenance_ready = _is_phase6_ready(cfg)
    manifest: dict[str, Any] = {}
    if provenance_ready:
        manifest = json.loads((cfg.provenance_dir / PHASE6_MANIFEST).read_text(encoding="utf-8"))

    return {
        "phase2_ready": phase2_ready,
        "phase4_ready": phase4_ready,
        "provenance_ready": provenance_ready,
        "generated_at": manifest.get("completed_at"),
        "active_mechanism": manifest.get("active_mechanism"),
        "active_missing_rate": manifest.get("active_missing_rate"),
        "supported_mechanisms": list(cfg.mechanisms),
        "supported_missing_rates": list(cfg.missing_rates),
        "supported_states": list(PROVENANCE_STATES),
        "disclosure": asdict(ProvenanceMetadataDisclosure()),
        "artifacts": {
            "reference_graph": (
                str(cfg.reference_graph_dir / "reference_graph.pt")
                if (cfg.reference_graph_dir / "reference_graph.pt").exists()
                else None
            ),
            "observed_graph": (
                str(cfg.provenance_dir / "observed_graph.pt") if provenance_ready else None
            ),
            "provenance_ledger_csv": (
                str(cfg.provenance_dir / "provenance_ledger.csv") if provenance_ready else None
            ),
            "report_json": (
                str(cfg.reports_dir / "provenance_observability_report.json")
                if provenance_ready
                else None
            ),
        },
    }


def _load_high_risk_tx_ids(cfg: Phase6Config) -> set[int]:
    preds_path = cfg.gnn_dir / "gnn_predictions.csv"
    if not preds_path.exists():
        return set()
    df = pd.read_csv(preds_path, usecols=["tx_id", "prob_gat", "prob_graphsage"])
    flagged = df[(df["prob_gat"] >= 0.50) | (df["prob_graphsage"] >= 0.50)]
    return set(flagged["tx_id"].astype(int).tolist())


def _render_provenance_markdown(report: dict[str, Any]) -> str:
    disclosure = report["disclosure"]
    active = report["active_scenario"]
    summary = active["ledger_summary"]
    bench = report.get("benchmark", {})
    conditions = bench.get("conditions", [])

    lines = [
        "# Phase 6 — Partial Observability & Provenance Simulation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Simulation Tag (`is_simulated`):** `{disclosure['is_simulated']}`",
        f"- **Disclosure:** {disclosure['note']}",
        f"- **Reference Graph Path:** `{report['artifacts']['reference_graph']}`",
        f"- **Active Observed Graph Path:** `{report['artifacts']['observed_graph']}`",
        f"- **Active Scenario:** `{active['mechanism']}` at `{int(round(active['missing_rate'] * 100))}%` simulated missingness",
        "",
        "## Active Scenario State Breakdown",
        "",
        "| State | Edge Count | Share (%) |",
        "|---|---:|---:|",
    ]
    total_edges = max(1, int(summary["total_reference_edges"]))
    for state in PROVENANCE_STATES:
        cnt = int(summary["state_counts"].get(state, 0))
        lines.append(f"| `{state}` | {cnt:,} | {cnt / total_edges * 100:.2f}% |")

    lines.extend(
        [
            "",
            "## Observability Benchmark Across Mechanisms & Missingness Rates",
            "",
            "| Mechanism | Missing (%) | Observed Edges | WCC Count | Isolated Nodes | GAT PR-AUC | GAT Flip Rate | GraphSAGE PR-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in conditions:
        s = row["structure"]
        gat = row["models"].get("gat", {})
        sage = row["models"].get("graphsage", {})
        lines.append(
            f"| `{row['mechanism']}` | {row['missing_pct']}% | {s['edge_count']:,} | "
            f"{s['wcc_count']:,} | {s['isolated_nodes']:,} | "
            f"{gat.get('pr_auc', 'N/A')} | "
            f"{(str(round(gat['prediction_flip_rate'] * 100, 2)) + '%') if 'prediction_flip_rate' in gat else 'N/A'} | "
            f"{sage.get('pr_auc', 'N/A')} |"
        )

    lines.extend(["", f"Pipeline completed in `{report['total_pipeline_seconds']}s`.", ""])
    return "\n".join(lines)


def run_phase6_provenance_pipeline(
    config: Phase6Config | None = None,
    mechanism: MissingnessMechanism | None = None,
    missing_rate: float | None = None,
    run_benchmark: bool = True,
) -> dict[str, Any]:
    """Execute Phase 6 partial observability simulation, benchmarking, and artifact export."""
    t0 = time.perf_counter()
    cfg = config or load_phase6_config()

    full_graph_path = cfg.graphs_splits_dir / "full_graph.pt"
    if not full_graph_path.exists():
        raise ProvenanceDataNotReadyError(
            "Phase 2 full_graph.pt is required before running Phase 6 provenance simulation."
        )

    active_mechanism = mechanism or cfg.default_active_mechanism
    active_rate = cfg.default_active_rate if missing_rate is None else float(missing_rate)

    if active_mechanism not in cfg.mechanisms:
        raise ValueError(
            f"Unsupported mechanism '{active_mechanism}'. Choose from {cfg.mechanisms}."
        )
    if not (0.0 <= active_rate <= 0.90):
        raise ValueError(f"missing_rate must be in [0.0, 0.90]; got {active_rate}")

    reference_data: Data = torch.load(full_graph_path, weights_only=False)

    # 1. Preserve immutable reference graph in separate directory
    ref_graph_path = cfg.reference_graph_dir / "reference_graph.pt"
    _save_torch_atomically(reference_data, ref_graph_path)
    disclosure = asdict(ProvenanceMetadataDisclosure())
    ref_meta = {
        "preserved_at": datetime.now(timezone.utc).isoformat(),
        "source_graph": str(full_graph_path),
        "num_nodes": int(reference_data.num_nodes),
        "num_edges": int(reference_data.edge_index.shape[1]),
        "disclosure": disclosure,
    }
    _write_text_atomically(
        json.dumps(ref_meta, indent=2),
        cfg.reference_graph_dir / "reference_metadata.json",
    )

    # 2. Generate active simulated provenance ledger & verified ObservedGraphView
    high_risk_tx_ids = _load_high_risk_tx_ids(cfg)
    active_ledger = simulate_provenance_ledger(
        reference_data=reference_data,
        mechanism=active_mechanism,
        missing_rate=active_rate,
        seed=cfg.seed,
        high_risk_tx_ids=high_risk_tx_ids,
    )
    observed_view = build_observed_view_from_ledger(reference_data, active_ledger)
    assert_no_hidden_edge_leakage(observed_view.observed_data, active_ledger)

    obs_graph_path = cfg.provenance_dir / "observed_graph.pt"
    ledger_csv_path = cfg.provenance_dir / "provenance_ledger.csv"
    _save_torch_atomically(observed_view.observed_data, obs_graph_path)
    cfg.provenance_dir.mkdir(parents=True, exist_ok=True)
    tmp_csv = ledger_csv_path.with_name(f"{ledger_csv_path.name}.tmp")
    active_ledger.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, ledger_csv_path)

    # 3. Benchmark all missingness mechanisms & rates + generate figures
    benchmark_result: dict[str, Any] = {}
    figures: dict[str, str] = {}
    if run_benchmark:
        benchmark_result = run_partial_observability_benchmark(
            reference_data=reference_data,
            gnn_dir=cfg.gnn_dir,
            mechanisms=list(cfg.mechanisms),
            missing_rates=list(cfg.missing_rates),
            seed=cfg.seed,
            high_risk_tx_ids=high_risk_tx_ids,
        )
        figures = generate_provenance_figures(benchmark_result, cfg.figures_dir)
    else:
        existing = load_provenance_report(cfg)
        if existing:
            benchmark_result = existing.get("benchmark", {})
            figures = existing.get("figures", {})

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "random_seed": cfg.seed,
        "disclosure": disclosure,
        "active_scenario": {
            "mechanism": active_mechanism,
            "missing_rate": round(active_rate, 4),
            "observed_edge_count": observed_view.observed_edge_count,
            "reference_edge_count": int(reference_data.edge_index.shape[1]),
            "ledger_summary": summarize_ledger_states(active_ledger),
        },
        "benchmark": benchmark_result,
        "figures": figures,
        "artifacts": {
            "reference_graph": str(ref_graph_path),
            "observed_graph": str(obs_graph_path),
            "provenance_ledger_csv": str(ledger_csv_path),
        },
        "total_pipeline_seconds": elapsed,
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "provenance_observability_report.json",
    )
    _write_text_atomically(
        _render_provenance_markdown(report),
        cfg.reports_dir / "provenance_observability_report.md",
    )

    manifest = {
        "status": "completed",
        "completed_at": report["generated_at"],
        "active_mechanism": active_mechanism,
        "active_missing_rate": round(active_rate, 4),
        "observed_edge_count": observed_view.observed_edge_count,
        "reference_edge_count": int(reference_data.edge_index.shape[1]),
    }
    _write_text_atomically(json.dumps(manifest, indent=2), cfg.provenance_dir / PHASE6_MANIFEST)
    _LEDGER_CACHE.clear()
    logger.info("Phase 6 provenance pipeline completed in %.2fs.", elapsed)
    return report


def load_provenance_report(config: Phase6Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase6_config()
    path = cfg.reports_dir / "provenance_observability_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_ledger_cached(cfg: Phase6Config) -> dict[str, Any] | None:
    ledger_path = cfg.provenance_dir / "provenance_ledger.csv"
    if not ledger_path.exists():
        return None
    mtime_ns = ledger_path.stat().st_mtime_ns
    key = (str(ledger_path.resolve()), mtime_ns)
    if key in _LEDGER_CACHE:
        return _LEDGER_CACHE[key]

    df = pd.read_csv(ledger_path)
    by_id = df.set_index("edge_id", drop=False)
    manifest_path = cfg.provenance_dir / PHASE6_MANIFEST
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    entry = {
        "df": df,
        "by_id": by_id,
        "mechanism": str(manifest.get("active_mechanism", cfg.default_active_mechanism)),
        "missing_rate": float(manifest.get("active_missing_rate", cfg.default_active_rate)),
    }
    _LEDGER_CACHE.clear()
    _LEDGER_CACHE[key] = entry
    return entry


def _serialize_ledger_row(
    row: dict[str, Any],
    active_mechanism: str,
    active_rate: float,
) -> dict[str, Any]:
    obs_t = row.get("observation_time")
    exp_t = row.get("expected_arrival_time")
    ts = int(row.get("effective_timestep", row.get("timestep", 0)))
    state = str(row.get("provenance_state", row.get("state", "unverified")))
    return {
        "edge_id": str(row["edge_id"]),
        "src_tx_id": int(row["src_tx_id"]),
        "dst_tx_id": int(row["dst_tx_id"]),
        "src_timestep": int(row.get("src_timestep", ts)),
        "dst_timestep": int(row.get("dst_timestep", ts)),
        "effective_timestep": ts,
        "split": str(row["split"]),
        "provenance_state": state,
        "in_observed_graph": bool(row.get("in_observed_graph", state == "observed")),
        "source": str(row["source"]),
        "observation_time": None if pd.isna(obs_t) else int(obs_t),
        "expected_arrival_time": None if pd.isna(exp_t) else int(exp_t),
        "verification_state": str(row["verification_state"]),
        "reason": str(row["reason"]),
        "mechanism": str(row.get("mechanism", active_mechanism)),
        "missing_rate": float(row.get("missing_rate", active_rate)),
        "is_simulated": bool(row["is_simulated"]),
    }


def query_provenance_edges(
    config: Phase6Config | None = None,
    state: str | None = None,
    split: str | None = None,
    timestep: int | None = None,
    tx_id: int | None = None,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    """Filter and paginate simulated edge provenance metadata."""
    cfg = config or load_phase6_config()
    cached = _load_ledger_cached(cfg)
    if cached is None:
        return {
            "available": False,
            "total_matching": 0,
            "limit": limit,
            "offset": offset,
            "items": [],
        }

    df: pd.DataFrame = cached["df"]
    active_mechanism: str = cached["mechanism"]
    active_rate: float = cached["missing_rate"]
    state_col = "provenance_state" if "provenance_state" in df.columns else "state"
    ts_col = "effective_timestep" if "effective_timestep" in df.columns else "timestep"

    mask = pd.Series(True, index=df.index)
    if state:
        mask &= df[state_col] == state
    if split:
        mask &= df["split"] == split
    if timestep is not None:
        mask &= df[ts_col] == int(timestep)
    if tx_id is not None:
        tid = int(tx_id)
        mask &= (df["src_tx_id"] == tid) | (df["dst_tx_id"] == tid)

    filtered = df.loc[mask]
    total = int(len(filtered))
    sliced = filtered.iloc[offset : offset + limit]
    items = [
        _serialize_ledger_row(r, active_mechanism, active_rate)
        for r in sliced.to_dict(orient="records")
    ]
    return {
        "available": True,
        "total_matching": total,
        "limit": limit,
        "offset": offset,
        "items": items,
    }


def get_provenance_edge_detail(
    config: Phase6Config | None = None,
    edge_id: str = "",
) -> dict[str, Any]:
    """Retrieve provenance details for one relationship from the public ledger."""
    cfg = config or load_phase6_config()
    cached = _load_ledger_cached(cfg)
    if cached is None:
        raise ProvenanceDataNotReadyError("Phase 6 provenance ledger has not been generated yet.")

    by_id: pd.DataFrame = cached["by_id"]
    if edge_id not in by_id.index:
        raise KeyError(f"Edge ID '{edge_id}' was not found in the provenance ledger.")

    row = by_id.loc[edge_id]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    detail = _serialize_ledger_row(
        row.to_dict(),
        cached["mechanism"],
        cached["missing_rate"],
    )
    detail["disclosure"] = asdict(ProvenanceMetadataDisclosure())
    return detail
