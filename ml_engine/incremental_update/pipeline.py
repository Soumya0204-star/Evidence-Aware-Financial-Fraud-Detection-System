"""Phase 9 verified incremental graph updating pipeline, benchmarking, and workspace state."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
import yaml

from ml_engine.incremental_update.exceptions import IncrementalDataNotReadyError
from ml_engine.incremental_update.updater import (
    ARCHITECTURAL_LIMITATION_NOTE,
    apply_verified_edges_to_state,
    benchmark_graph_sizes_and_volumes,
    run_incremental_vs_full_recomputation,
)
from ml_engine.incremental_update.verifier import verify_incoming_records
from ml_engine.incremental_update.visualizer import generate_update_figures
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.provenance.ledger import assert_no_hidden_edge_leakage

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_engine" / "configs" / "default.yaml"
PHASE9_MANIFEST = "_phase9_manifest.json"


@dataclass(slots=True)
class Phase9Config:
    """Filesystem paths and benchmark parameters for Phase 9 verified updates."""

    gnn_dir: Path
    provenance_dir: Path
    updates_dir: Path
    reports_dir: Path
    figures_dir: Path
    seed: int
    benchmark_graph_sizes: list[int]
    benchmark_update_volumes: list[int]


def load_phase9_config(
    config_path: Path | None = None,
    base_dir: Path | None = None,
) -> Phase9Config:
    root = base_dir or REPO_ROOT
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    raw_cfg: dict[str, Any] = {}
    if cfg_path.exists():
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    paths_cfg = raw_cfg.get("paths", {})
    upd_cfg = raw_cfg.get("graph_updates", {})

    return Phase9Config(
        gnn_dir=root / paths_cfg.get("models_dir", "data/processed/models") / "gnn",
        provenance_dir=root / paths_cfg.get("provenance_dir", "data/processed/provenance"),
        updates_dir=root / paths_cfg.get("updates_dir", "data/processed/graph_updates"),
        reports_dir=root / paths_cfg.get("reports_dir", "reports"),
        figures_dir=root / paths_cfg.get("figures_dir", "reports/figures"),
        seed=int(raw_cfg.get("project", {}).get("seed", 42)),
        benchmark_graph_sizes=[int(s) for s in upd_cfg.get("benchmark_graph_sizes", [10000, 50000, 203769])],
        benchmark_update_volumes=[int(v) for v in upd_cfg.get("benchmark_update_volumes", [1, 10, 50, 200])],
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


def _save_csv_atomically(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, target)


def _is_inputs_ready(cfg: Phase9Config) -> bool:
    return (
        (cfg.provenance_dir / "observed_graph.pt").exists()
        and (cfg.provenance_dir / "provenance_ledger.csv").exists()
        and ((cfg.gnn_dir / "gat.pt").exists() or (cfg.gnn_dir / "graphsage.pt").exists())
    )


def _is_phase9_ready(cfg: Phase9Config) -> bool:
    manifest = cfg.updates_dir / PHASE9_MANIFEST
    report = cfg.reports_dir / "incremental_update_report.json"
    if not (manifest.exists() and report.exists()):
        return False
    try:
        return json.loads(manifest.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def get_updates_status(config: Phase9Config | None = None) -> dict[str, Any]:
    cfg = config or load_phase9_config()
    inputs_ready = _is_inputs_ready(cfg)
    ready = _is_phase9_ready(cfg)
    manifest: dict[str, Any] = {}
    if ready:
        manifest = json.loads((cfg.updates_dir / PHASE9_MANIFEST).read_text(encoding="utf-8"))

    active_graph = cfg.updates_dir / "active_observed_graph.pt"
    if active_graph.exists():
        data_ref: Data = torch.load(active_graph, weights_only=False)
        active_edges = int(data_ref.edge_index.shape[1])
    elif inputs_ready:
        data_ref = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
        active_edges = int(data_ref.edge_index.shape[1])
    else:
        active_edges = 0

    return {
        "inputs_ready": inputs_ready,
        "updates_ready": ready,
        "generated_at": manifest.get("completed_at"),
        "model_key": manifest.get("model_key"),
        "active_observed_edges": active_edges,
        "architectural_note": ARCHITECTURAL_LIMITATION_NOTE,
        "artifacts": {
            "report_json": (
                str(cfg.reports_dir / "incremental_update_report.json") if ready else None
            ),
        },
    }


def _load_gnn_bundle(cfg: Phase9Config, model_key: str) -> dict[str, Any]:
    order = [model_key] if model_key in ("gat", "graphsage") else ["gat", "graphsage"]
    for mk in order:
        p = cfg.gnn_dir / f"{mk}.pt"
        if p.exists():
            ckpt = torch.load(p, weights_only=False)
            cls_ref = GATFraudNet if mk == "gat" else GraphSAGEFraudNet
            model = cls_ref(**ckpt["model_init_kwargs"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            return {
                "model_key": mk,
                "display_name": str(ckpt.get("display_name", mk.upper())),
                "model": model,
                "threshold": float(ckpt["threshold"]),
                "feature_mean": ckpt["feature_mean"].float(),
                "feature_std": ckpt["feature_std"].float(),
                "bidirectional": bool(ckpt.get("bidirectional", True)),
            }
    raise IncrementalDataNotReadyError("Trained Phase 4 GNN checkpoints are required.")


def _render_update_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 9 — Verified Incremental Graph Updating Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Model Benchmarked:** `{report['display_name']}` (`{report['model_key']}`)",
        f"- **Architecture Note:** {report['architectural_limitation']}",
        "",
        "## Incremental k-Hop vs. Full Graph Recomputation Benchmarks",
        "",
        "| Graph Nodes | Update Edges | Affected Targets | Recomputed Subgraph | Subgraph (%) | Inc Latency (ms) | Full Latency (ms) | Speedup | Max \|Δ vs Full\| |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.get("benchmark_rows", []):
        lines.append(
            f"| {r['graph_nodes']:,} | {r['update_edges_count']} | {r['affected_nodes_count']:,} | "
            f"{r['recomputed_nodes_count']:,} | {r['recompute_fraction']*100:.2f}% | "
            f"{r['incremental_latency_ms']} | {r['full_latency_ms']} | "
            f"{r['speedup_ratio']}x | {r['max_abs_diff_vs_full']} |"
        )
    lines.extend(["", f"Pipeline completed in `{report['total_pipeline_seconds']}s`.", ""])
    return "\n".join(lines)


def run_phase9_benchmark_pipeline(
    config: Phase9Config | None = None,
    model_key: str = "gat",
) -> dict[str, Any]:
    """Run scaling benchmarks across graph sizes and update volumes, and initialize workspace."""
    t0 = time.perf_counter()
    cfg = config or load_phase9_config()
    if not _is_inputs_ready(cfg):
        raise IncrementalDataNotReadyError(
            "Phase 4 GNN checkpoints and Phase 6 observed_graph.pt / provenance_ledger.csv are required."
        )

    bundle = _load_gnn_bundle(cfg, model_key)
    observed_data: Data = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
    ledger_df = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    assert_no_hidden_edge_leakage(observed_data, ledger_df)

    x_norm = (observed_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]

    bench_rows = benchmark_graph_sizes_and_volumes(
        observed_data=observed_data,
        ledger_df=ledger_df,
        x_norm_full=x_norm,
        model=bundle["model"],
        decision_threshold=bundle["threshold"],
        bidirectional=bundle["bidirectional"],
        graph_sizes=cfg.benchmark_graph_sizes,
        update_volumes=cfg.benchmark_update_volumes,
    )

    figures = generate_update_figures(bench_rows, cfg.figures_dir)

    # Initialize active working state from Phase 6 observed graph
    _save_torch_atomically(observed_data, cfg.updates_dir / "active_observed_graph.pt")
    _save_csv_atomically(ledger_df, cfg.updates_dir / "active_ledger.csv")
    mp_base = (
        to_undirected(observed_data.edge_index, num_nodes=int(observed_data.num_nodes))
        if bundle["bidirectional"] and observed_data.edge_index.shape[1] > 0
        else observed_data.edge_index
    )
    with torch.no_grad():
        base_probs = torch.sigmoid(bundle["model"](x_norm, mp_base)).cpu().numpy()
    np.save(cfg.updates_dir / "active_probs.npy", base_probs)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_key": bundle["model_key"],
        "display_name": bundle["display_name"],
        "model_threshold": round(bundle["threshold"], 4),
        "architectural_limitation": ARCHITECTURAL_LIMITATION_NOTE,
        "benchmark_rows": bench_rows,
        "figures": figures,
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
    }

    _write_text_atomically(
        json.dumps(report, indent=2),
        cfg.reports_dir / "incremental_update_report.json",
    )
    _write_text_atomically(
        _render_update_markdown(report),
        cfg.reports_dir / "incremental_update_report.md",
    )
    manifest = {
        "status": "completed",
        "completed_at": report["generated_at"],
        "model_key": bundle["model_key"],
    }
    _write_text_atomically(json.dumps(manifest, indent=2), cfg.updates_dir / PHASE9_MANIFEST)
    logger.info("Phase 9 incremental update benchmark completed in %.2fs.", report["total_pipeline_seconds"])
    return report


def load_updates_report(config: Phase9Config | None = None) -> dict[str, Any] | None:
    cfg = config or load_phase9_config()
    path = cfg.reports_dir / "incremental_update_report.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def submit_and_verify_updates(
    config: Phase9Config | None = None,
    records: list[dict[str, Any]] | None = None,
    sample_valid_count: int = 10,
    include_invalid_demo: bool = True,
    verify_full_equivalence: bool = True,
    model_key: str = "gat",
) -> dict[str, Any]:
    """Verify submitted evidence records and execute incremental graph + GNN update for accepted records."""
    cfg = config or load_phase9_config()
    if not _is_inputs_ready(cfg):
        raise IncrementalDataNotReadyError("Phase 4 & Phase 6 artifacts are required before submitting updates.")

    bundle = _load_gnn_bundle(cfg, model_key)
    active_graph_path = cfg.updates_dir / "active_observed_graph.pt"
    active_ledger_path = cfg.updates_dir / "active_ledger.csv"
    active_probs_path = cfg.updates_dir / "active_probs.npy"

    obs_data: Data = torch.load(
        active_graph_path if active_graph_path.exists() else cfg.provenance_dir / "observed_graph.pt",
        weights_only=False,
    )
    ledger_df = pd.read_csv(
        active_ledger_path if active_ledger_path.exists() else cfg.provenance_dir / "provenance_ledger.csv"
    )
    x_norm = (obs_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]

    if active_probs_path.exists():
        base_probs = np.load(active_probs_path)
    else:
        mp_base = (
            to_undirected(obs_data.edge_index, num_nodes=int(obs_data.num_nodes))
            if bundle["bidirectional"] and obs_data.edge_index.shape[1] > 0
            else obs_data.edge_index
        )
        with torch.no_grad():
            base_probs = torch.sigmoid(bundle["model"](x_norm, mp_base)).cpu().numpy()

    tx_ids = obs_data.tx_id.numpy().astype(np.int64).tolist()
    timesteps = obs_data.timestep.numpy().astype(np.int64).tolist()
    known_tx_ts = {int(tx): int(ts) for tx, ts in zip(tx_ids, timesteps)}

    state_col = "provenance_state" if "provenance_state" in ledger_df.columns else "state"
    submission = records
    if submission is None:
        # Build a realistic simulated submission batch from pending non-observed ledger entries
        submission = []
        pending = ledger_df[ledger_df[state_col] != "observed"].head(max(1, sample_valid_count))
        for r in pending.to_dict(orient="records"):
            submission.append(
                {
                    "src_tx_id": int(r["src_tx_id"]),
                    "dst_tx_id": int(r["dst_tx_id"]),
                    "timestep": int(r["timestep"]),
                    "source": "simulated_settlement_verification_feed",
                    "verification_state": "verified",
                    "reason": "Simulated external settlement verification",
                    "is_simulated": True,
                }
            )
        if include_invalid_demo and len(ledger_df) > 0:
            # 1) Unverified submission, 2) Duplicate observed edge, 3) Temporal violation
            obs_row = ledger_df[ledger_df[state_col] == "observed"].iloc[0]
            submission.append(
                {
                    "src_tx_id": int(obs_row["src_tx_id"]),
                    "dst_tx_id": int(obs_row["dst_tx_id"]),
                    "timestep": int(obs_row["timestep"]),
                    "source": "simulated_untrusted_feed",
                    "verification_state": "verified",
                    "is_simulated": True,
                }
            )
            if len(pending) > 0:
                p0 = pending.iloc[0]
                submission.append(
                    {
                        "src_tx_id": int(p0["src_tx_id"]),
                        "dst_tx_id": int(p0["dst_tx_id"]),
                        "timestep": int(p0["timestep"]) - 1,
                        "source": "simulated_corrupted_feed",
                        "verification_state": "verified",
                        "is_simulated": True,
                    }
                )
            submission.append(
                {
                    "src_tx_id": int(tx_ids[0]),
                    "dst_tx_id": int(tx_ids[1]),
                    "timestep": max(int(timesteps[0]), int(timesteps[1])),
                    "source": "simulated_unconfirmed_feed",
                    "verification_state": "unverified",
                    "is_simulated": True,
                }
            )

    verification = verify_incoming_records(
        records=submission,
        known_tx_timesteps=known_tx_ts,
        existing_ledger_df=ledger_df,
    )
    accepted_records = verification["accepted_records"]

    updated_data, updated_ledger, seed_nodes = apply_verified_edges_to_state(
        observed_data=obs_data,
        ledger_df=ledger_df,
        accepted_records=accepted_records,
    )

    recomp = run_incremental_vs_full_recomputation(
        base_probs=base_probs,
        updated_data=updated_data,
        seed_node_indices=seed_nodes,
        x_norm=x_norm,
        model=bundle["model"],
        decision_threshold=bundle["threshold"],
        bidirectional=bundle["bidirectional"],
        verify_full_equivalence=verify_full_equivalence,
    )
    updated_probs = recomp.pop("updated_probs")

    if accepted_records:
        _save_torch_atomically(updated_data, active_graph_path)
        _save_csv_atomically(updated_ledger, active_ledger_path)
        np.save(active_probs_path, updated_probs)

    return {
        "total_submitted": verification["total_submitted"],
        "accepted_count": verification["accepted_count"],
        "rejected_count": verification["rejected_count"],
        "outcomes": verification["outcomes"],
        "edges_before": int(obs_data.edge_index.shape[1]),
        "edges_after": int(updated_data.edge_index.shape[1]),
        "recomputation": recomp,
    }


def reset_update_workspace(config: Phase9Config | None = None) -> dict[str, Any]:
    """Restore active working observed graph and predictions back to Phase 6 baseline."""
    cfg = config or load_phase9_config()
    if not _is_inputs_ready(cfg):
        raise IncrementalDataNotReadyError("Phase 6 baseline artifacts are unavailable.")

    obs_data: Data = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
    ledger_df = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    _save_torch_atomically(obs_data, cfg.updates_dir / "active_observed_graph.pt")
    _save_csv_atomically(ledger_df, cfg.updates_dir / "active_ledger.csv")
    probs_file = cfg.updates_dir / "active_probs.npy"
    if probs_file.exists():
        probs_file.unlink()
    return {"status": "reset", "active_observed_edges": int(obs_data.edge_index.shape[1])}
