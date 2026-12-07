"""Model performance and graph structural degradation benchmarks under partial observability."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.models.gnn import GATFraudNet, GraphSAGEFraudNet
from ml_engine.provenance.ledger import (
    MissingnessMechanism,
    ObservedGraphView,
    ReferenceGraphOracle,
    assert_no_hidden_edge_leakage,
    build_observed_view_from_ledger,
)
from ml_engine.provenance.simulator import simulate_provenance_ledger, summarize_ledger_states

logger = logging.getLogger(__name__)


def compute_graph_structural_metrics(
    data: Data,
    reference_edge_count: int | None = None,
) -> dict[str, Any]:
    """Compute structural health metrics for an observed or reference PyG graph."""
    num_nodes = int(data.num_nodes)
    edge_count = int(data.edge_index.shape[1])
    ref_edges = reference_edge_count if reference_edge_count is not None else edge_count

    if num_nodes == 0:
        return {
            "num_nodes": 0,
            "edge_count": 0,
            "edge_retention_rate": 1.0,
            "wcc_count": 0,
            "largest_wcc_size": 0,
            "largest_wcc_share": 0.0,
            "isolated_nodes": 0,
            "mean_total_degree": 0.0,
            "density": 0.0,
        }

    edge_np = data.edge_index.numpy()
    if edge_count > 0:
        src = edge_np[0]
        dst = edge_np[1]
        weights = np.ones(edge_count, dtype=np.int8)
        adj = csr_matrix((weights, (src, dst)), shape=(num_nodes, num_nodes))
        wcc_count, comp_labels = connected_components(
            adj, directed=False, return_labels=True
        )
        comp_sizes = np.bincount(comp_labels)
        largest_wcc_size = int(comp_sizes.max()) if comp_sizes.size > 0 else 0
        deg = np.bincount(src, minlength=num_nodes) + np.bincount(dst, minlength=num_nodes)
    else:
        wcc_count = num_nodes
        largest_wcc_size = 1
        deg = np.zeros(num_nodes, dtype=np.int64)

    isolated_nodes = int(np.sum(deg == 0))
    mean_total_degree = float(np.mean(deg))
    density = float(edge_count / (num_nodes * (num_nodes - 1))) if num_nodes > 1 else 0.0
    retention = float(edge_count / ref_edges) if ref_edges > 0 else 1.0

    return {
        "num_nodes": num_nodes,
        "edge_count": edge_count,
        "edge_retention_rate": round(retention, 4),
        "wcc_count": int(wcc_count),
        "largest_wcc_size": largest_wcc_size,
        "largest_wcc_share": round(largest_wcc_size / num_nodes, 6),
        "isolated_nodes": isolated_nodes,
        "mean_total_degree": round(mean_total_degree, 4),
        "density": density,
    }


def _load_gnn_checkpoints(gnn_dir: Path) -> dict[str, dict[str, Any]]:
    """Load trained Phase 4 GNN checkpoints if available."""
    loaded: dict[str, dict[str, Any]] = {}
    for model_key, cls_ref in (("graphsage", GraphSAGEFraudNet), ("gat", GATFraudNet)):
        ckpt_path = gnn_dir / f"{model_key}.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, weights_only=False)
        model = cls_ref(**ckpt["model_init_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        loaded[model_key] = {
            "model": model,
            "display_name": str(ckpt.get("display_name", model_key.upper())),
            "threshold": float(ckpt["threshold"]),
            "feature_mean": ckpt["feature_mean"].float(),
            "feature_std": ckpt["feature_std"].float(),
            "bidirectional": bool(ckpt.get("bidirectional", True)),
        }
    return loaded


def _score_observed_view(
    observed_view: ObservedGraphView,
    x_norm_by_model: dict[str, torch.Tensor],
    models_bundle: dict[str, dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Run GNN inference strictly on ObservedGraphView.observed_data (no oracle access)."""
    obs_data = observed_view.observed_data
    num_nodes = int(obs_data.num_nodes)
    probs_out: dict[str, np.ndarray] = {}

    # Cache undirected/directed edge_index conversion across models sharing bidirectional setting
    mp_cache: dict[bool, torch.Tensor] = {}
    with torch.no_grad():
        for model_key, bundle in models_bundle.items():
            bidir = bundle["bidirectional"]
            if bidir not in mp_cache:
                if bidir and obs_data.edge_index.shape[1] > 0:
                    mp_cache[bidir] = to_undirected(obs_data.edge_index, num_nodes=num_nodes)
                else:
                    mp_cache[bidir] = obs_data.edge_index
            logits = bundle["model"](x_norm_by_model[model_key], mp_cache[bidir])
            probs_out[model_key] = torch.sigmoid(logits).cpu().numpy()
    return probs_out


def _summarize_condition_predictions(
    test_eval_mask: np.ndarray,
    y_test_np: np.ndarray,
    ref_probs_by_model: dict[str, np.ndarray],
    cond_probs_by_model: dict[str, np.ndarray],
    models_bundle: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute held-out test metrics and prediction shifts against 0% reference probs."""
    model_results: dict[str, dict[str, Any]] = {}
    illicit_test_submask = y_test_np == 1

    for model_key, bundle in models_bundle.items():
        threshold = bundle["threshold"]
        ref_test = ref_probs_by_model[model_key][test_eval_mask]
        cond_test = cond_probs_by_model[model_key][test_eval_mask]

        metrics = compute_classification_metrics(y_test_np, cond_test, threshold=threshold)
        abs_diff = np.abs(cond_test - ref_test)
        ref_pred = ref_test >= threshold
        cond_pred = cond_test >= threshold
        flips = ref_pred != cond_pred
        illicit_flips = int(np.sum(flips & illicit_test_submask))

        model_results[model_key] = {
            "display_name": bundle["display_name"],
            "threshold": threshold,
            "pr_auc": metrics["pr_auc"],
            "roc_auc": metrics["roc_auc"],
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "mean_abs_prob_shift": round(float(np.mean(abs_diff)), 6),
            "p95_abs_prob_shift": round(float(np.percentile(abs_diff, 95)), 6),
            "max_abs_prob_shift": round(float(np.max(abs_diff)), 6),
            "prediction_flip_rate": round(float(np.mean(flips)), 6),
            "prediction_flip_count": int(np.sum(flips)),
            "test_illicit_flip_count": illicit_flips,
        }
    return model_results


def run_partial_observability_benchmark(
    reference_data: Data,
    gnn_dir: Path,
    mechanisms: list[MissingnessMechanism],
    missing_rates: list[float],
    seed: int = 42,
    high_risk_tx_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Benchmark structural and GNN degradation across missingness mechanisms and rates.

    Maintains strict separation: inference only ever receives an `ObservedGraphView`
    verified against hidden-edge leakage, while `ReferenceGraphOracle` stays isolated
    for ground-truth structural comparison.
    """
    ref_ledger = simulate_provenance_ledger(
        reference_data=reference_data,
        mechanism="random",
        missing_rate=0.0,
        seed=seed,
        high_risk_tx_ids=high_risk_tx_ids,
    )
    oracle = ReferenceGraphOracle(reference_data=reference_data, edge_ledger_df=ref_ledger)
    ref_structure = compute_graph_structural_metrics(
        oracle.get_reference_pyg_for_evaluation(),
        reference_edge_count=oracle.num_reference_edges,
    )

    models_bundle = _load_gnn_checkpoints(gnn_dir)
    models_available = sorted(models_bundle.keys())
    x_norm_by_model = {
        m_key: (reference_data.x.float() - bundle["feature_mean"]) / bundle["feature_std"]
        for m_key, bundle in models_bundle.items()
    }

    test_eval_mask = (reference_data.test_mask & reference_data.labeled_mask).numpy().astype(bool)
    y_test_np = reference_data.y.numpy()[test_eval_mask]

    ref_view = build_observed_view_from_ledger(reference_data, ref_ledger)
    assert_no_hidden_edge_leakage(ref_view.observed_data, ref_ledger)
    ref_probs_by_model = _score_observed_view(ref_view, x_norm_by_model, models_bundle)
    ref_model_metrics = _summarize_condition_predictions(
        test_eval_mask=test_eval_mask,
        y_test_np=y_test_np,
        ref_probs_by_model=ref_probs_by_model,
        cond_probs_by_model=ref_probs_by_model,
        models_bundle=models_bundle,
    )

    conditions: list[dict[str, Any]] = []
    for mechanism in mechanisms:
        # Anchor every mechanism curve with its 0% complete reference point
        conditions.append(
            {
                "condition_id": f"{mechanism}_0pct",
                "mechanism": mechanism,
                "missing_rate": 0.0,
                "missing_pct": 0,
                "is_reference": True,
                "ledger_summary": summarize_ledger_states(ref_ledger),
                "structure": ref_structure,
                "models": ref_model_metrics,
            }
        )

        for idx, rate in enumerate(sorted(set(float(r) for r in missing_rates if r > 0.0))):
            cond_seed = seed + 100 * (mechanisms.index(mechanism) + 1) + idx
            ledger_df = simulate_provenance_ledger(
                reference_data=reference_data,
                mechanism=mechanism,
                missing_rate=rate,
                seed=cond_seed,
                high_risk_tx_ids=high_risk_tx_ids,
            )
            observed_view = build_observed_view_from_ledger(reference_data, ledger_df)
            assert_no_hidden_edge_leakage(observed_view.observed_data, ledger_df)

            struct_metrics = compute_graph_structural_metrics(
                observed_view.observed_data,
                reference_edge_count=oracle.num_reference_edges,
            )
            cond_probs = _score_observed_view(observed_view, x_norm_by_model, models_bundle)
            cond_model_metrics = _summarize_condition_predictions(
                test_eval_mask=test_eval_mask,
                y_test_np=y_test_np,
                ref_probs_by_model=ref_probs_by_model,
                cond_probs_by_model=cond_probs,
                models_bundle=models_bundle,
            )

            pct_label = int(round(rate * 100))
            conditions.append(
                {
                    "condition_id": f"{mechanism}_{pct_label}pct",
                    "mechanism": mechanism,
                    "missing_rate": round(rate, 4),
                    "missing_pct": pct_label,
                    "is_reference": False,
                    "ledger_summary": summarize_ledger_states(ledger_df),
                    "structure": struct_metrics,
                    "models": cond_model_metrics,
                }
            )
            logger.info(
                "Benchmarked %s at %d%% missingness: observed_edges=%d, wcc=%d",
                mechanism,
                pct_label,
                struct_metrics["edge_count"],
                struct_metrics["wcc_count"],
            )

    return {
        "models_evaluated": models_available,
        "test_labeled_nodes": int(np.sum(test_eval_mask)),
        "reference_baseline": {
            "structure": ref_structure,
            "models": ref_model_metrics,
        },
        "conditions": conditions,
    }
