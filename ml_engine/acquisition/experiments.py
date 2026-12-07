"""Controlled acquisition episode execution, strategy benchmarks, and ablations."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from ml_engine.acquisition.strategy import (
    AcquisitionStrategyName,
    FormulationName,
    UtilityWeights,
    compute_candidate_features_and_utilities,
    select_candidates_under_budget,
    verify_retrieved_evidence_record,
)
from ml_engine.evaluation.metrics import compute_classification_metrics
from ml_engine.provenance.ledger import (
    ObservedGraphView,
    ReferenceGraphOracle,
    assert_no_hidden_edge_leakage,
    build_observed_view_from_ledger,
)
from ml_engine.reliability.assessor import (
    assess_node_reliability,
    compute_node_evidence_coverage,
    evaluate_perturbation_stability,
)
from ml_engine.reliability.calibration import compute_calibration_metrics


def _summarize_state_metrics(
    rel_df: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    """Summarize reliability, prediction uncertainty, and post-hoc labeled test quality."""
    labeled_test = rel_df[(rel_df["split"] == "test") & (rel_df["y_true"] >= 0)]
    y_test = labeled_test["y_true"].to_numpy(dtype=np.int64)
    p_test = labeled_test["fraud_probability"].to_numpy(dtype=np.float64)

    cal = compute_calibration_metrics(y_test, p_test, num_bins=10)
    cls_m = (
        compute_classification_metrics(y_test, p_test, threshold=threshold)
        if y_test.size > 0
        else {"pr_auc": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    )
    hr_lr_count = int((rel_df["risk_reliability_quadrant"] == "high_risk_low_reliability").sum())

    return {
        "mean_reliability": round(float(rel_df["evidence_reliability_score"].mean()), 5),
        "mean_coverage": round(float(rel_df["coverage_score"].mean()), 5),
        "mean_stability": round(float(rel_df["stability_score"].mean()), 5),
        "high_risk_low_reliability_count": hr_lr_count,
        "incomplete_dependent_count": int(rel_df["dependent_on_incomplete_edges"].sum()),
        "test_pr_auc": cls_m["pr_auc"],
        "test_f1": cls_m["f1"],
        "test_brier": cal["brier_score"],
        "test_ece": cal["ece"],
    }


def execute_acquisition_episode(
    base_ledger_df: pd.DataFrame,
    base_rel_df: pd.DataFrame,
    base_metrics: dict[str, Any],
    candidates_df: pd.DataFrame,
    oracle: ReferenceGraphOracle,
    reference_data: Data,
    x_norm: torch.Tensor,
    model: torch.nn.Module,
    threshold: float,
    bidirectional: bool,
    strategy: AcquisitionStrategyName,
    budget: float,
    formulation: FormulationName = "submodular_ratio",
    pass_rate: float = 0.96,
    submodular_decay: float = 0.35,
    seed: int = 42,
    num_perturbations: int = 3,
) -> dict[str, Any]:
    """Execute one budgeted acquisition episode, verifying retrieved edges via ReferenceGraphOracle."""
    selected = select_candidates_under_budget(
        candidates_df=candidates_df,
        strategy=strategy,
        budget=budget,
        formulation=formulation,
        submodular_decay=submodular_decay,
        seed=seed,
    )

    if len(selected) == 0:
        return {
            "strategy": strategy,
            "formulation": formulation,
            "budget": float(budget),
            "requests_executed": 0,
            "verified_count": 0,
            "rejected_count": 0,
            "total_cost": 0.0,
            "mean_reliability_gain": 0.0,
            "coverage_gain": 0.0,
            "hr_lr_reduction": 0,
            "brier_reduction": 0.0,
            "quality_gain_per_request": 0.0,
            "quality_gain_per_cost": 0.0,
            "after_metrics": base_metrics,
            "events": [],
            "updated_ledger_df": base_ledger_df,
            "updated_rel_df": base_rel_df,
        }

    rng = np.random.default_rng(seed + 77)
    state_col = "provenance_state" if "provenance_state" in base_ledger_df.columns else "state"
    updated_ledger = base_ledger_df.copy()
    edge_id_to_idx = {
        str(eid): idx for idx, eid in enumerate(updated_ledger["edge_id"].astype(str).tolist())
    }

    verified_count = 0
    rejected_count = 0
    total_cost = 0.0
    events: list[dict[str, Any]] = []
    touched_nodes: set[int] = set()

    for row in selected.to_dict(orient="records"):
        eid = str(row["edge_id"])
        cost = float(row["retrieval_cost"])
        total_cost += cost
        # Query external oracle ONLY at execution time for selected candidates
        oracle_rec = oracle.retrieve_simulated_edge(eid)
        ok, verify_msg = verify_retrieved_evidence_record(oracle_rec, pass_rate=pass_rate, rng=rng)
        if ok:
            verified_count += 1
            l_idx = edge_id_to_idx.get(eid)
            if l_idx is not None:
                updated_ledger.at[l_idx, state_col] = "observed"
                updated_ledger.at[l_idx, "source"] = "simulated_oracle_retrieval"
                updated_ledger.at[l_idx, "verification_state"] = "verified"
                updated_ledger.at[l_idx, "reason"] = verify_msg
                updated_ledger.at[l_idx, "expected_arrival_time"] = pd.NA
                if pd.isna(updated_ledger.at[l_idx, "observation_time"]):
                    updated_ledger.at[l_idx, "observation_time"] = int(row["timestep"])
            touched_nodes.add(int(row["src_tx_id"]))
            touched_nodes.add(int(row["dst_tx_id"]))
        else:
            rejected_count += 1

        events.append(
            {
                "edge_id": eid,
                "src_tx_id": int(row["src_tx_id"]),
                "dst_tx_id": int(row["dst_tx_id"]),
                "prior_state": str(row["provenance_state"]),
                "cost": round(cost, 4),
                "expected_delta_q": float(row["expected_delta_q"]),
                "utility_per_cost": float(row["utility_per_cost"]),
                "verified": bool(ok),
                "verification_message": verify_msg,
                "selection_reason": str(row["selection_reason"]),
                "affected_groups": str(row["affected_groups"]),
            }
        )

    # Rebuild ObservedGraphView strictly with verified edges only & verify zero hidden leakage
    updated_view: ObservedGraphView = build_observed_view_from_ledger(reference_data, updated_ledger)
    assert_no_hidden_edge_leakage(updated_view.observed_data, updated_ledger)

    # Recalculate affected GNN predictions, coverage, stability & reliability
    cov_after = compute_node_evidence_coverage(updated_view)
    stab_after = evaluate_perturbation_stability(
        observed_view=updated_view,
        x_norm=x_norm,
        model=model,
        threshold=threshold,
        bidirectional=bidirectional,
        num_perturbations=num_perturbations,
        drop_rate=0.20,
        seed=seed,
    )
    rel_after_df = assess_node_reliability(
        observed_view=updated_view,
        stability_metrics=stab_after,
        coverage_metrics=cov_after,
        threshold=threshold,
    )
    after_metrics = _summarize_state_metrics(rel_after_df, threshold=threshold)

    # Measure direct improvements both globally (scaled per 1k nodes) and specifically on touched nodes
    touched_mask_before = base_rel_df["tx_id"].isin(touched_nodes)
    touched_mask_after = rel_after_df["tx_id"].isin(touched_nodes)
    touched_rel_before = (
        float(base_rel_df.loc[touched_mask_before, "evidence_reliability_score"].mean())
        if touched_mask_before.any()
        else 0.0
    )
    touched_rel_after = (
        float(rel_after_df.loc[touched_mask_after, "evidence_reliability_score"].mean())
        if touched_mask_after.any()
        else 0.0
    )
    touched_rel_gain = round(touched_rel_after - touched_rel_before, 5)
    # Cumulative reliability improvement summed across all nodes (measures total graph evidence restored)
    total_rel_gain = float(
        (rel_after_df["evidence_reliability_score"] - base_rel_df["evidence_reliability_score"]).sum()
    )
    mean_rel_gain = round(
        after_metrics["mean_reliability"] - base_metrics["mean_reliability"], 6
    )
    cov_gain = round(after_metrics["mean_coverage"] - base_metrics["mean_coverage"], 6)
    hr_lr_reduction = int(
        base_metrics["high_risk_low_reliability_count"]
        - after_metrics["high_risk_low_reliability_count"]
    )
    brier_reduction = round(base_metrics["test_brier"] - after_metrics["test_brier"], 6)
    n_req = len(selected)

    return {
        "strategy": strategy,
        "formulation": formulation,
        "budget": float(budget),
        "requests_executed": n_req,
        "verified_count": verified_count,
        "rejected_count": rejected_count,
        "total_cost": round(total_cost, 3),
        "touched_nodes_count": len(touched_nodes),
        "touched_reliability_gain": touched_rel_gain,
        "cumulative_reliability_gain": round(total_rel_gain, 4),
        "mean_reliability_gain": mean_rel_gain,
        "coverage_gain": cov_gain,
        "hr_lr_reduction": hr_lr_reduction,
        "brier_reduction": brier_reduction,
        "quality_gain_per_request": round(total_rel_gain / max(1, n_req), 5),
        "quality_gain_per_cost": round(total_rel_gain / max(0.1, total_cost), 5),
        "after_metrics": after_metrics,
        "events": events,
        "updated_ledger_df": updated_ledger,
        "updated_rel_df": rel_after_df,
    }


def run_strategy_and_ablation_suite(
    base_ledger_df: pd.DataFrame,
    base_rel_df: pd.DataFrame,
    oracle: ReferenceGraphOracle,
    reference_data: Data,
    x_norm: torch.Tensor,
    model: torch.nn.Module,
    threshold: float,
    bidirectional: bool,
    suspicious_group_by_tx: dict[int, list[str]],
    budgets: list[float],
    default_budget: float,
    cost_by_state: dict[str, float],
    weights: UtilityWeights,
    pass_rate: float = 0.96,
    submodular_decay: float = 0.35,
    max_candidates: int = 6000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare all 4 strategies across budgets plus mathematical formulation & utility ablations."""
    base_metrics = _summarize_state_metrics(base_rel_df, threshold=threshold)

    base_candidates = compute_candidate_features_and_utilities(
        ledger_df=base_ledger_df,
        reliability_df=base_rel_df,
        decision_threshold=threshold,
        suspicious_group_by_tx=suspicious_group_by_tx,
        cost_by_state=cost_by_state,
        weights=weights,
        max_candidates=max_candidates,
    )

    strategies: list[AcquisitionStrategyName] = [
        "selective_reliability_aware",
        "highest_risk_region",
        "fixed_priority",
        "random",
    ]
    strategy_comparison: list[dict[str, Any]] = []

    for b in budgets:
        for strat in strategies:
            ep = execute_acquisition_episode(
                base_ledger_df=base_ledger_df,
                base_rel_df=base_rel_df,
                base_metrics=base_metrics,
                candidates_df=base_candidates,
                oracle=oracle,
                reference_data=reference_data,
                x_norm=x_norm,
                model=model,
                threshold=threshold,
                bidirectional=bidirectional,
                strategy=strat,
                budget=float(b),
                formulation="submodular_ratio",
                pass_rate=pass_rate,
                submodular_decay=submodular_decay,
                seed=seed,
                num_perturbations=2,
            )
            strategy_comparison.append(
                {k: v for k, v in ep.items() if k not in ("events", "updated_ledger_df", "updated_rel_df")}
            )

    # Alternative Mathematical Formulations & Ablations at default_budget
    ablation_specs: list[dict[str, Any]] = [
        {
            "variant_name": "submodular_ratio_full",
            "label": "Proposed Submodular Ratio (E[dQ]*exp(-decay)/C)",
            "formulation": "submodular_ratio",
            "weights": weights,
            "cost_map": cost_by_state,
        },
        {
            "variant_name": "cost_normalized_ratio_raw",
            "label": "Initial Candidate Formula (E[dQ]/C without submodularity)",
            "formulation": "cost_normalized_ratio",
            "weights": weights,
            "cost_map": cost_by_state,
        },
        {
            "variant_name": "lagrangian_penalized",
            "label": "Lagrangian Objective (E[dQ] - lambda*C)",
            "formulation": "lagrangian_penalized",
            "weights": weights,
            "cost_map": cost_by_state,
        },
        {
            "variant_name": "reliability_only_ratio",
            "label": "Reliability-Only Ratio (No Fraud Risk Focus)",
            "formulation": "reliability_only_ratio",
            "weights": weights,
            "cost_map": cost_by_state,
        },
        {
            "variant_name": "ablation_no_cost_awareness",
            "label": "Ablation: Uniform Cost (C(a) = 1.0)",
            "formulation": "submodular_ratio",
            "weights": weights,
            "cost_map": {"delayed": 1.0, "unverified": 1.0, "missing": 1.0},
        },
        {
            "variant_name": "ablation_no_stability",
            "label": "Ablation: No Stability Term (w_S = 0)",
            "formulation": "submodular_ratio",
            "weights": replace(weights, stability=0.0),
            "cost_map": cost_by_state,
        },
        {
            "variant_name": "ablation_no_group_impact",
            "label": "Ablation: No Suspicious Group Impact (w_G = 0)",
            "formulation": "submodular_ratio",
            "weights": replace(weights, group=0.0),
            "cost_map": cost_by_state,
        },
    ]

    ablation_results: list[dict[str, Any]] = []
    for spec in ablation_specs:
        cands_v = compute_candidate_features_and_utilities(
            ledger_df=base_ledger_df,
            reliability_df=base_rel_df,
            decision_threshold=threshold,
            suspicious_group_by_tx=suspicious_group_by_tx,
            cost_by_state=spec["cost_map"],
            weights=spec["weights"],
            max_candidates=max_candidates,
        )
        # Recompute actual cost spend under real cost_by_state for fair budget accounting
        ep = execute_acquisition_episode(
            base_ledger_df=base_ledger_df,
            base_rel_df=base_rel_df,
            base_metrics=base_metrics,
            candidates_df=cands_v,
            oracle=oracle,
            reference_data=reference_data,
            x_norm=x_norm,
            model=model,
            threshold=threshold,
            bidirectional=bidirectional,
            strategy="selective_reliability_aware",
            budget=default_budget,
            formulation=spec["formulation"],
            pass_rate=pass_rate,
            submodular_decay=submodular_decay,
            seed=seed,
            num_perturbations=2,
        )
        ablation_results.append(
            {
                "variant_name": spec["variant_name"],
                "label": spec["label"],
                "requests_executed": ep["requests_executed"],
                "verified_count": ep["verified_count"],
                "total_cost": ep["total_cost"],
                "cumulative_reliability_gain": ep["cumulative_reliability_gain"],
                "touched_reliability_gain": ep["touched_reliability_gain"],
                "hr_lr_reduction": ep["hr_lr_reduction"],
                "brier_reduction": ep["brier_reduction"],
                "quality_gain_per_request": ep["quality_gain_per_request"],
                "quality_gain_per_cost": ep["quality_gain_per_cost"],
            }
        )

    return {
        "baseline_metrics": base_metrics,
        "strategy_comparison": strategy_comparison,
        "ablation_results": ablation_results,
    }
