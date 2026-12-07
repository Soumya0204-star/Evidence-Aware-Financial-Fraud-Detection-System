"""Partial observability missingness mechanisms and provenance ledger simulation."""

import logging
from typing import Any

import numpy as np
import pandas as pd
from torch_geometric.data import Data

from ml_engine.provenance.ledger import MissingnessMechanism

logger = logging.getLogger(__name__)


def simulate_provenance_ledger(
    reference_data: Data,
    mechanism: MissingnessMechanism = "random",
    missing_rate: float = 0.20,
    seed: int = 42,
    high_risk_tx_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Simulate a per-edge provenance ledger on the reference graph.

    Supports:
    - `random`: Uniform random non-observability across edges.
    - `temporal_delay`: Recent timesteps have higher delayed/missing probability.
    - `selective_regional`: Specific structural/suspicious regions experience
      concentrated missingness, delayed arrivals, and unverified records.

    All generated fields are explicitly tagged `is_simulated=True` so simulated
    metadata is never confused with real Elliptic dataset attributes.
    """
    if not (0.0 <= missing_rate <= 0.90):
        raise ValueError(f"missing_rate must be in [0.0, 0.90]; got {missing_rate}")

    rng = np.random.default_rng(seed)
    tx_ids = reference_data.tx_id.numpy().astype(np.int64)
    timesteps = reference_data.timestep.numpy().astype(np.int64)
    train_mask = reference_data.train_mask.numpy().astype(bool)
    val_mask = reference_data.val_mask.numpy().astype(bool)

    edge_np = reference_data.edge_index.numpy()
    num_edges = int(edge_np.shape[1])
    src_local = edge_np[0]
    dst_local = edge_np[1]

    src_tx = tx_ids[src_local]
    dst_tx = tx_ids[dst_local]
    src_ts = timesteps[src_local]
    dst_ts = timesteps[dst_local]
    eff_ts = np.maximum(src_ts, dst_ts)
    max_ts = int(np.max(timesteps)) if timesteps.size > 0 else 1

    edge_splits = np.where(
        train_mask[src_local] & train_mask[dst_local],
        "train",
        np.where(val_mask[src_local] & val_mask[dst_local], "val", "test"),
    )

    # Determine sampling probabilities according to missingness mechanism
    n_hide = int(round(num_edges * missing_rate))
    hidden_indices = np.empty((0,), dtype=np.int64)

    if n_hide > 0 and num_edges > 0:
        if mechanism == "random":
            weights = np.ones(num_edges, dtype=np.float64)
        elif mechanism == "temporal_delay":
            # Later timesteps suffer heavier delayed/missing arrival probability
            weights = (eff_ts.astype(np.float64) / max(1.0, float(max_ts))) ** 2 + 0.05
        elif mechanism == "selective_regional":
            # Target high-degree or high-risk neighborhood edges selectively
            deg = np.bincount(src_local, minlength=int(reference_data.num_nodes)) + np.bincount(
                dst_local, minlength=int(reference_data.num_nodes)
            )
            high_deg_edge = (deg[src_local] >= 4) | (deg[dst_local] >= 4)
            if high_risk_tx_ids:
                hr_mask = np.isin(src_tx, list(high_risk_tx_ids)) | np.isin(
                    dst_tx, list(high_risk_tx_ids)
                )
                target_region = high_deg_edge | hr_mask
            else:
                target_region = high_deg_edge
            weights = np.where(target_region, 5.0, 0.35)
        else:
            raise ValueError(f"Unsupported missingness mechanism: {mechanism}")

        probs = weights / weights.sum()
        hidden_indices = rng.choice(num_edges, size=n_hide, replace=False, p=probs)

    states = np.full(num_edges, "observed", dtype=object)
    sources = np.full(num_edges, "elliptic_primary_snapshot", dtype=object)
    verification_states = np.full(num_edges, "verified", dtype=object)
    reasons = np.full(
        num_edges,
        "Observed and verified in simulated baseline snapshot",
        dtype=object,
    )
    obs_times: list[int | None] = eff_ts.tolist()
    exp_arrivals: list[int | None] = [None] * num_edges

    if hidden_indices.size > 0:
        if mechanism == "temporal_delay":
            # Mostly delayed arrivals + some missing/unverified
            sub_choices = rng.choice(
                ["delayed", "missing", "unverified"],
                size=hidden_indices.size,
                p=[0.65, 0.20, 0.15],
            )
        elif mechanism == "selective_regional":
            sub_choices = rng.choice(
                ["missing", "unverified", "delayed"],
                size=hidden_indices.size,
                p=[0.50, 0.30, 0.20],
            )
        else:
            sub_choices = rng.choice(
                ["missing", "delayed", "unverified"],
                size=hidden_indices.size,
                p=[0.60, 0.20, 0.20],
            )

        delays = rng.integers(1, 5, size=hidden_indices.size)

        for pos, state_val, delay in zip(hidden_indices.tolist(), sub_choices.tolist(), delays.tolist()):
            states[pos] = state_val
            if state_val == "missing":
                sources[pos] = "simulated_withheld_relationship"
                verification_states[pos] = "unavailable"
                obs_times[pos] = None
                exp_arrivals[pos] = None
                reasons[pos] = f"Withheld under {mechanism} ({int(missing_rate * 100)}%) missingness"
            elif state_val == "delayed":
                sources[pos] = "simulated_delayed_settlement_feed"
                verification_states[pos] = "unavailable"
                obs_times[pos] = None
                exp_arrivals[pos] = int(eff_ts[pos]) + int(delay)
                reasons[pos] = f"Delayed arrival (+{int(delay)} timesteps) under {mechanism}"
            else:
                sources[pos] = "simulated_unverified_secondary_feed"
                verification_states[pos] = "unverified"
                obs_times[pos] = int(eff_ts[pos])
                exp_arrivals[pos] = None
                reasons[pos] = f"Received unverified record awaiting verification ({mechanism})"

    edge_ids = [f"{int(s)}->{int(d)}" for s, d in zip(src_tx.tolist(), dst_tx.tolist())]
    ledger_df = pd.DataFrame(
        {
            "edge_id": edge_ids,
            "src_tx_id": src_tx,
            "dst_tx_id": dst_tx,
            "timestep": eff_ts,
            "split": edge_splits,
            "state": states,
            "source": sources,
            "observation_time": pd.Series(obs_times, dtype="Int64"),
            "expected_arrival_time": pd.Series(exp_arrivals, dtype="Int64"),
            "verification_state": verification_states,
            "reason": reasons,
            "is_simulated": True,
        }
    )

    return ledger_df


def summarize_ledger_states(ledger_df: pd.DataFrame) -> dict[str, Any]:
    """Return exact counts and shares of Observed, Missing, Delayed, and Unverified edges."""
    total = int(len(ledger_df))
    counts = {
        state: int((ledger_df["state"] == state).sum())
        for state in ("observed", "missing", "delayed", "unverified")
    }
    non_obs = total - counts["observed"]
    obs_rate = round(counts["observed"] / max(1, total), 4)
    non_obs_rate = round(non_obs / max(1, total), 4)
    return {
        "total_reference_edges": total,
        **counts,
        "state_counts": counts,
        "observed_edges_in_view": counts["observed"],
        "hidden_edges_count": non_obs,
        "non_observed_total": non_obs,
        "observed_rate": obs_rate,
        "non_observed_rate": non_obs_rate,
        "effective_missing_rate": non_obs_rate,
        "is_simulated": True,
    }
