"""Provenance states, simulated edge ledger, and strict reference/observed isolation."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from ml_engine.provenance.exceptions import ReferenceLeakageError

ProvenanceState = Literal["observed", "missing", "delayed", "unverified"]
MissingnessMechanism = Literal["random", "temporal_delay", "selective_regional"]

PROVENANCE_STATES: tuple[ProvenanceState, ...] = (
    "observed",
    "missing",
    "delayed",
    "unverified",
)


@dataclass(frozen=True, slots=True)
class ProvenanceMetadataDisclosure:
    """Explicit disclosure separating real Elliptic fields from simulated provenance."""

    is_simulated: bool = True
    dataset_source: str = "Elliptic Bitcoin Transaction Dataset"
    note: str = (
        "All edge observability states (Observed, Missing, Delayed, Unverified), "
        "arrival delays, sources, and verification flags are controlled experimental "
        "simulations. The Elliptic dataset does not contain real bank evidence provenance."
    )


class ReferenceGraphOracle:
    """Isolated holder for the complete reference graph used ONLY for evaluation & simulated retrieval.

    Inference and acquisition models must never receive this object directly;
    they interact solely with `ObservedGraphView` (or an explicit gated
    retrieval callback when authorized under budget).
    """

    def __init__(self, reference_data: Data, edge_ledger_df: pd.DataFrame) -> None:
        self._reference_data = reference_data
        self._edge_ledger_df = edge_ledger_df
        self._edge_lookup: dict[str, dict[str, Any]] = {
            row["edge_id"]: row
            for row in edge_ledger_df.to_dict(orient="records")
        }

    @property
    def num_reference_edges(self) -> int:
        return int(self._reference_data.edge_index.shape[1])

    def get_reference_pyg_for_evaluation(self) -> Data:
        """Return reference Data strictly for ground-truth structural/benchmark comparison."""
        return self._reference_data

    def retrieve_simulated_edge(self, edge_id: str) -> dict[str, Any] | None:
        """Simulate retrieving a single hidden relationship from the external oracle."""
        record = self._edge_lookup.get(edge_id)
        if record is None:
            return None
        return {**record, "retrieved_from_oracle": True}


class ObservedGraphView:
    """Strictly isolated observed graph view exposed to inference & acquisition.

    Contains ONLY `observed` (verified) edges. Hidden (`missing`, `delayed`) and
    `unverified` edges are physically absent from `observed_data.edge_index` and
    unreachable from this object.
    """

    def __init__(
        self,
        observed_data: Data,
        observed_edge_ids: set[str],
        public_ledger_df: pd.DataFrame,
    ) -> None:
        self._observed_data = observed_data
        self._observed_edge_ids = observed_edge_ids
        # Strip any internal oracle/truth fields before exposing ledger metadata
        safe_cols = [
            c
            for c in public_ledger_df.columns
            if c not in ("hidden_in_reference", "oracle_payload")
        ]
        self._public_ledger_df = public_ledger_df[safe_cols].copy()

    @property
    def observed_data(self) -> Data:
        return self._observed_data

    @property
    def observed_edge_count(self) -> int:
        return int(self._observed_data.edge_index.shape[1])

    @property
    def observed_edge_ids(self) -> set[str]:
        return set(self._observed_edge_ids)

    @property
    def public_ledger(self) -> pd.DataFrame:
        return self._public_ledger_df


def build_observed_view_from_ledger(
    reference_data: Data,
    ledger_df: pd.DataFrame,
) -> ObservedGraphView:
    """Construct an ObservedGraphView containing ONLY `observed` (verified) edges.

    Verifies that zero `missing`, `delayed`, or `unverified` edges enter the
    observed inference `edge_index`.
    """
    if len(ledger_df) != int(reference_data.edge_index.shape[1]):
        raise ValueError(
            "Provenance ledger row count must match reference edge count."
        )

    obs_mask = (ledger_df["state"] == "observed").to_numpy(dtype=bool)
    obs_indices = np.nonzero(obs_mask)[0]

    observed_data = reference_data.clone()
    if obs_indices.size > 0:
        idx_tensor = torch.from_numpy(obs_indices).long()
        observed_data.edge_index = reference_data.edge_index[:, idx_tensor].contiguous()
        if hasattr(reference_data, "edge_timestep") and reference_data.edge_timestep is not None:
            observed_data.edge_timestep = reference_data.edge_timestep[idx_tensor].contiguous()
    else:
        observed_data.edge_index = torch.empty((2, 0), dtype=torch.long)
        if hasattr(reference_data, "edge_timestep") and reference_data.edge_timestep is not None:
            observed_data.edge_timestep = torch.empty((0,), dtype=torch.long)

    observed_edge_ids = set(ledger_df.loc[obs_mask, "edge_id"].astype(str).tolist())
    assert_no_hidden_edge_leakage(observed_data, ledger_df)

    return ObservedGraphView(
        observed_data=observed_data,
        observed_edge_ids=observed_edge_ids,
        public_ledger_df=ledger_df,
    )


def assert_no_hidden_edge_leakage(
    observed_data: Data,
    ledger_df: pd.DataFrame,
) -> None:
    """Verify that no non-observed edge is present inside `observed_data.edge_index`."""
    tx_ids = observed_data.tx_id.numpy()
    obs_edges_np = observed_data.edge_index.numpy()
    actual_pairs = {
        f"{int(tx_ids[u])}->{int(tx_ids[v])}"
        for u, v in zip(obs_edges_np[0].tolist(), obs_edges_np[1].tolist())
    }
    non_observed_ids = set(
        ledger_df.loc[ledger_df["state"] != "observed", "edge_id"].astype(str).tolist()
    )
    leaked = actual_pairs & non_observed_ids
    if leaked:
        raise ReferenceLeakageError(
            f"Detected {len(leaked)} non-observed edges leaked into observed graph: {sorted(leaked)[:5]}"
        )
