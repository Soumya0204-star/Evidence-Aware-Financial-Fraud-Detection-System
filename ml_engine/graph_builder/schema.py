"""Authoritative graph schema definition grounded strictly in the Elliptic dataset."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class GraphSchemaDefinition:
    """Documents strictly supported and unsupported graph entities for Elliptic."""

    dataset_name: str = "Elliptic Bitcoin Transaction Dataset"
    graph_type: str = "Directed Temporal Transaction Graph (nx.DiGraph -> PyG Data)"
    node_types: tuple[str, ...] = ("transaction",)
    edge_types: tuple[str, ...] = ("transaction_flow",)
    node_attributes: tuple[str, ...] = (
        "tx_id",
        "timestep",
        "split",
        "label",
        "is_labeled",
        "features (165 float32)",
    )
    edge_attributes: tuple[str, ...] = (
        "src_tx_id",
        "dst_tx_id",
        "src_timestep",
        "dst_timestep",
        "effective_timestep",
        "is_cross_timestep",
    )
    label_encoding: dict[str, int] | None = None
    unsupported_entities: tuple[dict[str, str], ...] = (
        {
            "entity": "Account / Wallet",
            "status": "NOT_SUPPORTED",
            "reason": "Elliptic contains transaction-to-transaction edges only; no account IDs exist.",
        },
        {
            "entity": "Merchant",
            "status": "NOT_SUPPORTED",
            "reason": "No merchant identifiers or merchant categories exist in Elliptic.",
        },
        {
            "entity": "Device / IP",
            "status": "NOT_SUPPORTED",
            "reason": "No device fingerprints or network session metadata exist in Elliptic.",
        },
    )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["label_encoding"] = self.label_encoding or {
            "licit": 0,
            "illicit": 1,
            "unknown": -1,
        }
        return payload


ELLIPTIC_GRAPH_SCHEMA = GraphSchemaDefinition(
    label_encoding={"licit": 0, "illicit": 1, "unknown": -1}
)
