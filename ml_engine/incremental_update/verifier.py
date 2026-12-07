"""Strict pre-ingestion record verification gate for trusted graph updates."""

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class CandidateEdgeRecord:
    """Incoming simulated transaction-relationship record awaiting verification."""

    src_tx_id: int
    dst_tx_id: int
    timestep: int
    source: str
    verification_state: str
    reason: str = "Simulated evidence submission"
    is_simulated: bool = True

    @property
    def edge_id(self) -> str:
        return f"{int(self.src_tx_id)}->{int(self.dst_tx_id)}"


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """Detailed audit outcome for a single candidate record."""

    edge_id: str
    src_tx_id: int
    dst_tx_id: int
    timestep: int
    source: str
    verification_state: str
    accepted: bool
    status: str  # "verified" | "rejected_duplicate" | "rejected_conflict" | "rejected_unverified" | "rejected_schema"
    reason: str
    is_simulated: bool


def verify_incoming_records(
    records: list[dict[str, Any]],
    known_tx_timesteps: dict[int, int],
    existing_ledger_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validate identifier, schema, timestamp, duplicate, conflict, and provenance rules.

    Guarantees invalid, duplicate, conflicting, or unverified records NEVER modify the trusted graph.
    """
    state_col = (
        "provenance_state"
        if "provenance_state" in existing_ledger_df.columns
        else "state"
    )
    existing_obs_edges: set[str] = set()
    existing_states: dict[str, tuple[str, int]] = {}
    if len(existing_ledger_df) > 0:
        for row in existing_ledger_df[
            ["edge_id", state_col, "timestep"]
        ].to_dict(orient="records"):
            eid = str(row["edge_id"])
            st = str(row[state_col])
            ts = int(row["timestep"])
            existing_states[eid] = (st, ts)
            if st == "observed":
                existing_obs_edges.add(eid)

    outcomes: list[VerificationOutcome] = []
    accepted_records: list[CandidateEdgeRecord] = []
    seen_in_batch: dict[str, tuple[int, str]] = {}

    for raw in records:
        # 1. Schema & identifier type validation
        try:
            src_tx = int(raw["src_tx_id"])
            dst_tx = int(raw["dst_tx_id"])
            ts = int(raw["timestep"])
            source = str(raw.get("source", "")).strip()
            ver_state = str(raw.get("verification_state", "")).strip().lower()
            reason = str(raw.get("reason", "Simulated evidence submission")).strip()
            is_sim = bool(raw.get("is_simulated", True))
        except (KeyError, TypeError, ValueError) as exc:
            outcomes.append(
                VerificationOutcome(
                    edge_id=f"{raw.get('src_tx_id', '?')}->{raw.get('dst_tx_id', '?')}",
                    src_tx_id=-1,
                    dst_tx_id=-1,
                    timestep=-1,
                    source=str(raw.get("source", "")),
                    verification_state=str(raw.get("verification_state", "")),
                    accepted=False,
                    status="rejected_schema",
                    reason=f"Invalid record schema/identifier type: {exc}",
                    is_simulated=True,
                )
            )
            continue

        eid = f"{src_tx}->{dst_tx}"

        if src_tx == dst_tx or src_tx < 0 or dst_tx < 0 or ts <= 0 or not source:
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_schema",
                    reason="Failed schema checks (non-negative distinct tx_ids, positive timestep, non-empty source required).",
                    is_simulated=is_sim,
                )
            )
            continue

        # 2. Endpoint existence & timestamp consistency validation
        if src_tx not in known_tx_timesteps or dst_tx not in known_tx_timesteps:
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_conflict",
                    reason="Endpoint transaction ID not present in trusted graph node registry.",
                    is_simulated=is_sim,
                )
            )
            continue

        expected_min_ts = max(known_tx_timesteps[src_tx], known_tx_timesteps[dst_tx])
        if ts < expected_min_ts:
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_conflict",
                    reason=(
                        f"Temporal inconsistency: submitted timestep t{ts} precedes endpoint "
                        f"transaction timestep t{expected_min_ts}."
                    ),
                    is_simulated=is_sim,
                )
            )
            continue

        if known_tx_timesteps[src_tx] > known_tx_timesteps[dst_tx]:
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_conflict",
                    reason=(
                        f"Temporal order violation: source tx t{known_tx_timesteps[src_tx]} > "
                        f"target tx t{known_tx_timesteps[dst_tx]}."
                    ),
                    is_simulated=is_sim,
                )
            )
            continue

        # 3. Conflict / duplicate checks within batch and trusted graph
        if eid in seen_in_batch:
            prev_ts, prev_ver = seen_in_batch[eid]
            is_conflict = (prev_ts != ts) or (prev_ver != ver_state)
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_conflict" if is_conflict else "rejected_duplicate",
                    reason=(
                        "Conflicting attribute metadata for edge within submission batch."
                        if is_conflict
                        else "Duplicate edge submission within the same batch."
                    ),
                    is_simulated=is_sim,
                )
            )
            continue
        seen_in_batch[eid] = (ts, ver_state)

        if eid in existing_obs_edges:
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_duplicate",
                    reason="Edge is already observed and verified in the trusted graph.",
                    is_simulated=is_sim,
                )
            )
            continue

        if eid in existing_states and existing_states[eid][1] != ts:
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_conflict",
                    reason=(
                        f"Conflicting timestep t{ts} against known provenance slot "
                        f"t{existing_states[eid][1]}."
                    ),
                    is_simulated=is_sim,
                )
            )
            continue

        # 4. Provenance verification gate
        if ver_state not in ("verified", "oracle_confirmed"):
            outcomes.append(
                VerificationOutcome(
                    edge_id=eid,
                    src_tx_id=src_tx,
                    dst_tx_id=dst_tx,
                    timestep=ts,
                    source=source,
                    verification_state=ver_state,
                    accepted=False,
                    status="rejected_unverified",
                    reason=(
                        f"Rejected: verification_state='{ver_state}' does not meet trusted "
                        "graph provenance verification criteria."
                    ),
                    is_simulated=is_sim,
                )
            )
            continue

        # Accepted!
        cand = CandidateEdgeRecord(
            src_tx_id=src_tx,
            dst_tx_id=dst_tx,
            timestep=ts,
            source=source,
            verification_state="verified",
            reason=reason or "Verified incremental evidence record",
            is_simulated=is_sim,
        )
        accepted_records.append(cand)
        outcomes.append(
            VerificationOutcome(
                edge_id=eid,
                src_tx_id=src_tx,
                dst_tx_id=dst_tx,
                timestep=ts,
                source=source,
                verification_state="verified",
                accepted=True,
                status="verified",
                reason="Verified: passed schema, consistency, duplicate, and provenance checks.",
                is_simulated=is_sim,
            )
        )

    return {
        "total_submitted": len(records),
        "accepted_count": len(accepted_records),
        "rejected_count": len(records) - len(accepted_records),
        "accepted_records": accepted_records,
        "outcomes": [asdict(o) for o in outcomes],
    }
