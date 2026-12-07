"""Pydantic schemas for Phase 2 temporal transaction graph APIs."""

from typing import Any

from pydantic import BaseModel, Field


class GraphStatusResponse(BaseModel):
    phase1_ready: bool
    graph_ready: bool
    snapshot_count: int
    built_at: str | None = None
    schema_info: dict[str, Any] = Field(alias="schema")
    artifacts: dict[str, str | None]

    model_config = {"populate_by_name": True}


class GraphBuildResponse(BaseModel):
    status: str
    message: str
    global_statistics: dict[str, Any]
    snapshot_count: int


class GraphStatisticsResponse(BaseModel):
    available: bool
    statistics: dict[str, Any] | None = None


class GraphNodeSchema(BaseModel):
    tx_id: int
    timestep: int
    split: str
    label: str
    is_labeled: bool
    in_degree: int
    out_degree: int
    is_center: bool = False


class GraphEdgeSchema(BaseModel):
    id: str
    source: int
    target: int
    src_timestep: int
    dst_timestep: int
    effective_timestep: int
    is_cross_timestep: bool


class GraphSubgraphResponse(BaseModel):
    mode: str
    node_count: int
    edge_count: int
    truncated: bool
    nodes: list[GraphNodeSchema]
    edges: list[GraphEdgeSchema]
    center_tx_id: int | None = None
    hops: int | None = None
    max_timestep: int | None = None
    timestep: int | None = None
    seed_tx_id: int | None = None
    total_snapshot_nodes: int | None = None
    snapshot_summary: dict[str, Any] | None = None


class SampleSeedNodeSchema(BaseModel):
    tx_id: int
    timestep: int
    split: str
    label: str
    total_degree: int


class SampleSeedNodesResponse(BaseModel):
    available: bool
    seeds: list[SampleSeedNodeSchema]
