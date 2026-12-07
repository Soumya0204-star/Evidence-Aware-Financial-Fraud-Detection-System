"""Pydantic schemas for dataset status, audit reports, data dictionary, and transactions."""

from typing import Any

from pydantic import BaseModel, Field


class RawFileInfoSchema(BaseModel):
    role: str
    expected_filename: str
    exists: bool
    path: str | None = None
    size_bytes: int | None = None
    modified_at: str | None = None


class RawDiscoverySchema(BaseModel):
    raw_dir: str
    all_present: bool
    missing_roles: list[str]
    files: dict[str, RawFileInfoSchema]


class DatasetStatusResponse(BaseModel):
    dataset_name: str
    raw_files: RawDiscoverySchema
    processed_available: bool
    data_dictionary_available: bool
    audit_report_available: bool
    artifacts: dict[str, str | None]


class IngestionTriggerResponse(BaseModel):
    status: str
    message: str
    audit: dict[str, Any]


class DatasetAuditResponse(BaseModel):
    available: bool
    audit: dict[str, Any] | None = None


class DataDictionaryResponse(BaseModel):
    available: bool
    dictionary: dict[str, Any] | None = None


class TransactionItemSchema(BaseModel):
    tx_id: int
    timestep: int
    split: str
    label: str
    is_labeled: bool
    sample_features: dict[str, float] = Field(default_factory=dict)


class TransactionSearchResponse(BaseModel):
    available: bool
    total_matching: int
    limit: int
    offset: int
    items: list[TransactionItemSchema]
