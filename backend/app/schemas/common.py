"""Shared API response and error schemas."""

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Structured error payload returned by API exception handlers."""

    code: str = Field(..., description="Machine-readable error identifier")
    message: str = Field(..., description="Human-readable error description")
    details: str | None = Field(default=None, description="Optional diagnostic detail")

