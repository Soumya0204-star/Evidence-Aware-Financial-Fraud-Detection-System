"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Typed application settings backed by environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE) if DEFAULT_ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(
        default="Evidence-Aware Financial Fraud Detection System",
        alias="APP_NAME",
    )
    app_env: str = Field(default="development", alias="APP_ENV")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    api_v1_prefix: str = Field(default="/api/v1", alias="API_V1_PREFIX")
    cors_origins: str | list[str] = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        alias="CORS_ORIGINS",
    )

    database_url: str = Field(
        default="postgresql+psycopg://fraud_user:change_me_local_dev_password@localhost:5432/fraud_detection",
        alias="DATABASE_URL",
    )
    db_pool_size: int = Field(default=5, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, alias="DB_MAX_OVERFLOW")
    db_connect_timeout: int = Field(default=3, alias="DB_CONNECT_TIMEOUT")

    @field_validator("api_v1_prefix")
    @classmethod
    def _normalize_prefix(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        return cleaned.rstrip("/") or "/api/v1"

    @property
    def cors_origins_list(self) -> list[str]:
        """Return CORS origins as a normalized list of URLs."""
        if isinstance(self.cors_origins, list):
            return [origin.strip() for origin in self.cors_origins if origin.strip()]
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def masked_database_url(self) -> str:
        """Return database URL with password masked for safe logging/status output."""
        return mask_database_url(self.database_url)


def mask_database_url(url: str) -> str:
    """Mask any password component in a SQLAlchemy database URL."""
    try:
        parts = urlsplit(url)
        if not parts.password:
            return url
        username = parts.username or ""
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
        netloc = f"{username}:***@{host}{port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        return "***"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def validate_database_url(url: Any) -> str:
    """Ensure database URL is a non-empty string."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("DATABASE_URL must be a non-empty connection string.")
    return url.strip()

