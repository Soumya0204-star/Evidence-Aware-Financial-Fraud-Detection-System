"""File discovery, format inspection, and safe CSV loading for Elliptic datasets."""

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import csv
from typing import Any

import pandas as pd

from ml_engine.data_ingestion.exceptions import (
    DatasetNotFoundError,
    DatasetValidationError,
)

logger = logging.getLogger(__name__)

DEFAULT_ELLIPTIC_FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edgelist": "elliptic_txs_edgelist.csv",
}


@dataclass(slots=True)
class DiscoveredFileInfo:
    """Metadata describing a single discovered (or missing) raw CSV file."""

    role: str
    expected_filename: str
    exists: bool
    path: Path | None
    size_bytes: int | None = None
    modified_at: str | None = None


@dataclass(slots=True)
class DatasetFileDiscovery:
    """Discovery summary for the three Elliptic dataset CSV files."""

    raw_dir: Path
    files: dict[str, DiscoveredFileInfo]

    @property
    def all_present(self) -> bool:
        return all(info.exists and info.path is not None for info in self.files.values())

    @property
    def missing_roles(self) -> list[str]:
        return [role for role, info in self.files.items() if not info.exists]

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_dir": str(self.raw_dir),
            "all_present": self.all_present,
            "missing_roles": self.missing_roles,
            "files": {
                role: {
                    "role": info.role,
                    "expected_filename": info.expected_filename,
                    "exists": info.exists,
                    "path": str(info.path) if info.path else None,
                    "size_bytes": info.size_bytes,
                    "modified_at": info.modified_at,
                }
                for role, info in self.files.items()
            },
        }


@dataclass(slots=True)
class TableLoadResult:
    """Loaded DataFrame paired with authoritative CSV inspection metadata."""

    role: str
    path: Path
    dataframe: pd.DataFrame
    header_detected: bool
    raw_column_names: list[str]
    row_count: int
    column_count: int


def _is_numeric_token(token: str) -> bool:
    """Return True if a string token parses cleanly as a finite float."""
    stripped = token.strip()
    if not stripped:
        return False
    try:
        float(stripped)
        return True
    except ValueError:
        return False


def locate_elliptic_files(
    raw_dir: Path,
    filenames: dict[str, str] | None = None,
) -> DatasetFileDiscovery:
    """Locate the three Elliptic CSV files inside raw_dir (case-insensitive, up to depth 2)."""
    expected = filenames or DEFAULT_ELLIPTIC_FILES
    resolved_raw = Path(raw_dir)
    candidates: dict[str, Path] = {}

    if resolved_raw.exists() and resolved_raw.is_dir():
        for path in resolved_raw.rglob("*.csv"):
            try:
                rel_depth = len(path.relative_to(resolved_raw).parts)
            except ValueError:
                continue
            if rel_depth <= 3:
                candidates.setdefault(path.name.lower(), path)

    discovered: dict[str, DiscoveredFileInfo] = {}
    for role, expected_name in expected.items():
        match = candidates.get(expected_name.lower())
        if match is not None and match.is_file():
            stat = match.stat()
            mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            discovered[role] = DiscoveredFileInfo(
                role=role,
                expected_filename=expected_name,
                exists=True,
                path=match,
                size_bytes=stat.st_size,
                modified_at=mtime,
            )
        else:
            discovered[role] = DiscoveredFileInfo(
                role=role,
                expected_filename=expected_name,
                exists=False,
                path=None,
            )

    return DatasetFileDiscovery(raw_dir=resolved_raw, files=discovered)


def detect_csv_has_header(path: Path) -> bool:
    """Inspect the first row of a CSV to determine whether a header row is present.

    In the official Elliptic Kaggle release, `elliptic_txs_features.csv` is
    headerless (every token in row 0 is numeric), whereas `classes` and
    `edgelist` carry string headers (`txId`, `class`, `txId1`, `txId2`).
    Checking the first row avoids hardcoding header assumptions.
    """
    if not path.exists():
        raise DatasetNotFoundError(f"CSV file does not exist: {path}")
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"CSV file is empty: {path.name}")

    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        try:
            first_row = next(reader)
        except StopIteration as exc:
            raise DatasetValidationError(f"CSV file has no rows: {path.name}") from exc

    if not first_row or all(cell.strip() == "" for cell in first_row):
        raise DatasetValidationError(f"CSV file first row is blank: {path.name}")

    # If every non-empty token in the first row is numeric, treat the CSV as headerless.
    non_empty = [cell for cell in first_row if cell.strip() != ""]
    if non_empty and all(_is_numeric_token(cell) for cell in non_empty):
        return False
    return True


def load_csv_with_inspection(path: Path, role: str) -> TableLoadResult:
    """Load a CSV file safely while preserving authoritative column metadata."""
    size_mb = path.stat().st_size / (1024 * 1024)
    logger.info("Inspecting and loading %s CSV: %s (%.2f MB)", role, path.name, size_mb)
    has_header = detect_csv_has_header(path)

    try:
        if has_header:
            df = pd.read_csv(path, low_memory=False)
            raw_columns = [str(col).strip() for col in df.columns]
            df.columns = raw_columns
        else:
            df = pd.read_csv(path, header=None, low_memory=False)
            raw_columns = [f"col_{idx}" for idx in range(df.shape[1])]
            df.columns = raw_columns
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(f"CSV file '{path.name}' contains no data.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetValidationError(
            f"Malformed CSV in '{path.name}': {exc}"
        ) from exc
    except Exception as exc:
        raise DatasetValidationError(
            f"Failed to read '{path.name}': {exc}"
        ) from exc

    if df.shape[0] == 0:
        raise DatasetValidationError(
            f"CSV file '{path.name}' contains a header but zero data rows."
        )
    if df.shape[1] < 2:
        raise DatasetValidationError(
            f"CSV file '{path.name}' has fewer than 2 columns ({df.shape[1]})."
        )

    logger.info(
        "Loaded %s: %d rows x %d columns (header_detected=%s)",
        path.name,
        int(df.shape[0]),
        int(df.shape[1]),
        has_header,
    )

    return TableLoadResult(
        role=role,
        path=path,
        dataframe=df,
        header_detected=has_header,
        raw_column_names=raw_columns,
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
    )


def load_raw_elliptic_tables(
    discovery: DatasetFileDiscovery,
) -> dict[str, TableLoadResult]:
    """Load all three required Elliptic tables after verifying they exist."""
    if not discovery.all_present:
        missing = ", ".join(
            f"{role} ({discovery.files[role].expected_filename})"
            for role in discovery.missing_roles
        )
        raise DatasetNotFoundError(
            f"Missing required dataset files in '{discovery.raw_dir}': {missing}"
        )

    loaded: dict[str, TableLoadResult] = {}
    for role, info in discovery.files.items():
        assert info.path is not None
        loaded[role] = load_csv_with_inspection(info.path, role=role)
    return loaded
