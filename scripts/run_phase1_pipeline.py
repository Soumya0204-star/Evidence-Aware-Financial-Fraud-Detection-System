"""Reproducible CLI runner for Phase 1 Elliptic dataset ingestion & audit."""

import argparse
import json
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.data_ingestion import (  # noqa: E402
    DatasetIngestionError,
    get_dataset_status,
    load_phase1_config,
    run_phase1_pipeline,
)


def _configure_cli_logging(verbose: bool = True) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 Elliptic dataset inspection, validation, preprocessing, and audit."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional override for raw CSV directory (defaults to config paths.raw_data_dir).",
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Only check whether raw/processed dataset files exist without running ingestion.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=None,
        help="Optional CSV output chunksize (defaults to config preprocessing.csv_chunksize or 20000).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress INFO progress logs.",
    )
    args = parser.parse_args()

    _configure_cli_logging(verbose=not args.quiet)

    cfg = load_phase1_config()
    if args.raw_dir is not None:
        cfg.raw_dir = args.raw_dir
    if args.chunksize is not None:
        cfg.csv_chunksize = args.chunksize

    if args.status_only:
        print(json.dumps(get_dataset_status(cfg), indent=2))
        return 0

    try:
        audit = run_phase1_pipeline(cfg)
    except DatasetIngestionError as exc:
        print(f"[ERROR] Phase 1 ingestion failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected pipeline failure: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(audit["summary_metrics"], indent=2))
    print(f"\nAudit report written to: {cfg.reports_dir / 'dataset_audit_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
