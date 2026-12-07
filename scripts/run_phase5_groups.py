"""Reproducible CLI runner for Phase 5 suspicious group and fraud-ring analysis."""

import argparse
import json
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.group_analysis import (  # noqa: E402
    GroupAnalysisError,
    get_groups_status,
    load_phase5_config,
    run_phase5_group_pipeline,
)


def _configure_logging(quiet: bool = False) -> None:
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 5 suspicious group extraction, scoring, and evaluation."
    )
    parser.add_argument("--status-only", action="store_true", help="Check Phase 5 readiness.")
    parser.add_argument("--quiet", action="store_true", help="Suppress INFO logs.")
    args = parser.parse_args()

    _configure_logging(quiet=args.quiet)
    cfg = load_phase5_config()

    if args.status_only:
        print(json.dumps(get_groups_status(cfg), indent=2))
        return 0

    try:
        report = run_phase5_group_pipeline(cfg)
    except GroupAnalysisError as exc:
        print(f"[ERROR] Phase 5 group analysis failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report["evaluation"], indent=2))
    print(f"\nReport written to: {cfg.reports_dir / 'suspicious_groups_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
