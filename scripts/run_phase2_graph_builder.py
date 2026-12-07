"""Reproducible CLI runner for Phase 2 temporal transaction graph construction."""

import argparse
import json
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.graph_builder import (  # noqa: E402
    GraphConstructionError,
    get_graph_status,
    load_phase2_config,
    run_phase2_pipeline,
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
        description="Build Phase 2 temporal NetworkX & PyTorch Geometric transaction graphs."
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Check Phase 2 graph build status without running construction.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress INFO progress logs.",
    )
    args = parser.parse_args()

    _configure_logging(quiet=args.quiet)
    cfg = load_phase2_config()

    if args.status_only:
        print(json.dumps(get_graph_status(cfg), indent=2))
        return 0

    try:
        report = run_phase2_pipeline(cfg)
    except GraphConstructionError as exc:
        print(f"[ERROR] Phase 2 graph build failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report["global_statistics"], indent=2))
    print(f"\nGraph statistics written to: {cfg.reports_dir / 'graph_statistics_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
