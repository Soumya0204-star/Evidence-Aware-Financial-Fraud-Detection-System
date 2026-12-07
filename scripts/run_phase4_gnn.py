"""Reproducible CLI runner for Phase 4 GraphSAGE & GAT fraud detection."""

import argparse
import json
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.models import (  # noqa: E402
    ModelPipelineError,
    get_gnn_status,
    load_phase4_config,
    run_phase4_gnn_pipeline,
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
        description="Train, tune (val-only), and evaluate Phase 4 GraphSAGE & GAT models."
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Check Phase 4 GNN checkpoint & artifact readiness without training.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress INFO progress logs.",
    )
    args = parser.parse_args()

    _configure_logging(quiet=args.quiet)
    cfg = load_phase4_config()

    if args.status_only:
        print(json.dumps(get_gnn_status(cfg), indent=2))
        return 0

    try:
        report = run_phase4_gnn_pipeline(cfg)
    except ModelPipelineError as exc:
        print(f"[ERROR] Phase 4 GNN pipeline failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report["comparison_table"], indent=2))
    print(f"\nSummary: {report['comparison_summary']}")
    print(f"GNN report written to: {cfg.reports_dir / 'gnn_evaluation_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
