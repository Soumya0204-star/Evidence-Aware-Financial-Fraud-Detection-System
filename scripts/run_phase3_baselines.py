"""Reproducible CLI runner for Phase 3 conventional ML fraud baselines."""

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
    get_baseline_status,
    load_phase3_config,
    run_phase3_baseline_pipeline,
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
        description="Train, tune (val-only), and evaluate Phase 3 conventional ML fraud baselines."
    )
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="Only check Phase 3 baseline training status.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress INFO progress logs.",
    )
    args = parser.parse_args()

    _configure_logging(quiet=args.quiet)
    cfg = load_phase3_config()

    if args.status_only:
        print(json.dumps(get_baseline_status(cfg), indent=2))
        return 0

    try:
        report = run_phase3_baseline_pipeline(cfg)
    except ModelPipelineError as exc:
        print(f"[ERROR] Phase 3 baseline pipeline failed: {exc}", file=sys.stderr)
        return 1

    comparison = [
        {
            "model": m["display_name"],
            "val_pr_auc": m["validation_metrics"]["pr_auc"],
            "threshold": m["selected_threshold"],
            "test_precision": m["test_metrics"]["precision"],
            "test_recall": m["test_metrics"]["recall"],
            "test_f1": m["test_metrics"]["f1"],
            "test_pr_auc": m["test_metrics"]["pr_auc"],
            "test_roc_auc": m["test_metrics"]["roc_auc"],
            "test_accuracy": m["test_metrics"]["accuracy"],
            "train_seconds": m["resource_usage"]["tuning_and_training_seconds"],
        }
        for m in report["models"]
    ]
    print(json.dumps(comparison, indent=2))
    print(f"\nEvaluation report written to: {cfg.reports_dir / 'baseline_evaluation_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
