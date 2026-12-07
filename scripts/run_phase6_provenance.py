"""Execute Phase 6 partial observability simulation and GNN degradation benchmark."""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.provenance.pipeline import run_phase6_provenance_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 partial observability pipeline.")
    parser.add_argument(
        "--mechanism",
        default=None,
        choices=["random", "temporal_delay", "selective_regional"],
        help="Active missingness mechanism for persisted observed graph & ledger.",
    )
    parser.add_argument(
        "--missing-rate",
        type=float,
        default=None,
        help="Active missingness fraction (0.0 - 0.90) for persisted observed graph.",
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip multi-rate benchmark sweep and update only the active scenario.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    report = run_phase6_provenance_pipeline(
        mechanism=args.mechanism,
        missing_rate=args.missing_rate,
        run_benchmark=not args.skip_benchmark,
    )
    print(
        json.dumps(
            {
                "active_scenario": report["active_scenario"],
                "models_evaluated": report.get("benchmark", {}).get("models_evaluated", []),
                "conditions_count": len(report.get("benchmark", {}).get("conditions", [])),
                "total_pipeline_seconds": report["total_pipeline_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
