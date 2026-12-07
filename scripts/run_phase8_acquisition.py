"""Execute Phase 8 provenance-aware selective evidence acquisition benchmarks and ablations."""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.acquisition.pipeline import run_phase8_acquisition_experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 acquisition benchmarks.")
    parser.add_argument(
        "--model-key",
        default="gat",
        choices=["gat", "graphsage"],
        help="Phase 4 GNN model to use for recalculating predictions.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    report = run_phase8_acquisition_experiments(model_key=args.model_key)
    print(
        json.dumps(
            {
                "model_key": report["model_key"],
                "total_candidates_evaluated": report["total_candidates_evaluated"],
                "baseline_metrics": report["baseline_metrics"],
                "strategy_comparison_count": len(report["strategy_comparison"]),
                "ablation_count": len(report["ablation_results"]),
                "total_pipeline_seconds": report["total_pipeline_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
