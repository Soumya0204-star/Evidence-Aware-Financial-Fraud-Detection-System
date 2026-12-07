"""Execute Phase 9 verified incremental vs. full graph recomputation benchmarks."""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.incremental_update.pipeline import run_phase9_benchmark_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 9 incremental graph update benchmarks.")
    parser.add_argument(
        "--model-key",
        default="gat",
        choices=["gat", "graphsage"],
        help="Phase 4 GNN model to benchmark.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    report = run_phase9_benchmark_pipeline(model_key=args.model_key)
    print(
        json.dumps(
            {
                "model_key": report["model_key"],
                "benchmark_rows_count": len(report["benchmark_rows"]),
                "benchmark_rows": report["benchmark_rows"],
                "total_pipeline_seconds": report["total_pipeline_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
