"""Execute Phase 7 evidence reliability assessment, calibration, and controlled experiments."""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.reliability.pipeline import run_phase7_reliability_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 evidence reliability pipeline.")
    parser.add_argument(
        "--model-key",
        default="gat",
        choices=["gat", "graphsage"],
        help="Phase 4 GNN model checkpoint to assess.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    report = run_phase7_reliability_pipeline(model_key=args.model_key)
    print(
        json.dumps(
            {
                "model_key": report["model_key"],
                "summary": report["summary"],
                "overall_calibration": {
                    k: v
                    for k, v in report["calibration"]["overall"].items()
                    if k != "bins"
                },
                "explanation_stability": report["explanation_stability"],
                "total_pipeline_seconds": report["total_pipeline_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
