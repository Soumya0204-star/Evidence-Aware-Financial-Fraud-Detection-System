"""Execute Phase 10 temporal drift monitoring and cold-start fraud assessment."""

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.adaptation.pipeline import run_phase10_drift_and_cold_start_pipeline


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    report = run_phase10_drift_and_cold_start_pipeline()
    print(
        json.dumps(
            {
                "alerts_summary": report["drift_analysis"]["alerts_summary"],
                "controlled_scenarios": report["controlled_drift_experiment"]["scenarios"],
                "adaptation_strategies": report["adaptation_evaluation"]["post_drift_strategies"],
                "cold_start_summary": report["cold_start_analysis"]["summary"],
                "total_pipeline_seconds": report["total_pipeline_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
