"""Execute Phase 11 evidence-aware investigation prioritisation and feedback evaluation."""

import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_engine.investigations.pipeline import run_phase11_prioritisation_pipeline


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    report = run_phase11_prioritisation_pipeline()
    print(
        json.dumps(
            {
                "total_cases": report["total_cases"],
                "exposure_supported": report["exposure_supported"],
                "action_counts": report["action_counts"],
                "ranking_rows": report["ranking_evaluation"]["rows"],
                "feedback_experiment": report["feedback_experiment"],
                "total_pipeline_seconds": report["total_pipeline_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
