"""Model calibration diagnostics (ECE, MCE, Brier score, reliability curve bins)."""

from typing import Any

import numpy as np


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, Brier score, and reliability diagram bins."""
    if y_true.size == 0 or y_prob.size == 0:
        return {
            "sample_count": 0,
            "brier_score": 0.0,
            "ece": 0.0,
            "mce": 0.0,
            "positive_rate": 0.0,
            "mean_predicted_prob": 0.0,
            "bins": [],
        }

    y_t = y_true.astype(np.float64)
    y_p = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    n = float(y_t.size)

    brier = float(np.mean((y_p - y_t) ** 2))
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)

    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []

    for b in range(num_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        if b == num_bins - 1:
            in_bin = (y_p >= lo) & (y_p <= hi)
        else:
            in_bin = (y_p >= lo) & (y_p < hi)

        cnt = int(np.sum(in_bin))
        if cnt > 0:
            mean_conf = float(np.mean(y_p[in_bin]))
            emp_rate = float(np.mean(y_t[in_bin]))
            gap = abs(emp_rate - mean_conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            mean_conf = round((lo + hi) / 2.0, 4)
            emp_rate = None
            gap = 0.0

        bins_out.append(
            {
                "bin_index": b,
                "bin_label": f"{lo:.1f}-{hi:.1f}",
                "bin_midpoint": round((lo + hi) / 2.0, 4),
                "count": cnt,
                "mean_predicted_prob": round(mean_conf, 4) if cnt > 0 else round((lo + hi) / 2.0, 4),
                "empirical_illicit_rate": round(emp_rate, 4) if emp_rate is not None else None,
                "calibration_gap": round(gap, 4),
            }
        )

    return {
        "sample_count": int(n),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "mce": round(mce, 5),
        "positive_rate": round(float(np.mean(y_t)), 5),
        "mean_predicted_prob": round(float(np.mean(y_p)), 5),
        "bins": bins_out,
    }
