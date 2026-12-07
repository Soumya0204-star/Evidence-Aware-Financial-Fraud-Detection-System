"""Static Matplotlib diagnostics for Phase 7 reliability, calibration, and missingness sensitivity."""

import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig_atomically(fig: plt.Figure, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.png")
    fig.savefig(tmp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp, target)


def generate_reliability_figures(
    report: dict[str, Any],
    node_sample_df: Any,
    figures_dir: Path,
) -> dict[str, str]:
    """Generate reliability-vs-probability scatter, calibration curve, and missingness comparison PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    # 1. Fraud Probability vs. Evidence Reliability Scatter (illustrating Risk != Reliability)
    if len(node_sample_df) > 0:
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        colors = {
            "high_risk_high_reliability": "#dc2626",
            "high_risk_low_reliability": "#d97706",
            "low_risk_high_reliability": "#059669",
            "low_risk_low_reliability": "#64748b",
        }
        labels = {
            "high_risk_high_reliability": "High Risk / High Reliability",
            "high_risk_low_reliability": "High Risk / Low Reliability (Verify)",
            "low_risk_high_reliability": "Low Risk / High Reliability",
            "low_risk_low_reliability": "Low Risk / Low Reliability (Blind Spot)",
        }
        for quad, color in colors.items():
            sub = node_sample_df[node_sample_df["risk_reliability_quadrant"] == quad]
            if len(sub) > 0:
                ax.scatter(
                    sub["fraud_probability"],
                    sub["evidence_reliability_score"],
                    c=color,
                    label=f"{labels[quad]} ({len(sub)})",
                    alpha=0.55,
                    s=16,
                )
        ax.axhline(0.55, linestyle="--", color="#475569", linewidth=1.0)
        thr = float(report.get("model_threshold", 0.50))
        ax.axvline(thr, linestyle="--", color="#475569", linewidth=1.0)
        ax.set_title("Fraud Risk Probability vs. Evidence Reliability (Decoupled)")
        ax.set_xlabel("GNN Fraud Probability p")
        ax.set_ylabel("Evidence Reliability Score R")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="lower left")
        p1 = figures_dir / "reliability_vs_risk_scatter.png"
        _save_fig_atomically(fig, p1)
        outputs["risk_vs_reliability"] = str(p1)

    # 2. Reliability Calibration Diagram (Overall vs High Reliability vs Low Reliability)
    cal = report.get("calibration", {})
    overall_bins = cal.get("overall", {}).get("bins", [])
    if overall_bins:
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", label="Perfect Calibration")
        for key, label, color, marker in (
            ("overall", "All Test Labeled", "#2563eb", "o"),
            ("high_reliability", "High Reliability (R >= 0.75)", "#059669", "s"),
            ("low_reliability", "Low Reliability (R < 0.50)", "#dc2626", "^"),
        ):
            bins = [
                b for b in cal.get(key, {}).get("bins", [])
                if b.get("count", 0) > 0 and b.get("empirical_illicit_rate") is not None
            ]
            if bins:
                xs = [b["mean_predicted_prob"] for b in bins]
                ys = [b["empirical_illicit_rate"] for b in bins]
                ax.plot(xs, ys, label=f"{label} (ECE={cal[key]['ece']:.4f})", color=color, marker=marker, linewidth=2)

        ax.set_title("Model Calibration Curve Stratified by Evidence Reliability")
        ax.set_xlabel("Mean Predicted Fraud Probability")
        ax.set_ylabel("Empirical Illicit Fraction")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        p2 = figures_dir / "reliability_calibration_curve.png"
        _save_fig_atomically(fig, p2)
        outputs["calibration_curve"] = str(p2)

    # 3. Controlled Missingness Comparison Across Rates (5%, 10%, 20%, 40%)
    sweep = report.get("missingness_comparison", [])
    if sweep:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
        pcts = [row["missing_pct"] for row in sweep]
        mean_r = [row["mean_reliability"] for row in sweep]
        mean_cov = [row["mean_coverage"] for row in sweep]
        mean_stab = [row["mean_stability"] for row in sweep]
        brier = [row["brier_score"] for row in sweep]
        ece = [row["ece"] for row in sweep]

        ax1.plot(pcts, mean_r, marker="o", color="#4f46e5", linewidth=2, label="Mean Reliability R")
        ax1.plot(pcts, mean_cov, marker="s", color="#059669", linewidth=2, label="Mean Coverage C")
        ax1.plot(pcts, mean_stab, marker="^", color="#d97706", linewidth=2, label="Mean Stability S")
        ax1.set_title("Evidence Reliability Components vs. Missingness")
        ax1.set_xlabel("Simulated Missingness (%)")
        ax1.set_ylabel("Score [0 - 1]")
        ax1.set_xticks(pcts)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8)

        ax2.plot(pcts, brier, marker="o", color="#dc2626", linewidth=2, label="Brier Score")
        ax2.plot(pcts, ece, marker="s", color="#0284c7", linewidth=2, label="ECE")
        ax2.set_title("Test Calibration Error vs. Missingness")
        ax2.set_xlabel("Simulated Missingness (%)")
        ax2.set_ylabel("Error (Lower is Better)")
        ax2.set_xticks(pcts)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8)

        fig.suptitle("Controlled Missingness Experiments (Phase 7 Validation)", fontsize=12)
        fig.tight_layout()
        p3 = figures_dir / "reliability_missingness_comparison.png"
        _save_fig_atomically(fig, p3)
        outputs["missingness_comparison"] = str(p3)

    return outputs
