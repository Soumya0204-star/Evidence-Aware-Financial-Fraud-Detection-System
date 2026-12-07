"""Static Matplotlib diagnostics for Phase 10 drift timeline, adaptation, and cold-start evaluation."""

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


def generate_drift_and_cold_start_figures(
    timeline: list[dict[str, Any]],
    adaptation_strategies: list[dict[str, Any]],
    cold_start_tier_eval: dict[str, dict[str, Any]],
    figures_dir: Path,
) -> dict[str, str]:
    """Generate temporal drift timeline, adaptation overhead/PR-AUC, and cold-start tier PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}

    if timeline:
        ts = [r["timestep"] for r in timeline]
        ks = [r["feature_mean_ks"] for r in timeline]
        deg = [r["mean_degree"] for r in timeline]
        illicit = [r["empirical_illicit_rate"] if r["empirical_illicit_rate"] is not None else np.nan for r in timeline]

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
        ax1.plot(ts, ks, marker="o", markersize=3, color="#2563eb", linewidth=1.8, label="Mean Feature KS vs Train")
        adwin_f = [r["timestep"] for r in timeline if r["adwin_feature_alert"]]
        if adwin_f:
            ax1.scatter(adwin_f, [ks[ts.index(t)] for t in adwin_f], color="#dc2626", zorder=5, label="ADWIN Alert")
        ax1.set_ylabel("Feature KS")
        ax1.set_title("Chronological Feature Shift, Structural Degree, and Empirical Illicit Rate (t1–t49)")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8)

        ax2.plot(ts, deg, marker="s", markersize=3, color="#059669", linewidth=1.8, label="Mean Node Degree")
        adwin_s = [r["timestep"] for r in timeline if r["adwin_structure_alert"]]
        if adwin_s:
            ax2.scatter(adwin_s, [deg[ts.index(t)] for t in adwin_s], color="#dc2626", zorder=5, label="ADWIN Alert")
        ax2.set_ylabel("Mean Degree")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8)

        ax3.plot(ts, illicit, marker="^", markersize=3, color="#d97706", linewidth=1.8, label="Empirical Illicit Rate")
        ax3.axvline(43, linestyle="--", color="#64748b", label="Held-Out Test Boundary (t43)")
        ax3.set_xlabel("Timestep t")
        ax3.set_ylabel("Illicit Rate")
        ax3.grid(True, linestyle="--", alpha=0.35)
        ax3.legend(fontsize=8)

        fig.tight_layout()
        p1 = figures_dir / "drift_temporal_timeline.png"
        _save_fig_atomically(fig, p1)
        outputs["temporal_timeline"] = str(p1)

    if adaptation_strategies:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
        names = [s["strategy_key"].replace("_", "\n") for s in adaptation_strategies]
        pr_aucs = [s["test_pr_auc"] for s in adaptation_strategies]
        overheads = [s["overhead_seconds"] for s in adaptation_strategies]

        ax1.bar(names, pr_aucs, color="#4f46e5")
        ax1.set_title("Post-Drift Held-Out Test PR-AUC by Adaptation Strategy")
        ax1.set_ylabel("Test PR-AUC")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)

        ax2.bar(names, overheads, color="#d97706")
        ax2.set_title("Total Adaptation Compute Overhead (Seconds)")
        ax2.set_ylabel("Seconds")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

        fig.suptitle("Phase 10 Adaptation Strategy Comparison", fontsize=12)
        fig.tight_layout()
        p2 = figures_dir / "drift_adaptation_comparison.png"
        _save_fig_atomically(fig, p2)
        outputs["adaptation_comparison"] = str(p2)

    if cold_start_tier_eval:
        tiers = ["zero_history", "low_history", "established"]
        model_keys = list(
            next(
                (v["models"].keys() for v in cold_start_tier_eval.values() if v.get("models")),
                [],
            )
        )
        if model_keys:
            fig, ax = plt.subplots(figsize=(9.5, 4.8))
            x = np.arange(len(tiers))
            width = 0.8 / max(1, len(model_keys))
            colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
            for idx, m_key in enumerate(model_keys):
                vals = [
                    cold_start_tier_eval[t].get("models", {}).get(m_key, {}).get("pr_auc", 0.0)
                    for t in tiers
                ]
                ax.bar(
                    x + (idx - (len(model_keys) - 1) / 2.0) * width,
                    vals,
                    width=width,
                    label=m_key,
                    color=colors[idx % len(colors)],
                )
            ax.set_xticks(x)
            ax.set_xticklabels(["Zero History (deg=0)", "Low History (deg=1)", "Established (deg>=2)"])
            ax.set_ylabel("Held-Out Test PR-AUC")
            ax.set_title("Cold-Start vs. Established Node Performance Across Models")
            ax.grid(True, axis="y", linestyle="--", alpha=0.35)
            ax.legend(fontsize=8)
            fig.tight_layout()
            p3 = figures_dir / "cold_start_tier_comparison.png"
            _save_fig_atomically(fig, p3)
            outputs["cold_start_comparison"] = str(p3)

    return outputs
