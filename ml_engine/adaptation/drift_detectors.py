"""Streaming drift detectors (ADWIN, Page-Hinkley), PSI/KS covariate & graph structure monitors."""

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, f1_score
from torch_geometric.data import Data

DRIFT_SIGNAL_LIMITATIONS: list[str] = [
    "Covariate shift (P(X) or graph degree change) does NOT automatically prove fraud patterns (P(Y|X) concept drift) changed.",
    "Real ground-truth fraud labels arrive with significant operational delay, so unsupervised detectors cannot distinguish adversarial evasion from benign market spikes without delayed label validation.",
    "Sequential tests (ADWIN, Page-Hinkley) trade false-alarm rate against detection latency; short-lived seasonal bursts can trigger unnecessary retraining.",
    "Elliptic lacks persistent cross-time user/account IDs (nodes are transactions within timesteps), so graph cold-start reflects sparse neighborhood links at transaction time rather than multi-month account tenure.",
]


class PageHinkleyDetector:
    """Two-sided Page-Hinkley sequential change-point detector."""

    def __init__(
        self,
        delta: float = 0.01,
        threshold: float = 0.25,
        min_instances: int = 8,
    ) -> None:
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.min_instances = int(min_instances)
        self.n = 0
        self.mean = 0.0
        self.cum_pos = 0.0
        self.min_pos = 0.0
        self.cum_neg = 0.0
        self.max_neg = 0.0

    def update(self, value: float) -> bool:
        self.n += 1
        self.mean += (value - self.mean) / self.n
        self.cum_pos += value - self.mean - self.delta
        self.cum_neg += value - self.mean + self.delta
        self.min_pos = min(self.min_pos, self.cum_pos)
        self.max_neg = max(self.max_neg, self.cum_neg)

        if self.n < self.min_instances:
            return False

        up_stat = self.cum_pos - self.min_pos
        down_stat = self.max_neg - self.cum_neg
        if up_stat > self.threshold or down_stat > self.threshold:
            # Reset statistics after detection to track subsequent drift regimes
            self.n = 0
            self.mean = 0.0
            self.cum_pos = 0.0
            self.min_pos = 0.0
            self.cum_neg = 0.0
            self.max_neg = 0.0
            return True
        return False


class ADWINDetector:
    """Adaptive Windowing (ADWIN) detector using Hoeffding bound across window splits."""

    def __init__(self, delta: float = 0.05, min_window: int = 8, max_window: int = 30) -> None:
        self.delta = float(delta)
        self.min_window = int(min_window)
        self.max_window = int(max_window)
        self.window: list[float] = []

    def update(self, value: float) -> bool:
        self.window.append(float(value))
        if len(self.window) > self.max_window:
            self.window.pop(0)

        n = len(self.window)
        if n < self.min_window:
            return False

        arr = np.asarray(self.window, dtype=np.float64)
        # Scale variance empirically so Hoeffding bound adapts to metric range
        val_range = max(float(np.max(arr) - np.min(arr)), 1e-6)
        norm_arr = (arr - np.min(arr)) / val_range
        prefix_sum = np.cumsum(norm_arr)
        total = float(prefix_sum[-1])

        for split_idx in range(3, n - 2):
            n0 = float(split_idx)
            n1 = float(n - split_idx)
            mu0 = float(prefix_sum[split_idx - 1]) / n0
            mu1 = (total - float(prefix_sum[split_idx - 1])) / n1
            m_harm = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps = math.sqrt((1.0 / (2.0 * m_harm)) * math.log(4.0 * n / self.delta))
            if abs(mu0 - mu1) >= eps:
                # Shrink older sub-window upon confirmed shift
                self.window = self.window[split_idx:]
                return True
        return False


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and target distributions."""
    if expected.size < 5 or actual.size < 5:
        return 0.0
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if edges.size < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, expected.size), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, actual.size), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_temporal_drift_timeline(
    data: Data,
    probs: np.ndarray | None = None,
    probs_xgb: np.ndarray | None = None,
    gat_threshold: float = 0.50,
    xgb_threshold: float = 0.50,
    adwin_delta: float = 0.05,
    ph_delta: float = 0.01,
    ph_lambda: float = 0.25,
) -> dict[str, Any]:
    """Compute per-timestep feature, graph-structure, and concept drift series with ADWIN & Page-Hinkley alerts."""
    timesteps = data.timestep.numpy().astype(np.int64)
    y_np = data.y.numpy().astype(np.int64)
    train_mask = data.train_mask.numpy().astype(bool)
    x_np = data.x.numpy().astype(np.float64)

    edge_np = data.edge_index.numpy()
    num_nodes = int(data.num_nodes)
    deg = np.zeros(num_nodes, dtype=np.int64)
    if edge_np.shape[1] > 0:
        deg = np.bincount(edge_np[0], minlength=num_nodes) + np.bincount(
            edge_np[1], minlength=num_nodes
        )

    # Reference baseline distribution (training split t1-t34) for PSI / KS covariate checks
    ref_x = x_np[train_mask]
    ref_l2 = np.linalg.norm(ref_x, axis=1)
    # Also track first 3 features (represent local Elliptic activity dimensions)
    probe_cols = [c for c in range(min(3, x_np.shape[1]))]

    adwin_feat = ADWINDetector(delta=adwin_delta)
    ph_feat = PageHinkleyDetector(delta=ph_delta, threshold=ph_lambda)
    adwin_struct = ADWINDetector(delta=adwin_delta)
    ph_struct = PageHinkleyDetector(delta=ph_delta, threshold=ph_lambda)
    adwin_concept = ADWINDetector(delta=adwin_delta, min_window=6)
    ph_concept = PageHinkleyDetector(delta=ph_delta, threshold=0.10, min_instances=6)

    unique_ts = sorted(int(t) for t in np.unique(timesteps).tolist())
    timeline: list[dict[str, Any]] = []
    adwin_feature_alerts: list[int] = []
    ph_feature_alerts: list[int] = []
    adwin_structure_alerts: list[int] = []
    ph_structure_alerts: list[int] = []
    adwin_concept_alerts: list[int] = []
    ph_concept_alerts: list[int] = []

    for t in unique_ts:
        mask_t = timesteps == t
        idx_t = np.nonzero(mask_t)[0]
        n_t = int(idx_t.size)

        # Feature covariate shift: PSI on L2 norm + mean KS across top 3 features
        cur_l2 = np.linalg.norm(x_np[idx_t], axis=1)
        psi_l2 = compute_psi(ref_l2, cur_l2)
        ks_vals = [float(ks_2samp(ref_x[:, c], x_np[idx_t, c]).statistic) for c in probe_cols]
        mean_ks = float(np.mean(ks_vals)) if ks_vals else 0.0

        # Graph structural metrics within timestep t
        deg_t = deg[idx_t]
        mean_deg = float(np.mean(deg_t)) if n_t > 0 else 0.0
        cold_share = float(np.mean(deg_t <= 1)) if n_t > 0 else 0.0
        split_name = (
            "train"
            if bool(np.all(data.train_mask.numpy()[idx_t]))
            else ("val" if bool(np.all(data.val_mask.numpy()[idx_t])) else "test")
        )

        # Delayed labeled performance & illicit prevalence (for post-hoc concept drift tracking)
        y_t = y_np[idx_t]
        labeled_t = y_t >= 0
        labeled_count = int(np.sum(labeled_t))
        illicit_rate = float(np.mean(y_t[labeled_t] == 1)) if labeled_count > 0 else None

        mean_prob_t = float(np.mean(probs[idx_t])) if probs is not None and n_t > 0 else None
        pred_illicit_rate = (
            float(np.mean(probs[idx_t] >= gat_threshold)) if probs is not None and n_t > 0 else None
        )

        gat_pr_auc_t: float | None = None
        gat_f1_t: float | None = None
        xgb_pr_auc_t: float | None = None
        if labeled_count > 0:
            y_lab = y_t[labeled_t]
            has_both = len(np.unique(y_lab)) >= 2
            if probs is not None:
                p_gat_lab = probs[idx_t][labeled_t]
                if has_both:
                    gat_pr_auc_t = round(float(average_precision_score(y_lab, p_gat_lab)), 4)
                gat_f1_t = round(
                    float(f1_score(y_lab, (p_gat_lab >= gat_threshold).astype(int), zero_division=0)),
                    4,
                )
            if probs_xgb is not None and has_both:
                p_xgb_lab = probs_xgb[idx_t][labeled_t]
                xgb_pr_auc_t = round(float(average_precision_score(y_lab, p_xgb_lab)), 4)

        a_f = adwin_feat.update(mean_ks)
        p_f = ph_feat.update(mean_ks)
        a_s = adwin_struct.update(mean_deg)
        p_s = ph_struct.update(mean_deg)

        a_c = False
        p_c = False
        if illicit_rate is not None:
            a_c = adwin_concept.update(illicit_rate)
            p_c = ph_concept.update(illicit_rate)

        if a_f:
            adwin_feature_alerts.append(t)
        if p_f:
            ph_feature_alerts.append(t)
        if a_s:
            adwin_structure_alerts.append(t)
        if p_s:
            ph_structure_alerts.append(t)
        if a_c:
            adwin_concept_alerts.append(t)
        if p_c:
            ph_concept_alerts.append(t)

        timeline.append(
            {
                "timestep": t,
                "split": split_name,
                "node_count": n_t,
                "mean_degree": round(mean_deg, 4),
                "cold_start_share": round(cold_share, 4),
                "feature_psi_l2": round(psi_l2, 4),
                "feature_mean_ks": round(mean_ks, 4),
                "labeled_count": labeled_count,
                "empirical_illicit_rate": round(illicit_rate, 4) if illicit_rate is not None else None,
                "mean_predicted_prob": round(mean_prob_t, 4) if mean_prob_t is not None else None,
                "predicted_illicit_rate": round(pred_illicit_rate, 4) if pred_illicit_rate is not None else None,
                "gat_pr_auc": gat_pr_auc_t,
                "gat_f1": gat_f1_t,
                "xgb_pr_auc": xgb_pr_auc_t,
                "adwin_feature_alert": a_f,
                "ph_feature_alert": p_f,
                "adwin_structure_alert": a_s,
                "ph_structure_alert": p_s,
                "adwin_concept_alert": a_c,
                "ph_concept_alert": p_c,
            }
        )

    return {
        "timeline": timeline,
        "alerts_summary": {
            "adwin_feature_timesteps": adwin_feature_alerts,
            "ph_feature_timesteps": ph_feature_alerts,
            "adwin_structure_timesteps": adwin_structure_alerts,
            "ph_structure_timesteps": ph_structure_alerts,
            "adwin_concept_timesteps": adwin_concept_alerts,
            "ph_concept_timesteps": ph_concept_alerts,
        },
        "limitations": DRIFT_SIGNAL_LIMITATIONS,
    }
