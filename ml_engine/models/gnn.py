"""GraphSAGE and GAT PyTorch Geometric fraud detection models and training loop."""

from dataclasses import dataclass
import logging
import os
import random
import time
from typing import Any

import numpy as np
import psutil
from sklearn.metrics import average_precision_score
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, SAGEConv
from torch_geometric.utils import to_undirected

from ml_engine.evaluation.metrics import (
    compute_classification_metrics,
    compute_downsampled_curves,
    select_optimal_threshold_on_validation,
)

logger = logging.getLogger(__name__)


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class GraphSAGEFraudNet(nn.Module):
    """2-layer GraphSAGE inductive/transductive classifier with residual feature skip."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.dropout = dropout

        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr="mean")
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.skip = nn.Linear(in_channels, hidden_channels)
        self.head = nn.Linear(hidden_channels, 1)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        h = F.relu(h + self.skip(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)


class GATFraudNet(nn.Module):
    """2-layer Graph Attention Network supporting edge attention weight extraction."""

    def __init__(
        self,
        in_channels: int,
        hidden_per_head: int = 16,
        heads: int = 4,
        dropout: float = 0.3,
        attn_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_per_head = hidden_per_head
        self.heads = heads
        self.dropout = dropout
        self.attn_dropout = attn_dropout

        out_dim = hidden_per_head * heads
        self.conv1 = GATConv(
            in_channels,
            hidden_per_head,
            heads=heads,
            dropout=attn_dropout,
            concat=True,
        )
        self.norm1 = nn.LayerNorm(out_dim)
        self.conv2 = GATConv(
            out_dim,
            out_dim,
            heads=1,
            dropout=attn_dropout,
            concat=False,
        )
        self.norm2 = nn.LayerNorm(out_dim)
        self.skip = nn.Linear(in_channels, out_dim)
        self.head = nn.Linear(out_dim, 1)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        logits, _ = self.forward_with_attention(x, edge_index, return_attention=False)
        return logits

    def forward_with_attention(
        self,
        x: Tensor,
        edge_index: Tensor,
        return_attention: bool = True,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        if return_attention:
            h, _ = self.conv1(x, edge_index, return_attention_weights=True)
        else:
            h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        attn_layer2: tuple[Tensor, Tensor] | None = None
        if return_attention:
            h, (att_edges, att_weights) = self.conv2(
                h, edge_index, return_attention_weights=True
            )
            attn_layer2 = (att_edges.detach(), att_weights.detach())
        else:
            h = self.conv2(h, edge_index)

        h = self.norm2(h)
        h = F.elu(h + self.skip(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.head(h).squeeze(-1)
        return logits, attn_layer2


@dataclass(slots=True)
class GNNPreparedGraphs:
    """Temporally isolated train, val-cumulative, and full PyG Data objects."""

    train_data: Data
    val_data: Data
    full_data: Data
    feature_mean: Tensor
    feature_std: Tensor
    train_edge_index: Tensor
    val_edge_index: Tensor
    full_edge_index: Tensor
    pos_weight: float
    split_metadata: dict[str, Any]


@dataclass(slots=True)
class TrainedGNNResult:
    """Trained GNN model checkpoint metadata, validation-locked threshold, and metrics."""

    model_key: str
    display_name: str
    state_dict: dict[str, Tensor]
    model_init_kwargs: dict[str, Any]
    best_params: dict[str, Any]
    tuning_trials: list[dict[str, Any]]
    training_history: list[dict[str, float]]
    best_epoch: int
    selected_threshold: float
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    test_metrics_at_050: dict[str, Any]
    curves: dict[str, list[dict[str, float]]]
    full_probs: np.ndarray
    resource_usage: dict[str, Any]


def prepare_gnn_graphs(
    train_data: Data,
    val_data: Data,
    full_data: Data,
    bidirectional: bool = True,
) -> GNNPreparedGraphs:
    """Normalize features strictly using train statistics and prepare message-passing edges.

    Temporal & label leakage prevention:
    1. Feature mean/std are computed strictly from `train_data.x` (`t <= max_train_t`).
    2. `train_data` contains ONLY training-window nodes & edges.
    3. `val_data` contains ONLY `train + val` nodes & edges (`test` is absent).
    4. Loss is computed strictly on `train_mask & labeled_mask`; `unknown` (-1) labels
       never enter supervised gradients.
    """
    if int(train_data.timestep.max()) >= int(val_data.timestep[val_data.val_mask].min()):
        raise ValueError("Train graph max timestep overlaps validation split.")
    if int(val_data.timestep.max()) >= int(full_data.timestep[full_data.test_mask].min()):
        raise ValueError("Validation cumulative graph overlaps held-out test split.")

    x_train_raw = train_data.x.float()
    feat_mean = x_train_raw.mean(dim=0, keepdim=True)
    feat_std = x_train_raw.std(dim=0, unbiased=False, keepdim=True)
    feat_std = torch.where(feat_std < 1e-6, torch.ones_like(feat_std), feat_std)

    def _clone_normalized(d: Data) -> tuple[Data, Tensor]:
        cloned = d.clone()
        cloned.x = (d.x.float() - feat_mean) / feat_std
        edge_idx = d.edge_index.long()
        if bidirectional and edge_idx.numel() > 0:
            mp_edges = to_undirected(edge_idx, num_nodes=d.num_nodes)
        else:
            mp_edges = edge_idx
        return cloned, mp_edges

    norm_train, train_mp_edges = _clone_normalized(train_data)
    norm_val, val_mp_edges = _clone_normalized(val_data)
    norm_full, full_mp_edges = _clone_normalized(full_data)

    train_sup_mask = norm_train.train_mask & norm_train.labeled_mask
    y_train_sup = norm_train.y[train_sup_mask]
    n_illicit = max(1, int((y_train_sup == 1).sum().item()))
    n_licit = int((y_train_sup == 0).sum().item())
    pos_weight = round(float(n_licit) / float(n_illicit), 4)

    val_eval_mask = norm_val.val_mask & norm_val.labeled_mask
    test_eval_mask = norm_full.test_mask & norm_full.labeled_mask

    split_meta = {
        "feature_count": int(norm_train.x.shape[1]),
        "bidirectional_message_passing": bidirectional,
        "pos_weight": pos_weight,
        "train_total_nodes": int(norm_train.num_nodes),
        "train_message_passing_edges": int(train_mp_edges.shape[1]),
        "train_labeled_nodes": int(train_sup_mask.sum().item()),
        "train_illicit": n_illicit,
        "train_licit": n_licit,
        "val_cumulative_nodes": int(norm_val.num_nodes),
        "val_labeled_nodes": int(val_eval_mask.sum().item()),
        "val_illicit": int((norm_val.y[val_eval_mask] == 1).sum().item()),
        "val_licit": int((norm_val.y[val_eval_mask] == 0).sum().item()),
        "full_nodes": int(norm_full.num_nodes),
        "test_labeled_nodes": int(test_eval_mask.sum().item()),
        "test_illicit": int((norm_full.y[test_eval_mask] == 1).sum().item()),
        "test_licit": int((norm_full.y[test_eval_mask] == 0).sum().item()),
    }

    return GNNPreparedGraphs(
        train_data=norm_train,
        val_data=norm_val,
        full_data=norm_full,
        feature_mean=feat_mean.squeeze(0),
        feature_std=feat_std.squeeze(0),
        train_edge_index=train_mp_edges,
        val_edge_index=val_mp_edges,
        full_edge_index=full_mp_edges,
        pos_weight=pos_weight,
        split_metadata=split_meta,
    )


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _train_single_gnn_candidate(
    model_builder: Any,
    params: dict[str, Any],
    graphs: GNNPreparedGraphs,
    max_epochs: int,
    patience: int,
    seed: int,
) -> dict[str, Any]:
    set_deterministic_seed(seed)
    model: nn.Module = model_builder(params)

    lr = float(params.get("lr", 0.005))
    weight_decay = float(params.get("weight_decay", 5e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([graphs.pos_weight], dtype=torch.float32)
    )

    train_sup_mask = graphs.train_data.train_mask & graphs.train_data.labeled_mask
    y_train_target = graphs.train_data.y[train_sup_mask].float()

    val_eval_mask = graphs.val_data.val_mask & graphs.val_data.labeled_mask
    y_val_np = graphs.val_data.y[val_eval_mask].numpy()

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state: dict[str, Tensor] = {}
    best_val_probs = np.zeros_like(y_val_np, dtype=np.float32)
    history: list[dict[str, float]] = []
    epochs_without_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(graphs.train_data.x, graphs.train_edge_index)
        loss = criterion(out[train_sup_mask], y_train_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(graphs.val_data.x, graphs.val_edge_index)
            val_probs = torch.sigmoid(val_logits[val_eval_mask]).cpu().numpy()

        val_pr_auc = (
            float(average_precision_score(y_val_np, val_probs))
            if len(np.unique(y_val_np)) >= 2
            else 0.0
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(float(loss.item()), 5),
                "val_pr_auc": round(val_pr_auc, 4),
            }
        )

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_val_probs = val_probs.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                break

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "model": model,
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(best_val_pr_auc, 4),
        "best_val_probs": best_val_probs,
        "history": history,
        "fit_seconds": elapsed,
        "param_count": sum(p.numel() for p in model.parameters()),
    }


def _tune_and_finalize_gnn(
    model_key: str,
    display_name: str,
    param_grid: list[dict[str, Any]],
    model_factory: Any,
    init_kwargs_extractor: Any,
    graphs: GNNPreparedGraphs,
    max_epochs: int,
    patience: int,
    seed: int,
) -> TrainedGNNResult:
    mem_before = _rss_mb()
    total_start = time.perf_counter()

    best_trial: dict[str, Any] | None = None
    best_params: dict[str, Any] = {}
    trials: list[dict[str, Any]] = []

    for params in param_grid:
        trial = _train_single_gnn_candidate(
            model_builder=model_factory,
            params=params,
            graphs=graphs,
            max_epochs=max_epochs,
            patience=patience,
            seed=seed,
        )
        trials.append(
            {
                "params": params,
                "val_pr_auc": trial["best_val_pr_auc"],
                "best_epoch": trial["best_epoch"],
                "fit_seconds": trial["fit_seconds"],
                "param_count": trial["param_count"],
            }
        )
        logger.info(
            "  [%s] params=%s -> val_pr_auc=%.4f at epoch %d (%.2fs)",
            model_key,
            params,
            trial["best_val_pr_auc"],
            trial["best_epoch"],
            trial["fit_seconds"],
        )
        if best_trial is None or trial["best_val_pr_auc"] > best_trial["best_val_pr_auc"]:
            best_trial = trial
            best_params = params

    assert best_trial is not None
    final_model: nn.Module = model_factory(best_params)
    final_model.load_state_dict(best_trial["state_dict"])
    final_model.eval()

    val_eval_mask = graphs.val_data.val_mask & graphs.val_data.labeled_mask
    y_val_np = graphs.val_data.y[val_eval_mask].numpy()
    selected_threshold = select_optimal_threshold_on_validation(
        y_val_np, best_trial["best_val_probs"]
    )
    val_metrics = compute_classification_metrics(
        y_val_np, best_trial["best_val_probs"], threshold=selected_threshold
    )

    # Single held-out test evaluation (no further tuning)
    test_eval_mask = graphs.full_data.test_mask & graphs.full_data.labeled_mask
    y_test_np = graphs.full_data.y[test_eval_mask].numpy()

    infer_start = time.perf_counter()
    with torch.no_grad():
        full_logits = final_model(graphs.full_data.x, graphs.full_edge_index)
        full_probs = torch.sigmoid(full_logits).cpu().numpy()
    full_infer_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)

    test_probs = full_probs[test_eval_mask.numpy()]
    test_metrics = compute_classification_metrics(
        y_test_np, test_probs, threshold=selected_threshold
    )
    test_metrics_050 = compute_classification_metrics(
        y_test_np, test_probs, threshold=0.50
    )
    curves = compute_downsampled_curves(y_test_np, test_probs)

    total_sec = round(time.perf_counter() - total_start, 3)
    mem_after = _rss_mb()

    return TrainedGNNResult(
        model_key=model_key,
        display_name=display_name,
        state_dict=best_trial["state_dict"],
        model_init_kwargs=init_kwargs_extractor(best_params),
        best_params=best_params,
        tuning_trials=trials,
        training_history=best_trial["history"],
        best_epoch=best_trial["best_epoch"],
        selected_threshold=selected_threshold,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        test_metrics_at_050=test_metrics_050,
        curves=curves,
        full_probs=full_probs,
        resource_usage={
            "tuning_and_training_seconds": total_sec,
            "full_graph_inference_ms": full_infer_ms,
            "param_count": best_trial["param_count"],
            "process_rss_before_mb": mem_before,
            "process_rss_after_mb": mem_after,
            "rss_delta_mb": round(max(0.0, mem_after - mem_before), 2),
        },
    )


def train_gnn_suite(
    graphs: GNNPreparedGraphs,
    seed: int = 42,
    max_epochs: int = 60,
    patience: int = 15,
    sage_grid: list[dict[str, Any]] | None = None,
    gat_grid: list[dict[str, Any]] | None = None,
) -> dict[str, TrainedGNNResult]:
    """Train and tune GraphSAGE and GAT strictly using train/val splits."""
    in_channels = int(graphs.train_data.x.shape[1])

    sage_configs = sage_grid or [
        {"hidden_channels": 64, "dropout": 0.30, "lr": 0.005, "weight_decay": 0.0005},
        {"hidden_channels": 128, "dropout": 0.40, "lr": 0.003, "weight_decay": 0.0005},
    ]
    gat_configs = gat_grid or [
        {"hidden_per_head": 16, "heads": 4, "dropout": 0.30, "attn_dropout": 0.20, "lr": 0.005, "weight_decay": 0.0005},
        {"hidden_per_head": 24, "heads": 4, "dropout": 0.40, "attn_dropout": 0.20, "lr": 0.003, "weight_decay": 0.0005},
    ]

    results: dict[str, TrainedGNNResult] = {}

    logger.info("Training and tuning GraphSAGE (pos_weight=%.4f)...", graphs.pos_weight)
    results["graphsage"] = _tune_and_finalize_gnn(
        model_key="graphsage",
        display_name="GraphSAGE",
        param_grid=sage_configs,
        model_factory=lambda p: GraphSAGEFraudNet(
            in_channels=in_channels,
            hidden_channels=int(p["hidden_channels"]),
            dropout=float(p["dropout"]),
        ),
        init_kwargs_extractor=lambda p: {
            "in_channels": in_channels,
            "hidden_channels": int(p["hidden_channels"]),
            "dropout": float(p["dropout"]),
        },
        graphs=graphs,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
    )

    logger.info("Training and tuning GAT (pos_weight=%.4f)...", graphs.pos_weight)
    results["gat"] = _tune_and_finalize_gnn(
        model_key="gat",
        display_name="GAT",
        param_grid=gat_configs,
        model_factory=lambda p: GATFraudNet(
            in_channels=in_channels,
            hidden_per_head=int(p["hidden_per_head"]),
            heads=int(p["heads"]),
            dropout=float(p["dropout"]),
            attn_dropout=float(p["attn_dropout"]),
        ),
        init_kwargs_extractor=lambda p: {
            "in_channels": in_channels,
            "hidden_per_head": int(p["hidden_per_head"]),
            "heads": int(p["heads"]),
            "dropout": float(p["dropout"]),
            "attn_dropout": float(p["attn_dropout"]),
        },
        graphs=graphs,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
    )

    return results
