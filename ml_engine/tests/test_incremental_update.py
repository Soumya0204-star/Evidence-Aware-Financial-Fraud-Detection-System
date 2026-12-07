"""Unit, verification-gate, exactness equivalence, and scaling tests for Phase 9."""

from pathlib import Path

import pandas as pd
import torch

from ml_engine.incremental_update import (
    Phase9Config,
    apply_verified_edges_to_state,
    reset_update_workspace,
    run_phase9_benchmark_pipeline,
    submit_and_verify_updates,
    verify_incoming_records,
)
from ml_engine.provenance import run_phase6_provenance_pipeline
from ml_engine.tests.test_provenance import seed_synthetic_phase6_workspace


def seed_synthetic_phase9_workspace(tmp_path: Path) -> Phase9Config:
    p6_cfg = seed_synthetic_phase6_workspace(tmp_path)
    run_phase6_provenance_pipeline(
        config=p6_cfg,
        mechanism="random",
        missing_rate=0.30,
        run_benchmark=False,
    )
    return Phase9Config(
        gnn_dir=p6_cfg.gnn_dir,
        provenance_dir=p6_cfg.provenance_dir,
        updates_dir=tmp_path / "data" / "processed" / "graph_updates",
        reports_dir=p6_cfg.reports_dir,
        figures_dir=p6_cfg.figures_dir,
        seed=42,
        benchmark_graph_sizes=[40, 80],
        benchmark_update_volumes=[1, 5],
    )


def test_verification_pipeline_rejects_invalid_duplicate_conflict_and_unverified(
    tmp_path: Path,
) -> None:
    cfg = seed_synthetic_phase9_workspace(tmp_path)
    obs_data = torch.load(cfg.provenance_dir / "observed_graph.pt", weights_only=False)
    ledger_df = pd.read_csv(cfg.provenance_dir / "provenance_ledger.csv")
    known_ts = {
        int(tx): int(ts)
        for tx, ts in zip(obs_data.tx_id.numpy().tolist(), obs_data.timestep.numpy().tolist())
    }

    obs_row = ledger_df[ledger_df["state"] == "observed"].iloc[0]
    pend_row = ledger_df[ledger_df["state"] != "observed"].iloc[0]

    records = [
        # 1. Valid record
        {
            "src_tx_id": int(pend_row["src_tx_id"]),
            "dst_tx_id": int(pend_row["dst_tx_id"]),
            "timestep": int(pend_row["timestep"]),
            "source": "verified_test_feed",
            "verification_state": "verified",
        },
        # 2. Duplicate within batch
        {
            "src_tx_id": int(pend_row["src_tx_id"]),
            "dst_tx_id": int(pend_row["dst_tx_id"]),
            "timestep": int(pend_row["timestep"]),
            "source": "verified_test_feed",
            "verification_state": "verified",
        },
        # 3. Duplicate already observed in graph
        {
            "src_tx_id": int(obs_row["src_tx_id"]),
            "dst_tx_id": int(obs_row["dst_tx_id"]),
            "timestep": int(obs_row["timestep"]),
            "source": "verified_test_feed",
            "verification_state": "verified",
        },
        # 4. Unverified record
        {
            "src_tx_id": 1000,
            "dst_tx_id": 1005,
            "timestep": max(known_ts[1000], known_ts[1005]),
            "source": "untrusted_feed",
            "verification_state": "unverified",
        },
        # 5. Temporal inconsistency (precedes node timestep)
        {
            "src_tx_id": 1002,
            "dst_tx_id": 1070,
            "timestep": 1,
            "source": "corrupted_feed",
            "verification_state": "verified",
        },
        # 6. Non-existent endpoint
        {
            "src_tx_id": 999999,
            "dst_tx_id": 1001,
            "timestep": 10,
            "source": "bad_id_feed",
            "verification_state": "verified",
        },
        # 7. Self-loop schema violation
        {
            "src_tx_id": 1001,
            "dst_tx_id": 1001,
            "timestep": 10,
            "source": "schema_bad",
            "verification_state": "verified",
        },
    ]

    ver = verify_incoming_records(records, known_ts, ledger_df)
    assert ver["total_submitted"] == 7
    assert ver["accepted_count"] == 1
    assert ver["rejected_count"] == 6

    statuses = [o["status"] for o in ver["outcomes"]]
    assert statuses[0] == "verified"
    assert statuses[1] == "rejected_duplicate"
    assert statuses[2] == "rejected_duplicate"
    assert statuses[3] == "rejected_unverified"
    assert statuses[4] == "rejected_conflict"
    assert statuses[5] == "rejected_conflict"
    assert statuses[6] == "rejected_schema"


def test_incremental_matches_full_recomputation_and_invalid_leaves_graph_untouched(
    tmp_path: Path,
) -> None:
    cfg = seed_synthetic_phase9_workspace(tmp_path)
    report = run_phase9_benchmark_pipeline(config=cfg, model_key="gat")

    assert len(report["benchmark_rows"]) == 4  # 2 graph sizes * 2 volumes
    for row in report["benchmark_rows"]:
        # Mathematical exactness guarantee for L=2 GNN + 3-hop enclosing subgraph
        assert row["max_abs_diff_vs_full"] < 1e-4

    assert (cfg.reports_dir / "incremental_update_report.json").exists()
    assert (cfg.figures_dir / "incremental_update_benchmark.png").exists()

    # Submit strictly unverified records -> graph edges MUST remain identical
    unv_res = submit_and_verify_updates(
        config=cfg,
        records=[
            {
                "src_tx_id": 1000,
                "dst_tx_id": 1010,
                "timestep": 40,
                "source": "untrusted",
                "verification_state": "unverified",
            }
        ],
        verify_full_equivalence=True,
        model_key="gat",
    )
    assert unv_res["accepted_count"] == 0
    assert unv_res["rejected_count"] == 1
    assert unv_res["edges_before"] == unv_res["edges_after"]

    # Submit valid demo batch + invalid demo mix -> accepted admitted, equivalence < 1e-4
    mix_res = submit_and_verify_updates(
        config=cfg,
        sample_valid_count=5,
        include_invalid_demo=True,
        verify_full_equivalence=True,
        model_key="gat",
    )
    assert mix_res["accepted_count"] >= 1
    assert mix_res["rejected_count"] >= 1
    assert mix_res["edges_after"] == mix_res["edges_before"] + mix_res["accepted_count"]
    assert mix_res["recomputation"]["max_abs_diff_vs_full"] < 1e-4

    rst = reset_update_workspace(config=cfg)
    assert rst["status"] == "reset"
