import pytest

from cgl.run.artifact_store import LocalArtifactStore
from cgl.run.config import RunConfig
from cgl.run.runner import InterruptedRun, Runner


def _cfg():
    return RunConfig(
        run_id="eq",
        experiment="resume-test",
        dataset="vt",
        model="frozen_dinov2_vit_s14_linear",
        seed=7,
        resolution=64,
        estimated_vram_gb=2.0,
        tuning_budget={"trials": 1, "epochs": 2},
        conformal={"alpha": 0.1, "beta": 1.0, "K": 5, "loss": "indicator"},
        final=True,
    )


def test_interrupted_and_resumed_run_matches_uninterrupted(tmp_path):
    cfg = _cfg()

    # Uninterrupted reference run
    store_ref = LocalArtifactStore(tmp_path / "ref")
    ref_metrics = Runner(cfg, store_ref, run_id="ref").run()
    assert ref_metrics["status"] == "completed"

    # Interrupted run: session kill after checkpoint at global_step=2
    store_int = LocalArtifactStore(tmp_path / "int")
    runner = Runner(cfg, store_int, run_id="eq", interrupt_at_step=2)
    with pytest.raises(InterruptedRun):
        runner.run()

    state_path = "runs/eq/state.json"
    assert store_int.exists(state_path)  # state is on disk, not only in memory
    state = store_int.get_json(state_path)
    assert state["status"] == "interrupted"
    assert state["global_step"] == 2
    assert state["training_complete"] is False
    assert store_int.exists("runs/eq/manifest.json")
    assert store_int.exists("runs/eq/config.json")

    # Resume from a fresh object reading only disk state
    resumed_runner = Runner.from_store(store_int, "eq")
    resumed_metrics = resumed_runner.run()
    assert resumed_metrics["status"] == "completed"
    final_state = store_int.get_json(state_path)
    assert final_state["status"] == "completed"
    assert final_state["global_step"] == 4

    for key in (
        "model",
        "dataset",
        "seed",
        "detection",
        "grading",
        "grading_boundary_split",
        "conformal",
        "calibration",
        "n_test",
        "n_test_groups",
    ):
        assert resumed_metrics[key] == ref_metrics[key], f"mismatch in {key}"

    # Persisted per-sample predictions also match
    assert store_int.get_bytes("runs/eq/predictions.jsonl") == store_ref.get_bytes(
        "runs/ref/predictions.jsonl"
    )
    assert store_int.exists("runs/eq/metrics.json")


def test_resume_refuses_changed_config(tmp_path):
    cfg = _cfg()
    store = LocalArtifactStore(tmp_path / "store")
    with pytest.raises(InterruptedRun):
        Runner(cfg, store, run_id="eq", interrupt_at_step=1).run()
    changed = cfg.model_copy(update={"seed": 99})
    with pytest.raises(Exception, match="Config hash"):
        Runner(changed, store, run_id="eq").run()
