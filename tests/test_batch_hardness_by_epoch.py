"""scripts/batch_hardness_by_epoch.py: hard triplets in the training batch and zero-loss steps, epoch by epoch."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "batch_hardness_by_epoch.py"
    spec = importlib.util.spec_from_file_location("batch_hardness_by_epoch_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _step(loss: float, hard: float | None = None) -> dict:
    row = {"train/loss_step": loss}
    if hard is not None:
        row["health/hard_frac"] = hard
    return row


def _end(epoch: int) -> dict:
    return {"epoch": epoch, "train/loss_epoch_mean": 0.3}


def _config(tmp_path: Path, k: int = 2) -> None:
    (tmp_path / "stdout.log").write_text("\n".join(
        ["start", "=" * 70, "num_epochs: 5", "num_iters_per_epoch: 2", "diagnostics_every: 1",
         "sampler:", "  name: pk_sa", "  P: 8", f"  K: {k}", "=" * 70, "Epoch 0: ..."]))


def test_shares_are_averaged_per_complete_epoch_and_the_rest_is_counted() -> None:
    rows = [_step(0.3, 0.5), _step(0.3), _step(0.0, 0.25), _end(0),
            {"valid/mAP": 0.41},                                    # a validation row holds no share
            _step(0.0, 0.0), _step(0.1, 0.1), _end(1),
            _step(0.2, 0.0)]                                        # stopped before the epoch ended
    means, rest = _load_script().hard_shares_by_epoch(rows, 2)
    assert means == pytest.approx([0.375, 0.05])
    assert rest == 1


def test_an_epoch_with_a_missing_share_is_refused() -> None:
    script = _load_script()
    with pytest.raises(ValueError, match="epoch 1: 1 measurements, expected 2"):
        script.hard_shares_by_epoch([_step(0.3, 0.5), _step(0.3), _end(0)], 2)


def test_epochs_must_end_in_order() -> None:
    script = _load_script()
    with pytest.raises(ValueError, match="the end of epoch 2 follows 0 complete epochs"):
        script.hard_shares_by_epoch([_step(0.3, 0.5), _step(0.3, 0.5), _end(1)], 2)


def test_window_means_group_five_epochs_from_the_first() -> None:
    script = _load_script()
    assert script.window_means([0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5]) == pytest.approx([0.3, 0.1])
    with pytest.raises(ValueError):
        script.window_means([0.1] * 7)


def test_summary_reads_the_epochs_from_the_configuration_and_counts_zero_loss_steps(tmp_path, monkeypatch) -> None:
    script = _load_script()
    _config(tmp_path)
    rows = []
    for epoch in range(5):
        rows += [_step(0.0, 0.0), _step(0.2 if epoch < 4 else 0.0, 0.5), _end(epoch)]
    monkeypatch.setattr(script, "history_rows", lambda run_dir: rows)
    summary = script.summarize(tmp_path)
    assert summary["sampler"] == "pk_sa"
    assert summary["measurements_per_epoch"] == 2
    assert summary["hard_triplets_by_epoch"] == pytest.approx([0.25] * 5)
    assert summary["hard_triplets_by_five_epochs"] == pytest.approx([0.25])
    assert summary["zero_loss_by_epoch"] == pytest.approx([0.5, 0.5, 0.5, 0.5, 1.0])
    assert summary["zero_loss_by_five_epochs"] == pytest.approx([0.6])
    assert summary["zero_loss_frac"] == pytest.approx(0.6)


def test_a_run_that_did_not_finish_is_refused(tmp_path, monkeypatch) -> None:
    script = _load_script()
    _config(tmp_path)
    rows = [_step(0.2, 0.5), _step(0.2, 0.5), _end(0)]
    monkeypatch.setattr(script, "history_rows", lambda run_dir: rows)
    with pytest.raises(ValueError, match="1 complete epochs"):
        script.summarize(tmp_path)


def test_more_than_two_crops_per_class_are_refused(tmp_path, monkeypatch) -> None:
    script = _load_script()
    _config(tmp_path, k=4)
    monkeypatch.setattr(script, "history_rows", lambda run_dir: [])
    with pytest.raises(ValueError, match="K = 4"):
        script.summarize(tmp_path)


def test_the_runs_are_the_six_stage_1_variants_and_five_of_stage_5() -> None:
    script = _load_script()
    assert script.STAGE1_RUNS == ("G1_PK_BH", "G1_PK_SH", "G1_PK_BH_XBM",
                                  "G1_PK_SA_BH", "G1_PK_SA_SH", "G1_PK_SA_BH_XBM")
    assert script.STAGE5_RUNS == ("G5_REF", "G5_REF_S1", "G5_REF_S2", "G5_PK", "G5_XBM")
