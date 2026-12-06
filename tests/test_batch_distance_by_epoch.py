"""scripts/batch_distance_by_epoch.py: the mean distance in the training batch, epoch by epoch."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "batch_distance_by_epoch.py"
    spec = importlib.util.spec_from_file_location("batch_distance_by_epoch_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _distance(value: float) -> dict:
    return {"train/loss_step": 0.3, "health/pairwise_dist_mean": value}


def _end(epoch: int) -> dict:
    return {"epoch": epoch, "train/loss_epoch_mean": 0.3}


def test_measurements_are_averaged_per_complete_epoch_and_the_rest_is_counted() -> None:
    rows = [_distance(1.4), {"train/loss_step": 0.3}, _distance(1.5), _end(0),
            {"valid/mAP": 0.41},                                       # a validation row holds no distance
            _distance(0.2), _distance(0.0), _end(1),
            _distance(0.0)]                                            # stopped before the epoch ended
    means, rest = _load_script().distance_by_epoch(rows, 2)
    assert means == pytest.approx([1.45, 0.1])
    assert rest == 1


def test_an_epoch_with_a_wrong_number_of_measurements_is_refused() -> None:
    script = _load_script()
    with pytest.raises(ValueError, match="epoch 1: 1 measurements, expected 2"):
        script.distance_by_epoch([_distance(1.4), _end(0)], 2)


def test_epochs_must_end_in_order() -> None:
    script = _load_script()
    with pytest.raises(ValueError, match="the end of epoch 2 follows 0 complete epochs"):
        script.distance_by_epoch([_distance(1.4), _distance(1.4), _end(1)], 2)


def test_the_number_of_measurements_per_epoch_comes_from_the_printed_configuration(tmp_path, monkeypatch) -> None:
    script = _load_script()
    (tmp_path / "stdout.log").write_text("\n".join(
        ["start", "=" * 70, "num_iters_per_epoch: 4", "diagnostics_every: 2", "=" * 70, "Epoch 0: ..."]))
    rows = [_distance(1.0), _distance(2.0), _end(0), _distance(0.5), _distance(0.5), _end(1)]
    monkeypatch.setattr(script, "history_rows", lambda run_dir: rows)
    assert script.summarize(tmp_path) == {"measurements_per_epoch": 2, "distance_by_epoch": [1.5, 0.5],
                                          "measurements_after_last_epoch": 0}


def test_the_runs_are_the_two_pairs_of_the_initialisation_figure() -> None:
    assert _load_script().INITIALISATION_RUNS == ("G5_STRONG", "G6_SCRATCH", "G5_CIRCLE", "G6_SCRATCH_CIRCLE")
