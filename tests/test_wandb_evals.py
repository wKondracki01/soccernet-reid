"""scripts/wandb_evals.py: the validations of a stopped run, read from its W&B history and checked against its log."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "wandb_evals.py"
    spec = importlib.util.spec_from_file_location("wandb_evals_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROWS = [
    {"_step": 250, "health/pairwise_dist_mean": 1.45},
    {"_step": 25004, "epoch": 4, "train/loss_epoch_mean": 0.387, "valid/mAP": 0.41266, "valid/rank-1": 0.27006,
     "valid/rank-5": 0.65939, "valid/rank-10": 0.89534},
    {"_step": 25005, "train/loss_step": 0.36},
    {"_step": 50009, "epoch": 9, "valid/mAP": 0.45138, "valid/rank-1": 0.31534, "valid/rank-5": 0.70364,
     "valid/rank-10": 0.89671},
]
LOG = ("Epoch 4: train_loss=0.3874\n  Eval: mAP=0.4127 R-1=0.2701 time=47.7s\n"
       "Epoch 9: train_loss=0.3122\n  Eval: mAP=0.4514 R-1=0.3153 time=45.8s\n")


def test_only_rows_with_a_validation_are_kept_in_their_order() -> None:
    evals = _load_script().validations(ROWS)
    assert [e["epoch"] for e in evals] == [4, 9]
    assert evals[1] == {"epoch": 9, "mAP": 0.45138, "rank-1": 0.31534, "rank-5": 0.70364, "rank-10": 0.89671}


def test_the_validations_must_be_those_printed_in_the_training_log() -> None:
    script = _load_script()
    evals = script.validations(ROWS)
    script.check_against_log(evals, LOG)                     # same number, order, mAP and Rank-1
    with pytest.raises(ValueError, match="2 validations in W&B, 1 in the training log"):
        script.check_against_log(evals, LOG.split("Epoch 9")[0])
    with pytest.raises(ValueError, match="after epoch 10"):
        script.check_against_log(evals, LOG.replace("R-1=0.3153", "R-1=0.3154"))
