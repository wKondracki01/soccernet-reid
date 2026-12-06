"""Mean distance between the embeddings of a training batch in every epoch, from the local W&B history.

Every ``diagnostics_every`` steps the training logged the mean Euclidean distance between the
L2-normalised embeddings of all pairs of different crops of the batch (health/pairwise_dist_mean,
computed by batch_embedding_stats in src/soccernet_reid/training/health.py). It lies between 0 and 2,
and it is 0 when every crop of the batch gets the same embedding. The thesis shows its mean over every
complete epoch for the two pairs of trainings that differ only in the initial weights of the feature
extractor, ImageNet or random: with the triplet loss of the final configuration and with Circle.

An epoch ends at the history row that holds its mean loss (train/loss_epoch_mean) and its number
(``epoch``, counted from 0). Every complete epoch must hold num_iters_per_epoch / diagnostics_every
measurements, as configured for the run (printed at its start in stdout.log). The measurements after
the last complete epoch of a run that was stopped early are counted but not averaged. Only the local
files under outputs/runs/RUN are read; nothing is trained or evaluated.

Output: for every run the number of measurements per epoch, the mean of every complete epoch and the
number of measurements after the last complete epoch.

Usage
-----
    uv run python scripts/batch_distance_by_epoch.py     # writes outputs/_g/BATCH_DISTANCE_BY_EPOCH.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wandb_evals import history_rows  # noqa: E402
from zero_loss_by_epoch import run_config  # noqa: E402

# the pairs of figure fig:krzywe-inicjalizacja: ImageNet weights, then random weights
INITIALISATION_RUNS = ("G5_STRONG", "G6_SCRATCH", "G5_CIRCLE", "G6_SCRATCH_CIRCLE")
DISTANCE_KEY = "health/pairwise_dist_mean"


def distance_by_epoch(rows: list[dict], per_epoch: int) -> tuple[list[float], int]:
    """The mean distance of every complete epoch and the number of measurements after the last one."""
    means: list[float] = []
    current: list[float] = []
    for row in rows:
        if DISTANCE_KEY in row:
            current.append(float(row[DISTANCE_KEY]))
        if "train/loss_epoch_mean" in row:
            if int(row["epoch"]) != len(means):
                raise ValueError(f"the end of epoch {int(row['epoch']) + 1} follows {len(means)} complete epochs")
            if len(current) != per_epoch:
                raise ValueError(f"epoch {len(means) + 1}: {len(current)} measurements, expected {per_epoch}")
            means.append(statistics.fmean(current))
            current = []
    return means, len(current)


def summarize(run_dir: Path) -> dict:
    config = run_config(run_dir)
    steps, every = int(config["num_iters_per_epoch"]), int(config["diagnostics_every"])
    if steps % every:
        raise ValueError(f"{run_dir.name}: an epoch of {steps} steps is not a whole number of {every}-step intervals")
    means, rest = distance_by_epoch(history_rows(run_dir), steps // every)
    return {"measurements_per_epoch": steps // every, "distance_by_epoch": means,
            "measurements_after_last_epoch": rest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    parser.add_argument("--names", nargs="+", default=list(INITIALISATION_RUNS))
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "outputs" / "_g" / "BATCH_DISTANCE_BY_EPOCH.json")
    args = parser.parse_args()

    result = {}
    for name in args.names:
        result[name] = summary = summarize(args.runs / name)
        means = summary["distance_by_epoch"]
        print(f"{name}: {len(means)} complete epochs of {summary['measurements_per_epoch']} measurements "
              f"(and {summary['measurements_after_last_epoch']} after them), mean distance from "
              f"{min(means):.4f} to {max(means):.4f}")
    args.out.write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
