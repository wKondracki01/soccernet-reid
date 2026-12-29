"""Share of anchors with a hard triplet in the training batch, and of steps with zero loss, epoch by epoch.

Every ``diagnostics_every`` steps the training logged, for the batch of that step, the share of its
anchors whose nearest crop of another class lay closer than the farthest crop of their own class
(health/hard_frac, computed by batch_embedding_stats in src/soccernet_reid/training/health.py from the
L2-normalised embeddings of the batch, without the XBM memory). All runs here sample two crops per class
(K = 2), so the farthest crop of the anchor's class is the only other one, and such an anchor forms a hard
triplet in the sense of chapter 4 of the thesis: the crop of another class lies no farther from it than
the crop of its own class. The share is averaged over the measurements of every epoch. An epoch ends at
the history row that holds its mean loss (train/loss_epoch_mean) and its number (``epoch``, counted from
0), and it must hold num_iters_per_epoch / diagnostics_every measurements, as configured for the run
(printed at its start in stdout.log). A batch logs no share when none of its anchors has both a crop of
its class and one of another class; with two crops per class this never happens, so a missing share is
an error. The random sampler of stage 1 has such batches and is not among the runs.

The share of steps with zero loss in every epoch is computed as in scripts/zero_loss_by_epoch.py, from
the loss logged at every step. Both shares are also given as means over five consecutive epochs, the
interval of the validations, and over the whole training.

The runs: the six variants of stage 1 with the PK and PK-SA samplers, which the thesis shows in one
figure, and from stage 5 the three trainings of the base configuration and the two that change its
sampler to PK or add XBM, which the text quotes. Only the local files under outputs/runs/RUN are read;
nothing is trained or evaluated.

Usage
-----
    uv run python scripts/batch_hardness_by_epoch.py     # writes outputs/_g/BATCH_HARDNESS_BY_EPOCH.json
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
from zero_loss_by_epoch import run_config, shares_by_epoch  # noqa: E402

# stage 1 on ResNet-18 (PK and PK-SA, each with BH, SH and BH with XBM), as in the figure of the
# sampling variants; then stage 5 on ResNet-34: the three seeds of the base configuration, PK, XBM
STAGE1_RUNS = ("G1_PK_BH", "G1_PK_SH", "G1_PK_BH_XBM", "G1_PK_SA_BH", "G1_PK_SA_SH", "G1_PK_SA_BH_XBM")
STAGE5_RUNS = ("G5_REF", "G5_REF_S1", "G5_REF_S2", "G5_PK", "G5_XBM")
HARD_KEY = "health/hard_frac"
LOSS_KEY = "train/loss_step"
WINDOW = 5     # epochs between two validations


def hard_shares_by_epoch(rows: list[dict], per_epoch: int) -> tuple[list[float], int]:
    """The mean share of every complete epoch and the number of measurements after the last one."""
    means: list[float] = []
    current: list[float] = []
    for row in rows:
        if HARD_KEY in row:
            current.append(float(row[HARD_KEY]))
        if "train/loss_epoch_mean" in row:
            if int(row["epoch"]) != len(means):
                raise ValueError(f"the end of epoch {int(row['epoch']) + 1} follows {len(means)} complete epochs")
            if len(current) != per_epoch:
                raise ValueError(f"epoch {len(means) + 1}: {len(current)} measurements, expected {per_epoch}")
            means.append(statistics.fmean(current))
            current = []
    return means, len(current)


def window_means(values: list[float], window: int = WINDOW) -> list[float]:
    """Means of consecutive groups of ``window`` epochs, from the first epoch on."""
    if not values or len(values) % window:
        raise ValueError(f"{len(values)} epochs do not fill whole groups of {window}")
    return [statistics.fmean(values[i:i + window]) for i in range(0, len(values), window)]


def summarize(run_dir: Path) -> dict:
    config = run_config(run_dir)
    if int(config["sampler"]["K"]) != 2:
        raise ValueError(f"{run_dir.name}: K = {config['sampler']['K']}; the share counts hard triplets only with K = 2")
    steps, every, epochs = (int(config["num_iters_per_epoch"]), int(config["diagnostics_every"]),
                            int(config["num_epochs"]))
    if steps % every:
        raise ValueError(f"{run_dir.name}: an epoch of {steps} steps is not a whole number of {every}-step intervals")
    rows = history_rows(run_dir)
    hard, rest = hard_shares_by_epoch(rows, steps // every)
    if len(hard) != epochs or rest:
        raise ValueError(f"{run_dir.name}: {len(hard)} complete epochs and {rest} measurements after them, "
                         f"expected {epochs} epochs")
    losses = [float(row[LOSS_KEY]) for row in rows if LOSS_KEY in row]
    if len(losses) != steps * epochs:
        raise ValueError(f"{run_dir.name}: {len(losses)} logged steps, expected {epochs} x {steps}")
    zero = shares_by_epoch(losses, steps)
    return {
        "sampler": config["sampler"]["name"],
        "measurements_per_epoch": steps // every,
        "hard_triplets_by_epoch": hard,
        "hard_triplets_by_five_epochs": window_means(hard),
        "hard_triplets_mean": statistics.fmean(hard),
        "zero_loss_by_epoch": zero,
        "zero_loss_by_five_epochs": window_means(zero),
        "zero_loss_frac": sum(v == 0 for v in losses) / len(losses),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    parser.add_argument("--names", nargs="+", default=[*STAGE1_RUNS, *STAGE5_RUNS])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "_g" / "BATCH_HARDNESS_BY_EPOCH.json")
    args = parser.parse_args()

    result = {}
    for name in args.names:
        result[name] = summary = summarize(args.runs / name)
        first, last = summary["hard_triplets_by_five_epochs"][0], summary["hard_triplets_by_five_epochs"][-1]
        print(f"{name}: hard triplets {100 * first:.1f}% in the first five epochs, {100 * last:.1f}% in the last "
              f"five; zero loss in {100 * summary['zero_loss_by_five_epochs'][-1]:.1f}% of the steps of the last five")
    args.out.write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
