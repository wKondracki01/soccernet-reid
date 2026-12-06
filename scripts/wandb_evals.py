"""All four validation measures of a run that was stopped early, read from its local W&B history.

After a finished training its saved best checkpoint is evaluated again, and the result, with
mAP, Rank-1, Rank-5 and Rank-10, is written to eval_valid.json. A run that was stopped early has
no such file, and its training log (stdout.log) prints only mAP and Rank-1 of every validation.
Every validation was also logged to W&B with all four measures. This script copies them from the
local W&B file of the run, so that the table of all trainings (scripts/make_thesis_tables.py)
can give Rank-5 and Rank-10 of such a run as well. The validations read from W&B must be the
ones printed in the training log: the same number, in the same order, with the same mAP and
Rank-1 to the four decimals printed there. Only the local files under outputs/runs/RUN are read;
nothing is trained or evaluated.

Output: outputs/runs/RUN/wandb_evals.json with every validation in the order it was logged, its
epoch counted from 0 (as in eval_valid.json) and the four measures.

Usage
-----
    uv run python scripts/wandb_evals.py     # G6_SCRATCH, the only training that was stopped early
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOPPED_RUNS = ("G6_SCRATCH",)
METRICS = ("mAP", "rank-1", "rank-5", "rank-10")
_EVAL_LINE = re.compile(r"Eval: mAP=([0-9.]+) R-1=([0-9.]+)")


def history_rows(run_dir: Path) -> list[dict]:
    """Every history row of the last W&B run file of ``run_dir``, in the order it was logged."""
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    files = sorted(run_dir.glob("wandb/run-*/*.wandb"))
    if not files:
        raise FileNotFoundError(f"no W&B history under {run_dir}")
    store = datastore.DataStore()
    store.open_for_scan(str(files[-1]))
    rows: list[dict] = []
    while True:
        try:
            data = store.scan_data()
        except Exception:      # as in zero_loss_by_epoch.py; a short read is caught by check_against_log
            break
        if data is None:
            break
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") == "history":
            rows.append({item.key or "/".join(item.nested_key): json.loads(item.value_json)
                         for item in record.history.item})
    return rows


def validations(rows: list[dict]) -> list[dict]:
    """The epoch (counted from 0) and the four measures of every history row that holds a validation."""
    return [{"epoch": int(row["epoch"]), **{m: float(row[f"valid/{m}"]) for m in METRICS}}
            for row in rows if "valid/mAP" in row]


def check_against_log(evals: list[dict], log: str) -> None:
    """Raise unless ``evals`` are the validations printed in the training log, in the same order."""
    printed = _EVAL_LINE.findall(log)
    if len(printed) != len(evals):
        raise ValueError(f"{len(evals)} validations in W&B, {len(printed)} in the training log")
    for found, (m_ap, rank1) in zip(evals, printed, strict=True):
        if (f"{found['mAP']:.4f}", f"{found['rank-1']:.4f}") != (m_ap, rank1):
            raise ValueError(f"validation after epoch {found['epoch'] + 1}: W&B has mAP {found['mAP']:.4f} and "
                             f"Rank-1 {found['rank-1']:.4f}, the training log {m_ap} and {rank1}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    parser.add_argument("--names", nargs="+", default=list(STOPPED_RUNS))
    args = parser.parse_args()

    for name in args.names:
        run_dir = args.runs / name
        evals = validations(history_rows(run_dir))
        check_against_log(evals, (run_dir / "stdout.log").read_text(errors="ignore"))
        out = run_dir / "wandb_evals.json"
        out.write_text(json.dumps({"evals": evals}, indent=1))
        print(f"{name}: {len(evals)} validations, after epochs {', '.join(str(e['epoch'] + 1) for e in evals)}; "
              f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
