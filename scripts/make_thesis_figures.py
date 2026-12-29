"""Draw the result figures of the thesis from the saved review files of series G.

Inputs (all written by earlier steps, nothing is trained or evaluated here)
    outputs/_g/REVIEW_*.json   per-run validation curves and best epochs
    outputs/_g/ZERO_LOSS_BY_EPOCH.json   scripts/zero_loss_by_epoch.py (only for ``curves``)
    outputs/_g/BATCH_HARDNESS_BY_EPOCH.json   scripts/batch_hardness_by_epoch.py (only for ``partie``)
    outputs/_g/speed.json      scripts/benchmark_speed.py (only for ``cost``)
    outputs/runs/RUN/rerank_valid.json   scripts/eval_rerank.py (only for ``ladder`` and ``wyszukiwanie``)
    outputs/runs/G6_SCRATCH/stdout.log   validation of the interrupted run (only for ``inicjalizacja``)
    outputs/_g/BATCH_DISTANCE_BY_EPOCH.json   scripts/batch_distance_by_epoch.py (only for ``inicjalizacja``)
    outputs/runs/RUN/embeddings_valid.npz   scripts/eval_checkpoint.py (only for ``cmc`` and ``wyszukiwanie``)
    outputs/catalog.parquet and the dataset images   (only for ``augment``, ``cmc`` and ``wyszukiwanie``)

Figures (``--only`` picks a subset; each is saved as .pdf and .png)
    ladder      validation mAP after every change of the configuration, from the PK-BH variant of stage 1 to
                the final configuration with re-ranking, with the gain of each change
    curves      learning curves, eight separate figures: the augmentation sets on ResNet-18 with their
                training loss and share of zero-loss steps, both classification losses of stage 2
                with their training loss, AUG-MED against AUG-STRONG in stage 5 with their training
                loss and share of zero-loss steps, Multi-Similarity and Circle in their two settings,
                the two cross-entropy reference runs with their training loss, the sampling variants
                of stage 1, the eight feature extractors of stage 4 with their training loss, and four
                variants of stage 5 against the base configuration
    partie      the sampling variants of stage 1 laid out as in their learning curves, with the share of the
                anchors of a training batch that form a hard triplet and the share of zero-loss steps, in
                every epoch
    roznice     the difference of validation mAP between two variants after every evaluation, in stage 1 and
                in stage 5: PK-SA against PK, and batch-hard with XBM against batch-hard alone, one panel each
    dimension  validation mAP against the embedding size, with the range of the three final seeds
    inicjalizacja  validation mAP of pretrained and randomly initialised models, and under it the mean
                distance between the embeddings of a training batch in every epoch
    cost        validation mAP against the inference time of the backbone
    augment     the four augmentation presets applied to the same training crops
    cmc         share of queries answered within the first k results, for three models
    wyszukiwanie  four figures of validation queries with their first five results: random queries and
                queries answered wrongly at the first position by the final model, queries that only one
                of the final and the reference model answers at the first position, side by side, and
                queries whose first result re-ranking makes right or wrong, without and with it side by side

Text on the figures is Polish, numbers use a decimal comma.

Usage
-----
    python scripts/make_thesis_figures.py --out outputs/figures
    python scripts/make_thesis_figures.py --only cost dimension
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Categorical slots 1-3 and the neutrals of the palette used for every figure.
# The three hues pass the colour-vision checks for adjacent and all-pairs use;
# aqua is light on white, so every series is also labelled at its line.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

# The look of the chapter 3 and 4 schematics (scripts/make_thesis_schematics.py), used by the learning
# curves: dark slate text, thin lines and figures drawn at their printed size, so that an 8 pt label
# is 8 pt in the thesis. The text is one point smaller than on the schematics, at the author's request.
TEXT_WIDTH_IN = 154 / 25.4                 # the text block of the EiTI template
SLATE, RULE = "#26323D", "#BCC4CB"
SIZE_TEXT, SIZE_NOTE, SIZE_TITLE = 8, 7, 8.7
DASH = (0, (4.5, 3))                       # in units of the line width
# Series colours of the learning curves: muted blue, copper and teal in the spirit of the schematics
# (a 15% tint of the blue is close to their blue fill). Checked with the colour-vision and contrast
# checks of the dataviz palette validator against white: all pairs pass.
CURVE_1, CURVE_2, CURVE_3 = "#356fa8", "#cf6f3c", "#2c9b84"
REFERENCE = "#8E979F"   # neutral grey of a reference curve drawn under the compared series

FINAL_SEEDS = ("G5_STRONG", "G5_STRONG_S1", "G5_STRONG_S2")
BASE_SEEDS = ("G5_REF", "G5_REF_S1", "G5_REF_S2")


def pl(value: float, digits: int = 4) -> str:
    """A number with a decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def load_reviews(review_dir: Path) -> dict[str, dict]:
    """All runs found in REVIEW_*.json; a later file wins if a run appears twice."""
    runs: dict[str, dict] = {}
    for path in sorted(review_dir.glob("REVIEW_*.json")):
        runs.update(json.loads(path.read_text()))
    return runs


ZERO_LOSS_FILE = "ZERO_LOSS_BY_EPOCH.json"     # written by scripts/zero_loss_by_epoch.py


def with_zero_loss(runs: dict[str, dict], path: Path) -> dict[str, dict]:
    """``runs`` with the share of zero-loss steps in every epoch added to the runs that ``path`` holds."""
    shares = json.loads(path.read_text())
    return {name: {**run, "zero_loss_by_epoch": shares[name]["zero_loss_by_epoch"]} if name in shares else run
            for name, run in runs.items()}


def curve(run: dict) -> tuple[list[int], list[float]]:
    """(epochs, validation mAP) of one run."""
    return [int(e[0]) for e in run["evals"]], [float(e[1]) for e in run["evals"]]


def best_map(run: dict) -> float:
    return float(run["best"][1])


def mean_best(runs: dict[str, dict], names: tuple[str, ...]) -> float:
    return statistics.mean(best_map(runs[n]) for n in names)


def _style(ax) -> None:
    """Recessive axes and a solid hairline grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)


def _comma_axis(ax, digits: int = 2, step: float | None = None) -> None:
    """Decimal commas on the y axis; ``step`` puts the ticks on round values the labels can show."""
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    if step is not None:
        ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, digits)))


def _save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {out_dir / name}.pdf / .png")


def ladder_steps(runs: dict[str, dict], runs_dir: Path) -> list[tuple[str, float]]:
    """(label, validation mAP) of the starting variant and of the model after every change of the configuration.

    The ladder starts from the PK-BH variant of stage 1, not from the triplet-loss reference of table 5.1: the
    reference has the same configuration but was trained for 60 epochs, and the first four models here were
    all trained for 40. The first label names the starting variant as the summary table does, and each of the
    others names what has changed in the words of the thesis. The fifth step changes
    two things at once, the augmentation set and the number of epochs, and its value is the mean of the three
    final trainings, while the first four come from single trainings. Re-ranking is the combined variant."""
    steps = [
        ("wariant PK-BH\n(ResNet-18,\nAUG-MIN, 40 epok)", best_map(runs["G1_PK_BH"])),
        ("próbkowanie\nPK-SA", best_map(runs["G1_PK_SA_BH"])),
        ("zestaw\nAUG-MED", best_map(runs["G3_AUG_MED"])),
        ("ekstraktor\nResNet-34", best_map(runs["G4_R34"])),
        ("zestaw\nAUG-STRONG,\n60 epok", mean_best(runs, FINAL_SEEDS)),
    ]
    reranked = []
    for name in FINAL_SEEDS:
        path = runs_dir / name / "rerank_valid.json"
        if path.exists():
            reranked.append(json.loads(path.read_text())["best"]["both"]["metrics"]["mAP"])
    if len(reranked) == len(FINAL_SEEDS):
        steps.append(("re-ranking,\nwariant\nłączony", statistics.mean(reranked)))
    return steps


def ladder_gains(values: list[float]) -> list[float]:
    """Gains between consecutive values in percentage points, counted from the four decimals that the figure
    and the tables show, so that they agree with the differences given in the text (6.71, not 6.70)."""
    shown = [round(v, 4) for v in values]
    return [round(100 * (after - before), 2) for before, after in zip(shown, shown[1:])]


def draw_ladder(runs: dict[str, dict], runs_dir: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    steps = ladder_steps(runs, runs_dir)
    xs, ys = list(range(len(steps))), [v for _, v in steps]
    gains = ladder_gains(ys)
    if min(gains) <= 0:
        raise ValueError("a change lowered the mAP: the labels and their place assume a rising line")
    width = 0.9 * TEXT_WIDTH_IN                  # printed at 0.9 of the text width
    fig, ax = plt.subplots(figsize=(width, 0.54 * width))
    _curve_style(ax, xlabel="kolejne zmiany konfiguracji", ylabel="mAP")
    ax.plot(xs, ys, **_measured(CURVE_1, len(xs)))
    for x, y, gain in zip(xs, ys, [None, *gains], strict=True):
        # p.p. (punkt procentowy) is written with dots, as in the headers of the tables
        text = pl(y) if gain is None else f"{pl(y)}\n(+{pl(gain, 2)} p.p.)"
        # every label stands to the upper left of its point, over the segment that leads to it: the line
        # leaves the point to the right and upwards, and ran into the labels centred above the points
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(3, 6), ha="right",
                    va="bottom", fontsize=SIZE_NOTE, color=SLATE, linespacing=1.15)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for label, _ in steps], fontsize=SIZE_NOTE, color=SLATE)
    ax.set_xlim(-0.5, len(steps) - 0.5)
    # the axis starts on the labelled 0.65, and the room above 0.85 is for the label of the highest point
    low, high = 0.65, 0.87
    if not all(low + 0.01 < y < high - 0.03 for y in ys):
        raise ValueError("a point or its label would leave the plot: widen the y limits")
    ax.set_ylim(low, high)
    _comma_axis(ax, step=0.05)
    fig.tight_layout()
    _save(fig, out_dir, "narastajace_zyski")
    plt.close(fig)

# One file per learning-curve figure, so that each can sit in the section it belongs to.
CURVE_FIGURES = ("krzywe_augmentacja", "krzywe_klasyfikacja", "krzywe_konfiguracja_koncowa",
                 "krzywe_ustawienia_strat", "krzywe_odniesienie", "krzywe_dobor", "krzywe_ekstraktory",
                 "krzywe_weryfikacja_wariantow")

# The stage-5 variants drawn one per panel against the base configuration; ArcFace is left out, as its
# mAP stays far below the scale of the others (the thesis says so in the text).
STAGE5_VARIANT_PANELS = (("Pamięć XBM", "G5_XBM"), ("Próbkowanie PK", "G5_PK"),
                         ("Strata Circle", "G5_CIRCLE"), ("Strata Multi-Similarity", "G5_MS"))

# Stage 1: one panel per sampler, one colour per selection of triplets, in the same order in each panel.
# Both figures of the stage use them: validation mAP (krzywe_dobor) and the batch diagnostics
# (krzywe_partie_dobor), so that a colour stands for the same variant in both.
STAGE1_SELECTION = ((CURVE_1, "dobór BH"), (CURVE_2, "dobór SH"), (CURVE_3, "dobór BH i pamięć XBM"))
STAGE1_SAMPLERS = (("Próbkowanie PK", ("G1_PK_BH", "G1_PK_SH", "G1_PK_BH_XBM")),
                   ("Próbkowanie PK-SA", ("G1_PK_SA_BH", "G1_PK_SA_SH", "G1_PK_SA_BH_XBM")))


def _curve_style(ax, xlabel: str = "epoka", ylabel: str | None = "mAP",
                 title: str | None = None) -> None:
    """Axes of a learning-curve figure in the look of the chapter 3 and 4 schematics."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE, labelsize=SIZE_NOTE, length=0)
    ax.set_xlabel(xlabel, fontsize=SIZE_TEXT, color=SLATE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=SIZE_TEXT, color=SLATE)
    if title:
        ax.set_title(title, fontsize=SIZE_TITLE, color=SLATE)


BAND_ALPHA = 0.20      # the band of the trainings around their mean, in the plot and in the legend; the
                       # author chose 0.20, since at 0.15 it was hardly visible in print


def _band(ax, epochs, values: list, colour: str, measured: bool = False) -> None:
    """The mean of several trainings at every epoch over a band from the lowest to the highest of them;
    ``values`` holds the values of all trainings at each epoch. With ``measured`` the mean is drawn as
    evaluations (markers on a dashed line), otherwise as a continuous line."""
    epochs = list(epochs)
    ax.fill_between(epochs, [min(v) for v in values], [max(v) for v in values], color=colour,
                    alpha=BAND_ALPHA, linewidth=0)
    means = [statistics.mean(v) for v in values]
    if measured:
        ax.plot(epochs, means, **_measured(colour, len(epochs)))
    else:
        ax.plot(epochs, means, color=colour, linewidth=1.0, solid_capstyle="round")


def _measured(colour: str, points: int, linewidth: float = 0.8) -> dict:
    """Plot style of values measured at separate epochs: markers joined by a thin dashed line."""
    return dict(color=colour, linewidth=linewidth, linestyle=DASH, marker="o",
                markersize=4.2 if points <= 15 else 2.8, markeredgecolor="white", markeredgewidth=0.5)


BEST_LABEL = "wybrany model (najwyższe mAP)"


def _best_ring(markersize: float) -> dict:
    """An open circle drawn around the evaluation whose saved model gives the reported result."""
    return dict(linestyle="none", marker="o", markersize=markersize + 4.5, markerfacecolor="none",
                markeredgewidth=1.0)


def _curve_line(ax, run: dict, colour: str, from_epoch: int = 0, mark_best: bool = True, **kw):
    x, y = curve(run)
    x, y = zip(*[(a, b) for a, b in zip(x, y, strict=True) if a >= from_epoch], strict=True)
    style = {**_measured(colour, len(x)), **kw}
    ax.plot(x, y, **style)
    best_epoch = int(run["best"][0])
    if mark_best and best_epoch in x:
        i = x.index(best_epoch)
        ax.plot([x[i]], [y[i]], markeredgecolor=colour, zorder=4, **_best_ring(style["markersize"]))
    return x, y


def _legend_items(entries: list[tuple[str, str]], best: bool = False, extra: list | None = None):
    """Handles and labels of the series; ``best`` adds the open circle of the selected model and
    ``extra`` holds further (handle, label) pairs."""
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], **_measured(colour, 1)) for colour, _ in entries]
    labels = [label for _, label in entries]
    if best:
        handles.append(Line2D([0], [0], markeredgecolor=SLATE, **_best_ring(_measured(SLATE, 1)["markersize"])))
        labels.append(BEST_LABEL)
    for handle, label in extra or []:
        handles.append(handle)
        labels.append(label)
    return handles, labels


LEGEND = dict(frameon=False, fontsize=SIZE_NOTE, labelcolor=SLATE, handlelength=2.4)


def _curve_legend(ax, entries: list[tuple[str, str]], loc: str = "lower right", best: bool = False,
                  extra: list | None = None) -> None:
    """Legend inside the axes."""
    handles, labels = _legend_items(entries, best, extra)
    ax.legend(handles, labels, loc=loc, **LEGEND)


def _stacked_handler():
    """Legend handler for a pair of lines: two line samples, one above the other, in the space of one
    legend handle (the marks of the measured mAP over the continuous line of the training loss)."""
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D

    class Stacked(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            x0, x1 = -xdescent, -xdescent + width
            artists = []
            for line, share in zip(orig_handle, (0.85, 0.15), strict=True):
                y = -ydescent + share * height
                art = Line2D([x0, (x0 + x1) / 2, x1], [y, y, y])
                art.update_from(line)
                art.set_markevery([1])
                art.set_transform(trans)
                artists.append(art)
            return artists

    return Stacked()


def _stacked_entry(colour: str, solid: float = 1.0) -> tuple:
    """The two samples of one series for ``_stacked_handler``: its mAP marks and its loss line."""
    from matplotlib.lines import Line2D

    return Line2D([0], [0], **_measured(colour, 1)), Line2D([0], [0], color=colour, linewidth=solid)


class _BandSwatch:
    """Legend handle of the bands drawn around the means: one light patch per colour, side by side, each
    in the colour and transparency its band has in the plot."""

    def __init__(self, colours: tuple[str, ...]):
        self.colours = colours


def _band_handler():
    """Legend handler of ``_BandSwatch``: the patches in a strip across the middle of the handle."""
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.patches import Rectangle

    class Bands(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            part, strip = width / len(orig_handle.colours), 0.5 * height
            y = -ydescent + (height - strip) / 2
            return [Rectangle((-xdescent + i * part, y), part, strip, facecolor=colour, alpha=BAND_ALPHA,
                              linewidth=0, transform=trans)
                    for i, colour in enumerate(orig_handle.colours)]

    return Bands()


def _legend_below(fig, entries: list[tuple[str, str]], best: bool = False, extra: list | None = None,
                  ncol: int | None = None, solid: float | None = None, inline: list | None = None) -> None:
    """Legend centred under the axes: the series in one row (or ``ncol`` columns), followed in the same
    row by any ``inline`` (handle, label) pairs, and in a second row the open circle of the selected
    model and any ``extra`` (handle, label) pairs. With ``solid`` (a line width) each series shows,
    under its usual sample, the continuous line it has in another panel. Drawn after tight_layout, so
    that it never covers a line."""
    from matplotlib.lines import Line2D

    rows = []
    if entries:
        handles, labels = _legend_items(entries)
        if solid:
            handles = [(h, Line2D([0], [0], color=colour, linewidth=solid))
                       for h, (colour, _) in zip(handles, entries, strict=True)]
        for handle, label in inline or []:
            handles.append(handle)
            labels.append(label)
        rows.append((handles, labels))
    if best or extra:
        rows.append(_legend_items([], best, extra))
    top = 0.0
    for i, (handles, labels) in enumerate(rows):
        stacked = i == 0 and bool(solid)
        handler_map = {_BandSwatch: _band_handler(), **({tuple: _stacked_handler()} if stacked else {})}
        legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, top),
                            ncol=(ncol if i == 0 and ncol else len(labels)), columnspacing=1.5,
                            handler_map=handler_map,
                            **{**LEGEND, "handleheight": 1.9} if stacked else LEGEND)
        if stacked:   # a taller row: the next one starts right under it
            box = legend.get_window_extent(fig.canvas.get_renderer())
            top = (box.y0 - fig.bbox.y0) / fig.bbox.height + 0.005
        else:
            top -= 0.075


def draw_curves(runs: dict[str, dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    # augmentation on ResNet-18, three panels side by side: validation mAP every five epochs, and in
    # every epoch the mean training loss and the share of steps with zero loss (continuous lines).
    # With flips only, the loss keeps falling and more and more batches give no gradient while mAP
    # stays where it was after ten epochs. AUG-COLOR is not drawn, at the author's request.
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.5))
    augment = (("G1_PK_SA_BH", CURVE_1, "AUG-MIN"), ("G3_AUG_MED", CURVE_2, "AUG-MED"),
               ("G3_AUG_STRONG", CURVE_3, "AUG-STRONG"))
    _curve_style(left, ylabel=None, title="mAP")
    _curve_style(middle, ylabel=None, title="Strata treningowa")
    _curve_style(right, ylabel=None, title="Kroki z zerową stratą [%]")
    for ax in (left, middle, right):
        ax.set_xticks(list(range(0, 41, 10)))
        ax.set_xlim(0, 42)
    _comma_axis(left, step=0.05)
    _comma_axis(middle, digits=1, step=0.1)
    _comma_axis(right, digits=0, step=10)
    for name, colour, _ in augment:
        _curve_line(left, runs[name], colour)
        for ax, values in ((middle, runs[name]["train_loss_epoch"]),
                           (right, [100 * v for v in runs[name]["zero_loss_by_epoch"]])):
            ax.plot(range(1, len(values) + 1), [float(v) for v in values], color=colour, linewidth=1.0,
                    solid_capstyle="round")
    left.set_ylim(0.58, 0.81)
    middle.set_ylim(0, 0.4)
    right.set_ylim(0, 60)
    fig.tight_layout(w_pad=1.0)
    _legend_below(fig, [(colour, label) for _, colour, label in augment], best=True, solid=1.0)
    _save(fig, out_dir, CURVE_FIGURES[0])
    plt.close(fig)

    # both classification losses of stage 2 on ResNet-18, with and without weight decay, one row each:
    # validation mAP after every epoch next to the mean training loss of every epoch (a continuous line)
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 5.0))
    classification = (
        ("Entropia krzyżowa", ("G2_CE", "G2_CE_WD"), (0.30, 0.57), 12.5, 2),
        ("ArcFace", ("G2_ARC", "G2_ARC_WD"), (0.27, 0.67), 29, 5),
    )
    weight_decay = ((CURVE_1, "bez regularyzacji wag"), (CURVE_2, "z regularyzacją wag"))
    for (loss_name, pair, map_limits, loss_top, loss_step), (left, right) in zip(classification, axes, strict=True):
        _curve_style(left, ylabel=None, title=f"{loss_name}: mAP")
        _curve_style(right, ylabel=None, title=f"{loss_name}: strata treningowa")
        for ax in (left, right):
            ax.set_xticks(list(range(0, 41, 10)))
            ax.set_xlim(0, 41)
        _comma_axis(left, step=0.05)
        _comma_axis(right, digits=0, step=loss_step)
        for name, (colour, _) in zip(pair, weight_decay, strict=True):
            _curve_line(left, runs[name], colour)
            loss = [float(v) for v in runs[name]["train_loss_epoch"]]
            right.plot(range(1, len(loss) + 1), loss, color=colour, linewidth=1.0, solid_capstyle="round")
        left.set_ylim(*map_limits)
        right.set_ylim(0, loss_top)
    fig.tight_layout(h_pad=1.2)
    _legend_below(fig, list(weight_decay), best=True, solid=1.0)
    _save(fig, out_dir, CURVE_FIGURES[1])
    plt.close(fig)

    # stage 5 on ResNet-34, the base configuration (AUG-MED) against the same setup with AUG-STRONG, in
    # three panels as the stage-3 figure: validation mAP from epoch 10, and in every epoch the mean
    # training loss and the share of steps with zero loss. Each set is the mean of its three seeds over a
    # band from the lowest to the highest of them; the seeds select their models at different epochs, so
    # no single point is marked. AUG-MED and AUG-STRONG keep the colours of the stage-3 figure.
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.5))
    stage5_sets = ((BASE_SEEDS, CURVE_2, "AUG-MED"), (FINAL_SEEDS, CURVE_3, "AUG-STRONG"))
    _curve_style(left, ylabel=None, title="mAP")
    _curve_style(middle, ylabel=None, title="Strata treningowa")
    _curve_style(right, ylabel=None, title="Kroki z zerową stratą [%]")
    left.set_xticks(list(range(10, 61, 10)))
    left.set_xlim(8, 62)
    for ax in (middle, right):
        ax.set_xticks(list(range(0, 61, 10)))
        ax.set_xlim(0, 62)
    _comma_axis(left, step=0.02)
    _comma_axis(middle, digits=1, step=0.1)
    _comma_axis(right, digits=0, step=5)
    for names, colour, _ in stage5_sets:
        seeds = [dict(zip(*curve(runs[name]), strict=True)) for name in names]
        epochs = sorted(e for e in seeds[0] if e >= 10 and all(e in s for s in seeds))
        _band(left, epochs, [[s[e] for s in seeds] for e in epochs], colour, measured=True)
        for ax, key, scale in ((middle, "train_loss_epoch", 1.0), (right, "zero_loss_by_epoch", 100.0)):
            per_epoch = list(zip(*[[scale * float(v) for v in runs[n][key]] for n in names], strict=True))
            _band(ax, range(1, len(per_epoch) + 1), per_epoch, colour)
    left.set_ylim(0.72, 0.82)
    middle.set_ylim(0, 0.4)
    right.set_ylim(0, 20)
    fig.tight_layout(w_pad=1.0)
    # the band entry stands in the row of the series, in the colours of both bands, as the author asked
    band = _BandSwatch(tuple(colour for _, colour, _ in stage5_sets))
    _legend_below(fig, [(colour, f"{label}, średnia") for _, colour, label in stage5_sets], solid=1.0,
                  inline=[(band, "zakres trzech treningów")])
    _save(fig, out_dir, CURVE_FIGURES[2])
    plt.close(fig)

    # Multi-Similarity and Circle on ResNet-18, each in both settings of stage 2, side by side on one
    # mAP scale, over the triplet loss kept from stage 1 as a grey reference; each panel names its
    # settings, the open circle and the reference are explained once under both
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.7), sharey=True)
    panels = (
        ("Multi-Similarity", (("G2_MS", CURVE_1, "$\\lambda = 1{,}0$"), ("G2_MS_B05", CURVE_2, "$\\lambda = 0{,}5$"))),
        ("Circle", (("G2_CIRCLE", CURVE_1, "$(m, \\gamma) = (0{,}25;\\,64)$"),
                    ("G2_CIRCLE_M04", CURVE_2, "$(m, \\gamma) = (0{,}4;\\,80)$"))),
    )
    for ax, (title, series) in zip(axes, panels, strict=True):
        _curve_style(ax, ylabel="mAP" if ax is axes[0] else None, title=title)
        _comma_axis(ax, step=0.05)
        ax.set_xticks(list(range(0, 41, 10)))
        ax.set_xlim(0, 42)
        _curve_line(ax, runs["G1_PK_SA_BH"], REFERENCE, mark_best=False, zorder=1)
        for name, colour, _ in series:
            _curve_line(ax, runs[name], colour)
        _curve_legend(ax, [(colour, label) for _, colour, label in series])
    axes[0].set_ylim(0.52, 0.77)
    fig.tight_layout()
    reference = Line2D([0], [0], **_measured(REFERENCE, 1))
    _legend_below(fig, [], best=True, extra=[(reference, "strata trójkowa (margines 0,3)")])
    _save(fig, out_dir, CURVE_FIGURES[3])
    plt.close(fig)

    # the two cross-entropy reference runs (60 epochs): validation mAP, measured every five epochs,
    # next to the mean training loss of every epoch, which is drawn as a continuous line
    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.7))
    series = (("G0b_variant_K", CURVE_1, "bez regularyzacji wag"), ("G0c_variant_K_WD", CURVE_2, "z regularyzacją wag"))
    _curve_style(left, ylabel=None, title="mAP")
    _curve_style(right, ylabel=None, title="Strata treningowa (średnia w epoce)")
    for ax in (left, right):
        ax.set_xticks(list(range(0, 61, 10)))
        ax.set_xlim(0, 62)
    _comma_axis(left, step=0.05)
    for name, colour, _ in series:
        _curve_line(left, runs[name], colour)
    left.set_ylim(0.33, 0.58)
    _comma_axis(right, digits=0, step=2)
    for name, colour, _ in series:
        loss = [float(v) for v in runs[name]["train_loss_epoch"]]
        right.plot(range(1, len(loss) + 1), loss, color=colour, linewidth=1.0, solid_capstyle="round")
    right.set_ylim(0, 12.5)
    fig.tight_layout()
    _legend_below(fig, [(colour, label) for _, colour, label in series], best=True, solid=1.0)
    _save(fig, out_dir, CURVE_FIGURES[4])
    plt.close(fig)

    # stage 1 on ResNet-18: batch-hard, semi-hard and batch-hard with XBM, one panel per sampler on one
    # mAP scale; the random sampler stays close to the untrained network and is left out
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.7), sharey=True)
    selection, samplers = STAGE1_SELECTION, STAGE1_SAMPLERS
    for ax, (title, names) in zip(axes, samplers, strict=True):
        _curve_style(ax, ylabel="mAP" if ax is axes[0] else None, title=title)
        _comma_axis(ax, step=0.05)
        ax.set_xticks(list(range(0, 41, 10)))
        ax.set_xlim(0, 42)
        for name, (colour, _) in zip(names, selection, strict=True):
            _curve_line(ax, runs[name], colour)
    axes[0].set_ylim(0.54, 0.77)
    fig.tight_layout()
    _legend_below(fig, list(selection), best=True)
    _save(fig, out_dir, CURVE_FIGURES[5])
    plt.close(fig)

    # stage 4, the eight feature extractors: validation mAP every five epochs over the mean training loss
    # of every epoch, which can be compared between the networks because the loss and the augmentation
    # are the same. One column per group of EXTRACTOR_COLUMNS, each row on one scale; ResNet-18 (the
    # stage-3 run) is the grey reference in every panel. A column's legend sits in its loss panel, whose
    # lower part stays empty, so that it never covers the dip of VGG16-BN + fc after epoch 15.
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, 4.6), sharey="row")
    reference_run = BACKBONE_RUNS["R18"][0]
    for column, (title, codes) in enumerate(EXTRACTOR_COLUMNS):
        top, bottom = axes[0][column], axes[1][column]
        _curve_style(top, xlabel="", ylabel="mAP" if column == 0 else None, title=title)
        _curve_style(bottom, ylabel="strata treningowa" if column == 0 else None)
        for ax in (top, bottom):
            ax.set_xticks(list(range(0, 41, 10)))
            ax.set_xlim(0, 42)
        _comma_axis(top, step=0.05)
        _comma_axis(bottom, digits=1, step=0.1)
        series = [(*BACKBONE_RUNS[code], colour) for code, colour in zip(codes, (CURVE_1, CURVE_2, CURVE_3))]
        for name, colour, zorder in [(reference_run, REFERENCE, 1), *((run, c, 2) for run, _, c in series)]:
            _curve_line(top, runs[name], colour, mark_best=colour != REFERENCE, zorder=zorder)
            loss = [float(v) for v in runs[name]["train_loss_epoch"]]
            bottom.plot(range(1, len(loss) + 1), loss, color=colour, linewidth=1.0, solid_capstyle="round",
                        zorder=zorder)
        bottom.legend([_stacked_entry(colour) for *_, colour in series], [label for _, label, _ in series],
                      loc="lower left", handler_map={tuple: _stacked_handler()}, **{**LEGEND, "handleheight": 1.9})
    axes[0][0].set_ylim(0.60, 0.82)
    axes[1][0].set_ylim(0, 0.4)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    ring = Line2D([0], [0], markeredgecolor=SLATE, **_best_ring(_measured(SLATE, 1)["markersize"]))
    fig.legend([_stacked_entry(REFERENCE), ring], [BACKBONE_RUNS["R18"][1], BEST_LABEL], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=1.5, handler_map={tuple: _stacked_handler()},
               **{**LEGEND, "handleheight": 1.9})
    _save(fig, out_dir, CURVE_FIGURES[6])
    plt.close(fig)

    # stage 5, the variants of STAGE5_VARIANT_PANELS one per panel, on one mAP scale from epoch 10 as
    # figure 5.8; in every panel the base configuration trained with seed 0, against which the table
    # gives the differences of the variants (all trained with seed 0), is the grey reference
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.3), sharex=True, sharey=True)
    for ax, (title, name) in zip(axes.flat, STAGE5_VARIANT_PANELS, strict=True):
        spec = ax.get_subplotspec()
        _curve_style(ax, xlabel="epoka" if spec.is_last_row() else "",
                     ylabel="mAP" if spec.is_first_col() else None, title=title)
        _comma_axis(ax, step=0.04)
        ax.set_xticks(list(range(10, 61, 10)))
        ax.set_xlim(8, 62)
        _curve_line(ax, runs[BASE_SEEDS[0]], REFERENCE, from_epoch=10, mark_best=False, zorder=1)
        _curve_line(ax, runs[name], CURVE_1, from_epoch=10, zorder=2)
    axes[0][0].set_ylim(0.64, 0.82)
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    variant = Line2D([0], [0], **_measured(CURVE_1, 1))
    reference = Line2D([0], [0], **_measured(REFERENCE, 1))
    _legend_below(fig, [], best=True, extra=[(variant, "wariant"), (reference, "konfiguracja bazowa (ziarno 0)")])
    _save(fig, out_dir, CURVE_FIGURES[7])
    plt.close(fig)


def validation_curve_from_log(path: Path) -> tuple[list[int], list[float]]:
    """Read each evaluation with the one-based epoch it followed, including for interrupted runs."""
    epochs, values = [], []
    epoch = None
    with path.open() as log:
        for line in log:
            if line.startswith("Epoch "):
                epoch = int(line.split(":", 1)[0].split()[1]) + 1
            elif line.lstrip().startswith("Eval: mAP="):
                if epoch is None:
                    raise ValueError(f"{path}: validation before the first completed epoch")
                epochs.append(epoch)
                values.append(float(line.split("mAP=", 1)[1].split()[0]))
    if not epochs:
        raise ValueError(f"{path}: no validation results")
    return epochs, values


# The columns of the initialisation figure: the panel title, the run with ImageNet weights and the same
# run from random weights. G6_SCRATCH was stopped early and has no review entry. The titles name the loss
# only, as the panels of the stage-5 figure do; the caption gives the sampling and the augmentation set
# of both pairs.
INITIALISATION_PAIRS = (("Strata trójkowa", "G5_STRONG", "G6_SCRATCH"),
                        ("Strata Circle", "G5_CIRCLE", "G6_SCRATCH_CIRCLE"))
STOPPED_RUN = "G6_SCRATCH"
BATCH_DISTANCE_FILE = "BATCH_DISTANCE_BY_EPOCH.json"     # written by scripts/batch_distance_by_epoch.py


def initialisation_series(runs: dict[str, dict], runs_dir: Path) -> list[tuple[str, list[dict]]]:
    """Each column of the initialisation figure: its title and, for the run with ImageNet weights and
    the run from random weights, the validation mAP after every evaluated epoch and the epoch of the
    selected model. The stopped run is read from its training log, and its selected model is the one
    with the highest mAP, from which its checkpoint was kept."""
    columns = []
    for title, *names in INITIALISATION_PAIRS:
        series = []
        for name in names:
            if name == STOPPED_RUN:
                epochs, values = validation_curve_from_log(runs_dir / name / "stdout.log")
                best = epochs[values.index(max(values))]
            else:
                epochs, values = curve(runs[name])
                best = int(runs[name]["best"][0])
            series.append({"name": name, "epochs": list(epochs), "mAP": list(values), "best": best})
        columns.append((title, series))
    return columns


def draw_initialisation(runs: dict[str, dict], runs_dir: Path, distance: dict[str, dict], out_dir: Path) -> None:
    """Top row: validation mAP with the selected model ringed. Bottom row: the mean distance between the
    L2-normalised embeddings of the crops of a training batch, averaged over every complete epoch
    (``distance`` as written by scripts/batch_distance_by_epoch.py). Both initialisations are drawn as
    the series of the other learning curves are, with circles and ticks every ten epochs from 0. The
    training from random weights with the triplet loss was stopped after 20 epochs; a label with a short
    dark arrow to its last evaluation says so."""
    import matplotlib.pyplot as plt

    columns = initialisation_series(runs, runs_dir)
    width = 0.9 * TEXT_WIDTH_IN                  # printed at 0.9 of the text width, as the author set it
    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(width, 4.1))
    for column, (title, series) in enumerate(columns):
        top, bottom = axes[0, column], axes[1, column]
        for run, colour in zip(series, (CURVE_1, CURVE_2), strict=True):
            style = _measured(colour, len(run["epochs"]))
            top.plot(run["epochs"], run["mAP"], **style)
            i = run["epochs"].index(run["best"])
            top.plot([run["epochs"][i]], [run["mAP"][i]], markeredgecolor=colour, zorder=4,
                     **_best_ring(style["markersize"]))
            values = distance[run["name"]]["distance_by_epoch"]
            bottom.plot(range(1, len(values) + 1), values, color=colour, linewidth=1.0, solid_capstyle="round")
        _curve_style(top, xlabel="", ylabel="mAP" if column == 0 else None, title=title)
        _curve_style(bottom, ylabel="średnia odległość w partii" if column == 0 else None)
        _comma_axis(top, step=0.1)
        _comma_axis(bottom, digits=1, step=0.5)
    axes[1, 0].set_xticks(list(range(0, 61, 10)))
    axes[1, 0].set_xlim(0, 62)
    axes[0, 0].set_ylim(0.195, 0.845)
    axes[1, 0].set_ylim(-0.03, 1.6)
    stopped = columns[0][1][1]
    axes[0, 0].annotate("przerwanie treningu", xy=(stopped["epochs"][-1], stopped["mAP"][-1]),
                        xytext=(27, 0.34), ha="left", va="center", fontsize=SIZE_NOTE, color=SLATE,
                        arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.7, mutation_scale=6,
                                        shrinkA=2, shrinkB=4, relpos=(0, 0.5)))
    fig.tight_layout()
    _legend_below(fig, [(CURVE_1, "wagi ImageNet"), (CURVE_2, "wagi losowe")], best=True, solid=1.0)
    _save(fig, out_dir, "krzywe_inicjalizacja")
    plt.close(fig)


HARDNESS_FILE = "BATCH_HARDNESS_BY_EPOCH.json"     # written by scripts/batch_hardness_by_epoch.py


def _line_items(entries: list[tuple[str, str]]) -> list[tuple]:
    """(handle, label) pairs of series drawn only as continuous lines, for a figure without evaluations."""
    from matplotlib.lines import Line2D

    return [(Line2D([0], [0], color=colour, linewidth=1.0, solid_capstyle="round"), label)
            for colour, label in entries]


def draw_sampling_batches(hardness: dict[str, dict], out_dir: Path) -> None:
    """Stage 1 laid out as krzywe_dobor: one column per sampler, one colour per selection of triplets.
    Top row: the share of the anchors of a training batch that form a hard triplet, the mean of the
    measurements of every epoch. Bottom row: the share of the steps of every epoch with zero loss.
    Both are values of every epoch, so every series is a continuous line, in the legend as well
    (``hardness`` as written by scripts/batch_hardness_by_epoch.py)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(TEXT_WIDTH_IN, 4.5))
    for column, (title, names) in enumerate(STAGE1_SAMPLERS):
        top, bottom = axes[0, column], axes[1, column]
        _curve_style(top, xlabel="", ylabel="kotwice z trójką trudną [%]" if column == 0 else None, title=title)
        _curve_style(bottom, ylabel="kroki z zerową stratą [%]" if column == 0 else None)
        _comma_axis(top, digits=0, step=20)
        _comma_axis(bottom, digits=0, step=10)
        for name, (colour, _) in zip(names, STAGE1_SELECTION, strict=True):
            for ax, key in ((top, "hard_triplets_by_epoch"), (bottom, "zero_loss_by_epoch")):
                values = [100 * v for v in hardness[name][key]]
                ax.plot(range(1, len(values) + 1), values, color=colour, linewidth=1.0, solid_capstyle="round")
    axes[1, 0].set_xticks(list(range(0, 41, 10)))
    axes[1, 0].set_xlim(0, 42)
    axes[0, 0].set_ylim(0, 80)
    axes[1, 0].set_ylim(0, 60)
    fig.tight_layout()
    _legend_below(fig, [], extra=_line_items(list(STAGE1_SELECTION)))
    _save(fig, out_dir, "krzywe_partie_dobor")
    plt.close(fig)


# The same change of the configuration in stage 1 and in stage 5, one panel per change: (title, (variant,
# reference) of stage 1, (variant, reference) of stage 5). All six runs were trained with seed 0, and every
# pair was evaluated at the same epochs. Stage 5 compares PK and XBM with the base configuration (PK-SA-BH).
STAGE_DIFFERENCE_PANELS = (
    ("Próbkowanie PK-SA wobec PK", (("G1_PK_SA_BH", "G1_PK_BH"), ("G5_REF", "G5_PK"))),
    ("Dobór BH i pamięć XBM wobec doboru BH", (("G1_PK_SA_BH_XBM", "G1_PK_SA_BH"), ("G5_XBM", "G5_REF"))),
)
STAGE_DIFFERENCE_SERIES = ((CURVE_1, "etap 1 (ResNet-18, AUG-MIN, 40 epok)"),
                           (CURVE_2, "etap 5 (ResNet-34, AUG-MED, 60 epok)"))
# y limits of the two panels and the step of their ticks, in percentage points
STAGE_DIFFERENCE_LIMITS = ((0, 12, 2), (-20, 4, 4))


def map_differences(variant: dict, reference: dict) -> tuple[list[int], list[float]]:
    """(epochs, mAP of ``variant`` minus mAP of ``reference`` in percentage points) at every evaluation,
    counted from the four decimals that the tables and the text show, as the gains of the ladder: from the
    saved results in full the last difference of XBM in stage 5 would be -0.47, while the text gives
    0.7980 against 0.8028, that is 0.48 less. Both runs must have been evaluated at the same epochs."""
    epochs, variant_map = curve(variant)
    reference_epochs, reference_map = curve(reference)
    if epochs != reference_epochs:
        raise ValueError(f"the runs were evaluated at different epochs: {epochs} and {reference_epochs}")
    return epochs, [round(100 * (round(a, 4) - round(b, 4)), 2) for a, b in zip(variant_map, reference_map)]


def points_label(value: float) -> str:
    """Whole percentage points on an axis, with a typographic minus below zero."""
    text = pl(value, 0)
    return "0" if text in ("-0", "0") else text.replace("-", "−")


def draw_stage_differences(runs: dict[str, dict], out_dir: Path) -> None:
    """The difference of validation mAP between the runs of STAGE_DIFFERENCE_PANELS after every evaluation,
    stage 1 and stage 5 in the colours of STAGE_DIFFERENCE_SERIES. Evaluations, so markers on a dashed line.
    The panels have their own scales, so each names its y axis, and a line marks equal mAP."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.7))
    for ax, (title, pairs), (low, high, step) in zip(axes, STAGE_DIFFERENCE_PANELS, STAGE_DIFFERENCE_LIMITS,
                                                     strict=True):
        _curve_style(ax, ylabel="różnica mAP [p.p.]", title=title)
        ax.axhline(0, color=RULE, linewidth=0.8, zorder=1)
        ax.set_xticks(list(range(0, 61, 10)))
        ax.set_xlim(0, 62)
        for (variant, reference), (colour, _) in zip(pairs, STAGE_DIFFERENCE_SERIES, strict=True):
            epochs, values = map_differences(runs[variant], runs[reference])
            if not all(low < v < high for v in values):
                raise ValueError(f"{variant} against {reference} leaves the y limits {low} to {high}: widen them")
            ax.plot(epochs, values, zorder=2, **_measured(colour, len(epochs)))
        ax.set_ylim(low, high)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: points_label(v)))
    fig.tight_layout(w_pad=2.0)
    _legend_below(fig, list(STAGE_DIFFERENCE_SERIES))
    _save(fig, out_dir, "krzywe_roznice_etapow")
    plt.close(fig)


def dimension_points(runs: dict[str, dict]) -> list[tuple[int, float, float, float]]:
    """(D, mAP, lowest, highest); D = 512 is the mean of the three final seeds with their range."""
    points = []
    for d, name in ((64, "G6_D64"), (128, "G6_D128"), (256, "G6_D256"), (1024, "G6_D1024")):
        v = best_map(runs[name])
        points.append((d, v, v, v))
    final = [best_map(runs[n]) for n in FINAL_SEEDS]
    points.append((512, statistics.mean(final), min(final), max(final)))
    return sorted(points)


def draw_dimension(runs: dict[str, dict], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    pts = dimension_points(runs)
    xs = list(range(len(pts)))
    ys = [p[1] for p in pts]
    width = 0.75 * TEXT_WIDTH_IN                 # printed at 0.75 of the text width, as the author set it
    fig, ax = plt.subplots(figsize=(width, 0.62 * width))
    _curve_style(ax, xlabel="wymiar wektora cech", ylabel="mAP")
    seed_range = None
    for x, (_, mean, low, high) in zip(xs, pts, strict=True):
        if high > low:     # the range of the three seeds of D = 512: a vertical segment with short caps,
                           # strong enough to be seen in print, as the text and the caption point to it
            seed_range = ax.errorbar([x], [mean], yerr=[[mean - low], [high - mean]], fmt="none",
                                     ecolor=CURVE_1, elinewidth=1.1, capsize=3, capthick=1.1, alpha=0.8,
                                     zorder=1)
    ax.plot(xs, ys, **_measured(CURVE_1, len(xs)))
    for x, (_, mean, _, high) in zip(xs, pts, strict=True):   # above the top of the seed range
        ax.annotate(pl(mean), (x, high), textcoords="offset points", xytext=(0, 6), ha="center",
                    fontsize=SIZE_NOTE, color=SLATE)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(p[0]) for p in pts], fontsize=SIZE_NOTE, color=SLATE)
    ax.set_xlim(-0.45, len(xs) - 0.55)           # the labels of the outer points clear of the axes
    ax.set_ylim(0.79, 0.83)
    _comma_axis(ax, step=0.01)
    fig.tight_layout()
    # the segment is named under the plot in the words of the legend of the final configuration figure,
    # so that it is not taken for a confidence interval, which the text gives for many differences
    if seed_range is not None:
        _legend_below(fig, [], extra=[(seed_range, "zakres trzech treningów")])
    _save(fig, out_dir, "wymiar_embeddingu")
    plt.close(fig)

# backbone code in speed.json -> (run with the 40-epoch result of the backbone axis, label on the figure)
BACKBONE_RUNS: dict[str, tuple[str, str]] = {
    "R18": ("G3_AUG_MED", "ResNet-18"),
    "R34": ("G4_R34", "ResNet-34"),
    "EB1": ("G4_EB1", "EfficientNet-B1"),
    "EB2": ("G4_EB2", "EfficientNet-B2"),
    "VGG11-BN-CONV": ("G4_VGG11_BN_CONV", "VGG11-BN"),
    "VGG16-BN-CONV": ("G4_VGG16_BN_CONV", "VGG16-BN"),
    "VGG11-BN": ("G4_VGG11_BN", "VGG11-BN + fc"),
    "VGG16-BN": ("G4_VGG16_BN", "VGG16-BN + fc"),
}

# columns of the stage-4 learning-curve figure, as codes of BACKBONE_RUNS. At most three series per panel:
# the series palette passes its colour-vision checks for three hues, and a fourth hue or lighter steps
# of the same hues did not. ResNet-18 is drawn as the grey reference in every panel instead.
EXTRACTOR_COLUMNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ResNet i EfficientNet", ("R34", "EB2", "EB1")),
    ("VGG", ("VGG16-BN-CONV", "VGG11-BN-CONV")),
    ("VGG + fc", ("VGG16-BN", "VGG11-BN")),
)


def cost_points(runs: dict[str, dict], speed: dict) -> list[dict]:
    """One point per backbone: inference time, validation mAP, parameters, label."""
    points = []
    for row in speed["results"]:
        run, label = BACKBONE_RUNS[row["backbone"]]
        points.append({
            "label": label, "ms": row["inference_ms_per_image"], "mAP": best_map(runs[run]),
            "parameters": row["parameters"],
        })
    return points


def draw_cost(runs: dict[str, dict], speed: dict, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    pts = cost_points(runs, speed)
    width = 0.85 * TEXT_WIDTH_IN                 # printed at 0.85 of the text width, as the author set it
    fig, ax = plt.subplots(figsize=(width, 0.6 * width))
    # the time on the x axis is the batch time divided by its 64 crops, the inverse of the throughput, not
    # the latency of a single crop, which the cost table gives as well; the label says so, and the caption
    # gives the size of the batch
    _curve_style(ax, xlabel="średni czas przetworzenia wycinka w partii [ms]", ylabel="mAP")
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.scatter([p["ms"] for p in pts], [p["mAP"] for p in pts], s=26, color=CURVE_1,
               edgecolors="white", linewidths=0.6, zorder=3)
    for p in pts:
        ax.annotate(f"{p['label']}\n{pl(p['parameters'] / 1e6, 1)} mln", (p["ms"], p["mAP"]),
                    textcoords="offset points", xytext=(5, 0), ha="left", va="center",
                    fontsize=SIZE_NOTE, color=SLATE, linespacing=1.1)
    # the x axis ends on the round 0.8 ms, which leaves room for the labels right of the slowest variant
    # (0.61 ms); ticks every 0.1 ms with one decimal, which is all the scale needs
    if max(p["ms"] for p in pts) > 0.65:
        raise ValueError("the labels right of the slowest variant would not fit: widen the x limits")
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, 1)))
    # the x labels sit a little lower than by default, so that "0,0" keeps clear of "0,76" at the corner
    ax.tick_params(axis="x", pad=6)
    # round limits a tick below the lowest and above the highest point, so that neither the best mAP
    # (0.8083) nor the two "+ fc" variants (0.770) touch the edge of the plot
    low, high = 0.76, 0.82
    if not all(low + 0.005 < p["mAP"] < high - 0.005 for p in pts):
        raise ValueError("a point lies within half a tick of the edge of the plot: widen the y limits")
    ax.set_ylim(low, high)
    _comma_axis(ax, step=0.01)
    fig.tight_layout()
    _save(fig, out_dir, "dokladnosc_wobec_kosztu")
    plt.close(fig)

# preset key in the code -> name used in the thesis ("aug-bot" is called AUG-COLOR there)
AUGMENT_LABELS: dict[str, str] = {
    "aug-min": "AUG-MIN", "aug-med": "AUG-MED", "aug-strong": "AUG-STRONG", "aug-bot": "AUG-COLOR",
}


def draw_augmentations(
    catalog_path: Path, out_dir: Path, n_crops: int = 2, n_draws: int = 6, seed: int = 3
) -> None:
    """Each preset applied ``n_draws`` times to the same training crops; first column: the crop itself."""
    import pyarrow.dataset  # noqa: F401  (before torch, see scripts/eval_checkpoint.py)
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from PIL import Image

    from soccernet_reid.data.catalog import load_catalog
    from soccernet_reid.transforms import IMAGENET_MEAN, IMAGENET_STD, build_transform

    catalog = load_catalog(catalog_path)
    train = catalog[(catalog["split"] == "train") & (catalog["height"] >= 150)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    paths = [train.loc[int(i), "path"] for i in sorted(rng.choice(len(train), size=n_crops, replace=False))]
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    plain = build_transform("eval")

    torch.manual_seed(seed)
    n_rows, n_cols = n_crops * len(AUGMENT_LABELS), n_draws + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(0.95 * n_cols + 0.5, 1.85 * n_rows))
    for c, path in enumerate(paths):
        with Image.open(path) as im:
            im = im.convert("RGB")
            for r, (level, label) in enumerate(AUGMENT_LABELS.items()):
                row = c * len(AUGMENT_LABELS) + r
                transform = build_transform(level)
                for col in range(n_cols):
                    ax = axes[row][col]
                    x = plain(im) if col == 0 else transform(im)
                    ax.imshow((x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                axes[row][0].set_ylabel(label, fontsize=8, color=INK)
    axes[0][0].set_title("oryginał", fontsize=8, color=INK)
    axes[0][(n_cols + 1) // 2].set_title("losowe przekształcenia tego samego wycinka", fontsize=8, color=INK)
    fig.tight_layout(pad=0.3)
    _save(fig, out_dir, "przyklady_augmentacji")
    plt.close(fig)


def cmc_curve(emb: dict, catalog, split: str, max_rank: int = 10) -> list[float]:
    """CMC(k) for k = 1..max_rank: share of queries with a correct crop among the first k results.

    Uses the ranking of the evaluation (cosine, gallery of the query's action), so
    CMC(1), CMC(5) and CMC(10) are the Rank-1 / 5 / 10 of the result tables.
    """
    import numpy as np

    from soccernet_reid.eval.ranking import compute_rankings

    sub = catalog[catalog["split"] == split]
    q_person = sub[sub["role"] == "query"].set_index("bbox_idx")["person_uid"]
    g_person = sub[sub["role"] == "gallery"].set_index("bbox_idx")["person_uid"].to_dict()
    q_ids = [int(b) for b in emb["query_bbox_idx"]]
    rankings = compute_rankings(
        query_feats=emb["query_feats"], gallery_feats=emb["gallery_feats"],
        query_bbox_idx=q_ids, gallery_bbox_idx=[int(b) for b in emb["gallery_bbox_idx"]],
        query_actions=[int(a) for a in emb["query_action_idx"]],
        gallery_actions=[int(a) for a in emb["gallery_action_idx"]],
        distance="cosine",
    )
    hits = np.zeros(max_rank, dtype=np.int64)
    for qb in q_ids:
        person = int(q_person.at[qb])
        first = next((r for r, gb in enumerate(rankings[str(qb)][:max_rank]) if int(g_person[gb]) == person), None)
        if first is not None:
            hits[first:] += 1
    return (hits / len(q_ids)).tolist()


# (label on the figure, colour, runs whose curves are averaged). The labels name the models as the
# caption and the text do; the classification model is the stage-2 ArcFace run with weight decay.
CMC_SERIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("konfiguracja końcowa (średnia z trzech treningów)", CURVE_1, FINAL_SEEDS),
    ("punkt odniesienia ze stratą trójkową", CURVE_2, ("G0a_reference",)),
    ("model ze stratą ArcFace i regularyzacją wag", CURVE_3, ("G2_ARC_WD",)),
)


def cmc_series(runs_dir: Path, catalog, max_rank: int = 10) -> list[tuple[str, str, list[float]]]:
    """(label, colour, CMC values) per series; each curve is checked against the saved Rank-1 / 5 / 10."""
    import numpy as np

    out = []
    for label, colour, names in CMC_SERIES:
        curves = []
        for name in names:
            with np.load(runs_dir / name / "embeddings_valid.npz", allow_pickle=False) as data:
                emb = {k: data[k] for k in data.files}
            values = cmc_curve(emb, catalog, str(emb["split"]), max_rank)
            saved = json.loads((runs_dir / name / "eval_valid.json").read_text())
            for k in (1, 5, 10):
                if k <= max_rank and abs(values[k - 1] - saved[f"rank-{k}"]) > 1e-6:
                    raise SystemExit(f"{name}: CMC({k}) = {values[k - 1]:.6f}, saved Rank-{k} = {saved[f'rank-{k}']:.6f}")
            curves.append(values)
        out.append((label, colour, np.mean(curves, axis=0).tolist()))
    return out


def draw_cmc(runs_dir: Path, catalog_path: Path, out_dir: Path, max_rank: int = 10) -> None:
    import pyarrow.dataset  # noqa: F401  (before anything that may load torch)
    import matplotlib.pyplot as plt

    from soccernet_reid.data.catalog import load_catalog

    series = cmc_series(runs_dir, load_catalog(catalog_path), max_rank)
    ks = list(range(1, max_rank + 1))
    width = 0.75 * TEXT_WIDTH_IN                 # printed at 0.75 of the text width
    fig, ax = plt.subplots(figsize=(width, 0.66 * width))
    # the y axis is named by the measure, as the other figures name it mAP: the value of the curve at k
    # is the Rank-k of the text, where k is set in italics, and the ranking is counted in crops
    _curve_style(ax, xlabel="$k$ (liczba pierwszych wycinków rankingu)", ylabel="Rank-$k$")
    for label, colour, values in series:
        ax.plot(ks, values, **_measured(colour, len(ks)))
        # the curves meet on the right, so the values are written where they differ: at k = 1, with
        # four decimals, as the Rank-1 of the tables and the values on the other figures
        ax.annotate(pl(values[0]), (1, values[0]), textcoords="offset points", xytext=(-6, 0),
                    ha="right", va="center", fontsize=SIZE_NOTE, color=SLATE)
        print(f"{label}: " + " ".join(pl(v, 4) for v in values))
    ax.set_xticks(ks)
    ax.set_xlim(-0.5, max_rank + 0.4)      # room on the left for the values at k = 1
    ax.set_ylim(0.5, 1.0)
    # two decimals, as on the mAP axes of the other figures; ticks every 0.05, which the author chose
    # so that the values between the evaluated positions can be read off the grid
    _comma_axis(ax, step=0.05, digits=2)
    fig.tight_layout()
    _legend_below(fig, [(colour, label) for label, colour, _ in series], ncol=1)
    _save(fig, out_dir, "krzywe_cmc")
    plt.close(fig)


# The retrieval examples of section 5.9. The final model is the training of the final configuration with
# seed 0; the reference model is the triplet-loss reference of table 5.1 (ResNet-18, PK, AUG-MIN, 60 epochs).
RETRIEVAL_FINAL, RETRIEVAL_REFERENCE = "G5_STRONG", "G0a_reference"
# The queries are drawn by scripts/visualize_retrieval.py with seed 0, as for the first version of these
# figures, so the examples did not change when the figures were redrawn: six random validation queries,
# six random ones whose first result shows another person, and four random ones that exactly one of the
# two models answers with the right person at the first position.
RETRIEVAL_SEED, RETRIEVAL_RANDOM, RETRIEVAL_FAILURES, RETRIEVAL_DIFFERING = 0, 6, 6, 4
RETRIEVAL_TOP_K = 5                        # the first five results, those counted by Rank-5
# The frame colours of the task figure of chapter 1 (scripts/make_thesis_schematics.py).
FRAME_QUERY, FRAME_SAME, FRAME_OTHER = BLUE, "#1a9641", "#d7191c"
FRAME_LEGEND = ((FRAME_QUERY, "zapytanie"), (FRAME_SAME, "ta sama osoba"), (FRAME_OTHER, "inna osoba"))
# The printed geometry, in points. A crop is shown at the proportions of the network input (128 x 256),
# as on the task figure; 31-point crops let two queries with their first five results fill the text width.
CROP_W, CROP_H = 31.0, 62.0
CROP_GAP, QUERY_GAP = 3.0, 9.0             # between neighbouring results; between a query and its results
FRAME_WIDTH = 1.5
NUMBER_DROP = 8.5                          # from the lower edge of a crop to the baseline of the number under it
ROW_SPACE = 18.5                           # from the lower edge of a row of crops to the upper edge of the next
SIDE = 2.0                                 # room at both sides for "zapytanie", which is wider than a crop
LEGEND_BOTTOM, LEGEND_AREA = 3.0, 33.5     # the legend row; the lowest crops end LEGEND_AREA above the bottom
COMPARISON_WIDTH = 0.9                     # of the text width, the width at which the thesis prints it


def similarity_label(value: float) -> str:
    """A cosine similarity with a decimal comma and a typographic minus. Three decimals, as the text gives
    the similarities: with two, neighbouring results of two examples showed the same number, one of them a
    wrong crop ranked just above the right one. The measures of the tables keep their four decimals."""
    text = pl(value, 3)
    if text in ("-0,000", "0,000"):
        return "0,000"
    return text.replace("-", "−")


def check_retrieval_rows(rows: list[dict], top_k: int = RETRIEVAL_TOP_K, ordered: bool = True) -> None:
    """Each drawn query must show its first correct crop among the first ``top_k`` results, and the shown
    similarities must fall from left to right, as the ranking they come from does. Re-ranked rows are
    checked with ``ordered=False``: re-ranking orders the crops by other scores than these similarities."""
    for row in rows:
        if row["first_correct"] is None or row["first_correct"] > top_k:
            raise SystemExit(f"query {row['bbox_idx']}: first correct crop at {row['first_correct']}, "
                             f"after the {top_k} results drawn")
        if not ordered:
            continue
        shown = [g["similarity"] for g in row["gallery"][:top_k]]
        if any(b > a + 1e-9 for a, b in zip(shown, shown[1:])):
            raise SystemExit(f"query {row['bbox_idx']}: similarities not in ranking order: {shown}")


def retrieval_examples(runs_dir: Path, catalog) -> tuple[list[dict], list[dict], list[tuple[dict, dict]]]:
    """(random queries, failures, (final, reference) rows of the queries only one model answers at the first
    position) of the validation set. The rankings are checked against the saved mAP and Rank-1."""
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from visualize_retrieval import rank_queries, select_differing, select_queries

    ranked = {}
    for name in (RETRIEVAL_FINAL, RETRIEVAL_REFERENCE):
        with np.load(runs_dir / name / "embeddings_valid.npz", allow_pickle=False) as data:
            emb = {k: data[k] for k in data.files}
        rows = rank_queries(emb, catalog, "valid")
        saved = json.loads((runs_dir / name / "eval_valid.json").read_text())
        found = {"mAP": statistics.mean(r["ap"] for r in rows),
                 "rank-1": statistics.mean(r["first_correct"] == 1 for r in rows)}
        for key, value in found.items():
            if abs(value - saved[key]) > 1e-6:
                raise SystemExit(f"{name}: {key} of the drawn rankings {value:.6f}, saved {saved[key]:.6f}")
        ranked[name] = rows
    final, reference = ranked[RETRIEVAL_FINAL], ranked[RETRIEVAL_REFERENCE]
    random_rows = select_queries(final, "random", RETRIEVAL_RANDOM, RETRIEVAL_SEED)
    failures = select_queries(final, "failures", RETRIEVAL_FAILURES, RETRIEVAL_SEED)
    by_id = {r["bbox_idx"]: r for r in reference}
    pairs = [(r, by_id[r["bbox_idx"]]) for r in select_differing(final, reference, RETRIEVAL_DIFFERING,
                                                                  RETRIEVAL_SEED)]
    if any(r["first_correct"] == 1 for r in failures):
        raise SystemExit("a failure query is answered correctly at the first position")
    if any((a["first_correct"] == 1) == (b["first_correct"] == 1) for a, b in pairs):
        raise SystemExit("a compared query is answered at the first position by both models or by neither")
    for rows in (random_rows, failures, [r for pair in pairs for r in pair]):
        check_retrieval_rows(rows)
    print("retrieval queries (bbox_idx): random", [r["bbox_idx"] for r in random_rows],
          "failures", [r["bbox_idx"] for r in failures], "compared", [a["bbox_idx"] for a, _ in pairs])
    return random_rows, failures, pairs


# The re-ranking example of section 5.9: the same model and validation queries, ranked without re-ranking
# and with the combined variant of section 5.7.2 (k-reciprocal re-ranking with the normalisation over the
# queries of an action), at the parameters chosen for this model on the validation set. Of the queries whose
# first result re-ranking makes right, and of those whose first result it makes wrong, three and one are
# drawn with the seed of the other examples: on this model the first kind is about twice as common.
RERANK_METHOD = "both"
RERANK_FIXED, RERANK_BROKEN = 3, 1


def reorder_row(row: dict, order: list[int]) -> dict:
    """``row`` with its gallery in the given order of ``bbox_idx``. The position of the first correct crop
    and the average precision follow the new order; each crop keeps its similarity to the query."""
    by_id = {g["bbox_idx"]: g for g in row["gallery"]}
    if len(order) != len(by_id) or set(order) != set(by_id):
        raise SystemExit(f"query {row['bbox_idx']}: the new order holds other gallery crops than the ranking")
    gallery = [by_id[b] for b in order]
    hits = [k for k, g in enumerate(gallery, start=1) if g["correct"]]
    ap = statistics.mean((i + 1) / k for i, k in enumerate(hits)) if hits else 0.0
    return {**row, "gallery": gallery, "first_correct": hits[0] if hits else None, "ap": ap}


def reranking_examples(runs_dir: Path, catalog) -> list[tuple[dict, dict]]:
    """(without, with re-ranking) rows of the final model for the validation queries of the re-ranking
    figure: RERANK_FIXED whose first result re-ranking makes right, then RERANK_BROKEN whose first result
    it makes wrong. Both rankings are checked against the saved mAP and Rank-1."""
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_rerank import Actions
    from visualize_retrieval import rank_queries

    from soccernet_reid.eval.rerank import rankings_from_action_scores

    run = runs_dir / RETRIEVAL_FINAL
    with np.load(run / "embeddings_valid.npz", allow_pickle=False) as data:
        emb = {k: data[k] for k in data.files}
    tuned = json.loads((run / "rerank_valid.json").read_text())
    if tuned.get("mode") != "tune" or tuned.get("split") != "valid":
        raise SystemExit(f"{run / 'rerank_valid.json'} is not the result of tuning on the validation set")
    best = tuned["best"][RERANK_METHOD]
    plain = rank_queries(emb, catalog, "valid")
    order = rankings_from_action_scores(
        Actions(emb).scores(RERANK_METHOD, best["params"]),
        emb["query_bbox_idx"], emb["gallery_bbox_idx"], emb["query_action_idx"], emb["gallery_action_idx"],
    )
    reranked = [reorder_row(r, order[str(r["bbox_idx"])]) for r in plain]
    saved = json.loads((run / "eval_valid.json").read_text())
    for rows, expected, label in ((plain, saved, "without"), (reranked, best["metrics"], "with")):
        found = {"mAP": statistics.mean(r["ap"] for r in rows),
                 "rank-1": statistics.mean(r["first_correct"] == 1 for r in rows)}
        for key, value in found.items():
            if abs(value - expected[key]) > 1e-6:
                raise SystemExit(f"{RETRIEVAL_FINAL} {label} re-ranking: {key} of the drawn rankings "
                                 f"{value:.6f}, saved {expected[key]:.6f}")
    fixed = [(a, b) for a, b in zip(plain, reranked, strict=True)
             if a["first_correct"] != 1 and b["first_correct"] == 1]
    broken = [(a, b) for a, b in zip(plain, reranked, strict=True)
              if a["first_correct"] == 1 and b["first_correct"] != 1]
    rng = np.random.default_rng(RETRIEVAL_SEED)
    pairs = [pool[i] for pool, n in ((fixed, RERANK_FIXED), (broken, RERANK_BROKEN))
             for i in sorted(rng.choice(len(pool), size=n, replace=False))]
    check_retrieval_rows([a for a, _ in pairs])
    check_retrieval_rows([b for _, b in pairs], ordered=False)
    print(f"re-ranking: first result made right in {len(fixed)} queries, made wrong in {len(broken)}; drawn",
          [a["bbox_idx"] for a, _ in pairs], best["params"])
    return pairs


class _PrintCanvas:
    """A figure drawn at its printed size: positions, line widths and text sizes in points."""

    def __init__(self, width: float, height: float) -> None:
        import matplotlib.pyplot as plt

        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / 72, height / 72))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, width), ylim=(0, height))
        self.ax.axis("off")

    def crop(self, path: str, x: float, y: float, colour: str) -> None:
        """The crop at the proportions of the network input, its lower left corner at (x, y), framed."""
        from matplotlib.patches import Rectangle
        from PIL import Image

        with Image.open(PROJECT_ROOT / path) as im:      # catalog paths are relative to the project
            image = im.convert("RGB").resize((128, 256))
        self.ax.imshow(image, extent=(x, x + CROP_W, y, y + CROP_H), aspect="auto", interpolation="antialiased",
                       zorder=1)
        self.ax.add_patch(Rectangle((x, y), CROP_W, CROP_H, fill=False, edgecolor=colour, linewidth=FRAME_WIDTH,
                                    joinstyle="miter", zorder=2))

    def text(self, x: float, y: float, value: str, size: float = SIZE_NOTE, ha: str = "center",
             va: str = "baseline") -> None:
        self.ax.text(x, y, value, fontsize=size, color=SLATE, ha=ha, va=va)

    def text_width(self, value: str, size: float = SIZE_NOTE) -> float:
        probe = self.ax.text(0, 0, value, fontsize=size)
        width = probe.get_window_extent(self.fig.canvas.get_renderer()).width * 72 / self.fig.dpi
        probe.remove()
        return width

    def rule(self, x: float, y0: float, y1: float) -> None:
        self.ax.plot([x, x], [y0, y1], color=RULE, linewidth=0.8, solid_capstyle="butt")

    def frame_legend(self) -> None:
        """The three frame colours in one row centred under the crops, as the series of the other figures."""
        from matplotlib.patches import Rectangle

        swatch_w, swatch_h, pad, spacing = 6.0, 12.0, 4.0, 16.0
        widths = [self.text_width(label) for _, label in FRAME_LEGEND]
        x = (self.width - sum(swatch_w + pad + w for w in widths) - spacing * (len(widths) - 1)) / 2
        for (colour, label), w in zip(FRAME_LEGEND, widths, strict=True):
            self.ax.add_patch(Rectangle((x, LEGEND_BOTTOM), swatch_w, swatch_h, fill=False, edgecolor=colour,
                                        linewidth=FRAME_WIDTH, joinstyle="miter"))
            self.text(x + swatch_w + pad, LEGEND_BOTTOM + swatch_h / 2, label, ha="left", va="center_baseline")
            x += swatch_w + pad + w + spacing

    def save(self, out_dir: Path, name: str) -> None:
        """At the drawn size: a tight bounding box would change the printed size of the text."""
        import matplotlib.pyplot as plt

        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            self.fig.savefig(out_dir / f"{name}.{ext}", dpi=300, facecolor="white")
        plt.close(self.fig)
        print(f"wrote {out_dir / name}.pdf / .png")


def _results(canvas: _PrintCanvas, row: dict, x: float, y: float, header: float | None) -> None:
    """The first results of one query from ``x`` to the right, each with its similarity under it; with
    ``header`` the positions are written above them at that height."""
    for k, item in enumerate(row["gallery"][:RETRIEVAL_TOP_K]):
        cx = x + k * (CROP_W + CROP_GAP)
        canvas.crop(item["path"], cx, y, FRAME_SAME if item["correct"] else FRAME_OTHER)
        canvas.text(cx + CROP_W / 2, y - NUMBER_DROP, similarity_label(item["similarity"]))
        if header is not None:
            canvas.text(cx + CROP_W / 2, header, str(k + 1))


RESULTS_W = RETRIEVAL_TOP_K * CROP_W + (RETRIEVAL_TOP_K - 1) * CROP_GAP


def draw_retrieval_pairs(rows: list[dict], out_dir: Path, name: str) -> None:
    """Two queries in every row, each followed by its first results; the queries are lettered in reading
    order, so that the text can point to them. Drawn for the full text width.
    """
    width = TEXT_WIDTH_IN * 72
    block = CROP_W + QUERY_GAP + RESULTS_W
    gap = width - 2 * SIDE - 2 * block                       # between the two queries of a row
    n_rows = (len(rows) + 1) // 2
    header = 12.0
    height = LEGEND_AREA + n_rows * CROP_H + (n_rows - 1) * ROW_SPACE + header
    canvas = _PrintCanvas(width, height)
    top = height - header
    for i, row in enumerate(rows):
        line, column = divmod(i, 2)
        x = SIDE + column * (block + gap)
        y = top - line * (CROP_H + ROW_SPACE) - CROP_H
        canvas.crop(row["path"], x, y, FRAME_QUERY)
        canvas.text(x + CROP_W / 2, y - NUMBER_DROP, f"({chr(ord('a') + i)})")
        if line == 0:
            canvas.text(x + CROP_W / 2, top + 5, "zapytanie")
        _results(canvas, row, x + CROP_W + QUERY_GAP, y, top + 5 if line == 0 else None)
    canvas.rule(SIDE + block + gap / 2, LEGEND_AREA - NUMBER_DROP - 2, top)
    canvas.frame_legend()
    canvas.save(out_dir, name)


def draw_retrieval_comparison(pairs: list[tuple[dict, dict]], out_dir: Path, name: str,
                              titles: tuple[str, str] = ("Konfiguracja końcowa", "Punkt odniesienia")) -> None:
    """One query in every row, followed by the first results of each of the two models, under their titles.
    Drawn for COMPARISON_WIDTH of the text width.
    """
    width = COMPARISON_WIDTH * TEXT_WIDTH_IN * 72
    gap = width - 2 * SIDE - (CROP_W + QUERY_GAP + 2 * RESULTS_W)      # between the results of the models
    header = 25.0
    height = LEGEND_AREA + len(pairs) * CROP_H + (len(pairs) - 1) * ROW_SPACE + header
    canvas = _PrintCanvas(width, height)
    top = height - header
    starts = (SIDE + CROP_W + QUERY_GAP, SIDE + CROP_W + QUERY_GAP + RESULTS_W + gap)
    canvas.text(SIDE + CROP_W / 2, top + 5, "zapytanie")
    for x, title in zip(starts, titles, strict=True):
        canvas.text(x + RESULTS_W / 2, top + 16, title, size=SIZE_TITLE)
    for line, rows in enumerate(pairs):
        y = top - line * (CROP_H + ROW_SPACE) - CROP_H
        canvas.crop(rows[0]["path"], SIDE, y, FRAME_QUERY)
        canvas.text(SIDE + CROP_W / 2, y - NUMBER_DROP, f"({chr(ord('a') + line)})")
        for x, row in zip(starts, rows, strict=True):
            _results(canvas, row, x, y, top + 5 if line == 0 else None)
    canvas.rule(starts[1] - gap / 2, LEGEND_AREA - NUMBER_DROP - 2, top)
    canvas.frame_legend()
    canvas.save(out_dir, name)


def draw_retrieval(runs_dir: Path, catalog_path: Path, out_dir: Path) -> None:
    import pyarrow.dataset  # noqa: F401  (before anything that may load torch)

    from soccernet_reid.data.catalog import load_catalog

    catalog = load_catalog(catalog_path)
    random_rows, failures, pairs = retrieval_examples(runs_dir, catalog)
    draw_retrieval_pairs(random_rows, out_dir, "wyszukiwanie_koncowy_losowe")
    draw_retrieval_pairs(failures, out_dir, "wyszukiwanie_koncowy_pomylki")
    draw_retrieval_comparison(pairs, out_dir, "wyszukiwanie_koncowy_vs_odniesienie")
    draw_retrieval_comparison(reranking_examples(runs_dir, catalog), out_dir, "wyszukiwanie_koncowy_reranking",
                              titles=("Bez re-rankingu", "Z re-rankingiem"))


FIGURES = ("ladder", "curves", "partie", "roznice", "dimension", "inicjalizacja", "cost", "augment", "cmc",
           "wyszukiwanie")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reviews", type=Path, default=PROJECT_ROOT / "outputs" / "_g")
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    parser.add_argument("--speed", type=Path, default=PROJECT_ROOT / "outputs" / "_g" / "speed.json")
    parser.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "outputs" / "catalog.parquet")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "figures")
    parser.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    runs = load_reviews(args.reviews)
    if "ladder" in args.only:
        draw_ladder(runs, args.runs, args.out)
    if "curves" in args.only:
        zero_loss = args.reviews / ZERO_LOSS_FILE
        if not zero_loss.exists():
            raise SystemExit(f"{zero_loss} is missing: run scripts/zero_loss_by_epoch.py first")
        draw_curves(with_zero_loss(runs, zero_loss), args.out)
    if "partie" in args.only:
        hardness = args.reviews / HARDNESS_FILE
        if not hardness.exists():
            raise SystemExit(f"{hardness} is missing: run scripts/batch_hardness_by_epoch.py first")
        draw_sampling_batches(json.loads(hardness.read_text()), args.out)
    if "roznice" in args.only:
        draw_stage_differences(runs, args.out)
    if "dimension" in args.only:
        draw_dimension(runs, args.out)
    if "inicjalizacja" in args.only:
        distance = args.reviews / BATCH_DISTANCE_FILE
        if not distance.exists():
            raise SystemExit(f"{distance} is missing: run scripts/batch_distance_by_epoch.py first")
        draw_initialisation(runs, args.runs, json.loads(distance.read_text()), args.out)
    if "cost" in args.only:
        if not args.speed.exists():
            raise SystemExit(f"{args.speed} is missing: run scripts/benchmark_speed.py first")
        draw_cost(runs, json.loads(args.speed.read_text()), args.out)
    if "augment" in args.only:
        draw_augmentations(args.catalog, args.out)
    if "cmc" in args.only:
        draw_cmc(args.runs, args.catalog, args.out)
    if "wyszukiwanie" in args.only:
        draw_retrieval(args.runs, args.catalog, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
