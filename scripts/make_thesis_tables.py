"""Write the tables of the thesis as LaTeX files from the saved results of series G.

Nothing is trained or evaluated here: every result is read from a file written by
an earlier step, and the dataset tables are counted from the catalog.

Inputs
    outputs/_g/REVIEW_*.json                validation curve and best epoch of each run
    outputs/_g/BOOTSTRAP_*.json             paired bootstrap of differences between runs
    outputs/_g/speed.json                   scripts/benchmark_speed.py
    outputs/_g/UNTRAINED_valid.json         scripts/untrained_reference.py
    outputs/runs/RUN/stdout.log             the configuration the run was started with
    outputs/runs/RUN/eval_valid.json        re-evaluation of the saved best checkpoint
    outputs/runs/RUN/wandb_evals.json       scripts/wandb_evals.py, only for a run stopped early
    outputs/runs/RUN/eval_test.json         final models only
    outputs/runs/RUN/rerank_{valid,test}.json   final models only
    outputs/runs/RUN/embeddings_valid.npz   only for the table on loss settings
    outputs/catalog.parquet                 only for the three dataset tables

Every table goes to its own file NAME.tex and carries the label tab:NAME, so the
thesis can \\input it next to the text that discusses it. Text is Polish, numbers
use a decimal comma, the best value of a metric column is bold.

Usage
-----
    python scripts/make_thesis_tables.py --out outputs/tables
    python scripts/make_thesis_tables.py --only results appendix
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_thesis_figures import (  # noqa: E402
    AUGMENT_LABELS,
    BASE_SEEDS,
    FINAL_SEEDS,
    load_reviews,
    pl,
)

METRICS = ("mAP", "rank-1", "rank-5", "rank-10")
METRIC_HEADER = ["mAP", "Rank-1", "Rank-5", "Rank-10"]
DASH = "--"

# Leaderboard of the SoccerNet Re-Identification challenge 2023 (challenge split, per cent), as
# published in the README of the official repository github.com/SoccerNet/sn-reid; read 2026-10-11.
CHALLENGE_2023 = (
    ("UniBw Munich - VIS", 93.26, 91.26),
    ("Baseline (Inspur)", 91.68, 89.41),
    ("sjtu-lenovo", 91.51, 89.17),
    ("MTVACV", 90.11, 87.04),
    ("ErxianBridge", 85.76, 82.33),
    ("cm_test", 42.60, 28.73),
)

BACKBONES = {  # code -> (name in the thesis, pretrained weights in timm, dimension of the pooled feature)
    "R18": ("ResNet-18", "resnet18.a1_in1k", 512),
    "R34": ("ResNet-34", "resnet34.a1_in1k", 512),
    "EB1": ("EfficientNet-B1", "efficientnet_b1.ra4_e3600_r240_in1k", 1280),
    "EB2": ("EfficientNet-B2", "efficientnet_b2.ra_in1k", 1408),
    "VGG11-BN-CONV": ("VGG11-BN", "vgg11_bn.tv_in1k", 512),
    "VGG16-BN-CONV": ("VGG16-BN", "vgg16_bn.tv_in1k", 512),
    "VGG11-BN": ("VGG11-BN + fc", "vgg11_bn.tv_in1k", 4096),
    "VGG16-BN": ("VGG16-BN + fc", "vgg16_bn.tv_in1k", 4096),
}
BACKBONE_RUNS = {
    "R18": "G3_AUG_MED", "R34": "G4_R34", "EB1": "G4_EB1", "EB2": "G4_EB2",
    "VGG11-BN-CONV": "G4_VGG11_BN_CONV", "VGG16-BN-CONV": "G4_VGG16_BN_CONV",
    "VGG11-BN": "G4_VGG11_BN", "VGG16-BN": "G4_VGG16_BN",
}

# Every training of the thesis, in the order of the appendix: (heading, runs).
STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Punkty odniesienia", ("G0a_reference", "G0b_variant_K", "G0c_variant_K_WD")),
    ("Etap 1: dobór przykładów", ("G1_RAND", "G1_PK_SH", "G1_PK_BH", "G1_PK_BH_XBM", "G1_PK_SA_SH", "G1_PK_SA_BH",
                                  "G1_PK_SA_BH_XBM")),
    ("Etap 2: funkcje straty", ("G2_CONT", "G2_CONT_M1", "G2_MS", "G2_MS_B05", "G2_CIRCLE", "G2_CIRCLE_M04",
                                "G2_CE", "G2_CE_WD", "G2_ARC", "G2_ARC_WD")),
    ("Etap 3: augmentacje", ("G3_AUG_MED", "G3_AUG_STRONG", "G3_AUG_BOT")),
    ("Etap 4: ekstraktory cech", ("G4_R34", "G4_EB1", "G4_EB2", "G4_VGG11_BN_CONV", "G4_VGG16_BN_CONV",
                                  "G4_VGG11_BN", "G4_VGG16_BN")),
    ("Etap 5: weryfikacja wybranych wariantów", ("G5_REF", "G5_REF_S1", "G5_REF_S2", "G5_STRONG", "G5_XBM", "G5_CIRCLE",
                                     "G5_MS", "G5_PK", "G5_ARC_WD")),
    ("Konfiguracja końcowa: dodatkowe treningi", ("G5_STRONG_S1", "G5_STRONG_S2")),
    ("Badania uzupełniające", ("G6_D64", "G6_D128", "G6_D256", "G6_D1024", "G6_SCRATCH", "G6_SCRATCH_CIRCLE")),
)


# --------------------------------------------------------------------------- formatting

def num(value: int) -> str:
    """An integer with thin spaces between groups of three digits."""
    return f"{value:,}".replace(",", "\\,")


def percent(share: float, digits: int = 1) -> str:
    return pl(100 * share, digits) + "\\%"


def points(delta: float, digits: int = 2) -> str:
    """A difference between two scores in percentage points, with an explicit sign."""
    text = pl(abs(100 * delta), digits)
    if float(text.replace(",", ".")) == 0:
        return text                                   # a difference that rounds to zero has no sign
    return ("$-$" if delta < 0 else "+") + text


def shown(value: float, digits: int = 4) -> float:
    """A score as the tables show it."""
    return float(f"{value:.{digits}f}")


def shown_difference(a: float, b: float) -> float:
    """``a`` minus ``b`` from the values as the tables show them.

    A difference from the full values may differ by 0.01 of a point from the difference a reader gets from
    the four-decimal values in the table; the thesis gives every difference as the reader gets it, in its text
    as in its tables (the author's choice).
    """
    return shown(a) - shown(b)


def short(value: float) -> str:
    """A setting such as 0.5 or 80 without trailing zeros, for use inside math mode."""
    return pl(value, 2).rstrip("0").rstrip(",").replace(",", "{,}")


def tt(text: str) -> str:
    return "\\texttt{" + text.replace("_", "\\_") + "}"


def bold(text: str) -> str:
    return "\\textbf{" + text + "}"


def metric_cells(rows: list[tuple[float, ...]], digits: int = 4, mark_best: bool = True) -> list[list[str]]:
    """Format columns of scores; the highest value of every column is bold."""
    best = [max(col) for col in zip(*rows, strict=True)]
    out = []
    for row in rows:
        cells = []
        for value, top in zip(row, best, strict=True):
            text = pl(value, digits)
            cells.append(bold(text) if mark_best and pl(top, digits) == text else text)
        out.append(cells)
    return out


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


# --------------------------------------------------------------------------- tables as data

@dataclass
class Table:
    name: str                       # file stem; the label is tab:NAME
    caption: str
    spec: str                       # column specification of the tabular
    header: list[list[str]]
    rows: list[list[str] | None]    # None draws a horizontal rule
    size: str = "\\small"
    long: bool = False              # longtable that may break across pages
    notes: str = ""
    arraystretch: float | None = None
    tabcolsep: float | None = None   # local column padding in points
    width: str | None = None         # stretch the tabular to this width (tabular*), e.g. as wide as the note
    # with a width, put all the extra width after the first column instead of spreading it between all columns,
    # so that the columns of numbers stay close together and move away from the row names
    stretch_after_first: bool = False


_MULTICOLUMN = re.compile(r"^\\multicolumn\{(\d+)\}")


def par(width: float) -> str:
    """A paragraph column of the given share of the line width, set ragged right."""
    return f">{{\\raggedright\\arraybackslash}}p{{{width}\\linewidth}}"


def flush_right(width: float) -> str:
    """A paragraph column of the given share of the line width with its content flush right, for numbers."""
    return f">{{\\raggedleft\\arraybackslash}}p{{{width}\\linewidth}}"


# The cost table of stage 4: the extractor name and four number columns of one width, so that the numbers
# stand at equal distances even where a header is short. In the compiled thesis "Wycinki/s" takes about
# 0.10 of the line and the other headers of the cost table about 0.17, the longest, "Opóźnienie [ms]", with its
# side bearings about 0.171; 0.18 keeps it on one line. With the padding of 3 pt instead of 4.5 pt the name
# column (about 0.16) and four such columns fit in 0.97 of the line with some 9 pt to spare. At the author's
# wish the short throughput column stands left of the right edge of its share, farther from the latency
# column, whose header fills its share; the author set the shift to 0.08 of the line in the thesis. The other
# columns stay in place.
COST_GRID = "l" + flush_right(0.18) * 2 + "<{\\hspace*{0.08\\linewidth}}" + flush_right(0.18) * 2


def column_count(spec: str) -> int:
    """Number of columns in a specification made of l, c, r and p{...}, with optional @{...}, >{...} and <{...}."""
    stripped = re.sub(r"[@<>]\{(?:[^{}]|\{[^{}]*\})*\}", "", spec)
    stripped = re.sub(r"p\{[^{}]*\}", "p", stripped)
    if not re.fullmatch(r"[lcrp]+", stripped):
        raise ValueError(f"unsupported column specification: {spec!r}")
    return len(stripped)


def row_span(row: list[str]) -> int:
    total = 0
    for cell in row:
        match = _MULTICOLUMN.match(cell)
        total += int(match.group(1)) if match else 1
    return total


def render(table: Table) -> str:
    """LaTeX source of a table; raises if a row does not fill the declared columns."""
    n = column_count(table.spec)
    for row in [*table.header, *[r for r in table.rows if r is not None]]:
        if row_span(row) != n:
            raise ValueError(f"{table.name}: a row has {row_span(row)} columns, the table has {n}: {row}")
        for cell in row:
            if cell.count("{") != cell.count("}"):
                raise ValueError(f"{table.name}: unbalanced braces in {cell!r}")

    def line(row: list[str] | None) -> str:
        return "\\hline" if row is None else " & ".join(row) + " \\\\"

    head = [line(r) for r in table.header]
    body = [line(r) for r in table.rows]
    spacing = ([f"\\renewcommand{{\\arraystretch}}{{{table.arraystretch:g}}}"]
               if table.arraystretch is not None else [])
    if table.long:
        column_padding = table.tabcolsep if table.tabcolsep is not None else 3
        out = [
            "{" + table.size, *spacing, f"\\setlength{{\\tabcolsep}}{{{column_padding:g}pt}}",
            f"\\begin{{longtable}}{{{table.spec}}}",
            f"\\caption{{{table.caption}}}\\label{{tab:{table.name}}} \\\\",
            "\\hline", *head, "\\hline", "\\endfirsthead",
            "\\hline", *head, "\\hline", "\\endhead",
            "\\hline", "\\endfoot",
            *body, "\\end{longtable}", "}",
        ]
    else:
        if table.tabcolsep is not None:
            spacing.append(f"\\setlength{{\\tabcolsep}}{{{table.tabcolsep:g}pt}}")
        if table.width is None:
            begin, end = f"\\begin{{tabular}}{{{table.spec}}}", "\\end{tabular}"
        elif table.stretch_after_first:
            # the stretchable space sits only between the first and the second column and is switched off right
            # after it; the padding around both columns stays as in a plain tabular
            if len(table.spec) < 3 or table.spec[0] not in "lcr" or table.spec[1] not in "lcr":
                raise ValueError(f"{table.name}: stretching after the first column needs two plain first columns")
            first, second, rest = table.spec[0], table.spec[1], table.spec[2:]
            begin = (f"\\begin{{tabular*}}{{{table.width}}}{{@{{\\hspace{{\\tabcolsep}}}}{first}"
                     f"@{{\\extracolsep{{\\fill}}\\hspace{{2\\tabcolsep}}}}{second}"
                     f"@{{\\extracolsep{{0pt}}\\hspace{{2\\tabcolsep}}}}{rest}}}")
            end = "\\end{tabular*}"
        else:
            # the extra width goes between the columns; the outer padding stays as in a plain tabular
            begin = (f"\\begin{{tabular*}}{{{table.width}}}"
                     f"{{@{{\\hspace{{\\tabcolsep}}\\extracolsep{{\\fill}}}}{table.spec}}}")
            end = "\\end{tabular*}"
        out = [
            "\\begin{table}[!htbp]", "\\centering", f"\\caption{{{table.caption}}}", f"\\label{{tab:{table.name}}}",
            table.size, *spacing, begin,
            "\\hline", *head, "\\hline", *body, "\\hline", end, "\\end{table}",
        ]
        if table.notes:
            out.insert(-1, "\\par\\smallskip\\begin{minipage}{0.97\\linewidth}\\footnotesize "
                       + table.notes + "\\end{minipage}")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- reading results

def run_config(runs_dir: Path, name: str) -> dict:
    """The Hydra configuration printed at the start of a run (between the two rules in stdout.log)."""
    import yaml

    text = (runs_dir / name / "stdout.log").read_text(errors="ignore")
    return yaml.safe_load(text.split("=" * 70)[1])


_EVAL_LINE = re.compile(r"Eval: mAP=([0-9.]+) R-1=([0-9.]+)")


def logged_evals(runs_dir: Path, name: str) -> list[tuple[int, float, float]]:
    """(epoch, mAP, Rank-1) of every evaluation printed in the training log."""
    every = run_config(runs_dir, name)["eval"]["every_n_epochs"]
    text = (runs_dir / name / "stdout.log").read_text(errors="ignore")
    return [(every * (i + 1), float(m.group(1)), float(m.group(2))) for i, m in enumerate(_EVAL_LINE.finditer(text))]


def best_scores(runs_dir: Path, name: str) -> tuple[int, tuple[float | None, ...]]:
    """(epoch, scores) of the saved best checkpoint; the epoch is counted from 1.

    A run that was stopped early has no re-evaluation file. Its best validation is then found
    in the training log, which prints only mAP and Rank-1. All four measures of that validation
    come from wandb_evals.json (scripts/wandb_evals.py), which must agree with the log in mAP and
    Rank-1; without that file Rank-5 and Rank-10 are returned as None.
    """
    path = runs_dir / name / "eval_valid.json"
    if path.exists():
        data = json.loads(path.read_text())
        return int(data["epoch"]) + 1, tuple(float(data[m]) for m in METRICS)
    epoch, m_ap, rank1 = max(logged_evals(runs_dir, name), key=lambda e: e[1])
    logged = runs_dir / name / "wandb_evals.json"
    if not logged.exists():
        return epoch, (m_ap, rank1, None, None)
    found = [e for e in json.loads(logged.read_text())["evals"] if int(e["epoch"]) + 1 == epoch]
    if len(found) != 1 or (f"{found[0]['mAP']:.4f}", f"{found[0]['rank-1']:.4f}") != (f"{m_ap:.4f}", f"{rank1:.4f}"):
        raise ValueError(f"{name}: wandb_evals.json does not hold the validation after epoch {epoch} of the training log")
    return epoch, tuple(float(found[0][m]) for m in METRICS)


def scores(runs_dir: Path, name: str) -> tuple[float, ...]:
    return best_scores(runs_dir, name)[1]


def load_bootstrap(review_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(review_dir.glob("BOOTSTRAP_*.json")):
        out.update(json.loads(path.read_text()))
    return out


def difference(bootstrap: dict[str, dict], a: str, b: str) -> tuple[float, float, float]:
    """mAP of ``a`` minus mAP of ``b`` with its 95% interval, whichever way round it was saved."""
    if f"{a} - {b}" in bootstrap:
        entry = bootstrap[f"{a} - {b}"]
        return entry["d_map"], entry["d_map_ci"][0], entry["d_map_ci"][1]
    entry = bootstrap[f"{b} - {a}"]
    return -entry["d_map"], -entry["d_map_ci"][1], -entry["d_map_ci"][0]


def interval(low: float, high: float) -> str:
    return f"[{points(low)}; {points(high)}]"


def embedding_geometry(runs_dir: Path, name: str) -> tuple[float, float]:
    """(mean cosine of all pairs of different crops, participation ratio) of the validation embeddings."""
    import numpy as np

    with np.load(runs_dir / name / "embeddings_valid.npz", allow_pickle=False) as data:
        feats = np.concatenate([data["query_feats"], data["gallery_feats"]]).astype(np.float64)
    unit = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    n = len(unit)
    mean_cosine = (float(np.sum(unit.sum(axis=0) ** 2)) - n) / (n * (n - 1))
    eigenvalues = np.clip(np.linalg.eigvalsh(np.cov(unit, rowvar=False)), 0, None)
    return mean_cosine, float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


# --------------------------------------------------------------------------- describing a run

SAMPLER_CODES = {"random": "RAND", "pk": "PK", "pk_sa": "PK-SA"}
MINER_CODES = {"batch-hard": "BH", "semi-hard": "SH"}


def selection_code(config: dict) -> str:
    """Code of the example-selection variant, e.g. PK-SA-BH-XBM (only meaningful for the triplet loss)."""
    loss, sampler = config["loss"], SAMPLER_CODES[config["sampler"]["name"]]
    if sampler == "RAND":
        return sampler
    code = f"{sampler}-{MINER_CODES[loss.get('miner', 'batch-hard')]}"
    return code + "-XBM" if loss.get("xbm") else code


def loss_text(loss: dict) -> str:
    name = loss["name"]
    if name == "tri":
        return "trójkowa"
    if name == "cont":
        return f"kontrastywna (margines {pl(loss['neg_margin'], 1)})"
    if name == "ms":
        return f"multi-similarity ($\\lambda = {short(loss['base'])}$)"
    if name == "circle":
        return f"Circle ($m = {short(loss['m'])}$, $\\gamma = {short(loss['gamma'])}$)"
    if name == "ce":
        return "entropia krzyżowa"
    if name == "arc":
        return "ArcFace"
    raise ValueError(f"unknown loss: {name!r}")


def describe(config: dict) -> str:
    """One line with everything that distinguishes a run from the others."""
    loss = config["loss"]
    parts = [BACKBONES[config["backbone"]["name"]][0]]
    if not config["backbone"]["pretrained"]:
        parts.append("bez wag ImageNet")
    parts.append(loss_text(loss))
    if loss["name"] == "tri":
        parts.append(selection_code(config))
    else:
        parts.append("sampler losowy" if config["sampler"]["name"] == "random" else SAMPLER_CODES[config["sampler"]["name"]])
    if config["optimizer"]["weight_decay"] > 0:
        parts.append("regularyzacja wag")
    parts.append(AUGMENT_LABELS[config["transform"]["level"]])
    if config["embedding_dim"] != 512:
        parts.append(f"wektor cech o~wymiarze {config['embedding_dim']}")
    if config["seed"] != 0:
        parts.append(f"ziarno {config['seed']}")
    return ", ".join(parts)


# --------------------------------------------------------------------------- dataset tables

PLAYER_CLASSES = ("Player_team_left", "Player_team_right", "Goalkeeper_team_left", "Goalkeeper_team_right")


def dataset_tables(catalog) -> list[Table]:
    splits = []
    for split, label in (("train", "treningowy"), ("valid", "walidacyjny"), ("test", "testowy"),
                         ("challenge", "konkursowy")):
        part = catalog[catalog["split"] == split]
        queries, gallery = int((part["role"] == "query").sum()), int((part["role"] == "gallery").sum())
        games = part[["championship", "season", "game"]].dropna().drop_duplicates().shape[0]
        splits.append([
            label, num(len(part)), num(queries) if queries else DASH, num(gallery) if gallery else DASH,
            num(part["action_idx"].nunique()), num(games) if games else DASH,
        ])

    train = catalog[(catalog["split"] == "train") & catalog["clazz"].isin(PLAYER_CLASSES)]
    sizes = train.groupby(["action_idx", "person_uid"]).size()
    per_class = []
    for label, low, high in (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), (f"5{DASH}{sizes.max()}", 5, sizes.max())):
        count = int(((sizes >= low) & (sizes <= high)).sum())
        per_class.append([label, num(count), percent(count / len(sizes))])
    per_class += [None, ["razem", num(len(sizes)), percent(1.0)]]

    pairs = sizes[sizes >= 2]                                   # classes a P x K sampler with K = 2 can draw
    per_action = pairs.groupby(level=0).size()
    one_action = pairs[pairs.index.get_level_values(0).isin(per_action[per_action >= 8].index)]
    pools = [
        ["losowy", num(len(sizes)), num(int(sizes.sum())), percent(1.0)],
        ["PK ($16 \\times 2$)", num(len(pairs)), num(int(pairs.sum())), percent(pairs.sum() / sizes.sum())],
        ["PK-SA ($8 \\times 2$, jedna akcja)", num(len(one_action)), num(int(one_action.sum())),
         percent(one_action.sum() / sizes.sum())],
    ]
    return [
        Table("podzialy-zbioru", "Wielkość podziałów zbioru SoccerNet Re-Identification", "lrrrrr",
              [["Podział", "Wycinki", "Zapytania", "Galeria", "Akcje", "Mecze"]], splits),
        Table("wycinki-na-klase",
              "Liczba wycinków przypadających na klasę w zbiorze treningowym (klasy zawodników i bramkarzy)", "crr",
              [["Wycinki w klasie", "Liczba klas", "Udział klas"]], per_class),
        Table("pule-samplerow", "Klasy i wycinki zbioru treningowego dostępne dla poszczególnych samplerów", "lrrr",
              [["Sampler", "Klasy", "Wycinki", "Udział wycinków"]], pools),
    ]


# --------------------------------------------------------------------------- method tables

def method_tables(speed: dict) -> list[Table]:
    selection = Table(
        "warianty-doboru", "Badane warianty doboru przykładów", "lllll",
        [["Oznaczenie", "Sampler", "Rozmiar batcha", "Wybór trójek", "Pamięć XBM"]],
        [
            ["RAND", "losowy", "32", "wszystkie trójki", "nie"],
            ["PK-SH", "PK ($16 \\times 2$)", "32", "semi-hard", "nie"],
            ["PK-BH", "PK ($16 \\times 2$)", "32", "batch-hard", "nie"],
            ["PK-BH-XBM", "PK ($16 \\times 2$)", "32", "batch-hard", "1024 wektory cech"],
            ["PK-SA-SH", "PK-SA ($8 \\times 2$)", "16", "semi-hard", "nie"],
            ["PK-SA-BH", "PK-SA ($8 \\times 2$)", "16", "batch-hard", "nie"],
            ["PK-SA-BH-XBM", "PK-SA ($8 \\times 2$)", "16", "batch-hard", "1024 wektory cech"],
        ],
    )
    losses = Table(
        "funkcje-straty", "Badane funkcje straty i ich ustawienia",
        par(0.19) + par(0.42) + par(0.29),
        [["Funkcja straty", "Ustawienia", "Przykłady w batchu"]],
        [
            ["trójkowa", "margines 0,3", "według wariantu doboru (tabela~\\ref{tab:warianty-doboru})"],
            ["kontrastywna", "margines par pozytywnych 0, par negatywnych 0,5 albo 1,0", "wszystkie pary"],
            ["multi-similarity", "$\\alpha = 2$, $\\beta = 50$, $\\lambda = 1$ albo $\\lambda = 0{,}5$",
             "pary wybrane minerem multi-similarity ($\\varepsilon = 0{,}1$)"],
            ["Circle", "$m = 0{,}25$ i $\\gamma = 64$ albo $m = 0{,}4$ i $\\gamma = 80$", "wszystkie pary"],
            ["entropia krzyżowa", "wygładzanie etykiet 0,1", "sampler losowy, batch 32"],
            ["ArcFace", "skala 30, margines 0,5 rad", "sampler losowy, batch 32"],
        ],
    )
    yes = "tak"
    augment = Table(
        "zestawy-augmentacji", "Operacje wchodzące w skład zestawów augmentacji",
        par(0.40) + "cccc",
        [["Operacja", "AUG-MIN", "AUG-MED", "AUG-STRONG", "AUG-COLOR"]],
        [
            ["odbicie poziome ($p = 0{,}5$)", yes, yes, yes, yes],
            ["losowa zmiana jasności, kontrastu i~nasycenia (zakres)", DASH, "0,2", "0,2", "0,4"],
            ["losowa zmiana odcienia (zakres)", DASH, "0,05", "0,05", "0,1"],
            ["zamiana na skalę szarości ($p = 0{,}2$)", DASH, DASH, DASH, yes],
            ["dopełnienie o~10 pikseli i~losowe przycięcie do $256 \\times 128$", DASH, yes, yes, yes],
            ["losowy dobór przekształceń obrazu (2 operacje, siła 9)", DASH, DASH, yes, DASH],
            ["rozmycie Gaussa (jądro 3, $\\sigma$ od 0,1 do 2,0, $p = 0{,}5$)", DASH, DASH, yes, DASH],
            ["zniekształcenie perspektywiczne (siła 0,2, $p = 0{,}3$)", DASH, DASH, yes, DASH],
            ["Random Erasing ($p = 0{,}5$, od 2\\% do 40\\% pola)", DASH, yes, yes, yes],
        ],
    )
    parameters = {r["backbone"]: r["parameters"] for r in speed["results"]}
    backbones = Table(
        "ekstraktory-cech",
        "Badane ekstraktory cech (liczba parametrów razem z głową projekcyjną o~wymiarze 512)", "llrr",
        [["Sieć", "Wagi wstępne w bibliotece timm", "Wymiar cech", "Parametry [mln]"]],
        [[name, tt(weights), num(dim), pl(parameters[code] / 1e6, 2)] for code, (name, weights, dim) in BACKBONES.items()],
    )
    plan = Table(
        "plan-etapow", "Zakres badań i~powiązanie etapów porównań z~pytaniami badawczymi",
        par(0.22) + par(0.27) + par(0.30) + par(0.07),
        [["Część badań", "Porównywany element", "Ustawienia pozostałych elementów", "Epoki"]],
        [
            ["punkty odniesienia", "strata trójkowa oraz dwa warianty entropii krzyżowej, bez regularyzacji wag i~z~nią",
             "ResNet-18, AUG-MIN, PK-BH dla straty trójkowej, RAND dla entropii krzyżowej", "60"],
            ["etap 1: dobór przykładów (PB1)", "siedem wariantów", "ResNet-18, strata trójkowa, AUG-MIN", "40"],
            ["etap 2: funkcje straty (PB2)", "sześć funkcji i~ich ustawienia",
             "ResNet-18, AUG-MIN, PK-SA dla strat metrycznych, RAND dla klasyfikacyjnych", "40"],
            ["etap 3: augmentacje (PB3)", "cztery zestawy", "ResNet-18, strata trójkowa, PK-SA-BH", "40"],
            ["etap 4: ekstraktory cech (PB4)", "osiem wariantów", "strata trójkowa, PK-SA-BH, AUG-MED", "40"],
            ["etap 5: weryfikacja wybranych wariantów (PB5)",
             "sześć zmian konfiguracji bazowej: PK-BH, XBM, Multi-Similarity, Circle, ArcFace i~AUG-STRONG",
             "baza: ResNet-34, strata trójkowa, PK-SA-BH, AUG-MED", "60"],
            ["konfiguracja końcowa (PB5)", "ocena trzech modeli na zbiorze testowym, bez re-rankingu i~z~nim",
             "ResNet-34, strata trójkowa, PK-SA-BH, AUG-STRONG", "60"],
            ["badania uzupełniające", "wymiar wektora cech (64, 128, 256 i~1024) oraz inicjalizacja wagami ImageNet lub losowymi",
             "konfiguracja końcowa oraz wariant ze stratą Circle i~AUG-MED", "$60^{*}$"],
        ],
        notes="Podano planowaną liczbę epok uczenia modeli. $^{*}$Trening od losowych wag ze stratą trójkową "
              "przerwano w~21.~epoce, po ukończeniu 20 pełnych epok. Dodatkowe treningi z~innymi ziarnami "
              "losowania opisano w~tekście.",
    )
    training = Table(
        "ustawienia-treningu", "Ustawienia wspólne dla wszystkich treningów",
        par(0.30) + par(0.60),
        [["Parametr", "Wartość"]],
        [
            ["optymalizator", "Adam"],
            ["współczynnik uczenia", "$3{,}5 \\cdot 10^{-4}$"],
            ["współczynnik regularyzacji wag", "0 dla strat uczenia metryki, 0 albo $5 \\cdot 10^{-4}$ dla strat klasyfikacyjnych"],
            ["harmonogram", "liniowa rozgrzewka przez 5 epok, potem spadek kosinusowy do zera"],
            ["długość epoki", "5000 iteracji niezależnie od rozmiaru batcha"],
            ["liczba epok", "40 w etapach 1--4, 60 w pozostałych treningach"],
            ["format parametrów i~aktywacji", "32-bitowy zmiennoprzecinkowy, bez mieszanej precyzji"],
            ["rozmiar wejścia", "$256 \\times 128$ pikseli"],
            ["wymiar wektora cech", "512"],
            ["ocena w trakcie treningu", "zbiór walidacyjny co 5 epok (straty klasyfikacyjne w etapie 2 co epokę), "
             "zapisywany model o najwyższym mAP"],
            ["ziarno", "0, a dla konfiguracji bazowej i końcowej także 1 i 2"],
        ],
    )
    return [selection, losses, augment, backbones, plan, training]


# --------------------------------------------------------------------------- result tables

def reference_points_table(runs_dir: Path, untrained: dict) -> Table:
    """Scores without training (scripts/untrained_reference.py), then the three reference runs."""
    untrained_rows = (
        ("losowy ranking", untrained["random_ranking"]["mean"]),
        ("ten sam wektor dla każdego wycinka", untrained["same_vector"]),
        ("ResNet-18 z wagami ImageNet, bez douczania", untrained["resnet18_imagenet"]),
    )
    reference_runs = (
        ("strata trójkowa, PK-BH", "G0a_reference"),
        ("entropia krzyżowa bez regularyzacji wag", "G0b_variant_K"),
        ("entropia krzyżowa z regularyzacją wag", "G0c_variant_K_WD"),
    )
    results = [best_scores(runs_dir, run) for _, run in reference_runs]
    cells = metric_cells([tuple(values[m] for m in METRICS) for _, values in untrained_rows]
                         + [values for _, values in results])
    labels = [label for label, _ in untrained_rows] + [label for label, _ in reference_runs]
    epochs = [DASH] * len(untrained_rows) + [str(epoch) for epoch, _ in results]
    rows: list[list[str] | None] = [[label, epoch, *values]
                                    for label, epoch, values in zip(labels, epochs, cells, strict=True)]
    rows.insert(len(untrained_rows), None)
    draws = {5: "pięciu"}[len(untrained["random_ranking"]["seeds"])]     # small counts are written in words
    return Table(
        "wyniki-odniesienie",
        "Wyniki punktów odniesienia na zbiorze walidacyjnym: warianty bez uczenia na badanym zbiorze "
        "oraz trzy treningi sieci ResNet-18 z~zestawem AUG-MIN (60 epok)",
        par(0.40) + "rrrrr", [["Wariant", "Epoka", *METRIC_HEADER]], rows,
        notes=f"Losowy ranking to średnia z~{draws} losowań. "
              "Epoka wskazuje stan modelu o~najwyższym walidacyjnym mAP. "
              "W~wariantach z~entropią krzyżową stosowano próbkowanie RAND, "
              "a~w~wariancie z~regularyzacją wag jej współczynnik wynosił $5\\cdot10^{-4}$.",
    )


def selection_results_table(runs_dir: Path) -> Table:
    """The seven stage-one configurations, ordered by their saved validation mAP."""
    labelled = []
    for run in STAGES[1][1]:
        config = run_config(runs_dir, run)
        sampler = {"random": "RAND", "pk": "PK", "pk_sa": "PK-SA"}[config["sampler"]["name"]]
        miner = {"batch-hard": "BH", "semi-hard": "SH", "none": "wszystkie"}[
            config["loss"].get("miner", "batch-hard")]
        labels = [selection_code(config), sampler, miner, "tak" if config["loss"].get("xbm") else "nie"]
        labelled.append((labels, scores(runs_dir, run)))
    labelled.sort(key=lambda row: -row[1][0])
    cells = metric_cells([values for _, values in labelled])
    rows = [[*labels, *values] for (labels, _), values in zip(labelled, cells, strict=True)]
    return Table(
        "wyniki-dobor",
        "Wyniki wariantów doboru przykładów na zbiorze walidacyjnym "
        "(\\emph{ResNet-18}, strata trójkowa, AUG-MIN, 40 epok)",
        "llllrrrr",   # natural widths keep every header and cell on one line
        [["Wariant", "Próbkowanie", "Dobór trójek", "XBM", *METRIC_HEADER]], rows,
        arraystretch=1.18, tabcolsep=4.5,
    )


def backbone_results_table(runs_dir: Path) -> Table:
    """Validation scores of the eight feature extractors, sorted by mAP."""
    labelled = [(code, scores(runs_dir, run)) for code, run in BACKBONE_RUNS.items()]
    labelled.sort(key=lambda item: -item[1][0])
    cells = metric_cells([values for _, values in labelled])
    rows = [[BACKBONES[code][0], *values] for (code, _), values in zip(labelled, cells, strict=True)]
    # the scores only, as in the results tables of the other stages: the number of parameters and the
    # throughput stand in the cost table, with the other measures of cost they are compared with in the text;
    # no note, since the text explains "+ fc" (a note saying it again was rejected by the author); laid out
    # as table 5.1, which has the same four score columns, with the scores close together at the right of a
    # table of 0.97 of the line, but with the name column of a quarter of the line that the author chose for
    # this table in the thesis; "Ekstraktor" heads the first column as in the chapter 4 tables, since "+ fc"
    # rows are variants
    return Table(
        "wyniki-ekstraktory",
        "Wyniki ekstraktorów cech na zbiorze walidacyjnym (strata trójkowa, PK-SA-BH, AUG-MED, 40 epok)",
        par(0.25) + "rrrr", [["Ekstraktor", *METRIC_HEADER]], rows,
        arraystretch=1.18, width="0.97\\linewidth",
    )


def computational_cost_table(speed: dict) -> Table:
    """Parameters, throughput, latency and training steps per second, in the order of the backbone families."""
    by_code = {result["backbone"]: result for result in speed["results"]}
    rows = [[name, pl(by_code[code]["parameters"] / 1e6, 1), num(round(by_code[code]["inference_images_per_s"])),
             pl(by_code[code]["latency_ms_single_image"], 2), pl(by_code[code]["train_steps_per_s"], 1)]
            for code, (name, _, _) in BACKBONES.items()]
    # no value is bold, unlike the best scores in the tables of results (the author's choice): what is best
    # differs between the columns, the fewest parameters and the shortest latency but the most crops and
    # steps per second; the fastest training step changed places between the two series of measurements, as
    # the text says; and the text names the extremes of every column anyway
    # every measure of cost in one table, as section 4.8 counts both the parameters and the speed in it, in
    # the order the text names them; the grid of equal number columns keeps the short "Wycinki/s" from
    # standing closer to its neighbour than the other columns do; the text defines the throughput and
    # gives the batch of 64 and the single crop of the latency, so the note keeps only the model, the card
    # and the training step, as the author cut it in the thesis; the card is named without "graficznej"
    # here, as the author wants it in this note
    return Table(
        "koszt-ekstraktorow",
        "Koszt obliczeniowy ekstraktorów cech",
        COST_GRID, [["Ekstraktor", "Parametry [mln]", "Wycinki/s", "Opóźnienie [ms]", "Kroki uczenia/s"]],
        rows,
        notes="Każdy model obejmuje ekstraktor i~głowę projekcyjną o~wyjściu 512-elementowym. "
              "Pomiary wykonano na karcie \\emph{NVIDIA GeForce RTX~4090}. "
              "Szybkość kroku uczenia wyznaczono dla partii 16 wycinków, z~wykorzystaniem straty trójkowej, "
              "doboru BH i~optymalizatora \\emph{Adam}.",
        arraystretch=1.18, tabcolsep=3, width="0.97\\linewidth",
    )


def loss_results_tables(runs_dir: Path, bootstrap: dict[str, dict]) -> list[Table]:
    """The loss comparison and its paired settings, using saved validation results only."""
    metric = [
        (["Circle", "$(m,\\gamma)=(0{,}4;\\,80)$"], "G2_CIRCLE_M04"),
        (["Trójkowa", "margines $0{,}3$"], "G1_PK_SA_BH"),
        (["Multi-Similarity", "$\\lambda=0{,}5$"], "G2_MS_B05"),
        (["Kontrastywna", "$m_-=1{,}0$"], "G2_CONT_M1"),
    ]
    classification = [
        (["ArcFace", "z~regularyzacją wag"], "G2_ARC_WD"),
        (["Entropia krzyżowa", "z~regularyzacją wag"], "G2_CE_WD"),
    ]
    # each group from the highest mAP down; the line between the groups marks the change of sampling
    # and weight decay that the note under the table names
    groups = [sorted(group, key=lambda item: -scores(runs_dir, item[1])[0]) for group in (metric, classification)]
    labelled = [item for group in groups for item in group]
    cells = metric_cells([scores(runs_dir, run) for _, run in labelled])
    best_rows: list[list[str] | None] = [
        [*labels, *values] for (labels, _), values in zip(labelled, cells, strict=True)]
    best_rows.insert(len(groups[0]), None)
    best = Table(
        "wyniki-straty",
        "Wyniki funkcji straty na zbiorze walidacyjnym w~ustawieniach o~najwyższym mAP "
        "(\\emph{ResNet-18}, AUG-MIN, 40 epok)",
        "llrrrr", [["Funkcja straty", "Ustawienie", *METRIC_HEADER]],
        best_rows, arraystretch=1.18, tabcolsep=4.5, width="0.97\\linewidth",
        notes="Warianty metryczne uczono z~próbkowaniem PK-SA i~bez regularyzacji wag, "
              "a~klasyfikacyjne z~RAND.",
    )
    pairs = [
        ("Kontrastywna", "$m_-=0{,}5$", "G2_CONT", "$m_-=1{,}0$", "G2_CONT_M1"),
        ("Multi-Similarity", "$\\lambda=1{,}0$", "G2_MS", "$\\lambda=0{,}5$", "G2_MS_B05"),
        ("Circle", "$(m,\\gamma)=(0{,}25;\\,64)$", "G2_CIRCLE",
         "$(m,\\gamma)=(0{,}4;\\,80)$", "G2_CIRCLE_M04"),
        ("Entropia krzyżowa", "bez regularyzacji wag", "G2_CE", "z~regularyzacją wag", "G2_CE_WD"),
        ("ArcFace", "bez regularyzacji wag", "G2_ARC", "z~regularyzacją wag", "G2_ARC_WD"),
    ]
    rows: list[list[str] | None] = []
    for loss, first_label, first, second_label, second in pairs:
        _, low, high = difference(bootstrap, second, first)
        delta = shown_difference(scores(runs_dir, second)[0], scores(runs_dir, first)[0])   # as the mAP column
        for k, (label, run) in enumerate(((first_label, first), (second_label, second))):
            cosine, dimension = embedding_geometry(runs_dir, run)
            rows.append([
                loss if k == 0 else "", label, pl(scores(runs_dir, run)[0]), pl(cosine, 2), pl(dimension, 1),
                # the first setting is the reference of the difference, so its cell does not apply: a dash, as
                # in the tables of chapters 3 and 4, and in the other tables with a difference or a gain
                DASH if k == 0 else f"{points(delta)} {interval(low, high)}",
            ])
        rows.append(None)
    settings = Table(
        "wyniki-ustawienia-strat",
        "Wpływ ustawień funkcji straty na mAP i~rozmieszczenie wektorów cech na zbiorze walidacyjnym "
        "(\\emph{ResNet-18}, AUG-MIN, 40 epok)",
        "llrrrr", [["Funkcja straty", "Ustawienie", "mAP", "Kosinus", "$D_{\\mathrm{ef}}$", "Różnica mAP [p.p.]"]],
        rows[:-1], arraystretch=1.18, tabcolsep=3, width="0.97\\linewidth",
        # both statistics are defined in the thesis section on image representation, so the note only
        # says which vectors they were computed from
        notes="Różnica mAP dotyczy drugiego ustawienia względem pierwszego z~95-procentowym przedziałem ufności. "
              "Średni kosinus i~$D_{\\mathrm{ef}}$ obliczono dla wszystkich wycinków walidacyjnych na podstawie "
              "wektorów cech po normalizacji L2, uzyskanych z~najlepszego zapisu modelu z~każdego treningu.",
    )
    return [best, settings]


# Space between the validation and the test columns of the table of the final configuration, as the author
# set it in the thesis; the heading of the validation columns ends with the same space, so that it stays
# centred over its own columns.
SET_GAP = "@{\\hspace{2.5em}}"

# The setup of the final configuration, given in the captions of both of its tables, as the other result tables
# of chapter 5 give theirs.
FINAL_SETUP = "(\\emph{ResNet-34}, strata trójkowa, PK-SA-BH, AUG-STRONG, 60 epok)"


def final_table(runs_dir: Path, runs: tuple[str, ...] = FINAL_SEEDS) -> Table:
    """The three trainings of the final configuration on the validation and the test set, without re-ranking.

    Laid out as the author set it in the thesis: the columns of numbers stand close together, with all the
    extra width between the row names and the numbers and a wider space between the two sets, and the last
    row is "Odch. std." so that the name column stays narrow. The caption says that the table holds no
    re-ranking, so that it needs no note, like the table of the three base trainings; the sample standard
    deviation is stated in the thesis text and in chapter 4.
    """
    test = []
    for run in runs:
        evaluation = json.loads((runs_dir / run / "eval_test.json").read_text())
        test.append(tuple(float(evaluation[metric]) for metric in METRICS))
    valid = [scores(runs_dir, run) for run in runs]
    rows: list[list[str] | None] = [
        [f"Ziarno {run_config(runs_dir, run)['seed']}", *[pl(v) for v in v_row], *[pl(v) for v in t_row]]
        for run, v_row, t_row in zip(runs, valid, test, strict=True)]
    columns = [*zip(*valid, strict=True), *zip(*test, strict=True)]
    rows += [None, ["Średnia", *[pl(statistics.mean(c)) for c in columns]],
             ["Odch. std.", *[pl(statistics.stdev(c)) for c in columns]]]
    return Table(
        "wyniki-koncowa",
        "Wyniki trzech treningów konfiguracji końcowej bez re-rankingu na zbiorze walidacyjnym i~testowym "
        + FINAL_SETUP, "lrrrr" + SET_GAP + "rrrr",
        [["", f"\\multicolumn{{4}}{{c{SET_GAP}}}{{Zbiór walidacyjny}}", "\\multicolumn{4}{c}{Zbiór testowy}"],
         ["Trening", *METRIC_HEADER, *METRIC_HEADER]], rows,
        arraystretch=1.18, tabcolsep=5, width="0.97\\linewidth", stretch_after_first=True)


# Rows of the re-ranking table, named as in section 4.6 of the thesis; the code names the query normalisation
# dual_softmax and the combined variant both. The name of the method stays upright, as every name in the
# cells of the other tables (ResNet, EfficientNet, VGG, Circle, ArcFace, ...); the thesis sets names in italics
# only in the text, the captions and the notes.
RERANKING_METHODS = (("Bez re-rankingu", None), ("Metoda k-reciprocal", "k_reciprocal"),
                     ("Normalizacja po zapytaniach", "dual_softmax"), ("Wariant łączony", "both"))


def reranking_table(runs_dir: Path, runs: tuple[str, ...] = FINAL_SEEDS) -> Table:
    """Re-ranking of the final configuration, the mean over its trainings, with one block per set.

    Laid out as the author set it in the thesis. Each block opens with the name of its set in bold, as the
    stage headings of the appendix table. Only mAP, the main measure of the thesis, carries the sample standard
    deviation; with a deviation also at Rank-1 the name of the gain column did not fit on one line and the
    columns of mAP and Rank-1 stood too close together. The best mean of every column of a block is bold, and
    the last column is the gain in mean mAP over retrieval without re-ranking on the same set, computed from
    the means as the mAP column shows them and named on one line, as the difference columns of the tables of the loss settings and
    the stage-5 variants. The columns are padded by 3 pt, as in those tables. The caption gives the setup, as
    the table of the three trainings does. The note leaves out how the parameters were chosen, because the
    text right above the table says it.
    """
    rows: list[list[str] | None] = []
    for heading, file_name, key in (("Zbiór walidacyjny", "rerank_valid.json", "best"),
                                    ("Zbiór testowy", "rerank_test.json", "methods")):
        files = [json.loads((runs_dir / run / file_name).read_text()) for run in runs]
        means = []
        deviations = []
        for _, method in RERANKING_METHODS:
            per_seed = [f["baseline"] if method is None else f[key][method]["metrics"] for f in files]
            statistics_by_metric = [mean_sd([result[metric] for result in per_seed]) for metric in METRICS]
            means.append(tuple(mean for mean, sd in statistics_by_metric))
            deviations.append(tuple(sd for mean, sd in statistics_by_metric))
        if rows:
            rows.append(None)
        rows.append([f"\\multicolumn{{6}}{{l}}{{\\textbf{{{heading}}}}}"])
        baseline = means[0][0]
        for (label, method), mean, sd, cells in zip(RERANKING_METHODS, means, deviations, metric_cells(means),
                                                    strict=True):
            cells[0] += rf"\,$\pm$\,{pl(sd[0])}"                              # mAP only
            gain = DASH if method is None else points(shown_difference(mean[0], baseline))   # the reference has none
            rows.append([label, *cells, gain])
    return Table(
        "wyniki-reranking",
        "Wyniki re-rankingu dla konfiguracji końcowej na zbiorze walidacyjnym i~testowym " + FINAL_SETUP,
        "lrrrrr", [["Wariant", *METRIC_HEADER, "Zysk mAP [p.p.]"]], rows,
        notes="Podano średnie z~trzech treningów o~różnych ziarnach, a~dla mAP także odchylenie standardowe z~próby. "
              "Zysk mAP liczono względem wyszukiwania bez re-rankingu na tym samym zbiorze.",
        arraystretch=1.18, tabcolsep=3, width="0.97\\linewidth")


# The first rows of the summary table of section 5.10, each from a single training: the models of the figure of
# gains (``ladder_steps`` in make_thesis_figures.py), in its order and under its names. The starting variant has
# the name it has in table 5.2, followed by the settings that the later rows change.
SUMMARY_SINGLE_RUNS = (
    ("Wariant PK-BH (ResNet-18, AUG-MIN, 40 epok)", "G1_PK_BH"), ("Próbkowanie PK-SA", "G1_PK_SA_BH"),
    ("Zestaw AUG-MED", "G3_AUG_MED"), ("Ekstraktor ResNet-34", "G4_R34"),
)


def summary_table(runs_dir: Path, runs: tuple[str, ...] = FINAL_SEEDS) -> Table:
    """Section 5.10: the configurations of the figure of gains with all four measures on the validation set.

    The figure shows mAP alone, and the other measures of these configurations are spread over five tables of
    chapter 5. The gains stand on the figure, so the table does not repeat them. The last two rows are the means
    over the trainings of the final configuration, without re-ranking and with its combined variant, as in the two
    tables of that configuration. The test set is left out, because no other configuration was evaluated on it.
    The note gives the seed of the single trainings, as the notes of the stage-5 variants and of the embedding
    sizes do, so the seed is read from their logs. It also points to the two tables of the final configuration,
    as the note of the embedding sizes does: the first holds the results of its three trainings and their
    deviation, the second the means after re-ranking with the deviation of mAP.
    """
    seeds = {run: run_config(runs_dir, run)["seed"] for _, run in SUMMARY_SINGLE_RUNS}
    if set(seeds.values()) != {0}:
        raise ValueError(f"the note of the summary table gives the single trainings seed 0, but they have {seeds}")
    values = [scores(runs_dir, run) for _, run in SUMMARY_SINGLE_RUNS]
    plain = [scores(runs_dir, run) for run in runs]
    reranked = []
    for run in runs:
        metrics = json.loads((runs_dir / run / "rerank_valid.json").read_text())["best"]["both"]["metrics"]
        reranked.append(tuple(float(metrics[metric]) for metric in METRICS))
    values += [tuple(statistics.mean(column) for column in zip(*per_seed, strict=True))
               for per_seed in (plain, reranked)]
    labels = [*(label for label, _ in SUMMARY_SINGLE_RUNS), "Zestaw AUG-STRONG, 60 epok", "Re-ranking, wariant łączony"]
    return Table(
        "wyniki-podsumowanie",
        "Wyniki uzyskane na zbiorze walidacyjnym po kolejnych zmianach konfiguracji ze stratą trójkową, "
        "od wariantu PK-BH z~pierwszego etapu do konfiguracji końcowej z~re-rankingiem",
        "lrrrr", [["Konfiguracja", *METRIC_HEADER]],
        [[label, *cells] for label, cells in zip(labels, metric_cells(values), strict=True)],
        notes="W~czterech pierwszych wierszach podano wyniki pojedynczych treningów z~ziarnem~0, a~w~dwóch ostatnich "
              "średnie z~trzech treningów o~różnych ziarnach (tabele~\\ref{tab:wyniki-koncowa} "
              "i~\\ref{tab:wyniki-reranking}).",
        arraystretch=1.18, tabcolsep=4.5, width="0.97\\linewidth")


# The variants compared again in stage 5, all trained with seed 0 like the base they are compared with; the
# entries of the first column start with a capital letter, as in the tables of chapters 3 and 4.
VERIFIED_VARIANTS = (
    ("Zestaw AUG-STRONG", "G5_STRONG"), ("Pamięć XBM", "G5_XBM"), ("Strata Circle", "G5_CIRCLE"),
    ("Strata Multi-Similarity", "G5_MS"), ("Próbkowanie PK", "G5_PK"), ("Strata ArcFace", "G5_ARC_WD"),
)


def verification_table(runs_dir: Path, bootstrap: dict[str, dict]) -> Table:
    """Stage 5: the base with seed 0, then each variant with its difference in mAP and the 95% interval of it."""
    base = scores(runs_dir, BASE_SEEDS[0])
    cells = metric_cells([base] + [scores(runs_dir, run) for _, run in VERIFIED_VARIANTS])
    rows: list[list[str] | None] = [["Konfiguracja bazowa", *cells[0], DASH], None]   # the reference has none
    for (label, run), row_cells in zip(VERIFIED_VARIANTS, cells[1:], strict=True):
        _, low, high = difference(bootstrap, run, BASE_SEEDS[0])
        delta = shown_difference(scores(runs_dir, run)[0], base[0])                     # as the mAP column
        rows.append([label, *row_cells, f"{points(delta)} {interval(low, high)}"])
    return Table(
        "wyniki-weryfikacja",
        "Wyniki ponownego porównania wybranych wariantów na zbiorze walidacyjnym (\\emph{ResNet-34}, 60 epok)",
        "lrrrrr", [["Wariant", *METRIC_HEADER, "Różnica mAP [p.p.]"]], rows,
        notes="Konfiguracja bazowa obejmowała stratę trójkową, PK-SA-BH i~AUG-MED. "
              "Wszystkie treningi wykonano z~ziarnem~0. W~ostatniej kolumnie podano różnicę mAP względem "
              "konfiguracji bazowej wraz z~95-procentowym przedziałem ufności. Warianty ze stratami "
              "\\emph{Multi-Similarity} i~\\emph{Circle} uczono odpowiednio z~$\\lambda=0{,}5$ "
              "i~$(m,\\gamma)=(0{,}4;\\,80)$, a~wariant ze stratą \\emph{ArcFace} z~próbkowaniem RAND "
              "i~współczynnikiem regularyzacji wag równym $5\\cdot10^{-4}$.",
        arraystretch=1.18, tabcolsep=3, width="0.97\\linewidth",
    )


def result_tables(runs: dict[str, dict], runs_dir: Path, bootstrap: dict[str, dict], speed: dict,
                  untrained: dict) -> list[Table]:
    def table_of_runs(name: str, caption: str, spec: str, header: list[str], labelled: list[tuple[list[str], str]],
                      extra: list[list[str]] | None = None) -> Table:
        """Rows sorted by mAP, best first; ``extra`` are columns placed after the scores."""
        order = sorted(range(len(labelled)), key=lambda i: -scores(runs_dir, labelled[i][1])[0])
        cells = metric_cells([scores(runs_dir, labelled[i][1]) for i in order])
        rows = [[*labelled[i][0], *cells[k], *(extra[i] if extra else [])] for k, i in enumerate(order)]
        return Table(name, caption, spec, [header], rows)

    tables: list[Table] = []

    tables.append(reference_points_table(runs_dir, untrained))

    # stage 1
    tables.append(selection_results_table(runs_dir))

    # stage 2
    tables.extend(loss_results_tables(runs_dir, bootstrap))

    # stage 3
    stage3_runs = ["G1_PK_SA_BH", "G3_AUG_MED", "G3_AUG_STRONG", "G3_AUG_BOT"]
    stage3 = [([AUGMENT_LABELS[run_config(runs_dir, run)["transform"]["level"]]], run) for run in stage3_runs]
    zero = [[pl(100 * runs[run]["zero_loss_frac"], 1)] for run in stage3_runs]
    # "krok uczenia" is the term chapter 4 defines (one iteration up to the parameter update); the
    # header matches the title of the zero-loss panel of the augmentation figure
    stage3_table = table_of_runs(
        "wyniki-augmentacje",
        "Wyniki zestawów augmentacji na zbiorze walidacyjnym i~udział kroków uczenia, "
        "w~których strata była równa zeru (\\emph{ResNet-18}, strata trójkowa, PK-SA-BH, 40 epok)",
        "lrrrrr", ["Zestaw", *METRIC_HEADER, "Kroki z~zerową stratą [\\%]"], stage3, zero)
    stage3_table.arraystretch = 1.18
    stage3_table.tabcolsep = 4.5
    stage3_table.width = "0.97\\linewidth"
    stage3_table.notes = (
        "Udział kroków z~zerową stratą obliczono dla całego treningu, "
        "obejmującego 200\\,000 kroków uczenia."
    )
    tables.append(stage3_table)

    # stage 4
    tables.append(backbone_results_table(runs_dir))
    tables.append(computational_cost_table(speed))

    # stage 5
    tables.append(verification_table(runs_dir, bootstrap))

    def seeds_table(name: str, caption: str, seeds: tuple[str, ...]) -> Table:
        values = [scores(runs_dir, run) for run in seeds]
        rows = [[f"Ziarno {run_config(runs_dir, run)['seed']}", *[pl(v) for v in row]]
                for run, row in zip(seeds, values, strict=True)]
        columns = list(zip(*values, strict=True))
        rows += [None, ["Średnia", *[pl(statistics.mean(c)) for c in columns]],
                 ["Odchylenie standardowe", *[pl(statistics.stdev(c)) for c in columns]]]
        # stretched to the width of the other result tables of chapter 5, laid out as the table of the
        # feature extractors; the first column takes 0.37 of the line, as the author set it in the thesis
        return Table(name, caption, par(0.37) + "rrrr", [["Trening", *METRIC_HEADER]], rows, arraystretch=1.18,
                     width="0.97\\linewidth")

    tables.append(seeds_table(
        "wyniki-rozrzut",
        "Wyniki trzech treningów konfiguracji bazowej na zbiorze walidacyjnym "
        "(\\emph{ResNet-34}, strata trójkowa, PK-SA-BH, AUG-MED, 60 epok)", BASE_SEEDS))

    tables.append(final_table(runs_dir))
    tables.append(reranking_table(runs_dir))

    # embedding size; the row of 512 is the mean of the three trainings of the final configuration, for the scores
    # and for the effective dimensionality alike
    valid = [scores(runs_dir, run) for run in FINAL_SEEDS]
    final_mean = tuple(statistics.mean(col) for col in zip(*valid, strict=True))
    by_size = [(64, scores(runs_dir, "G6_D64")), (128, scores(runs_dir, "G6_D128")), (256, scores(runs_dir, "G6_D256")),
               (512, final_mean), (1024, scores(runs_dir, "G6_D1024"))]
    # the effective dimensionality of the validation embeddings of the same models, as in the table of the loss
    # settings; the text of the thesis reports these values next to the table
    spread = {size: embedding_geometry(runs_dir, f"G6_D{size}")[1] for size in (64, 128, 256, 1024)}
    spread[512] = statistics.mean(embedding_geometry(runs_dir, run)[1] for run in FINAL_SEEDS)
    cells = metric_cells([v for _, v in by_size])
    tables.append(Table(
        "wyniki-wymiar",
        # only the row of 512 is the final configuration, so the caption names the results, not the configuration
        "Wyniki uzyskane na zbiorze walidacyjnym w~zależności od wymiaru wektora cech " + FINAL_SETUP,
        # the sizes are centred, as the numbers in the first column of the table of class availability in chapter 3;
        # the vectors of these models are normalised by the projection head, so the note does not repeat it
        "crrrrr", [["Wymiar wektora cech", *METRIC_HEADER, "$D_{\\mathrm{ef}}$"]],
        [[str(size), *c, pl(spread[size], 1)] for (size, _), c in zip(by_size, cells, strict=True)],
        notes="Dla wymiaru 512 podano średnie z~trzech treningów konfiguracji końcowej zestawionych "
              "w~tabeli~\\ref{tab:wyniki-koncowa}. Każdy z~pozostałych wymiarów sprawdzono "
              "w~jednym treningu z~ziarnem~0. Wymiarowość efektywną $D_{\\mathrm{ef}}$ obliczono dla wszystkich "
              "wycinków walidacyjnych na podstawie wektorów cech wybranych modeli.",
        arraystretch=1.18, tabcolsep=4.5, width="0.97\\linewidth"))

    tables.append(summary_table(runs_dir))

    # the challenge leaderboard next to the final configuration; a different split, so only for orientation
    test_files = [json.loads((runs_dir / run / "rerank_test.json").read_text()) for run in FINAL_SEEDS]
    plain = [f["baseline"] for f in test_files]
    reranked = [f["methods"]["both"]["metrics"] for f in test_files]
    rows = [[team.replace("_", "\\_"), pl(m_ap, 2), pl(rank1, 2)] for team, m_ap, rank1 in CHALLENGE_2023]
    rows.append(None)
    for label, per_seed in (("konfiguracja końcowa", plain), ("konfiguracja końcowa z~re-rankingiem", reranked)):
        rows.append([label, pl(100 * statistics.mean(m["mAP"] for m in per_seed), 2),
                     pl(100 * statistics.mean(m["rank-1"] for m in per_seed), 2)])
    tables.append(Table(
        "wyniki-konkursu",
        "Wyniki konkursu SoccerNet Re-Identification 2023 na zbiorze konkursowym oraz wynik konfiguracji końcowej "
        "na zbiorze testowym, średnia z~trzech treningów (wartości w~procentach)",
        "lrr", [["Rozwiązanie", "mAP", "Rank-1"]], rows))
    return tables


# --------------------------------------------------------------------------- appendix

def appendix_table(runs: dict[str, dict], runs_dir: Path) -> Table:
    rows: list[list[str] | None] = []
    for heading, names in STAGES:
        if rows:
            rows.append(None)
        rows.append([f"\\multicolumn{{8}}{{l}}{{{bold(heading)}}}"])
        for name in names:
            config = run_config(runs_dir, name)
            epoch, values = best_scores(runs_dir, name)
            planned = config["num_epochs"]
            done = len(runs[name]["train_loss_epoch"]) if name in runs else logged_evals(runs_dir, name)[-1][0]
            epochs = str(planned) if done == planned else f"{done} z {planned}"
            rows.append([tt(name), describe(config), epochs, str(epoch), *[DASH if v is None else pl(v) for v in values]])
    return Table(
        "zestawienie-treningow",
        "Wszystkie treningi wykonane w~ramach pracy: konfiguracja, liczba epok, epoka o~najwyższym mAP "
        "na zbiorze walidacyjnym i~wynik z~tej epoki",
        "l" + par(0.29) + "rrrrrr",
        [["Identyfikator", "Konfiguracja", "Epoki", "Najlepsza", "mAP", "Rank-1", "Rank-5", "Rank-10"]],
        rows, size="\\footnotesize", long=True)


# --------------------------------------------------------------------------- entry point

GROUPS = ("dataset", "method", "results", "appendix")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reviews", type=Path, default=PROJECT_ROOT / "outputs" / "_g")
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    parser.add_argument("--speed", type=Path, default=PROJECT_ROOT / "outputs" / "_g" / "speed.json")
    parser.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "outputs" / "catalog.parquet")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "tables")
    parser.add_argument("--only", nargs="+", choices=GROUPS, default=list(GROUPS))
    args = parser.parse_args()

    tables: list[Table] = []
    if "dataset" in args.only:
        import pyarrow.dataset  # noqa: F401  (before anything that may load torch, see scripts/eval_checkpoint.py)

        from soccernet_reid.data.catalog import load_catalog

        tables += dataset_tables(load_catalog(args.catalog))
    speed = json.loads(args.speed.read_text())
    if "method" in args.only:
        tables += method_tables(speed)
    runs = load_reviews(args.reviews)
    if "results" in args.only:
        untrained = json.loads((args.reviews / "UNTRAINED_valid.json").read_text())
        tables += result_tables(runs, args.runs, load_bootstrap(args.reviews), speed, untrained)
    if "appendix" in args.only:
        tables.append(appendix_table(runs, args.runs))

    args.out.mkdir(parents=True, exist_ok=True)
    for table in tables:
        (args.out / f"{table.name}.tex").write_text(render(table), encoding="utf-8")
        print(f"wrote {args.out / table.name}.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
