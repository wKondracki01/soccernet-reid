"""scripts/make_thesis_tables.py: formatting, the consistency check of a table, reading of results."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "make_thesis_tables.py"
    spec = importlib.util.spec_from_file_location("make_thesis_tables_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


CONFIG = """backbone:
  name: R34
  pretrained: true
loss:
  name: tri
  margin: 0.3
sampler:
  name: pk_sa
  P: 8
  K: 2
transform:
  level: aug-bot
seed: 0
embedding_dim: 512
num_epochs: 60
optimizer:
  weight_decay: 0.0
eval:
  every_n_epochs: 5
"""


def _write_run(runs_dir: Path, name: str, config: str = CONFIG, evals: tuple[tuple[float, float], ...] = ()) -> None:
    (runs_dir / name).mkdir()
    lines = ["=" * 70, config, "=" * 70, "Device: cpu"]
    lines += [f"  Eval: mAP={m:.4f} R-1={r:.4f} time=1.0s" for m, r in evals]
    (runs_dir / name / "stdout.log").write_text("\n".join(lines))


def test_numbers_are_written_the_polish_way() -> None:
    script = _load_script()
    assert script.num(248234) == "248\\,234" and script.num(512) == "512"
    assert script.percent(0.548) == "54,8\\%"
    assert script.points(0.0085) == "+0,85" and script.points(-0.0514) == "$-$5,14"
    assert script.points(-0.00001) == "0,00"          # no sign on a difference that rounds to zero
    assert script.short(1.0) == "1" and script.short(0.25) == "0{,}25" and script.short(80) == "80"
    assert script.tt("G1_PK_BH") == "\\texttt{G1\\_PK\\_BH}"


def test_the_best_value_of_each_column_is_bold() -> None:
    cells = _load_script().metric_cells([(0.75, 0.60), (0.81, 0.55)])
    assert cells == [["0,7500", "\\textbf{0,6000}"], ["\\textbf{0,8100}", "0,5500"]]


def test_column_count_understands_paragraph_columns() -> None:
    script = _load_script()
    assert script.column_count("lrrr") == 4
    assert script.column_count("l" + script.par(0.3) + "r@{}") == 3
    with pytest.raises(ValueError):
        script.column_count("l|r")


def test_render_refuses_a_row_that_does_not_fill_the_columns() -> None:
    script = _load_script()
    good = script.Table("t", "Podpis", "lrr", [["a", "b", "c"]], [["x", "1", "2"], None, ["\\multicolumn{3}{l}{razem}"]])
    text = script.render(good)
    assert "\\caption{Podpis}" in text and "\\label{tab:t}" in text and text.count("\\hline") == 4
    assert text.index("\\caption") < text.index("\\begin{tabular}")       # the caption goes above the table
    with pytest.raises(ValueError):
        script.render(script.Table("t", "Podpis", "lrr", [["a", "b", "c"]], [["x", "1"]]))


def test_a_table_with_a_width_is_stretched_between_its_columns() -> None:
    script = _load_script()
    text = script.render(script.Table("t", "Podpis", "lr", [["a", "b"]], [["x", "1"]], width="0.97\\linewidth"))
    assert "\\begin{tabular*}{0.97\\linewidth}{@{\\hspace{\\tabcolsep}\\extracolsep{\\fill}}lr}" in text
    assert "\\end{tabular*}" in text and "\\begin{tabular}" not in text


def test_a_table_can_put_all_extra_width_after_its_first_column() -> None:
    script = _load_script()
    table = script.Table("t", "Podpis", "lrr@{\\hspace{1em}}r", [["a", "b", "c", "d"]], [["x", "1", "2", "3"]],
                         width="0.97\\linewidth", stretch_after_first=True)
    text = script.render(table)
    # the space stretches only between the first two columns and is switched off right after them
    assert ("\\begin{tabular*}{0.97\\linewidth}{@{\\hspace{\\tabcolsep}}l@{\\extracolsep{\\fill}\\hspace{2\\tabcolsep}}"
            "r@{\\extracolsep{0pt}\\hspace{2\\tabcolsep}}r@{\\hspace{1em}}r}") in text
    with pytest.raises(ValueError):
        script.render(script.Table("t", "Podpis", "p{2cm}rr", [["a", "b", "c"]], [["x", "1", "2"]],
                                   width="0.97\\linewidth", stretch_after_first=True))


def test_final_table_keeps_the_layout_the_author_set(tmp_path) -> None:
    script = _load_script()
    for seed, run in enumerate(("A", "B", "C")):
        _write_run(tmp_path, run, CONFIG.replace("seed: 0", f"seed: {seed}"))
        base = 0.80 + 0.001 * seed
        for file_name, value in (("eval_valid.json", base), ("eval_test.json", base - 0.007)):
            (tmp_path / run / file_name).write_text(json.dumps(
                {"epoch": 59, "mAP": value, "rank-1": value - 0.05, "rank-5": 0.94, "rank-10": 0.98}))
    table = script.final_table(tmp_path, ("A", "B", "C"))
    text = script.render(table)
    # the columns of numbers stay together, with the extra width after the row names and a wider space
    # between the validation and the test set, under which the heading of the validation set ends too
    assert table.stretch_after_first and table.tabcolsep == 5 and table.spec == "lrrrr@{\\hspace{2.5em}}rrrr"
    assert table.header[0][1] == "\\multicolumn{4}{c@{\\hspace{2.5em}}}{Zbiór walidacyjny}"
    # the short name of the last row keeps the first column narrow
    assert [row[0] for row in table.rows if row is not None] == ["Ziarno 0", "Ziarno 1", "Ziarno 2",
                                                                 "Średnia", "Odch. std."]
    assert table.rows[1][1:] == ["0,8010", "0,7510", "0,9400", "0,9800", "0,7940", "0,7440", "0,9400", "0,9800"]
    assert not table.notes and "bez re-rankingu" in table.caption
    assert text.count("\\hline") == 4


def test_long_table_repeats_its_header() -> None:
    script = _load_script()
    text = script.render(script.Table("t", "Podpis", "lr", [["a", "b"]], [["x", "1"]], long=True))
    assert "\\begin{longtable}{lr}" in text and "\\endfirsthead" in text and text.count("a & b \\\\") == 2


def test_run_is_described_by_what_distinguishes_it(tmp_path) -> None:
    script = _load_script()
    _write_run(tmp_path, "A")
    config = script.run_config(tmp_path, "A")
    assert script.selection_code(config) == "PK-SA-BH"
    assert script.describe(config) == "ResNet-34, trójkowa, PK-SA-BH, AUG-COLOR"
    config["loss"] = {"name": "circle", "m": 0.4, "gamma": 80}
    config["backbone"]["pretrained"] = False
    config["seed"] = 2
    assert script.describe(config) == "ResNet-34, bez wag ImageNet, Circle ($m = 0{,}4$, $\\gamma = 80$), PK-SA, AUG-COLOR, ziarno 2"
    config["loss"] = {"name": "ce", "label_smoothing": 0.1}
    config["sampler"] = {"name": "random", "batch_size": 32}
    config["optimizer"]["weight_decay"] = 0.0005
    assert "entropia krzyżowa, sampler losowy, regularyzacja wag" in script.describe(config)


def test_scores_come_from_the_re_evaluation_and_fall_back_to_the_log(tmp_path) -> None:
    script = _load_script()
    _write_run(tmp_path, "A", evals=((0.41, 0.30), (0.45, 0.32), (0.23, 0.10)))
    assert script.best_scores(tmp_path, "A") == (10, (0.45, 0.32, None, None))    # stopped run: only the log
    assert script.logged_evals(tmp_path, "A")[-1][0] == 15
    (tmp_path / "A" / "eval_valid.json").write_text(
        json.dumps({"epoch": 59, "mAP": 0.8, "rank-1": 0.7, "rank-5": 0.9, "rank-10": 0.95}))
    assert script.best_scores(tmp_path, "A") == (60, (0.8, 0.7, 0.9, 0.95))        # epochs are counted from 1


def test_a_stopped_run_takes_all_four_measures_of_its_best_validation_from_wandb(tmp_path) -> None:
    script = _load_script()
    _write_run(tmp_path, "A", evals=((0.41, 0.30), (0.45, 0.32), (0.23, 0.10)))
    logged = [(4, 0.410021, 0.299987, 0.66, 0.89), (9, 0.450012, 0.320031, 0.70, 0.90), (14, 0.23, 0.10, 0.40, 0.67)]
    path = tmp_path / "A" / "wandb_evals.json"
    path.write_text(json.dumps({"evals": [dict(zip(("epoch", *script.METRICS), e, strict=True)) for e in logged]}))
    assert script.best_scores(tmp_path, "A") == (10, (0.450012, 0.320031, 0.70, 0.90))
    logged[1] = (9, 0.4612, 0.320031, 0.70, 0.90)        # not the validation printed in the log
    path.write_text(json.dumps({"evals": [dict(zip(("epoch", *script.METRICS), e, strict=True)) for e in logged]}))
    with pytest.raises(ValueError, match="after epoch 10"):
        script.best_scores(tmp_path, "A")


def test_difference_is_found_whichever_way_round_it_was_saved() -> None:
    script = _load_script()
    saved = {"A - B": {"d_map": 0.02, "d_map_ci": [0.01, 0.03]}}
    assert script.difference(saved, "A", "B") == (0.02, 0.01, 0.03)
    assert script.difference(saved, "B", "A") == (-0.02, -0.03, -0.01)
    assert script.interval(-0.0042, 0.0043) == "[$-$0,42; +0,43]"


def test_a_difference_is_taken_from_the_values_the_tables_show() -> None:
    script = _load_script()
    # 0,8121 and 0,8035 are shown: 0,86 of a point apart, though the full values are 0,868 apart
    assert script.shown(0.81214) == 0.8121
    assert script.points(script.shown_difference(0.81214, 0.80346)) == "+0,86"
    assert script.points(0.81214 - 0.80346) == "+0,87"


def _write_scores(runs_dir: Path, name: str, m_ap: float) -> None:
    (runs_dir / name).mkdir()
    saved = {"epoch": 39, "mAP": m_ap, "rank-1": 0.7, "rank-5": 0.9, "rank-10": 0.98}
    (runs_dir / name / "eval_valid.json").write_text(json.dumps(saved))


def test_verification_differences_agree_with_the_map_column(tmp_path) -> None:
    script = _load_script()
    base = script.BASE_SEEDS[0]
    maps = {base: 0.80346, "G5_STRONG": 0.81214}          # shown 0,8035 and 0,8121
    maps.update({run: 0.70 + k / 100 for k, (_, run) in enumerate(script.VERIFIED_VARIANTS) if run not in maps})
    for run, m_ap in maps.items():
        _write_scores(tmp_path, run, m_ap)
    bootstrap = {f"{run} - {base}": {"d_map": maps[run] - maps[base], "d_map_ci": [0.0047, 0.0126]}
                 for _, run in script.VERIFIED_VARIANTS}
    table = script.verification_table(tmp_path, bootstrap)
    assert table.rows[0][0] == "Konfiguracja bazowa" and table.rows[0][-1] == script.DASH
    strong = next(row for row in table.rows if row is not None and row[0] == "Zestaw AUG-STRONG")
    assert strong[1] == "\\textbf{0,8121}" and strong[-1] == "+0,86 [+0,47; +1,26]"
    script.render(table)


def test_loss_setting_differences_agree_with_the_map_column(tmp_path, monkeypatch) -> None:
    script = _load_script()
    monkeypatch.setattr(script, "embedding_geometry", lambda runs_dir, name: (0.5, 10.0))
    pairs = [("G2_CONT", "G2_CONT_M1"), ("G2_MS", "G2_MS_B05"), ("G2_CIRCLE", "G2_CIRCLE_M04"),
             ("G2_CE", "G2_CE_WD"), ("G2_ARC", "G2_ARC_WD")]
    maps = {run: 0.60 + k / 100 for k, run in enumerate(name for pair in pairs for name in pair)}
    maps["G1_PK_SA_BH"] = 0.75
    maps["G2_CE"], maps["G2_CE_WD"] = 0.47434, 0.54736   # shown 0,4743 and 0,5474: 7,31 apart, 7,302 in full
    for run, m_ap in maps.items():
        _write_scores(tmp_path, run, m_ap)
    bootstrap = {f"{second} - {first}": {"d_map": maps[second] - maps[first], "d_map_ci": [0.0655, 0.0806]}
                 for first, second in pairs}
    _, settings = script.loss_results_tables(tmp_path, bootstrap)
    differences = [row[-1] for row in settings.rows if row is not None and row[-1] != script.DASH]
    assert differences[3] == "+7,31 [+6,55; +8,06]"
    script.render(settings)


def test_dataset_tables_count_classes_and_sampler_pools() -> None:
    pd = pytest.importorskip("pandas")
    script = _load_script()
    rows = []
    for action in range(2):                       # action 0: eight players with two crops; action 1: one with one
        for person in range(8 if action == 0 else 1):
            for _ in range(2 if action == 0 else 1):
                rows.append(("train", None, action, person, "Player_team_left", "liga", "2015", "mecz"))
    rows.append(("train", None, 0, 99, "Main_referee", "liga", "2015", "mecz"))          # filtered out
    rows += [("valid", "query", 5, 1, "Player_team_left", "liga", "2015", "inny"),
             ("valid", "gallery", 5, 1, "Player_team_left", "liga", "2015", "inny")]
    catalog = pd.DataFrame(rows, columns=["split", "role", "action_idx", "person_uid", "clazz", "championship",
                                          "season", "game"])
    splits, per_class, pools = script.dataset_tables(catalog)
    assert splits.rows[0] == ["treningowy", "18", "--", "--", "2", "1"]
    assert splits.rows[1] == ["walidacyjny", "2", "1", "1", "1", "1"]
    assert per_class.rows[0] == ["1", "1", "11,1\\%"] and per_class.rows[1] == ["2", "8", "88,9\\%"]
    assert pools.rows[1][1:3] == ["8", "16"] and pools.rows[2][1:3] == ["8", "16"]
    for table in (splits, per_class, pools):
        script.render(table)


def test_method_tables_are_consistent() -> None:
    script = _load_script()
    speed = {"results": [{"backbone": code, "parameters": 1_000_000 * (i + 1)} for i, code in enumerate(script.BACKBONES)]}
    tables = script.method_tables(speed)
    assert [t.name for t in tables] == ["warianty-doboru", "funkcje-straty", "zestawy-augmentacji", "ekstraktory-cech",
                                        "plan-etapow", "ustawienia-treningu"]
    for table in tables:
        script.render(table)
    plan = tables[4]
    names = [name for _, group in script.STAGES for name in group]
    assert len(names) == len(set(names)) == 47
    assert len(plan.rows) == len(script.STAGES)


def test_backbone_results_hold_only_the_scores_sorted_by_map(tmp_path) -> None:
    script = _load_script()
    expected = []
    for i, (code, run) in enumerate(script.BACKBONE_RUNS.items(), start=1):
        _write_run(tmp_path, run)
        values = (0.5 + i / 100, 0.4 + i / 100, 0.8 + i / 100, 0.9 + i / 100)
        (tmp_path / run / "eval_valid.json").write_text(json.dumps({"epoch": i, **dict(zip(script.METRICS, values))}))
        expected.append((script.BACKBONES[code][0], values))
    table = script.backbone_results_table(tmp_path)
    for row, (name, values) in zip(table.rows, reversed(expected), strict=True):
        assert row[0] == name
        assert [cell.removeprefix("\\textbf{").removesuffix("}") for cell in row[1:]] == [
            script.pl(value) for value in values]
    assert all(cell.startswith("\\textbf{") for cell in table.rows[0][1:])
    assert not any("\\textbf{" in cell for row in table.rows[1:] for cell in row[1:])
    # first column named as in chapter 4; the parameters and the throughput are in the cost table, so this
    # one has the scores only; no note, as the text explains "+ fc"; laid out as table 5.1, with the scores
    # close together at the right, and the name column of a quarter of the line the author chose for it
    assert table.header == [["Ekstraktor", *script.METRIC_HEADER]]
    assert "przepustowo" not in table.caption and not table.notes
    assert table.spec == script.par(0.25) + "rrrr" and table.width == "0.97\\linewidth" and table.tabcolsep is None
    script.render(table)


def test_computational_cost_keeps_family_order_and_code_mapping() -> None:
    script = _load_script()
    speed_rows = [{"backbone": code, "parameters": (i + 1) * 1_000_000, "inference_images_per_s": 1000 * i + 0.4,
                   "latency_ms_single_image": i + 0.125, "train_steps_per_s": i + 10.25}
                  for i, code in enumerate(script.BACKBONES)]
    table = script.computational_cost_table({"results": list(reversed(speed_rows))})
    # no value is bold: the author chose so, as what is best differs between the columns
    assert table.rows == [[name, f"{i + 1},0", script.num(1000 * i), script.pl(i + 0.125, 2), script.pl(i + 10.25, 1)]
                          for i, (name, _, _) in enumerate(script.BACKBONES.values())]
    # every measure of cost in one table, the parameters and the throughput included
    assert table.header == [["Ekstraktor", "Parametry [mln]", "Wycinki/s", "Opóźnienie [ms]", "Kroki uczenia/s"]]
    assert "RTX" not in table.caption and "na karcie \\emph{NVIDIA" in table.notes   # the author's wording here
    # the text defines the throughput and gives its batch, so the note keeps only the training step
    assert "czyli" not in table.notes
    assert "dla partii 64 wycinków" not in table.notes and "dla partii 16 wycinków" in table.notes
    # four number columns of one width, stretched to the width of the note
    assert table.spec == script.COST_GRID and table.width == "0.97\\linewidth" and table.tabcolsep == 3
    script.render(table)


def test_reranking_table_has_a_bold_block_per_set_and_the_deviation_of_map_only(tmp_path) -> None:
    script = _load_script()

    def result(m: float) -> dict:
        return {"mAP": m, "rank-1": m - 0.05, "rank-5": 0.94, "rank-10": 0.98}

    for k, run in enumerate(("A", "B", "C")):
        (tmp_path / run).mkdir()
        base = 0.800 + 0.001 * k
        methods = {name: {"metrics": result(base + gain)}
                   for name, gain in (("k_reciprocal", 0.003), ("dual_softmax", 0.010), ("both", 0.020))}
        for file_name, key in (("rerank_valid.json", "best"), ("rerank_test.json", "methods")):
            (tmp_path / run / file_name).write_text(json.dumps({"baseline": result(base), key: methods}))
    table = script.reranking_table(tmp_path, ("A", "B", "C"))
    text = script.render(table)
    body = text.split("\\begin{tabular*}")[1].split("\\end{tabular*}")[0]
    # "Zysk mAP [p.p.]", as the author named the column, on one line, as the difference columns of the tables
    # of the loss settings and the stage-5 variants
    assert table.header == [["Wariant", "mAP", "Rank-1", "Rank-5", "Rank-10", "Zysk mAP [p.p.]"]]
    # each set opens its block in bold, as the stage headings of the appendix table
    assert "\\multicolumn{6}{l}{\\textbf{Zbiór walidacyjny}} \\\\" in text
    assert "\\multicolumn{6}{l}{\\textbf{Zbiór testowy}} \\\\" in text
    rows = [row for row in table.rows if row is not None and not row[0].startswith("\\multicolumn")]
    # the variants are named as in section 4.6, upright like every name in the cells of the other tables
    assert [row[0] for row in rows] == [label for label, _ in script.RERANKING_METHODS] * 2
    assert rows[1][0] == "Metoda k-reciprocal" and "\\emph" not in body
    # only mAP, the main measure, carries the sample standard deviation, so that the gain column is named on
    # one line and the columns of mAP and Rank-1 stand apart
    assert rows[0][1:3] == ["0,8010\\,$\\pm$\\,0,0010", "0,7510"] and body.count("\\pm") == len(rows)
    # the gain in mean mAP over retrieval without re-ranking; the row without re-ranking is the reference, so
    # its cell does not apply and holds a dash, as in the tables of chapters 3 and 4
    assert [row[-1] for row in rows] == ["--", "+0,30", "+1,00", "+2,00"] * 2
    # padded and captioned as the other result tables of chapter 5
    assert table.tabcolsep == 3 and table.caption.endswith(" " + script.FINAL_SETUP)
    # the note says what the cells hold, and that the three trainings differ in their seeds, so that the reader
    # knows what the deviation of mAP measures; how the parameters were chosen is in the text right above the table
    assert "z~trzech treningów o~różnych ziarnach, a~dla mAP także odchylenie standardowe z~próby" in table.notes
    assert "Zysk mAP liczono względem wyszukiwania bez re-rankingu" in table.notes and "Parametry" not in table.notes


def test_reranking_gain_agrees_with_the_mean_map_shown(tmp_path) -> None:
    script = _load_script()

    def result(m: float) -> dict:
        return {"mAP": m, "rank-1": 0.75, "rank-5": 0.94, "rank-10": 0.98}

    # the means show 0,8116 and 0,8312, which are 1,96 of a point apart; in full they are 1,954 apart
    for run in ("A", "B", "C"):
        (tmp_path / run).mkdir()
        methods = {name: {"metrics": result(m)}
                   for name, m in (("k_reciprocal", 0.81464), ("dual_softmax", 0.82124), ("both", 0.83118))}
        for file_name, key in (("rerank_valid.json", "best"), ("rerank_test.json", "methods")):
            (tmp_path / run / file_name).write_text(json.dumps({"baseline": result(0.81164), key: methods}))
    table = script.reranking_table(tmp_path, ("A", "B", "C"))
    rows = [row for row in table.rows if row is not None and not row[0].startswith("\\multicolumn")]
    assert rows[3][0] == "Wariant łączony" and rows[3][-1] == "+1,96"


def test_summary_table_gives_all_four_measures_of_the_configurations_on_the_figure_of_gains(tmp_path) -> None:
    script = _load_script()

    def result(m: float) -> dict:
        return {"epoch": 39, "mAP": m, "rank-1": m - 0.05, "rank-5": 0.94, "rank-10": 0.98}

    single = dict(zip((run for _, run in script.SUMMARY_SINGLE_RUNS), (0.6805, 0.7476, 0.7903, 0.8083), strict=True))
    final = dict(zip(script.FINAL_SEEDS, (0.8121, 0.8128, 0.8099), strict=True))
    for run, m in {**single, **final}.items():
        if run in single:
            _write_run(tmp_path, run)               # the log of the run, with seed 0
        else:
            (tmp_path / run).mkdir()
        (tmp_path / run / "eval_valid.json").write_text(json.dumps(result(m)))
        if run in final:
            (tmp_path / run / "rerank_valid.json").write_text(json.dumps(
                {"baseline": result(m), "best": {"both": {"metrics": result(m + 0.0196)}}}))
    table = script.summary_table(tmp_path)
    text = script.render(table)
    rows = [[cell.removeprefix("\\textbf{").removesuffix("}") for cell in row] for row in table.rows]
    assert rows[0] == ["Wariant PK-BH (ResNet-18, AUG-MIN, 40 epok)", "0,6805", "0,6305", "0,9400", "0,9800"]
    assert [row[1:3] for row in rows[4:]] == [["0,8116", "0,7616"], ["0,8312", "0,7812"]]    # means of three
    # the same configurations as on the figure: their order, their names and their mAP
    ladder = sys.modules["make_thesis_figures"].ladder_steps(
        {run: {"best": [40, m]} for run, m in {**single, **final}.items()}, tmp_path)
    names = [label.replace("\n", " ") for label, _ in ladder]
    assert [row[0] for row in rows] == [name[0].upper() + name[1:] for name in names]
    assert [row[1] for row in rows] == [script.pl(value) for _, value in ladder]
    # every name in the cells is upright, and the note tells the means from the single trainings
    assert "\\emph" not in text and table.width == "0.97\\linewidth"
    assert "wyniki pojedynczych treningów z~ziarnem~0" in table.notes and "średnie z~trzech treningów" in table.notes
    # the note points to the two tables of the final configuration, where its three trainings stand in detail
    assert "(tabele~\\ref{tab:wyniki-koncowa} i~\\ref{tab:wyniki-reranking})" in table.notes
    # the seed in the note is read from the logs: a single training with another seed stops the table
    last = script.SUMMARY_SINGLE_RUNS[-1][1]
    (tmp_path / last / "stdout.log").write_text("\n".join(["=" * 70, CONFIG.replace("seed: 0", "seed: 1"), "=" * 70]))
    with pytest.raises(ValueError, match="seed 0"):
        script.summary_table(tmp_path)


def test_cost_grid_has_four_number_columns_of_one_width() -> None:
    script = _load_script()
    column = ">{\\raggedleft\\arraybackslash}p{0.18\\linewidth}"
    assert script.column_count(script.COST_GRID) == 5
    # the second number column, the throughput, stands left of the right edge of its share, by the 0.08 of
    # the line the author set in the thesis
    assert script.COST_GRID == "l" + 2 * column + "<{\\hspace*{0.08\\linewidth}}" + 2 * column
    assert script.column_count("l<{\\hspace*{1em}}r@{}") == 2
