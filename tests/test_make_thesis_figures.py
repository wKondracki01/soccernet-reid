"""scripts/make_thesis_figures.py: the numbers that go onto the figures."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "make_thesis_figures.py"
    spec = importlib.util.spec_from_file_location("make_thesis_figures_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(best: float, curve: list[float] | None = None) -> dict:
    curve = curve or [best]
    evals = [[5 * (i + 1), v, 0.0, 0.0, 0.0] for i, v in enumerate(curve)]
    return {"evals": evals, "best": [evals[-1][0], best, 0.0, 0.0, 0.0]}


@pytest.fixture
def runs() -> dict[str, dict]:
    r = {name: _run(v) for name, v in {
        "G1_PK_BH": 0.68, "G1_PK_SA_BH": 0.75, "G3_AUG_MED": 0.79, "G4_R34": 0.81,
        "G5_STRONG": 0.812, "G5_STRONG_S1": 0.813, "G5_STRONG_S2": 0.810,
        "G6_D64": 0.807, "G6_D128": 0.808, "G6_D256": 0.812, "G6_D1024": 0.809,
    }.items()}
    r["G4_EB1"] = _run(0.78, [0.70, 0.78, 0.77])
    return r


def test_decimal_comma() -> None:
    script = _load_script()
    assert script.pl(0.8116) == "0,8116"
    assert script.pl(6.71, 1) == "6,7"


def test_reviews_are_merged_and_a_later_file_wins(tmp_path) -> None:
    script = _load_script()
    (tmp_path / "REVIEW_axis1.json").write_text(json.dumps({"A": _run(0.5), "B": _run(0.6)}))
    (tmp_path / "REVIEW_final.json").write_text(json.dumps({"B": _run(0.7)}))
    merged = script.load_reviews(tmp_path)
    assert script.best_map(merged["A"]) == 0.5 and script.best_map(merged["B"]) == 0.7


def test_zero_loss_shares_are_added_only_to_their_runs(tmp_path) -> None:
    script = _load_script()
    path = tmp_path / script.ZERO_LOSS_FILE
    path.write_text(json.dumps({"A": {"zero_loss_by_epoch": [0.0, 0.5]}}))
    runs = {"A": _run(0.7), "B": _run(0.6)}
    merged = script.with_zero_loss(runs, path)
    assert merged["A"]["zero_loss_by_epoch"] == [0.0, 0.5] and "zero_loss_by_epoch" not in merged["B"]
    assert "zero_loss_by_epoch" not in runs["A"]          # the review data are not changed in place


def test_curve_returns_epochs_and_map(runs) -> None:
    assert _load_script().curve(runs["G4_EB1"]) == ([5, 10, 15], [0.70, 0.78, 0.77])


def test_validation_curve_keeps_actual_evaluation_epochs_of_interrupted_run(tmp_path) -> None:
    log = tmp_path / "stdout.log"
    log.write_text("Epoch 4: train_loss=0.4\n  Eval: mAP=0.41 R-1=0.27\n"
                   "Epoch 9: train_loss=0.3\nEpoch 14: train_loss=0.3\n"
                   "  Eval: mAP=0.23 R-1=0.09\n  epoch 15 step    50 | loss 0.3000\n")
    assert _load_script().validation_curve_from_log(log) == ([5, 15], [0.41, 0.23])


def test_ladder_ends_with_the_mean_of_the_final_seeds(runs, tmp_path) -> None:
    script = _load_script()
    steps = script.ladder_steps(runs, tmp_path)          # no re-ranking files yet
    assert [v for _, v in steps[:4]] == [0.68, 0.75, 0.79, 0.81]
    assert steps[-1][1] == pytest.approx((0.812 + 0.813 + 0.810) / 3)
    assert len(steps) == 5


def test_ladder_adds_reranking_only_when_all_three_seeds_have_it(runs, tmp_path) -> None:
    script = _load_script()
    for name, value in zip(script.FINAL_SEEDS, (0.833, 0.832, 0.831), strict=True):
        steps = script.ladder_steps(runs, tmp_path)
        assert len(steps) == 5
        (tmp_path / name).mkdir()
        (tmp_path / name / "rerank_valid.json").write_text(
            json.dumps({"best": {"both": {"metrics": {"mAP": value}}}}))
    steps = script.ladder_steps(runs, tmp_path)
    assert len(steps) == 6 and steps[-1][1] == pytest.approx(0.832)


def test_ladder_gains_are_counted_from_the_four_decimals_on_the_figure() -> None:
    # the saved results in full: counted from them, the first gain would be 6.70 and the last 1.97
    values = [0.680548, 0.747591, 0.790296, 0.808344, 0.811589, 0.831244]
    assert _load_script().ladder_gains(values) == [6.71, 4.27, 1.80, 0.33, 1.96]


def test_ladder_labels_use_the_names_of_the_thesis(runs, tmp_path) -> None:
    labels = [label.replace("\n", " ") for label, _ in _load_script().ladder_steps(runs, tmp_path)]
    assert labels == ["wariant PK-BH (ResNet-18, AUG-MIN, 40 epok)", "próbkowanie PK-SA", "zestaw AUG-MED",
                      "ekstraktor ResNet-34", "zestaw AUG-STRONG, 60 epok"]


def test_ladder_figure_is_saved_and_refuses_a_falling_map(runs, tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    script, out = _load_script(), tmp_path / "out"
    script.draw_ladder(runs, tmp_path, out)
    assert sorted(p.name for p in out.iterdir()) == ["narastajace_zyski.pdf", "narastajace_zyski.png"]
    runs["G4_R34"] = _run(0.78)                          # lower than the model before it
    with pytest.raises(ValueError, match="lowered the mAP"):
        script.draw_ladder(runs, tmp_path, out)


def test_learning_curves_are_saved_as_eight_separate_figures(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    script = _load_script()
    names = ("G1_PK_SA_BH", "G3_AUG_MED", "G3_AUG_STRONG", *script.BASE_SEEDS, *script.FINAL_SEEDS,
             "G2_MS", "G2_MS_B05", "G2_CIRCLE", "G2_CIRCLE_M04",
             "G1_PK_BH", "G1_PK_SH", "G1_PK_BH_XBM", "G1_PK_SA_SH", "G1_PK_SA_BH_XBM",
             *(name for _, name in script.STAGE5_VARIANT_PANELS))
    runs = {name: _run(0.8, [0.70, 0.75, 0.78, 0.80]) for name in names}
    # the reference figure and the classification figure also plot the training loss
    for name in ("G0b_variant_K", "G0c_variant_K_WD", "G2_CE", "G2_CE_WD", "G2_ARC", "G2_ARC_WD"):
        runs[name] = dict(_run(0.5, [0.47, 0.46, 0.45]), train_loss_epoch=[11.8, 9.4, 6.3, 4.7])
    # the augmentation figures of stages 3 and 5 also plot the training loss and the share of zero-loss
    # steps, in stage 5 as the mean of three seeds
    for name in ("G1_PK_SA_BH", "G3_AUG_MED", "G3_AUG_STRONG", *script.BASE_SEEDS, *script.FINAL_SEEDS):
        runs[name].update(train_loss_epoch=[0.36, 0.30, 0.22, 0.10], zero_loss_by_epoch=[0.0, 0.01, 0.2, 0.5])
    # the extractor figure plots every backbone of stage 4 with its training loss
    for run, _ in script.BACKBONE_RUNS.values():
        runs.setdefault(run, _run(0.79, [0.70, 0.76, 0.79])).setdefault("train_loss_epoch", [0.35, 0.25, 0.18])
    script.draw_curves(runs, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"{name}.{ext}" for name in script.CURVE_FIGURES for ext in ("pdf", "png"))
    assert len(script.CURVE_FIGURES) == 8


def test_stage5_variant_figure_has_one_panel_per_variant_without_arcface() -> None:
    script = _load_script()
    runs = [name for _, name in script.STAGE5_VARIANT_PANELS]
    assert runs == ["G5_XBM", "G5_PK", "G5_CIRCLE", "G5_MS"]          # ArcFace is described in the text
    assert script.BASE_SEEDS[0] == "G5_REF"                           # the reference trained with seed 0


def test_band_draws_the_mean_over_the_range_of_the_trainings() -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    script = _load_script()
    fig, ax = plt.subplots()
    script._band(ax, [1, 2], [[0.1, 0.3, 0.2], [0.4, 0.6, 0.5]], "#000000")
    (line,) = ax.get_lines()
    assert list(line.get_ydata()) == pytest.approx([0.2, 0.5])
    band = ax.collections[0].get_paths()[0].vertices
    assert band[:, 1].min() == pytest.approx(0.1) and band[:, 1].max() == pytest.approx(0.6)
    plt.close(fig)


def test_band_entry_stands_in_the_row_of_the_series() -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    script = _load_script()
    fig, _ = plt.subplots()
    band = script._BandSwatch(("#000000", "#ff0000"))
    script._legend_below(fig, [("#000000", "A"), ("#ff0000", "B")], solid=1.0, inline=[(band, "zakres")])
    (legend,) = fig.legends                                  # one row, no second legend under it
    assert [text.get_text() for text in legend.get_texts()] == ["A", "B", "zakres"]
    plt.close(fig)


def test_extractor_columns_cover_stage_4_with_at_most_three_series_per_panel() -> None:
    script = _load_script()
    codes = [code for _, column in script.EXTRACTOR_COLUMNS for code in column]
    # every backbone once, except ResNet-18, which is the grey reference in every panel
    assert sorted(codes) == sorted(set(script.BACKBONE_RUNS) - {"R18"})
    assert all(len(column) <= 3 for _, column in script.EXTRACTOR_COLUMNS)
    # "+ fc" on the figure must be the run with the fully connected layers, not the convolutional one
    for code in codes:
        run, label = script.BACKBONE_RUNS[code]
        if run.startswith("G4_VGG"):
            assert label.endswith(" + fc") == (not run.endswith("_CONV"))


def test_both_stage_1_figures_draw_the_runs_of_the_batch_script_in_the_same_colours() -> None:
    script = _load_script()
    path = Path(__file__).resolve().parent.parent / "scripts" / "batch_hardness_by_epoch.py"
    spec = importlib.util.spec_from_file_location("batch_hardness_by_epoch_for_figures", path)
    batches = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batches)
    names = [name for _, column in script.STAGE1_SAMPLERS for name in column]
    assert names == list(batches.STAGE1_RUNS)
    assert [title for title, _ in script.STAGE1_SAMPLERS] == ["Próbkowanie PK", "Próbkowanie PK-SA"]
    # in each panel the same selection of triplets in the same colour, under the names of the thesis
    assert [label for _, label in script.STAGE1_SELECTION] == ["dobór BH", "dobór SH", "dobór BH i pamięć XBM"]
    for _, column in script.STAGE1_SAMPLERS:
        assert [name.endswith("_SH") for name in column] == [False, True, False]
        assert [name.endswith("_XBM") for name in column] == [False, False, True]


def test_batch_figure_draws_lines_with_a_legend_of_lines(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    script = _load_script()
    hardness = {name: {"hard_triplets_by_epoch": [0.7, 0.2, 0.05], "zero_loss_by_epoch": [0.0, 0.1, 0.5]}
                for _, column in script.STAGE1_SAMPLERS for name in column}
    script.draw_sampling_batches(hardness, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["krzywe_partie_dobor.pdf", "krzywe_partie_dobor.png"]
    fig, _ = plt.subplots()
    script._legend_below(fig, [], extra=script._line_items(list(script.STAGE1_SELECTION)))
    (legend,) = fig.legends                                  # the series in one row
    assert [text.get_text() for text in legend.get_texts()] == [label for _, label in script.STAGE1_SELECTION]
    assert all(line.get_marker() in (None, "None", "") for line in legend.get_lines())
    plt.close(fig)


def test_map_differences_are_counted_from_the_four_decimals_at_the_same_epochs() -> None:
    script = _load_script()
    # the last evaluation of XBM against the base configuration in stage 5: in full the difference is -0.47
    variant, reference = _run(0.80347, [0.61, 0.79804]), _run(0.80353, [0.79, 0.80276])
    assert script.map_differences(variant, reference) == ([5, 10], [-18.0, -0.48])
    with pytest.raises(ValueError, match="different epochs"):
        script.map_differences(_run(0.8, [0.7, 0.8, 0.8]), reference)


def test_points_label_gives_whole_points_with_a_minus_sign() -> None:
    labels = [_load_script().points_label(v) for v in (-20, -4, -0.0, 0, 12)]
    assert labels == ["−20", "−4", "0", "0", "12"]


def test_stage_difference_panels_compare_the_same_change_in_stage_1_and_stage_5() -> None:
    script = _load_script()
    assert [title for title, _ in script.STAGE_DIFFERENCE_PANELS] == [
        "Próbkowanie PK-SA wobec PK", "Dobór BH i pamięć XBM wobec doboru BH"]
    # (variant, reference) of stage 1, then of stage 5, in the order of the series
    assert [pairs for _, pairs in script.STAGE_DIFFERENCE_PANELS] == [
        (("G1_PK_SA_BH", "G1_PK_BH"), ("G5_REF", "G5_PK")),
        (("G1_PK_SA_BH_XBM", "G1_PK_SA_BH"), ("G5_XBM", "G5_REF"))]
    assert script.BASE_SEEDS[0] == "G5_REF"                  # stage 5 compares with the base trained with seed 0
    assert [label for _, label in script.STAGE_DIFFERENCE_SERIES] == [
        "etap 1 (ResNet-18, AUG-MIN, 40 epok)", "etap 5 (ResNet-34, AUG-MED, 60 epok)"]


def test_stage_difference_figure_is_saved_and_refuses_a_difference_off_its_scale(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    script = _load_script()
    runs = {name: _run(curve[-1], curve) for name, curve in {
        "G1_PK_BH": [0.60, 0.65, 0.68], "G1_PK_SA_BH": [0.69, 0.74, 0.75], "G1_PK_SA_BH_XBM": [0.65, 0.73, 0.76],
        "G5_PK": [0.66, 0.72, 0.75], "G5_REF": [0.70, 0.75, 0.80], "G5_XBM": [0.55, 0.74, 0.80]}.items()}
    out = tmp_path / "out"
    script.draw_stage_differences(runs, out)
    assert sorted(p.name for p in out.iterdir()) == ["krzywe_roznice_etapow.pdf", "krzywe_roznice_etapow.png"]
    runs["G5_XBM"] = _run(0.80, [0.50, 0.74, 0.80])         # 20 points below the base configuration
    with pytest.raises(ValueError, match="y limits"):
        script.draw_stage_differences(runs, out)


def _initialisation_inputs(runs: dict[str, dict], tmp_path: Path) -> dict[str, dict]:
    """The runs of the initialisation figure: Circle from the reviews, the stopped run from its log."""
    runs["G5_CIRCLE"] = _run(0.80, [0.73, 0.78, 0.80])
    runs["G6_SCRATCH_CIRCLE"] = _run(0.79, [0.55, 0.67, 0.79])
    (tmp_path / "G6_SCRATCH").mkdir()
    (tmp_path / "G6_SCRATCH" / "stdout.log").write_text(
        "Epoch 4: train_loss=0.39\n  Eval: mAP=0.4127 R-1=0.27\nEpoch 9: train_loss=0.31\n  Eval: mAP=0.4514 R-1=0.32\n"
        "Epoch 14: train_loss=0.30\n  Eval: mAP=0.2325 R-1=0.09\n")
    return {name: {"distance_by_epoch": values} for name, values in {
        "G5_STRONG": [1.46, 1.45], "G6_SCRATCH": [1.45, 0.0001], "G5_CIRCLE": [1.45, 1.17],
        "G6_SCRATCH_CIRCLE": [1.44, 1.07]}.items()}


def test_initialisation_series_takes_the_stopped_run_and_its_best_epoch_from_its_log(runs, tmp_path) -> None:
    script = _load_script()
    _initialisation_inputs(runs, tmp_path)
    (triplet, (pretrained, random)), (circle, _) = script.initialisation_series(runs, tmp_path)
    assert (triplet, circle) == ("Strata trójkowa", "Strata Circle")
    assert (pretrained["name"], pretrained["best"]) == ("G5_STRONG", 5)
    # the kept checkpoint of the stopped run is the one with the highest mAP, after the 10th epoch
    assert random == {"name": "G6_SCRATCH", "epochs": [5, 10, 15], "mAP": [0.4127, 0.4514, 0.2325], "best": 10}


def test_initialisation_figure_is_saved(runs, tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    script = _load_script()
    distance = _initialisation_inputs(runs, tmp_path)
    script.draw_initialisation(runs, tmp_path, distance, tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["krzywe_inicjalizacja.pdf",
                                                                     "krzywe_inicjalizacja.png"]


def test_dimension_points_are_sorted_and_512_carries_the_seed_range(runs) -> None:
    pts = _load_script().dimension_points(runs)
    assert [p[0] for p in pts] == [64, 128, 256, 512, 1024]
    d512 = pts[3]
    assert d512[1] == pytest.approx((0.812 + 0.813 + 0.810) / 3) and (d512[2], d512[3]) == (0.810, 0.813)
    assert pts[0][1:] == (0.807, 0.807, 0.807)


def test_cost_points_join_speed_with_the_backbone_axis(runs) -> None:
    script = _load_script()
    speed = {"results": [
        {"backbone": "R34", "inference_ms_per_image": 0.5, "parameters": 21_500_000},
        {"backbone": "EB1", "inference_ms_per_image": 0.9, "parameters": 7_200_000},
    ]}
    pts = script.cost_points(runs, speed)
    assert [(p["label"], p["ms"], p["mAP"]) for p in pts] == [("ResNet-34", 0.5, 0.81), ("EfficientNet-B1", 0.9, 0.78)]


def test_thesis_name_of_the_colour_preset() -> None:
    assert _load_script().AUGMENT_LABELS["aug-bot"] == "AUG-COLOR"


def test_cmc_counts_queries_answered_within_k_results() -> None:
    import numpy as np
    import pandas as pd

    script = _load_script()
    rows = [("valid", "query", 0, 0, 1), ("valid", "query", 1, 0, 2), ("valid", "query", 2, 1, 1)]
    # action 0: gallery crops of persons 1, 9 (distractor), 1, 2;  action 1: persons 5 and 1
    rows += [("valid", "gallery", 0, 0, 1), ("valid", "gallery", 1, 0, 9), ("valid", "gallery", 2, 0, 1),
             ("valid", "gallery", 3, 0, 2), ("valid", "gallery", 4, 1, 5), ("valid", "gallery", 5, 1, 1)]
    catalog = pd.DataFrame(rows, columns=["split", "role", "bbox_idx", "action_idx", "person_uid"])

    def unit(*v):
        a = np.asarray(v, dtype=np.float32)
        return a / np.linalg.norm(a)

    emb = {
        "query_bbox_idx": np.array([0, 1, 2]), "query_action_idx": np.array([0, 0, 1]),
        "gallery_bbox_idx": np.array([0, 1, 2, 3, 4, 5]), "gallery_action_idx": np.array([0, 0, 0, 0, 1, 1]),
        # query 0: the distractor is closest, a correct crop second;  query 1: correct first;
        # query 2: the wrong person first, the correct one second
        "query_feats": np.stack([unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1)]),
        "gallery_feats": np.stack([unit(1, 0.5, 0), unit(1, 0.1, 0), unit(1, 1, 0), unit(0.2, 1, 0),
                                   unit(0, 0.2, 1), unit(0, 1, 1)]),
    }
    cmc = script.cmc_curve(emb, catalog, "valid", max_rank=3)
    assert cmc == pytest.approx([1 / 3, 1.0, 1.0])


def _printed_width(pdf: Path) -> float:
    """Width of the page of a one-page PDF, in PostScript points."""
    import re

    box = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)", pdf.read_bytes())
    return float(box.group(3)) - float(box.group(1))


def test_similarity_label_has_a_decimal_comma_and_a_minus_sign() -> None:
    script = _load_script()
    assert script.similarity_label(0.4943) == "0,494"
    assert script.similarity_label(-0.0312) == "−0,031"
    assert script.similarity_label(-0.0001) == "0,000"


def _retrieval_row(query: int, first_correct: int, path: str = "crop.png") -> dict:
    """A ranked query whose results fall in similarity and whose only match is at ``first_correct``."""
    gallery = [{"path": path, "similarity": 0.9 - 0.1 * k, "correct": k + 1 == first_correct} for k in range(8)]
    return {"bbox_idx": query, "path": path, "first_correct": first_correct, "gallery": gallery}


def test_retrieval_rows_must_show_their_first_match_in_ranking_order() -> None:
    script = _load_script()
    script.check_retrieval_rows([_retrieval_row(1, 1), _retrieval_row(2, 5)])
    with pytest.raises(SystemExit, match="first correct crop at 6"):
        script.check_retrieval_rows([_retrieval_row(3, 6)])
    unordered = _retrieval_row(4, 2)
    unordered["gallery"][3]["similarity"] = 0.95
    with pytest.raises(SystemExit, match="not in ranking order"):
        script.check_retrieval_rows([unordered])


def test_re_ranked_rows_must_show_their_first_match_in_any_order_of_similarities() -> None:
    script = _load_script()
    unordered = _retrieval_row(1, 2)
    unordered["gallery"][3]["similarity"] = 0.95
    script.check_retrieval_rows([unordered], ordered=False)
    with pytest.raises(SystemExit, match="first correct crop at 6"):
        script.check_retrieval_rows([_retrieval_row(2, 6)], ordered=False)


def test_reorder_row_follows_the_new_order_and_keeps_the_similarities() -> None:
    script = _load_script()
    gallery = [{"bbox_idx": b, "path": "crop.png", "similarity": s, "correct": c}
               for b, s, c in ((10, 0.9, False), (11, 0.8, True), (12, 0.7, False), (13, 0.6, True))]
    row = {"bbox_idx": 1, "path": "crop.png", "first_correct": 2, "ap": (1 / 2 + 2 / 4) / 2, "gallery": gallery}
    moved = script.reorder_row(row, [11, 10, 13, 12])
    assert [g["bbox_idx"] for g in moved["gallery"]] == [11, 10, 13, 12]
    assert [g["similarity"] for g in moved["gallery"]] == [0.8, 0.9, 0.6, 0.7]
    assert moved["first_correct"] == 1
    assert moved["ap"] == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert row["first_correct"] == 2 and row["gallery"][0]["bbox_idx"] == 10      # the input is unchanged
    for wrong in ([10, 11, 12], [10, 11, 12, 12], [10, 11, 12, 14]):
        with pytest.raises(SystemExit, match="other gallery crops"):
            script.reorder_row(row, wrong)


def test_retrieval_figures_are_drawn_at_their_printed_width(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib
    from PIL import Image

    matplotlib.use("Agg")
    script = _load_script()
    crop = tmp_path / "crop.png"
    Image.new("RGB", (30, 70), (40, 120, 60)).save(crop)
    rows = [_retrieval_row(i, 1 + i % 3, str(crop)) for i in range(6)]
    out = tmp_path / "out"
    script.draw_retrieval_pairs(rows, out, "pary")
    script.draw_retrieval_comparison(list(zip(rows[:4], rows[2:], strict=True)), out, "porownanie")
    assert sorted(p.name for p in out.iterdir()) == ["pary.pdf", "pary.png", "porownanie.pdf", "porownanie.png"]
    text_width = script.TEXT_WIDTH_IN * 72
    assert _printed_width(out / "pary.pdf") == pytest.approx(text_width, abs=0.1)
    assert _printed_width(out / "porownanie.pdf") == pytest.approx(script.COMPARISON_WIDTH * text_width, abs=0.1)
