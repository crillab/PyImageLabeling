"""The models of a project: several predict together, each on its labels.

Models… in the ML panel lists them (models.json in the project folder);
Predict Current asks every active model whose image filter accepts the
image, and merges their masks.
"""
import json
import os

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog

from PyImageLabeling.model.ML import ModelList as model_list_mod
from PyImageLabeling.model.ML.ModelList import ModelEntry, MODELS_FILE
from PyImageLabeling.controller.settings import ModelCardDialog as card_mod
from tests.test_model_card import _relabel, _trained


@pytest.fixture(scope="module")
def saved_files(tmp_path_factory):
    """Folder where the models are saved once for the module (each one is
    tens of MB: saving them for every test filled the temporary folder)."""
    return tmp_path_factory.mktemp("models")


@pytest.fixture()
def models(project, tmp_path, monkeypatch, saved_files):
    """Three saved one-label models: 'Cells' (label 0), 'Fibres' (1),
    'Vessels' (2), and an empty model list. The weights are linked from
    saved_files, the cards copied (a test may rewrite them)."""
    import shutil
    controller, view, model, paths = project
    _relabel(model, {0: "Cells", 1: "Fibres", 2: "Vessels"})
    files = {}
    for lid, name in ((0, "cells"), (1, "fibres"), (2, "vessels")):
        saved = saved_files / f"{name}.pth"
        if not saved.exists():
            _trained(model, {0: lid, 1: 255})
            model.save_model_file(str(saved_files), name)
        path = tmp_path / f"{name}.pth"
        os.symlink(saved, path)
        shutil.copy(f"{saved}.json", f"{path}.json")
        files[name] = str(path)
    model.ml_clear_trained_state()
    lst = controller.ml_model_list
    lst.entries.clear()
    lst.current = None
    monkeypatch.setattr(card_mod.ModelCardDialog, "exec",
                        lambda self: pytest.fail("no question expected"))
    yield controller, view, model, paths, files
    lst.entries.clear()
    lst.current = None
    model.ml_clear_trained_state()


def add(controller, monkeypatch, *paths):
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: (list(paths), "")))
    return controller.ml_models_add()


def fake_segmentation(model, monkeypatch, calls):
    """Each model 'predicts' its label on a square of the image."""
    def predict(image_path, confidence=None):
        lid = next(l for c, l in model.class_to_label_id.items()
                   if l != 255)
        calls.append(lid)
        mask = np.zeros((128, 128), np.uint8)
        mask[10 * lid:10 * lid + 20, :] = 255
        return {lid: mask}
    monkeypatch.setattr(model, "predict_segmentation", predict)


def test_active_models_predict_together(models, monkeypatch):
    controller, view, model, paths, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    model.select_image(paths[0])
    calls = []
    fake_segmentation(model, monkeypatch, calls)
    controller.ml_predict_current()
    assert sorted(calls) == [0, 1]
    assert set(model.ml_segmentation_predictions) == {0, 1}
    assert "cells" in view.statusBar().currentMessage()
    assert "fibres" in view.statusBar().currentMessage()


def test_masks_of_one_label_are_merged(models, monkeypatch):
    """Two models painting the same label: a pixel kept by either stays."""
    controller, _, model, paths, files = models
    first, second = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    second.mapping = {0: 0}          # both now paint 'Cells'
    model.select_image(paths[0])
    masks = iter([np.pad(np.full((64, 128), 255, np.uint8),
                         ((0, 64), (0, 0))),
                  np.pad(np.full((64, 128), 255, np.uint8),
                         ((64, 0), (0, 0)))])
    monkeypatch.setattr(model, "predict_segmentation",
                        lambda path, conf=None: {0: next(masks)})
    controller.ml_predict_current()
    assert np.all(model.ml_segmentation_predictions[0] == 255)


def test_unchecked_or_filtered_models_do_not_predict(models, monkeypatch):
    controller, _, model, paths, files = models
    cells, fibres, vessels = add(controller, monkeypatch, files["cells"],
                                 files["fibres"], files["vessels"])
    fibres.active = False
    vessels.filter = "img003; other"     # not the current image
    model.select_image(paths[0])
    calls = []
    fake_segmentation(model, monkeypatch, calls)
    controller.ml_predict_current()
    assert calls == [0]

    model.select_image(paths[3])
    calls.clear()
    controller.ml_predict_current()
    assert sorted(calls) == [0, 2]


def test_filter_patterns():
    entry = ModelEntry(name="m")
    assert entry.matches("/a/anything.png")
    entry.filter = "_he_"
    assert entry.matches("/a/S1_HE_x.jpg")           # case ignored
    assert not entry.matches("/a/S1_IHC_x.jpg")
    entry.filter = "*.png; ihc"
    assert entry.matches("/a/x.png") and entry.matches("/a/S_IHC.jpg")


def test_only_a_few_models_stay_in_memory(models, monkeypatch):
    controller, _, model, paths, files = models
    monkeypatch.setattr(model_list_mod.ModelList, "in_memory_limit",
                        lambda self: 2)
    entries = add(controller, monkeypatch, *files.values())
    lst = controller.ml_model_list
    for entry in entries:
        lst.activate(entry)
    assert [e.loaded for e in entries] == [False, True, True]
    lst.activate(entries[0])                     # read again from its file
    assert [e.loaded for e in entries] == [True, False, True]
    assert model.class_to_label_id == {0: 0, 1: 255}


def test_models_json_round_trip(models, monkeypatch):
    """The list is the project's: written to models.json, read back when
    the project opens, labels matched by name if they were renumbered."""
    controller, _, model, paths, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    fibres.active = False
    cells.filter = "img00"
    controller.ml_models_changed()
    project_dir = model.project_directory()
    with open(os.path.join(project_dir, MODELS_FILE)) as f:
        data = json.load(f)
    assert [m["active"] for m in data["models"]] == [True, False]
    assert data["models"][0]["labels"] == [
        {"class": 0, "label_id": 0, "name": "Cells"}]

    _relabel(model, {5: "Fibres", 7: "Cells", 2: "Vessels"})
    controller.ml_models_project_opened()
    lst = controller.ml_model_list
    assert [e.name for e in lst.entries] == ["cells", "fibres"]
    assert lst.entries[0].mapping == {0: 7}
    assert lst.entries[1].mapping == {0: 5}
    assert lst.entries[0].filter == "img00"
    assert lst.entries[1].active is False
    os.remove(os.path.join(project_dir, MODELS_FILE))


def test_a_training_joins_the_list_and_replaces_the_unsaved_one(models):
    controller, _, model, _, _ = models
    lst = controller.ml_model_list
    _trained(model, {0: 1, 1: 255})
    controller.ml_models_trained()
    _trained(model, {0: 2, 1: 255})
    controller.ml_models_trained()
    unsaved = [e for e in lst.entries if e.unsaved]
    assert len(unsaved) == 1
    assert unsaved[0].label_ids() == [2]
    assert lst.current is unsaved[0]


def test_saving_the_trained_model(models, monkeypatch, tmp_path):
    controller, _, model, _, _ = models
    _trained(model, {0: 1, 1: 255})
    entry = controller.ml_models_trained() or \
        controller.ml_model_list.entries[0]
    target = str(tmp_path / "out" / "fibre-model.pth")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (target, "")))
    assert controller.ml_models_save(entry) == target
    assert not entry.unsaved and entry.path == target
    assert os.path.exists(target + ".json")
    project_dir = model.project_directory()
    with open(os.path.join(project_dir, MODELS_FILE)) as f:
        assert json.load(f)["models"][0]["path"] == target
    os.remove(os.path.join(project_dir, MODELS_FILE))


def test_models_window_edits_the_list(models, monkeypatch):
    controller, view, model, _, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    from PyImageLabeling.controller.settings.ModelsDialog import (
        ModelsDialog, COL_ACTIVE, COL_FILTER, COL_LABELS)
    dialog = ModelsDialog(view, controller)
    try:
        assert dialog.table.rowCount() == 2
        assert dialog.table.item(1, COL_LABELS).text() == "Fibres"
        dialog.table.item(1, COL_ACTIVE).setCheckState(
            Qt.CheckState.Unchecked)
        dialog.table.item(0, COL_FILTER).setText("img001")
        assert fibres.active is False
        assert cells.filter == "img001"
        assert "cells" in view.ml_models_label.text()
        assert "fibres" not in view.ml_models_label.text()
        dialog.table.selectRow(1)
        dialog._remove()
        assert controller.ml_model_list.entries == [cells]
    finally:
        dialog.reject()
        path = os.path.join(model.project_directory(), MODELS_FILE)
        if os.path.exists(path):
            os.remove(path)


def test_unsupported_backbone_is_refused(models, monkeypatch, tmp_path):
    controller, _, _, _, files = models
    monkeypatch.setattr(
        model_list_mod, "peek_model_file",
        lambda path: {"class_to_label_id": {0: 0, 1: 255},
                      "backbone": "Unknown-B/16", "probe": False})
    assert add(controller, monkeypatch, files["cells"]) == []
    assert controller.ml_model_list.entries == []


def test_tiled_prediction_reports_its_progress(models):
    """The sliding window tells ml_progress each batch of tiles done."""
    _, _, model, _, _ = models
    _trained(model, {0: 0, 1: 255})
    model.tiling = {"tile_size": 64, "overlap": 16, "scale": 1.0}
    model.batch_size = 2
    model.model.to(model.device)
    steps = []
    model.ml_progress = lambda done, total: steps.append((done, total))
    try:
        model._predict_seg_tiled(np.zeros((128, 128, 3), np.uint8))
    finally:
        model.ml_progress = None
    total = steps[0][1]
    assert total > 2 and steps[0] == (0, total)
    assert steps[-1] == (total, total)
    assert [d for d, _ in steps] == sorted(d for d, _ in steps)


def test_prediction_shows_a_progress_window(models, monkeypatch):
    from PyImageLabeling.controller import MLEvents as events_mod
    controller, _, model, paths, files = models
    add(controller, monkeypatch, files["cells"], files["fibres"])
    model.select_image(paths[0])
    seen = []
    real_tiles = events_mod._PredictionProgress.tiles

    def tiles(self, done, total):
        real_tiles(self, done, total)
        seen.append((self.dialog.labelText(), self.dialog.value()))
    monkeypatch.setattr(events_mod._PredictionProgress, "tiles", tiles)

    def predict(image_path, confidence=None):
        for done in range(5):
            model._prediction_progress(done, 4)
        lid = next(l for l in model.class_to_label_id.values() if l != 255)
        return {lid: np.full((128, 128), 255, np.uint8)}
    monkeypatch.setattr(model, "predict_segmentation", predict)
    controller.ml_predict_current()
    assert "Model 1 of 2: cells" in seen[0][0]
    assert "Model 2 of 2: fibres" in seen[-1][0]
    assert "Tile 4 of 4" in seen[-1][0]
    assert seen[-1][1] == 2000           # both models done
    assert model.ml_progress is None
    assert set(model.ml_segmentation_predictions) == {0, 1}


def test_cancelling_a_prediction(models, monkeypatch):
    from PyQt6.QtWidgets import QProgressDialog
    controller, view, model, paths, files = models
    add(controller, monkeypatch, files["cells"], files["fibres"])
    model.select_image(paths[0])
    calls = []

    def predict(image_path, confidence=None):
        calls.append(image_path)
        monkeypatch.setattr(QProgressDialog, "wasCanceled",
                            lambda self: True)       # Cancel clicked
        model._prediction_progress(1, 4)
        pytest.fail("the prediction should have stopped")
    monkeypatch.setattr(model, "predict_segmentation", predict)
    controller.ml_predict_current()
    assert len(calls) == 1                     # the second model never ran
    assert not model.ml_segmentation_predictions
    assert not model.ml_predictions_are_current()
    assert view.statusBar().currentMessage() == "Prediction cancelled"
    assert model.ml_progress is None


def test_refused_models_are_reported_together(models, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox
    controller, _, _, _, files = models
    monkeypatch.setattr(
        model_list_mod, "peek_model_file",
        lambda path: {"class_to_label_id": {0: 0, 1: 255},
                      "backbone": "Unknown-B/16", "probe": False})
    shown = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: shown.append(a)))
    assert add(controller, monkeypatch, files["cells"], files["fibres"]) == []
    assert len(shown) == 1
    assert "2 models not added" == shown[0][1]
    assert "cells" in shown[0][2] and "fibres" in shown[0][2]


def test_a_model_waiting_its_turn_is_kept_in_ram(models, monkeypatch):
    """Only the model predicting is on the GPU; the others wait in RAM."""
    controller, _, model, paths, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    moves = []
    monkeypatch.setattr(type(model), "ml_park_model",
                        lambda self: moves.append(("park", self.model)))
    monkeypatch.setattr(type(model), "ml_unpark_model",
                        lambda self: moves.append(("unpark", self.model)))
    lst = controller.ml_model_list
    lst.activate(cells)
    lst.activate(fibres)            # cells parked, fibres read from file
    assert moves == [("park", cells.state["model"])]
    lst.activate(cells)             # fibres parked, cells back
    assert moves[1:] == [("park", fibres.state["model"]),
                         ("unpark", cells.state["model"])]
    assert lst.current is cells


def test_no_room_on_the_gpu(models, monkeypatch):
    from PyImageLabeling.model.ML.ModelList import ModelLoadError
    controller, _, model, _, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    lst = controller.ml_model_list
    lst.activate(cells)
    lst.activate(fibres)

    def full(self, net, reduce=False):
        raise MemoryError("not enough GPU memory for this model")
    monkeypatch.setattr(type(model), "_model_to_device", full)
    with pytest.raises(ModelLoadError, match="GPU memory"):
        lst.activate(cells)
    assert lst.current is None


def test_the_image_filter_is_kept_in_the_card(models, monkeypatch,
                                               tmp_path):
    """The Images column is written in the model's card, and a model added
    to another project comes with it."""
    from PyImageLabeling.model.ML import ModelCard
    from PyImageLabeling.controller.settings.ModelsDialog import (
        ModelsDialog, COL_FILTER)
    controller, view, model, _, files = models
    (cells,) = add(controller, monkeypatch, files["cells"])
    assert cells.filter == ""
    dialog = ModelsDialog(view, controller)
    dialog.table.item(0, COL_FILTER).setText("_HE")
    assert cells.filter == "_HE"
    card = ModelCard.read_card(files["cells"])
    assert ModelCard.card_filter(card) == "_HE"
    assert card["labels"] == cells.card["labels"]     # rest untouched
    dialog.close()

    controller.ml_model_list.entries.clear()        # "another project"
    (again,) = add(controller, monkeypatch, files["cells"])
    assert again.filter == "_HE"
    assert "_HE" in controller.ml_models_details(again)


def test_empty_filter_reads_all_images(models, monkeypatch):
    from PyImageLabeling.controller.settings.ModelsDialog import (
        ModelsDialog, COL_FILTER)
    controller, view, _, _, files = models
    add(controller, monkeypatch, files["cells"])
    dialog = ModelsDialog(view, controller)
    dialog.show()
    dialog.table.viewport().grab()                   # paints the cells
    header = dialog.table.horizontalHeaderItem(COL_FILTER).text()
    assert header == "Images (name contains)"
    dialog.close()


def test_user_picks_the_models_when_all_would_predict(models, monkeypatch):
    """Every checked model accepts the image: the user picks; a new
    confidence keeps that choice, another image asks again."""
    from PyImageLabeling.controller.settings.ModelsDialog import (
        ChooseModelsDialog)
    controller, _, model, paths, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    asked = []

    def ask(cls, parent, entries, describe, image_name):
        asked.append((list(entries), image_name, describe(entries[0])))
        return [fibres]
    monkeypatch.setattr(ChooseModelsDialog, "ask", classmethod(ask))
    calls = []
    fake_segmentation(model, monkeypatch, calls)
    model.select_image(paths[0])
    controller.ml_predict_current()
    assert asked[0][0] == [cells, fibres] and asked[0][2] == "Cells"
    assert calls == [1]
    controller.ml_predict_current(ask=False)        # confidence slider
    assert len(asked) == 1 and calls == [1, 1]
    model.select_image(paths[1])
    controller.ml_predict_current(ask=False)        # another image: asks
    assert len(asked) == 2

    # a filter tells them apart: no question
    cells.filter = "nothing-matches"
    controller.ml_predict_current()
    assert len(asked) == 2

    # cancelled: nothing predicted
    cells.filter = ""
    monkeypatch.setattr(ChooseModelsDialog, "ask",
                        classmethod(lambda cls, *a: None))
    calls.clear()
    controller.ml_predict_current()
    assert calls == []


def test_choose_models_dialog(models, monkeypatch):
    from PyImageLabeling.controller.settings.ModelsDialog import (
        ChooseModelsDialog)
    from PyQt6.QtWidgets import QDialogButtonBox
    controller, view, _, _, files = models
    cells, fibres = add(controller, monkeypatch, files["cells"],
                        files["fibres"])
    dialog = ChooseModelsDialog(view, [cells, fibres], lambda e: "x", "a.png")
    assert dialog.chosen() == [cells, fibres]
    dialog.boxes[0][0].setChecked(False)
    assert dialog.chosen() == [fibres]
    dialog.boxes[1][0].setChecked(False)
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    dialog.close()
