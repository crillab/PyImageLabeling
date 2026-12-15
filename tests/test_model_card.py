"""Model card: the names of the labels a model predicts, next to its file.

A .pth only knows its labels by number. Loaded in a project where the
numbers differ, its predictions landed on the wrong label without a word.
"""
import json
import os

import pytest
import torch
from PyQt6.QtGui import QColor

from PyImageLabeling.model.ML import ModelCard
from PyImageLabeling.model.ML.MLPredictor import (
    FastObjectDetectorWithSegmentation,
)
from PyImageLabeling.controller.settings import ModelCardDialog as dialog_mod


# ---------------------------------------------------------------- the card

def _card(labels):
    return ModelCard.build_card(
        [{"class": c, "label_id": l, "name": n, "color": [1, 2, 3]}
         for c, l, n in labels])


def test_card_round_trip(tmp_path):
    model_path = str(tmp_path / "m.pth")
    card = _card([(1, 4, "Cells")])
    path = ModelCard.write_card(model_path, card)
    assert path == model_path + ".json"
    read = ModelCard.read_card(model_path, {0: 255, 1: 4})
    assert read["labels"][0]["name"] == "Cells"
    assert read["labels"][0]["color"] == [1, 2, 3]


def test_a_card_of_another_model_is_ignored(tmp_path):
    """A card copied next to a model with other classes must not relabel
    it."""
    model_path = str(tmp_path / "m.pth")
    ModelCard.write_card(model_path, _card([(1, 4, "Cells")]))
    assert ModelCard.read_card(model_path, {0: 0, 1: 1, 2: 255}) is None


def test_unreadable_card_is_ignored(tmp_path):
    model_path = str(tmp_path / "m.pth")
    with open(model_path + ".json", "w") as f:
        f.write("{not json")
    assert ModelCard.read_card(model_path) is None


def test_labels_are_matched_by_name_not_number():
    card = _card([(0, 0, "Tumour cells"), (1, 1, "Stroma")])
    project = {0: "stroma", 3: "Tumour  Cells", 5: "Other"}
    assert ModelCard.match_labels(card["labels"], project) == {0: 3, 1: 0}


def test_without_card_the_number_is_the_guess():
    assert ModelCard.guess_by_number([(0, 1), (1, 7)], {1: "A"}) == \
        {0: 1, 1: None}


# ---------------------------------------------------------------- the app

def _trained(model, class_to_label_id, backbone="ResNet18"):
    """A small real network as the live model."""
    n = len(class_to_label_id)
    model.ml_clear_trained_state()
    model.model = FastObjectDetectorWithSegmentation(
        num_classes=n, pretrained=False, enable_segmentation=True,
        enable_detection=False, backbone_name=backbone)
    model.class_to_label_id = dict(class_to_label_id)
    model.label_id_to_class = {l: c for c, l in class_to_label_id.items()}
    model.training_mode = "segmentation"
    model.tiling = {"tile_size": 256, "overlap": 64, "scale": 1.0}
    model.val_metrics = {"seg_miou": 0.5, "seg_iou": {0: 0.5}}
    model.trained = True
    model._model_origin = "trained"


def _relabel(model, names):
    """Replace the project labels by {id: name}."""
    from PyImageLabeling.model.LabelItem import LabelItem
    model.label_items = {lid: LabelItem(name, "Pixel-by-pixel",
                                        QColor(10, 20, 30), id=lid)
                         for lid, name in names.items()}


@pytest.fixture()
def saved_model(project, tmp_path):
    """A model predicting the project labels 'Cells' (0) and 'Fibres' (1),
    saved with its card. The model list starts empty."""
    controller, view, model, _ = project
    _relabel(model, {0: "Cells", 1: "Fibres"})
    _trained(model, {0: 0, 1: 1, 2: 255})
    result = model.save_model_file(str(tmp_path), "two-labels")
    model.ml_clear_trained_state()
    controller.ml_model_list.entries.clear()
    controller.ml_model_list.current = None
    yield controller, view, model, result["path"]
    controller.ml_model_list.entries.clear()
    controller.ml_model_list.current = None
    model.ml_clear_trained_state()


def add_model(controller, monkeypatch, path):
    """Models… > Add… with `path` chosen in the file dialog."""
    from PyQt6.QtWidgets import QFileDialog
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        staticmethod(lambda *a, **k: ([path], "")))
    added = controller.ml_models_add()
    assert len(added) == 1
    return added[0]


def test_saving_writes_the_card(saved_model):
    _, _, _, path = saved_model
    with open(path + ".json", encoding="utf-8") as f:
        card = json.load(f)
    assert [(e["class"], e["label_id"], e["name"]) for e in card["labels"]] \
        == [(0, 0, "Cells"), (1, 1, "Fibres")]
    assert card["labels"][0]["validation_iou"] == 0.5
    assert card["training"]["tiles"]["tile_size"] == 256
    assert card["training"]["backbone"] == "ResNet18"


def test_loading_matches_the_labels_by_name(saved_model, monkeypatch):
    """Another project numbers the labels otherwise: the predictions follow
    the names."""
    controller, _, model, path = saved_model
    _relabel(model, {0: "Fibres", 1: "Other", 2: "Cells"})
    asked = []
    monkeypatch.setattr(dialog_mod.ModelCardDialog, "exec",
                        lambda self: asked.append(self) or 0)
    entry = add_model(controller, monkeypatch, path)
    assert asked == []
    assert entry.mapping == {0: 2, 1: 0}
    assert not entry.loaded             # weights read at first use only
    controller.ml_model_list.activate(entry)
    assert model.class_to_label_id == {0: 2, 1: 0, 2: 255}
    assert model.ml_model_info()["labels"] == ["Cells", "Fibres"]


def test_missing_label_is_asked_and_can_be_created(saved_model, monkeypatch):
    controller, _, model, path = saved_model
    _relabel(model, {0: "Cells"})
    seen = {}

    def answer(self):
        seen["mode"] = self.mode
        # 'Cells' is preset to the project label; 'Fibres' to a new label
        # with the card's name and colour
        seen["choices"] = self.choices()
        return 1

    monkeypatch.setattr(dialog_mod.ModelCardDialog, "exec", answer)
    entry = add_model(controller, monkeypatch, path)
    assert seen["mode"] == dialog_mod.MODE_MATCH
    assert seen["choices"][0] == ("label", 0)
    assert seen["choices"][1] == ("new", "Fibres", [10, 20, 30])
    new_id = entry.mapping[1]
    assert model.label_items[new_id].get_name() == "Fibres"
    # the card describes the model, not this project: left as it was
    with open(path + ".json", encoding="utf-8") as f:
        assert json.load(f)["labels"][1]["label_id"] == 1


def test_model_without_card_asks_and_writes_it(saved_model, monkeypatch):
    controller, _, model, path = saved_model
    os.remove(path + ".json")
    _relabel(model, {0: "Normal", 1: "Tumour", 4: "Stroma"})

    def answer(self):
        assert self.mode == dialog_mod.MODE_WRITE
        # preset by number, as before cards; the user fixes class 1
        assert self.choices() == {0: ("label", 0), 1: ("label", 1)}
        row = self.rows[1]
        row.combo.setCurrentIndex(row.combo.findData(4))
        self.notes_edit.setText("trained elsewhere")
        return 1

    monkeypatch.setattr(dialog_mod.ModelCardDialog, "exec", answer)
    entry = add_model(controller, monkeypatch, path)
    assert entry.mapping == {0: 0, 1: 4}

    card = ModelCard.read_card(path, {0: 0, 1: 1, 2: 255})
    assert card is not None
    # the card keeps the numbers of the model file, with the names given
    assert [(e["class"], e["label_id"], e["name"]) for e in card["labels"]] \
        == [(0, 0, "Normal"), (1, 1, "Stroma")]
    assert card["notes"] == "trained elsewhere"
    assert card["training"]["backbone"] == "ResNet18"
    controller.ml_model_list.activate(entry)
    assert model.ml_model_info()["card"] is True


def test_later_loads_by_number_and_writes_nothing(saved_model, monkeypatch):
    controller, _, model, path = saved_model
    os.remove(path + ".json")
    monkeypatch.setattr(dialog_mod.ModelCardDialog, "exec", lambda self: 0)
    entry = add_model(controller, monkeypatch, path)
    assert entry.mapping == {0: 0, 1: 1}
    assert not os.path.exists(path + ".json")


def test_dialog_refuses_two_classes_on_one_label(project):
    _, view, _, _ = project
    dlg = dialog_mod.ModelCardDialog(
        view, dialog_mod.MODE_WRITE, "/x/m.pth", "",
        [(0, "Class 0", 0, "", None), (1, "Class 1", 0, "", None)],
        {0: "A", 1: "B"})
    try:
        assert not dlg.ok_button.isEnabled()
        dlg.rows[1].combo.setCurrentIndex(1)            # B
        assert dlg.ok_button.isEnabled()
        dlg.rows[1].combo.setCurrentIndex(2)            # New label…
        assert not dlg.ok_button.isEnabled()            # no name yet
        dlg.rows[1].name_edit.setText("a")              # = existing 'A'
        assert not dlg.ok_button.isEnabled()
        dlg.rows[1].name_edit.setText("C")
        assert dlg.ok_button.isEnabled()
        assert dlg.choices()[1][:2] == ("new", "C")
    finally:
        dlg.reject()
