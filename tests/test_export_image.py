"""File > Export Image: the displayed image, with its visible label layers
and the prediction shown, saved as a picture at full size. Nothing is
accepted and nothing is written into the project."""
import os

import numpy as np
import pytest
from PIL import Image as PILImage
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QMessageBox

from tests.conftest import reset_app, write_labels_json

W, H = 160, 120


@pytest.fixture()
def shown_image(app_stack, tmp_path, monkeypatch):
    controller, view, model = app_stack
    reset_app(controller, view, model)
    project = tmp_path / "project"
    project.mkdir()
    path = str(project / "plain.png")
    PILImage.fromarray(np.full((H, W, 3), 128, np.uint8)).save(path)
    write_labels_json(project)
    model.load(str(project))
    model.select_image(path)
    warnings = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        staticmethod(lambda parent, title, text, *a, **k:
                     warnings.append(text)))
    return model, str(project), path, warnings


def _read(path):
    return np.asarray(PILImage.open(path).convert("RGB")).astype(int)


def test_export_has_the_layers_and_the_prediction(shown_image, tmp_path):
    model, project, path, warnings = shown_image
    # a stroke of label 0 (green) on the left
    model.start_paint_brush(QPointF(20.0, 20.0))
    model.end_paint_brush()
    # a prediction of label 0 shown on the right, not accepted
    mask = np.zeros((H, W), np.uint8)
    mask[60:100, 110:150] = 1
    model.ml_visualize_segmentation({0: mask})

    out = str(tmp_path / "out" / "view.png")
    os.makedirs(os.path.dirname(out))
    assert model.export_image(out) == out
    picture = _read(out)
    assert picture.shape == (H, W, 3)
    # untouched pixel = the image itself
    assert tuple(picture[110, 5]) == (128, 128, 128)
    # stroke and prediction tint the image towards green
    for y, x in [(20, 20), (80, 130)]:
        r, g, b = picture[y, x]
        assert g > 128 + 20 and r < 128 and b < 128, (y, x, picture[y, x])

    # nothing accepted, nothing written into the project
    assert model.ml_segmentation_predictions is not None
    assert sorted(os.listdir(project)) == ["labels.json", "plain.png"]
    assert not warnings


def test_export_into_the_project_folder_is_refused(shown_image):
    model, project, path, warnings = shown_image
    out = os.path.join(project, "view.png")
    assert model.export_image(out) is None
    assert not os.path.exists(out)
    assert warnings


def test_export_adds_the_png_extension(shown_image, tmp_path):
    model, project, path, warnings = shown_image
    out = str(tmp_path / "view")
    assert model.export_image(out) == out + ".png"
    assert os.path.exists(out + ".png")
