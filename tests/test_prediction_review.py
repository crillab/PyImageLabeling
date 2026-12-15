"""Accept / Reject panel over the image after a prediction.

Until the prediction is accepted or rejected, the image can still be zoomed
and moved, but the other controls of the window do not answer: the panel
flashes red instead."""
import numpy as np
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import QApplication

from tests.test_ml_stale_predictions import _painted, _predict


def _click(widget):
    for kind in (QEvent.Type.MouseButtonPress,
                 QEvent.Type.MouseButtonRelease):
        event = QMouseEvent(kind, QPointF(5, 5), QPointF(5, 5),
                            Qt.MouseButton.LeftButton,
                            Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(widget, event)


def _key(widget, key):
    QApplication.sendEvent(widget, QKeyEvent(
        QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))
    QApplication.processEvents()


class _SceneEvent:
    """Stand-in for a QGraphicsSceneMouseEvent (PyQt cannot build one)."""

    def __init__(self, kind, x, y):
        self.kind, self.pos = kind, QPointF(x, y)

    def type(self):
        return self.kind

    def button(self):
        return Qt.MouseButton.LeftButton

    def buttons(self):
        return Qt.MouseButton.LeftButton

    def scenePos(self):
        return self.pos

    def screenPos(self):
        return self.pos.toPoint()


def _scene_event(kind, x, y):
    return _SceneEvent(kind, x, y)


def _start(project, monkeypatch):
    controller, view, model, paths = project
    model.select_image(paths[0])
    _predict(controller, model, monkeypatch)
    return controller, view, model, paths, controller._ml_review_panel


def test_a_prediction_opens_the_panel(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    assert not panel.isHidden()
    assert panel.parent() is view.zoomable_graphics_view
    assert "L" in panel.labels.text()
    assert controller.ml_review_pending()
    model.ml_clear_trained_state()


def test_accept_paints_and_closes(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    panel.accept_button.click()
    assert panel.isHidden()
    assert _painted(model, paths[0])
    assert not controller.ml_review_pending()
    model.ml_clear_trained_state()


def test_reject_paints_nothing(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    panel.reject_button.click()
    assert panel.isHidden()
    assert not _painted(model, paths[0])
    assert model.ml_segmentation_predictions is None
    model.ml_clear_trained_state()


def test_other_controls_are_blocked_and_flash(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    predict = view.buttons_ml_bar["ml_predict"]
    clicked = []
    count = lambda *a: clicked.append(1)
    monkeypatch.setattr(controller, "ml_predict_current",
                        lambda *a, **k: None)
    predict.clicked.connect(count)
    try:
        _click(predict)
        assert clicked == []
        assert panel.is_red()
        # the panel still answers
        panel.accept_button.click()
        assert panel.isHidden()
        assert _painted(model, paths[0])
        # once answered, the window answers again
        _click(predict)
        assert clicked == [1]
    finally:
        predict.clicked.disconnect(count)
    model.ml_clear_trained_state()


def test_enter_accepts_and_escape_rejects(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    _key(view.zoomable_graphics_view.viewport(), Qt.Key.Key_Escape)
    assert panel.isHidden()
    assert not _painted(model, paths[0])

    _predict(controller, model, monkeypatch)
    assert not panel.isHidden()
    _key(view.zoomable_graphics_view.viewport(), Qt.Key.Key_Return)
    assert panel.isHidden()
    assert _painted(model, paths[0])
    model.ml_clear_trained_state()


def test_keys_elsewhere_are_blocked(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    _key(view.buttons_ml_bar["ml_predict"], Qt.Key.Key_Space)
    assert panel.is_red()
    assert not panel.isHidden()
    model.ml_clear_trained_state()


def test_the_image_moves_but_is_not_painted(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    model.paint_brush()
    eater = controller.event_eater
    eater.eventFilter(_scene_event(QEvent.Type.GraphicsSceneMousePress,
                                   40, 40))
    assert model.move_tool_activation
    eater.eventFilter(_scene_event(QEvent.Type.GraphicsSceneMouseMove,
                                   60, 60))
    eater.eventFilter(_scene_event(QEvent.Type.GraphicsSceneMouseRelease,
                                   60, 60))
    assert not model.move_tool_activation
    assert not _painted(model, paths[0])
    controller.ml_reject_predictions()
    model.ml_clear_trained_state()


def test_the_review_ends_when_the_prediction_is_gone(project, monkeypatch):
    controller, view, model, paths, panel = _start(project, monkeypatch)
    model.select_image(paths[1])      # by code: the scene was cleared
    assert not controller.ml_review_pending()
    assert panel.isHidden()
    model.ml_clear_trained_state()


def test_an_empty_prediction_opens_no_panel(project, monkeypatch):
    controller, view, model, paths = project
    model.select_image(paths[0])
    _predict(controller, model, monkeypatch, value=0)
    assert controller._ml_review_panel.isHidden() \
        if hasattr(controller, "_ml_review_panel") else True
    assert not controller.ml_review_pending()
    model.ml_clear_trained_state()


def test_no_accept_or_clear_button_left_in_the_ml_panel(app_stack):
    controller, view, model = app_stack
    assert "ml_accept" not in view.buttons_ml_bar
    assert "ml_clear" not in view.buttons_ml_bar
