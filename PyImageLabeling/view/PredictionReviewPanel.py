"""Accept / Reject panel shown over the image while a prediction waits for
an answer.

Until the prediction is accepted or rejected, the image can still be zoomed
and moved, and the confidence changed, but nothing else of the main window
answers: a click elsewhere makes the panel flash red instead.
"""
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
                             QPushButton, QVBoxLayout, QWidget)

_STYLE = ("QFrame#prediction_review {{ background-color: {background}; "
          "border: 2px solid {border}; border-radius: 6px; }}"
          "QFrame#prediction_review QLabel {{ background: transparent; "
          "color: white; }}")
_BORDER = "#5b8def"
_FLASH = "#ff2020"
_NORMAL = dict(background="rgba(30, 30, 30, 225)", border=_BORDER)
_RED = dict(background="rgba(210, 0, 0, 235)", border=_FLASH)


class PredictionReviewPanel(QFrame):
    """The small panel in the top-left corner of the image view."""

    MARGIN = 10

    def __init__(self, graphics_view, on_accept, on_reject):
        super().__init__(graphics_view)
        self.setObjectName("prediction_review")
        self.setStyleSheet(_STYLE.format(**_NORMAL))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        self.title = QLabel("<b>Prediction</b>")
        layout.addWidget(self.title)
        self.labels = QLabel("")
        self.labels.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.labels)
        buttons = QHBoxLayout()
        self.accept_button = QPushButton("Accept")
        self.accept_button.setToolTip(
            "Paint the prediction into the labels (Enter)")
        self.accept_button.clicked.connect(on_accept)
        self.reject_button = QPushButton("Reject")
        self.reject_button.setToolTip("Discard the prediction (Escape)")
        self.reject_button.clicked.connect(on_reject)
        buttons.addWidget(self.accept_button)
        buttons.addWidget(self.reject_button)
        layout.addLayout(buttons)

        self._flashes_left = 0
        self._flash_timer = QTimer(self)
        self._flash_timer.setInterval(120)
        self._flash_timer.timeout.connect(self._flash_step)
        self.hide()

    def show_for(self, labels):
        """labels: [(name, QColor)] of what the prediction paints."""
        dots = "<br>".join(
            f"<span style='color:{color.name()}'>■</span> {name}"
            for name, color in labels)
        self.labels.setText(dots)
        self.labels.setVisible(bool(labels))
        self.adjustSize()
        self.move(self.MARGIN, self.MARGIN)
        self.show()
        self.raise_()

    def flash(self):
        """Blink red: the answer is expected here first."""
        self._flashes_left = 6
        self._flash_step()
        self._flash_timer.start()

    def _flash_step(self):
        if self._flashes_left <= 0:
            self._flash_timer.stop()
            self.setStyleSheet(_STYLE.format(**_NORMAL))
            return
        red = self._flashes_left % 2 == 0
        self.setStyleSheet(_STYLE.format(**(_RED if red else _NORMAL)))
        self._flashes_left -= 1

    def is_red(self):
        return _FLASH in self.styleSheet()

    def hideEvent(self, event):
        self._flash_timer.stop()
        self._flashes_left = 0
        self.setStyleSheet(_STYLE.format(**_NORMAL))
        super().hideEvent(event)


class PredictionReviewGuard(QObject):
    """Application event filter, installed while a prediction waits:
    clicks, wheel and shortcuts of the main window go only to the image
    view, the panel and the few widgets allowed; anything else flashes the
    panel. Enter accepts, Escape rejects. Other windows (a progress window,
    a message box) are left alone."""

    _CLICKS = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick,
               QEvent.Type.MouseButtonRelease)

    def __init__(self, main_window, panel, allowed, on_accept, on_reject,
                 still_pending):
        super().__init__(main_window)
        self.main_window = main_window
        self.panel = panel
        self.allowed = allowed          # callable -> [QWidget]
        self.on_accept = on_accept
        self.on_reject = on_reject
        self.still_pending = still_pending
        self.installed = False

    def install(self):
        if not self.installed:
            QApplication.instance().installEventFilter(self)
            self.installed = True

    def remove(self):
        if self.installed:
            QApplication.instance().removeEventFilter(self)
            self.installed = False

    def _in_main_window(self, widget):
        return isinstance(widget, QWidget) and \
            widget.window() is self.main_window

    def _is_allowed(self, widget):
        for allowed in [self.panel] + list(self.allowed()):
            if allowed is not None and (widget is allowed or
                                        allowed.isAncestorOf(widget)):
                return True
        return False

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind not in self._CLICKS and kind not in (
                QEvent.Type.Wheel, QEvent.Type.ShortcutOverride,
                QEvent.Type.Shortcut, QEvent.Type.KeyPress):
            return False
        if not self._in_main_window(obj):
            return False
        if not self.still_pending():
            return False

        if kind == QEvent.Type.ShortcutOverride:
            # Enter / Escape come as plain key presses, not as shortcuts
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter,
                               Qt.Key.Key_Escape):
                event.accept()
                return True
            return False
        if kind == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                QTimer.singleShot(0, self.on_accept)
                return True
            if event.key() == Qt.Key.Key_Escape:
                QTimer.singleShot(0, self.on_reject)
                return True
            if self._is_allowed(obj):
                return False
            # the focus may sit on a button clicked before (Space would
            # press it) or on a text field
            self.panel.flash()
            return True
        if kind == QEvent.Type.Shortcut:
            self.panel.flash()
            return True

        if self._is_allowed(obj):
            return False
        if kind == QEvent.Type.Wheel:
            return True       # no scrolling of lists or combo boxes
        if kind == QEvent.Type.MouseButtonPress:
            self.panel.flash()
        return True
