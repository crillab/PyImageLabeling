"""Which project label does each class of a loaded model predict?

Two cases, one window:

- MODE_WRITE: the model has no card (trained elsewhere, or before cards
  existed). Each class is shown with the number its label had when the
  model was trained, preset to the project label with that number. On
  "Save Card" the answers are written next to the model, so the question is
  not asked again.
- MODE_MATCH: the model has a card, but some of the labels it names are not
  in the project. Each one is matched to a project label, or created.
- MODE_EDIT: change which project label each class of a model goes to
  (Labels… in the Models window). The card is not changed.

For every class the user picks a project label, or "New label" with a name
and a colour.
"""
import os
import random

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QComboBox, QLineEdit, QPushButton, QColorDialog, QGroupBox,
)

MODE_WRITE = "write"
MODE_MATCH = "match"
MODE_EDIT = "edit"

NEW_LABEL = "new"
PROJECT_LABEL = "label"
_NEW_ITEM = -1          # combo data of "New label…" (label ids are >= 0)


class _ClassRow:
    """One class of the model: a project label, or a new one."""

    def __init__(self, dialog, grid, row, cls, caption, project_labels,
                 preset, new_name="", new_color=None):
        self.cls = cls
        self.dialog = dialog
        grid.addWidget(QLabel(caption), row, 0)

        self.combo = QComboBox()
        for lid, name in project_labels.items():
            self.combo.addItem(name, int(lid))
        self.combo.addItem("New label…", _NEW_ITEM)
        grid.addWidget(self.combo, row, 1)

        self.name_edit = QLineEdit(new_name)
        self.name_edit.setPlaceholderText("Name of the new label")
        grid.addWidget(self.name_edit, row, 2)

        if new_color is None:
            new_color = QColor(random.choice(QColor.colorNames()))
        self.color = QColor(new_color)
        self.color_button = QPushButton("Colour")
        self.color_button.clicked.connect(self._pick_color)
        grid.addWidget(self.color_button, row, 3)
        self._show_color()

        index = self.combo.count() - 1          # "New label…"
        if preset is not None:
            found = self.combo.findData(int(preset))
            if found >= 0:
                index = found
        self.combo.setCurrentIndex(index)
        self.combo.currentIndexChanged.connect(self._mode_changed)
        self.name_edit.textChanged.connect(lambda _: dialog.check())
        self._mode_changed()

    def _pick_color(self):
        color = QColorDialog.getColor(self.color, self.dialog)
        if color.isValid():
            self.color = color
            self._show_color()

    def _show_color(self):
        c = self.color
        self.color_button.setStyleSheet(
            f"background-color: rgb({c.red()},{c.green()},{c.blue()});")

    def _mode_changed(self):
        is_new = self.is_new()
        self.name_edit.setVisible(is_new)
        self.color_button.setVisible(is_new)
        self.dialog.check()

    def is_new(self):
        return self.combo.currentData() == _NEW_ITEM

    def choice(self):
        if self.is_new():
            return (NEW_LABEL, self.name_edit.text().strip(),
                    [self.color.red(), self.color.green(), self.color.blue()])
        return (PROJECT_LABEL, int(self.combo.currentData()))


class ModelCardDialog(QDialog):
    """Ask which project label each class of the model predicts.

    classes: [(class, caption, preset project label id or None,
               new label name, new label colour or None)]
    project_labels: {label id: name}
    """

    def __init__(self, parent, mode, model_path, summary, classes,
                 project_labels, notes=""):
        super().__init__(parent)
        self.mode = mode
        self.project_labels = dict(project_labels)
        name = os.path.basename(model_path or "")

        if mode == MODE_WRITE:
            self.setWindowTitle("This model has no card")
            intro = (
                f"<b>{name}</b> does not say which labels it predicts: it "
                "only knows the number each label had in the project it was "
                "trained in.<br>Tell which label each class predicts. The "
                "answers are saved next to the model "
                f"(<i>{name}.json</i>), and are not asked again.")
        elif mode == MODE_MATCH:
            self.setWindowTitle("Labels of the model")
            intro = (
                f"<b>{name}</b> predicts labels that this project does not "
                "have (no label with the same name).<br>Choose the project "
                "label each of them goes to, or create it.")
        else:
            self.setWindowTitle("Labels of the model")
            intro = (
                f"Which label of this project does each class of "
                f"<b>{name}</b> paint?")

        layout = QVBoxLayout(self)
        intro_label = QLabel(intro)
        intro_label.setWordWrap(True)
        layout.addWidget(intro_label)
        if summary:
            summary_label = QLabel(summary)
            summary_label.setWordWrap(True)
            summary_label.setStyleSheet("color: gray;")
            layout.addWidget(summary_label)

        box = QGroupBox("What does each class predict?")
        grid = QGridLayout(box)
        self.rows = []
        for row, (cls, caption, preset, new_name, new_color) in \
                enumerate(classes):
            self.rows.append(_ClassRow(
                self, grid, row, cls, caption, self.project_labels, preset,
                new_name, new_color))
        layout.addWidget(box)

        self.notes_edit = None
        if mode == MODE_WRITE:
            notes_row = QHBoxLayout()
            notes_row.addWidget(QLabel("Notes (optional):"))
            self.notes_edit = QLineEdit(notes)
            self.notes_edit.setPlaceholderText(
                "What it was trained on, for which images…")
            notes_row.addWidget(self.notes_edit)
            layout.addLayout(notes_row)

        self.problem_label = QLabel()
        self.problem_label.setStyleSheet("color: #e06c75;")
        self.problem_label.setWordWrap(True)
        layout.addWidget(self.problem_label)

        self.buttons = QDialogButtonBox()
        self.ok_button = self.buttons.addButton(
            {MODE_WRITE: "Save Card", MODE_MATCH: "Use These Labels",
             MODE_EDIT: "Apply"}[mode],
            QDialogButtonBox.ButtonRole.AcceptRole)
        self.later_button = self.buttons.addButton(
            {MODE_WRITE: "Later", MODE_MATCH: "Use the Label Numbers",
             MODE_EDIT: "Cancel"}[mode],
            QDialogButtonBox.ButtonRole.RejectRole)
        if mode != MODE_EDIT:
            self.later_button.setToolTip(
                "Use the model as it is: each class goes to the project "
                "label with the number it had when trained, whatever its "
                "name.")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.setMinimumWidth(620)
        self.check()

    # ------------------------------------------------------------------

    def problem(self):
        """Why the answers cannot be used yet, or None."""
        rows = getattr(self, "rows", [])
        used, new_names = {}, set()
        taken = {" ".join(n.split()).casefold()
                 for n in self.project_labels.values()}
        for row in rows:
            choice = row.choice()
            if choice[0] == NEW_LABEL:
                key = " ".join(choice[1].split()).casefold()
                if not key:
                    return "Give a name to every new label."
                if key in taken:
                    return (f"The project already has a label "
                            f"'{choice[1]}': choose it in the list.")
                if key in new_names:
                    return f"Two new labels are called '{choice[1]}'."
                new_names.add(key)
            else:
                lid = choice[1]
                if lid in used:
                    return ("Two classes go to the same label "
                            f"'{self.project_labels.get(lid, lid)}'.")
                used[lid] = row.cls
        return None

    def check(self):
        if not hasattr(self, "ok_button"):
            return
        problem = self.problem()
        self.problem_label.setText(problem or "")
        self.problem_label.setVisible(bool(problem))
        self.ok_button.setEnabled(problem is None)

    def accept(self):
        if self.problem() is not None:
            return
        super().accept()

    def choices(self):
        """{class: ("label", project label id) | ("new", name, [r, g, b])}"""
        return {row.cls: row.choice() for row in self.rows}

    def notes(self):
        return self.notes_edit.text().strip() if self.notes_edit else ""
