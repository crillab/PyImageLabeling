"""ML panel > Models…: the models of the project.

Every checked model predicts on Predict Current, each on the labels of its
card; a model can be limited to some images by a filter on their names.
Changes apply at once (no OK / Cancel): the list is the project's
models.json.
"""
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView, QMessageBox,
    QDialogButtonBox, QLineEdit, QStyle, QStyledItemDelegate, QCheckBox,
)

COL_ACTIVE, COL_NAME, COL_LABELS, COL_FILTER = range(4)


class ModelsDialog(QDialog):

    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle("Models")
        self.setMinimumSize(760, 360)
        self._filling = False

        layout = QVBoxLayout(self)
        hint = QLabel(
            "Checked models predict together on <b>Predict Current</b>, each "
            "on its own labels.<br><b>Images (name contains)</b>: the model "
            "only predicts on the images whose name contains this text, "
            "for example <i>_HE</i> (several separated by ';', * and ? "
            "allowed). Double-click a cell to change it; the text is also "
            "kept in the model's card, for the next projects.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Use", "Model", "Predicts", "Images (name contains)"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(COL_ACTIVE,
                                    QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_NAME, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_LABELS,
                                    QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_FILTER,
                                    QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(COL_FILTER, 190)
        self.table.setItemDelegateForColumn(COL_FILTER,
                                            _FilterDelegate(self.table))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection)
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.itemDoubleClicked.connect(self._double_clicked)
        layout.addWidget(self.table)

        row = QHBoxLayout()
        self.add_button = QPushButton("Add…")
        self.add_button.setToolTip("Add model files (.pth) to the project")
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip(
            "Remove the model from the list (the file is not deleted)")
        self.labels_button = QPushButton("Labels…")
        self.labels_button.setToolTip(
            "Change which project label each class of the model paints")
        self.details_button = QPushButton("Details…")
        self.save_button = QPushButton("Save…")
        self.save_button.setToolTip("Save the model trained in this session")
        for button in (self.add_button, self.remove_button,
                       self.labels_button, self.details_button,
                       self.save_button):
            row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)

        self.add_button.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)
        self.labels_button.clicked.connect(self._labels)
        self.details_button.clicked.connect(self._details)
        self.save_button.clicked.connect(self._save)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.refresh()

    # ------------------------------------------------------------------

    @property
    def models(self):
        return self.controller.ml_model_list

    def entry_at(self, row):
        if 0 <= row < len(self.models.entries):
            return self.models.entries[row]
        return None

    def selected(self):
        rows = self.table.selectionModel().selectedRows()
        return self.entry_at(rows[0].row()) if rows else None

    def refresh(self, select=None):
        self._filling = True
        try:
            entries = self.models.entries
            self.table.setRowCount(len(entries))
            names = self.controller.model._label_name_or_number
            for row, entry in enumerate(entries):
                use = QTableWidgetItem()
                use.setFlags(Qt.ItemFlag.ItemIsUserCheckable
                             | Qt.ItemFlag.ItemIsEnabled
                             | Qt.ItemFlag.ItemIsSelectable)
                use.setCheckState(Qt.CheckState.Checked if entry.active
                                  else Qt.CheckState.Unchecked)
                self.table.setItem(row, COL_ACTIVE, use)

                status = []
                if entry.unsaved:
                    status.append("not saved")
                if entry.error:
                    status.append(entry.error)
                if entry.card is None and not entry.unsaved:
                    status.append("no card")
                text = entry.name + (f"  ({', '.join(status)})"
                                     if status else "")
                name = QTableWidgetItem(text)
                name.setFlags(Qt.ItemFlag.ItemIsEnabled
                              | Qt.ItemFlag.ItemIsSelectable)
                name.setToolTip(entry.path or "Trained in this session: only "
                                "in memory until saved")
                self.table.setItem(row, COL_NAME, name)

                labels = (", ".join(names(l) for l in entry.label_ids())
                          if entry.mapping else "? (asked before use)")
                item = QTableWidgetItem(labels)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled
                              | Qt.ItemFlag.ItemIsSelectable)
                item.setToolTip(labels)
                self.table.setItem(row, COL_LABELS, item)

                image_filter = QTableWidgetItem(entry.filter)
                image_filter.setToolTip(
                    "Only images whose name contains this text (e.g. "
                    "_HE); several separated by ';'. Empty = all images. "
                    "Double-click to change.")
                self.table.setItem(row, COL_FILTER, image_filter)
            if select is not None and select in entries:
                self.table.selectRow(entries.index(select))
        finally:
            self._filling = False
        self._update_buttons()

    def _update_buttons(self):
        entry = self.selected()
        for button in (self.remove_button, self.labels_button,
                       self.details_button):
            button.setEnabled(entry is not None)
        self.save_button.setEnabled(entry is not None and entry.unsaved
                                    and entry.loaded)

    # ------------------------------------------------------------------

    def _item_changed(self, item):
        if self._filling:
            return
        entry = self.entry_at(item.row())
        if entry is None:
            return
        if item.column() == COL_ACTIVE:
            entry.active = item.checkState() == Qt.CheckState.Checked
        elif item.column() == COL_FILTER:
            self.controller.ml_models_set_filter(entry, item.text())
            return
        else:
            return
        self.controller.ml_models_changed()

    def _double_clicked(self, item):
        if item.column() in (COL_NAME, COL_LABELS):
            self._details()

    def _add(self):
        added = self.controller.ml_models_add(self)
        self.refresh(select=added[-1] if added else None)

    def _remove(self):
        entry = self.selected()
        if entry is None:
            return
        if entry.unsaved:
            answer = QMessageBox.question(
                self, "Remove the trained model",
                "This model was trained in this session and is not saved: "
                "removing it loses it. Remove it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.models.remove(entry)
        self.controller.ml_models_changed()
        self.refresh()

    def _labels(self):
        entry = self.selected()
        if entry is None:
            return
        mapping = self.controller.ml_models_resolve_labels(
            entry, self, ask_all=True)
        try:
            self.controller.ml_models_set_labels(entry, mapping)
        except Exception as e:
            QMessageBox.warning(self, "Model not loaded", str(e))
        self.controller.ml_models_changed()
        self.refresh(select=entry)

    def _details(self):
        entry = self.selected()
        if entry is None:
            return
        box = QMessageBox(self)
        box.setWindowTitle("Model")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(self.controller.ml_models_details(entry))
        box.exec()

    def _save(self):
        entry = self.selected()
        if entry is None:
            return
        self.controller.ml_models_save(entry, self)
        self.refresh(select=entry)


class _FilterDelegate(QStyledItemDelegate):
    """Images column: an empty cell reads "all images" (grey), and the
    editor suggests an example."""

    def paint(self, painter, option, index):
        if str(index.data() or "").strip():
            super().paint(painter, option, index)
            return
        self.initStyleOption(option, index)
        option.text = "all images"
        option.font.setItalic(True)
        option.palette.setColor(QPalette.ColorRole.Text,
                                QColor(150, 150, 150))
        option.palette.setColor(QPalette.ColorRole.HighlightedText,
                                QColor(200, 200, 200))
        style = option.widget.style() if option.widget else None
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, option,
                          painter, option.widget)

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setPlaceholderText("e.g. _HE   (empty = all images)")
        return editor


class ChooseModelsDialog(QDialog):
    """Asked by Predict Current when every checked model would predict on
    the image (no Images filter tells them apart): which ones to use."""

    def __init__(self, parent, entries, describe, image_name):
        super().__init__(parent)
        self.setWindowTitle("Models for This Image")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        hint = QLabel(
            f"All the checked models would predict on <b>{image_name}</b>. "
            "Which ones should?<br><small>To skip this question, limit each "
            "model to its images in <b>Models…</b> (column <i>Images</i>, "
            "e.g. <i>_HE</i>).</small>")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.boxes = []
        for entry in entries:
            box = QCheckBox(f"{entry.name}  —  {describe(entry)}")
            box.setChecked(True)
            box.toggled.connect(self._update)
            layout.addWidget(box)
            self.boxes.append((box, entry))
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            "Predict")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _update(self):
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            bool(self.chosen()))

    def chosen(self):
        return [entry for box, entry in self.boxes if box.isChecked()]

    @classmethod
    def ask(cls, parent, entries, describe, image_name):
        """The entries to use, or None (cancelled)."""
        dialog = cls(parent, entries, describe, image_name)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.chosen()
