from PySide6.QtCore import QModelIndex, QSize, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QVBoxLayout, QWidget,
)

from gui.common import button, confirm_delete, icon, label, report_error
from gui.theme import current_theme
from preprocessing.pipeline import PreprocessingPipeline
from storage.database import DatabaseError


STEP_LABELS = {
    "normalization": "Band normalization",
    "cloud_masking": "Cloud and shadow masking",
    "feature_extraction": "NDVI / NDWI extraction",
}
PRESETS = {
    "Default": PreprocessingPipeline().get_config(),
    "With cloud mask": PreprocessingPipeline(mask_clouds=True).get_config(),
}


def summarize(names):
    return "  →  ".join(STEP_LABELS.get(name, name) for name in names) or "No preprocessing"


def make_pipeline(steps):
    """Restore the saved order and keep omitted steps disabled in older configurations."""
    pipeline = PreprocessingPipeline()
    settings = {step["name"]: step["enabled"] for step in steps}
    if len(settings) != len(steps) or not all(isinstance(v, bool) for v in settings.values()):
        raise ValueError("Invalid pipeline configuration.")
    order = list(settings) + [step.name for step in pipeline.steps if step.name not in settings]
    pipeline.set_step_order(order)
    for name in order:
        pipeline.set_step_enabled(name, settings.get(name, False))
    return pipeline


COMPACT_LABELS = {
    "normalization": "Normalize",
    "cloud_masking": "Cloud mask",
    "feature_extraction": "NDVI / NDWI",
}
DIALOG_THRESHOLD = 3


class StepList(QListWidget):
    """The same checkable steps are used by both sizes of the editor."""

    changed = Signal()

    def __init__(self, compact):
        super().__init__()
        self.compact = compact
        self.setObjectName("stepList")
        self.setAccessibleName("Preprocessing steps in execution order")
        self.setToolTip("Drag to reorder or use Alt + arrow keys. Check a step to enable it.")
        self.press_position = None
        self.ghost = QLabel(self.viewport())
        self.ghost.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.ghost.hide()
        self.setIconSize(QSize(16, 16))
        self.setSpacing(0)
        if compact:
            self.setFlow(QListWidget.Flow.LeftToRight)
            self.setWrapping(False)
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.setFixedHeight(40)
        else:
            self.setFixedHeight(152)
        self.itemChanged.connect(self.changed)
        self.model().rowsMoved.connect(self.changed)

    def set_steps(self, steps):
        pipeline = make_pipeline(steps)
        with QSignalBlocker(self):
            self.clear()
            for step in pipeline.steps:
                labels = COMPACT_LABELS if self.compact else STEP_LABELS
                item = QListWidgetItem(labels[step.name], self)
                item.setData(Qt.ItemDataRole.UserRole, step.name)
                item.setToolTip(f"{STEP_LABELS[step.name]} — drag to reorder or use Alt + arrow keys")
                item.setCheckState(Qt.CheckState.Checked if step.enabled else Qt.CheckState.Unchecked)
            self.apply_theme(current_theme())
            self.fit_items()
            self.setCurrentRow(0)

    def apply_theme(self, colors):
        with QSignalBlocker(self):
            grip = icon("grip", colors["muted"])
            for i in range(self.count()):
                self.item(i).setIcon(grip)

    def fit_items(self):
        with QSignalBlocker(self):
            width = self.viewport().width() // max(self.count(), 1)
            for i in range(self.count()):
                self.item(i).setSizeHint(QSize(width, 38) if self.compact else QSize(0, 50))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_items()

    def selected_steps(self):
        return [
            {"name": item.data(Qt.ItemDataRole.UserRole),
             "enabled": item.checkState() == Qt.CheckState.Checked}
            for item in (self.item(i) for i in range(self.count()))
        ]

    def move_step(self, source, target):
        if 0 <= source < self.count() and 0 <= target < self.count() and source != target:
            # Qt expects the insertion position before the source is removed.
            destination = target + 1 if target > source else target
            self.model().moveRow(QModelIndex(), source, QModelIndex(), destination)
            self.setCurrentRow(target)

    def keyPressEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_Right, Qt.Key.Key_Down):
                delta = -1 if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up) else 1
                self.move_step(self.currentRow(), self.currentRow() + delta)
                return
        super().keyPressEvent(event)

    # Drag within this list only. A drop outside the list cancels the move.
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press_position = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.press_position is None or not event.buttons() & Qt.MouseButton.LeftButton:
            return super().mouseMoveEvent(event)
        point = event.position().toPoint()
        source = self.itemAt(self.press_position)
        if self.ghost.isHidden():
            if source is None or (point - self.press_position).manhattanLength() < QApplication.startDragDistance():
                return
            rect = self.visualItemRect(source)
            self.ghost.setPixmap(self.viewport().grab(rect))
            self.ghost.resize(rect.size())
            self.ghost.show()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        self.ghost.move(point - self.ghost.rect().center())
        target = self.indexAt(point).row()
        self.setCurrentRow(target if target >= 0 else self.row(source))

    def mouseReleaseEvent(self, event):
        start, self.press_position = self.press_position, None
        if self.ghost.isHidden():
            return super().mouseReleaseEvent(event)
        self.viewport().unsetCursor()
        self.ghost.hide()
        source = self.indexAt(start).row()
        target = self.indexAt(event.position().toPoint()).row()
        self.move_step(source, target)


class PipelineEditor(QDialog):
    def __init__(self, parent, name, steps):
        super().__init__(parent)
        self.setWindowTitle("Preprocessing steps")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(label(name, "title"))
        layout.addWidget(label("Drag steps into order. Only checked steps will run.", "muted"))
        self.steps = StepList(compact=False)
        self.steps.set_steps(steps)
        layout.addWidget(self.steps)
        controls = QHBoxLayout()
        self.up = button("Move up", "up")
        self.down = button("Move down", "down")
        self.up.clicked.connect(lambda: self.move_step(-1))
        self.down.clicked.connect(lambda: self.move_step(1))
        self.steps.currentRowChanged.connect(self.update_buttons)
        self.steps.changed.connect(self.update_buttons)
        self.update_buttons()
        controls.addWidget(self.up)
        controls.addWidget(self.down)
        controls.addStretch()
        layout.addLayout(controls)
        actions = QHBoxLayout()
        actions.addStretch()
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        apply = button("Apply steps", role="primary")
        apply.clicked.connect(self.accept)
        apply.setDefault(True)
        actions.addWidget(apply)
        layout.addLayout(actions)

    def update_buttons(self):
        row = self.steps.currentRow()
        self.up.setEnabled(row > 0)
        self.down.setEnabled(0 <= row < self.steps.count() - 1)

    def move_step(self, delta):
        row = self.steps.currentRow()
        self.steps.move_step(row, row + delta)
        self.steps.setFocus()


class Pipelines(QWidget):
    """Keep edits local to each selection until the user saves them."""

    changed = Signal()

    def __init__(self, database):
        super().__init__()
        self.database = database
        self.drafts = {}
        self.setObjectName("pipelineControls")
        self.selector = QComboBox()
        self.selector.currentIndexChanged.connect(self.show_selection)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        actions = QHBoxLayout()
        self.hint = label("Drag steps to reorder", "muted")
        self.expand = button("Edit steps", "expand", "compact")
        self.expand.clicked.connect(self.open_editor)
        actions.addWidget(self.hint)
        actions.addWidget(self.expand)
        actions.addStretch()
        self.create = button("Save as…", "plus", "compact")
        self.create.clicked.connect(self.save_as)
        self.update_button = button("Save", "save", "compact")
        self.update_button.clicked.connect(self.save)
        self.rename = button("", "edit", "compact")
        self.rename.setToolTip("Rename configuration")
        self.rename.setAccessibleName("Rename configuration")
        self.rename.clicked.connect(self.rename_selected)
        self.delete = button("", "delete", "danger")
        self.delete.setToolTip("Delete configuration")
        self.delete.setAccessibleName("Delete configuration")
        self.delete.clicked.connect(self.remove)
        for action in (self.create, self.update_button, self.rename, self.delete):
            actions.addWidget(action)
        layout.addLayout(actions)
        self.steps = StepList(compact=True)
        self.steps.changed.connect(self.record_edit)
        layout.addWidget(self.steps)
        self.refresh()

    def refresh(self, selected="Default"):
        self.configs = {c["id"]: c for c in self.database.list_pipeline_configs()}
        with QSignalBlocker(self.selector):
            self.selector.clear()
            for name in PRESETS:
                self.selector.addItem(name, name)
            for key, config in self.configs.items():
                self.selector.addItem(config["name"], key)
            self.selector.setCurrentIndex(max(0, self.selector.findData(selected)))
        compact = len(self.configs) < DIALOG_THRESHOLD
        self.hint.setVisible(compact)
        self.steps.setVisible(compact)
        self.expand.setVisible(not compact)
        self.show_selection()

    def saved_steps(self):
        key = self.selector.currentData()
        return PRESETS[key] if key in PRESETS else self.configs[key]["steps"]

    def show_selection(self):
        key = self.selector.currentData()
        previous = self.steps.selected_steps()
        try:
            self.steps.set_steps(self.drafts.get(key, self.saved_steps()))
        except (KeyError, ValueError, TypeError):
            QMessageBox.warning(self, "Invalid configuration", "This pipeline cannot be loaded. The default pipeline will be selected.")
            self.selector.setCurrentIndex(0)
            return
        for control in (self.update_button, self.rename, self.delete):
            control.setVisible(key in self.configs)
        self.update_actions()
        if self.steps.selected_steps() != previous:
            self.changed.emit()

    def update_actions(self):
        key = self.selector.currentData()
        self.update_button.setEnabled(key in self.drafts)
        self.expand.setText("Edit steps *" if key in self.drafts else "Edit steps")
        self.hint.setText("Steps modified" if key in self.drafts else "Drag steps to reorder")
        self.expand.setToolTip(summarize(s["name"] for s in self.steps.selected_steps() if s["enabled"]))

    def record_edit(self):
        key = self.selector.currentData()
        steps = self.steps.selected_steps()
        if steps == self.saved_steps():
            self.drafts.pop(key, None)
        else:
            self.drafts[key] = steps
        self.update_actions()
        self.changed.emit()

    def open_editor(self):
        before = self.steps.selected_steps()
        dialog = PipelineEditor(self, self.selector.currentText(), before)
        try:
            if dialog.exec() and dialog.steps.selected_steps() != before:
                self.steps.set_steps(dialog.steps.selected_steps())
                self.record_edit()
        finally:
            dialog.deleteLater()

    def request_name(self, current=""):
        name, ok = QInputDialog.getText(
            self, "Rename configuration" if current else "Save configuration",
            "Configuration name", text=current,
        )
        name = name.strip()
        if not ok or (current and name == current):
            return None
        reserved = list(PRESETS) + [c["name"] for c in self.configs.values() if c["name"] != current]
        if not name or name.casefold() in {value.casefold() for value in reserved}:
            QMessageBox.warning(self, "Invalid name", "Enter a unique configuration name.")
            return None
        return name

    def save_as(self):
        name = self.request_name()
        if not name:
            return
        try:
            # The database upserts by name.
            if self.database.get_pipeline_config(name):
                raise ValueError("Duplicate configuration name.")
            new_id = self.database.save_pipeline_config(name, self.steps.selected_steps())
            self.drafts.pop(self.selector.currentData(), None)
            self.refresh(new_id)
        except (DatabaseError, ValueError):
            report_error(self, "Save failed", "Check the name and database access.")

    def rename_selected(self):
        name = self.request_name(self.selector.currentText())
        if name:
            self.save(name=name)

    def save(self, *, name=None):
        key = self.selector.currentData()
        steps = None if name else self.steps.selected_steps()
        try:
            if not self.database.update_pipeline_config(key, name=name, steps=steps):
                raise ValueError("Configuration no longer exists.")
            if steps is not None:
                self.drafts.pop(key, None)
            self.refresh(key)
        except (ValueError, DatabaseError):
            report_error(self, "Update failed", "Check the name and database access.")

    def remove(self):
        key = self.selector.currentData()
        if not confirm_delete(self, f"Delete the configuration “{self.selector.currentText()}”?"):
            return
        try:
            self.database.delete_pipeline_config(key)
            self.drafts.pop(key, None)
            self.refresh()
        except DatabaseError:
            report_error(self, "Delete failed", "Check database access and try again.")