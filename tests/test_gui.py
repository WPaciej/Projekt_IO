"""Exercise the desktop UI with temporary data and no interactive dialogs."""

import csv
import sys

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from gui import theme
from gui.pipelines import PipelineEditor
from main import MainWindow
from predictors.registry import create_default_registry


@pytest.fixture(scope="module")
def app():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("QT_QPA_PLATFORM", "offscreen")
        yield QApplication.instance() or QApplication([])


@pytest.fixture()
def window(app, tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "theme.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(theme, "QSettings", lambda *args: settings)
    registry = create_default_registry(plugins_dir=None)
    window = MainWindow(tmp_path / "gui.db", registry=registry)
    window.warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: window.warnings.append(text))
    yield window
    if window.task:
        finish(window)
    window.close()
    window.deleteLater()
    app.processEvents()


@pytest.fixture()
def sample(tmp_path):
    path = tmp_path / "field.npz"
    data = np.linspace(0, 1, 100, dtype=np.float32).reshape(1, 10, 10).repeat(4, axis=0)
    np.savez(path, data=data, mask=np.zeros_like(data, dtype=bool))
    return str(path)


def finish(window):
    assert window.task is not None
    assert window.task.wait(10000)
    QApplication.processEvents()
    assert window.task is None


def test_analysis_history_and_csv(window, sample, tmp_path, monkeypatch):
    assert not window.run_button.isEnabled()
    assert not window.results.export.isEnabled()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (sample, ""))
    window.preview.open_file.click()
    finish(window)
    assert window.run_button.isEnabled()
    assert window.image_id == window.database.list_images()[0]["id"]
    for index in range(window.algorithm.count()):
        window.algorithm.setCurrentIndex(index)
        assert not window.results.export.isEnabled()
        window.run_button.click()
        finish(window)
        assert window.results.result.algorithm_name == window.algorithm.currentText()
        assert len(window.results.axes.patches) == 6
        assert window.results.export.isEnabled()
    assert not window.warnings

    window.tabs.setCurrentWidget(window.history)
    history = window.history
    assert len(history.records) == window.algorithm.count()
    history.listing.setCurrentCell(1, 0)
    record = history.records[1]
    assert record.image_id == window.image_id
    target = tmp_path / "history.csv"
    monkeypatch.setattr(QFileDialog, "exec", lambda self: True)
    monkeypatch.setattr(QFileDialog, "selectedFiles", lambda self: [str(target)])
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    history.details.export.click()
    with target.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["image_name"] == "field.npz"
    assert row["algorithm_name"] == record.algorithm_name
    for i, (name, value) in enumerate(record.prediction.to_dict().items()):
        assert float(row[name]) == float(history.details.values.item(i, 1).text()) == value

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    history.remove.click()
    assert record in history.records
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    history.remove.click()
    assert window.database.get_analysis_result(record.id) is None
    assert record not in history.records


def test_overlay_is_reversible_and_cleared_between_runs(window, sample):
    window.load_image(sample)
    finish(window)
    assert window.preview.overlay.text() == (
        "Show cloud and shadow mask (available after running an analysis with cloud masking)"
    )
    window.pipeline.setCurrentText("With cloud mask")
    original_data = window.image.data.copy()
    window.run_button.click()
    finish(window)
    preview = window.preview
    assert preview.overlay.text() == "Show cloud and shadow mask"
    original = preview.canvas.pixmap.toImage()
    assert preview.overlay.isEnabled()
    preview.overlay.click()
    masked = preview.canvas.pixmap.toImage()
    assert original.pixel(0, 0) != masked.pixel(0, 0)
    assert original.pixel(5, 5) == masked.pixel(5, 5)
    np.testing.assert_array_equal(window.image.data, original_data)
    preview.overlay.click()
    assert preview.canvas.pixmap.toImage() == original
    window.pipeline.setCurrentText("Default")
    assert not preview.overlay.isEnabled()
    assert preview.overlay.text() == (
        "Show cloud and shadow mask (available after running an analysis with cloud masking)"
    )
    assert window.results.result is None
    window.run_button.click()
    finish(window)
    assert preview.mask is None
    assert not preview.overlay.isEnabled()


def drag_step(steps, source, target):
    viewport = steps.viewport()
    start = steps.visualItemRect(steps.item(source)).center()
    end = steps.visualItemRect(steps.item(target)).center()
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(viewport, end)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=end)


def test_save_edit_apply_and_delete_pipeline(window, sample, monkeypatch):
    window.show()
    QApplication.processEvents()
    assert window.tabs.count() == 2
    page = window.pipelines
    assert page.steps.isVisible() and not page.expand.isVisible()
    page.steps.item(1).setCheckState(Qt.CheckState.Checked)
    drag_step(page.steps, 1, 0)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Field", True))
    page.create.click()
    saved = window.database.get_pipeline_config("Field")
    assert saved["steps"][0] == {"name": "cloud_masking", "enabled": True}
    page.create.click()
    assert len(page.configs) == 1
    assert window.warnings == ["Enter a unique configuration name."]

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Winter field", True))
    page.rename.click()
    page.steps.item(2).setCheckState(Qt.CheckState.Unchecked)
    assert page.update_button.isEnabled()
    page.update_button.click()
    edited = window.database.get_pipeline_config("Winter field")
    assert edited["id"] == saved["id"]
    assert not edited["steps"][2]["enabled"]
    assert window.pipeline.currentText() == "Winter field"
    window.load_image(sample)
    finish(window)
    window.run_button.click()
    finish(window)
    assert window.results.result.pipeline_steps == ["cloud_masking", "normalization"]
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    page.delete.click()
    assert not window.database.list_pipeline_configs()
    assert window.pipeline.currentText() == "Default"


def test_compact_and_expanded_step_editor(window, sample, monkeypatch):
    window.show()
    QApplication.processEvents()
    page = window.pipelines
    for count in range(1, 5):
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (f"Field {count}", True))
        page.create.click()
        assert page.steps.isVisible() == (count < 3)
        assert page.expand.isVisible() == (count >= 3)

    def reorder(dialog):
        dialog.show()
        QApplication.processEvents()
        drag_step(dialog.steps, 0, 2)
        dialog.steps.item(0).setCheckState(Qt.CheckState.Checked)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(PipelineEditor, "exec", reorder)
    page.expand.click()
    expected = ["cloud_masking", "feature_extraction", "normalization"]
    assert [s["name"] for s in page.steps.selected_steps()] == expected
    assert page.update_button.isEnabled()
    page.update_button.click()
    assert [s["name"] for s in window.database.get_pipeline_config("Field 4")["steps"]] == expected
    window.load_image(sample)
    finish(window)
    window.run_button.click()
    finish(window)
    assert window.results.result.pipeline_steps == expected

    def cancel(dialog):
        dialog.steps.move_step(0, 1)
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(PipelineEditor, "exec", cancel)
    page.expand.click()
    assert window.results.result.pipeline_steps == expected
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    page.delete.click()
    assert page.expand.isVisible()
    window.pipeline.setCurrentText("Field 3")
    page.delete.click()
    assert page.steps.isVisible() and not page.expand.isVisible()


def test_theme_switch_preserves_analysis_and_drafts(window, sample):
    window.show()
    QApplication.processEvents()
    window.load_image(sample)
    finish(window)
    window.pipelines.steps.item(1).setCheckState(Qt.CheckState.Checked)
    window.run_button.click()
    finish(window)
    window.preview.overlay.click()
    result = window.results.result
    before = window.preview.canvas.pixmap.toImage()
    light, dark = window.theme_switch.group.buttons()
    assert light.isChecked()
    old_color = window.results.axes.get_facecolor()
    dark.click()
    QApplication.processEvents()
    assert theme.saved_mode() == "dark"
    assert window.results.axes.get_facecolor() != old_color
    assert window.history.details.axes.get_facecolor() == window.results.axes.get_facecolor()
    assert window.results.result is result and window.preview.overlay.isChecked()
    assert window.preview.canvas.pixmap.toImage() == before
    assert window.pipelines.steps.item(1).checkState() == Qt.CheckState.Checked
    light.click()
    assert theme.saved_mode() == "light"
    assert window.results.axes.get_facecolor() == old_color


def test_invalid_files_and_missing_rasterio(window, sample, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "rasterio", None)
    window.load_image(sample)
    finish(window)
    previous = window.image
    for name in ("broken.npz", "image.tiff"):
        path = tmp_path / name
        path.write_bytes(b"bad")
        window.load_image(str(path))
        finish(window)
        assert window.image is previous
        assert window.run_button.isEnabled()
    assert "NPZ" in window.warnings[0]
    assert "rasterio" in window.warnings[1]
    window.run_button.click()
    finish(window)
    assert window.results.result is not None


def test_geotiff_preview(window, tmp_path):
    rasterio = pytest.importorskip("rasterio")
    path = tmp_path / "field.tif"
    transform = rasterio.transform.from_origin(20, 50, 0.1, 0.1)
    with rasterio.open(path, "w", driver="GTiff", width=5, height=4, count=3,
                       crs="EPSG:4326", transform=transform, dtype="uint8") as dataset:
        dataset.write(np.arange(60, dtype=np.uint8).reshape((3, 4, 5)))
    window.load_image(str(path))
    finish(window)
    assert window.preview.rgb.shape == (4, 5, 3)
    assert window.preview.fields[-1].text() == "EPSG:4326"
    window.run_button.click()
    finish(window)
    assert window.results.result.image_name == "field.tif"
