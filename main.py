import logging
from pathlib import Path
import sqlite3
import sys

from PySide6.QtCore import QThread, Qt, Slot
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QMainWindow,
    QMessageBox, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from gui import theme
from gui.common import ThemeSwitch, button, card, icon, label, local_time, logo_icon
from gui.history import History
from gui.pipelines import Pipelines, make_pipeline
from gui.preview import Preview
from gui.results import Results
from predictors.registry import create_default_registry
from services.analysis_service import AnalysisService
from storage.database import SoilDatabase
from storage.image_loader import ImageLoader



ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / "data" / "hyperview_soil.db"


class AnalysisTask(QThread):
    """Run one operation off the UI thread, using a thread-local SQLite connection."""

    def __init__(self, database_path, registry, operation):
        super().__init__()
        self.database_path = database_path
        self.registry = registry
        self.operation = operation
        self.value = None
        self.error = None

    def run(self):
        try:
            with SoilDatabase(self.database_path) as database:
                service = AnalysisService(database=database, registry=self.registry)
                self.value = self.operation(service)
        except Exception as error:
            logging.exception("Analysis task failed")
            self.error = error.with_traceback(None)


class MainWindow(QMainWindow):
    def __init__(self, database_path=DATABASE, registry=None):
        super().__init__()
        self.setWindowTitle("HyperviewSoil")
        theme.apply_theme(theme.saved_mode(), remember=False)
        self.resize(1170, 770)
        self.setMinimumSize(980, 650)
        self.registry = registry if registry is not None else create_default_registry(ROOT / "plugins")
        self.database = SoilDatabase(database_path)
        self.database.initialize()
        self.image = None
        self.image_id = None
        self.task = None

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        brand = QWidget()
        brand.setObjectName("brand")
        brand_row = QHBoxLayout(brand)
        brand_row.setContentsMargins(26, 16, 42, 16)
        self.brand_icon = label("")
        self.brand_icon.setPixmap(logo_icon(theme.current_theme()["tab_accent"], 30).pixmap(30, 30))

        app_icon = logo_icon("#93e8c1", size=64, badge="#103c33")
        self.setWindowIcon(app_icon)

        brand_row.addWidget(self.brand_icon)
        brand_row.addWidget(label("HyperviewSoil", "brandName"))
        self.tabs.setCornerWidget(brand, Qt.Corner.TopLeftCorner)

        self.theme_switch = ThemeSwitch()
        self.tabs.setCornerWidget(self.theme_switch, Qt.Corner.TopRightCorner)

        self.analysis = QWidget()
        layout = QHBoxLayout(self.analysis)
        layout.setSpacing(18)
        self.preview = Preview()
        self.preview.open_requested.connect(self.select_file)
        self.preview.file_dropped.connect(self.load_image)
        layout.addWidget(self.preview, 9)
        right = QVBoxLayout()
        right.setSpacing(12)
        self.run_button = button("Run analysis", "run", "primary")
        self.run_button.clicked.connect(self.run_analysis)
        setup, settings = card("Analysis setup", self.run_button)
        settings.setContentsMargins(18, 12, 18, 14)
        settings.setSpacing(8)
        inputs = QHBoxLayout()
        inputs.setSpacing(16)
        self.algorithm = QComboBox()
        self.algorithm.addItems(self.registry.list_models())
        self.pipelines = Pipelines(self.database)
        self.pipeline = self.pipelines.selector
        for title, field in (("Algorithm", self.algorithm), ("Pipeline configuration", self.pipeline)):
            column = QVBoxLayout()
            column.setSpacing(6)
            column.addWidget(label(title, "field"))
            field.setAccessibleName(title)
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            column.addWidget(field)
            inputs.addLayout(column, 1)
        settings.addLayout(inputs)
        settings.addWidget(self.pipelines)
        right.addWidget(setup)
        self.results = Results()
        right.addWidget(self.results, 1)
        layout.addLayout(right, 11)

        self.history = History(self.database)
        self.history.deleted.connect(self.handle_delete)
        self.pipelines.changed.connect(self.reset_result)
        for page, title in ((self.analysis, "Analysis"), (self.history, "Analysis history")):
            page.layout().setContentsMargins(24, 18, 24, 18)
            self.tabs.addTab(page, title)
        self.tabs.currentChanged.connect(self.tab_changed)
        self.algorithm.currentIndexChanged.connect(self.reset_result)
        self.update_controls()

    def tab_changed(self):
        if self.tabs.currentWidget() is self.history:
            self.history.refresh()

    def update_controls(self):
        idle = self.task is None
        self.tabs.tabBar().setEnabled(idle)
        self.preview.open_file.setEnabled(idle)
        self.algorithm.setEnabled(idle)
        self.pipeline.setEnabled(idle)
        self.pipelines.setEnabled(idle)
        self.run_button.setEnabled(idle and self.image is not None and self.algorithm.currentIndex() >= 0)
        self.results.export.setEnabled(idle and self.results.result is not None)

    def reset_result(self):
        self.results.display(None)
        self.preview.set_mask(None)

    def handle_delete(self, result_id):
        if self.results.result and self.results.result.id == result_id:
            self.reset_result()

    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open satellite image", "",
            "Satellite images (*.npz *.tif *.tiff);;NPZ (*.npz);;GeoTIFF (*.tif *.tiff)",
        )
        if path:
            self.load_image(path)

    def load_image(self, path):
        if self.task is not None:
            return
        if Path(path).suffix.lower() not in ImageLoader.SUPPORTED_EXTENSIONS:
            QMessageBox.warning(self, "Unsupported file", "Select an NPZ or GeoTIFF file.")
            return

        def load(service):
            image, image_id = service.load_image(path)
            rgb = image.create_rgb_composition() if image.band_count >= 3 else None
            return image, image_id, rgb

        self.start_task(load, loading=True)

    def run_analysis(self):
        if self.image is None or self.task is not None:
            return
        try:
            pipeline = make_pipeline(self.pipelines.steps.selected_steps())
        except (ValueError, KeyError, TypeError):
            QMessageBox.warning(self, "Invalid configuration", "Choose another pipeline or edit its steps.")
            return
        image, image_id = self.image, self.image_id
        algorithm = self.algorithm.currentText()

        def analyze(service):
            service.pipeline = pipeline
            result, output = service.run_analysis(image, algorithm, image_id)
            return result, output.get("cloud_mask")

        self.start_task(analyze, loading=False)

    def start_task(self, operation, loading):
        self.loading = loading
        self.task = AnalysisTask(self.database.db_path, self.registry, operation)
        self.task.finished.connect(self.finish_task)
        self.run_button.setText("Opening image…" if loading else "Running analysis…")
        self.update_controls()
        self.task.start()

    @Slot()
    def finish_task(self):
        task = self.task
        self.task = None
        task.deleteLater()
        self.run_button.setText("Run analysis")
        if task.error is not None:
            self.update_controls()
            if isinstance(task.error, sqlite3.Error):
                message = "Could not save to the local database. Check write permissions."
            elif self.loading and isinstance(task.error, ImportError):
                message = "GeoTIFF needs rasterio. Install rasterio or open an NPZ file."
            elif self.loading:
                message = "Check that the file is a readable GeoTIFF or a three-dimensional NPZ image."
            else:
                message = "Check the image, selected algorithm and pipeline steps, then try again."
            QMessageBox.warning(self, "Image load failed" if self.loading else "Analysis failed", message)
            return
        if self.loading:
            self.image, self.image_id, rgb = task.value
            self.results.display(None)
            self.preview.display(self.image, rgb)
        else:
            result, mask = task.value
            self.results.display(result, f"Saved to history   /   {local_time(result.created_at)}")
            self.preview.set_mask(mask)
        self.update_controls()

    def closeEvent(self, event):
        if self.task is not None:
            event.ignore()
            return
        self.database.close()
        super().closeEvent(event)


def main():
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    try:
        window = MainWindow()
    except Exception:
        logging.exception("Startup failed")
        QMessageBox.critical(None, "Startup failed", "Check the local database and installed plugins.")
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
