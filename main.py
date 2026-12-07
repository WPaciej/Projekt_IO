
import sys
import numpy as np
import rasterio

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QMessageBox
)

from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Hyperview Soil Analysis")
        self.setMinimumSize(1000, 700)

        self.image = None

        # Glowny kontener
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout()
        central_widget.setLayout(layout)

        # Tytul
        title = QLabel("HYPERVIEW SOIL ANALYSIS")
        title.setStyleSheet(
            "font-size: 26px; font-weight: bold;"
        )

        description = QLabel(
            "System analizy gleby na podstawie "
            "zobrazowan satelitarnych."
        )

        # Przycisk wczytywania
        self.upload_button = QPushButton(
            "Wczytaj obraz satelitarny"
        )
        self.upload_button.clicked.connect(
            self.load_image
        )

        # Podglad obrazu
        self.image_label = QLabel(
            "Tutaj pojawi sie obraz satelitarny"
        )
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setStyleSheet(
            "background-color: #eeeeee;"
            "border: 1px solid #cccccc;"
        )

        # Informacje o obrazie
        self.info_label = QLabel(
            "Nie wczytano jeszcze obrazu."
        )

        layout.addWidget(title)
        layout.addWidget(description)
        layout.addWidget(self.upload_button)
        layout.addWidget(self.image_label)
        layout.addWidget(self.info_label)

    def load_image(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Wybierz obraz satelitarny",
            "",
            "GeoTIFF (*.tif *.tiff)"
        )

        if not file_path:
            return

        try:
            with rasterio.open(file_path) as dataset:

                self.image = dataset.read()

                height = dataset.height
                width = dataset.width
                bands = dataset.count

                info = (
                    f"Rozmiar: {width} x {height} px\n"
                    f"Liczba pasm: {bands}\n"
                    f"CRS: {dataset.crs}"
                )

                self.info_label.setText(info)

                # Przygotowanie obrazu RGB
                if bands >= 3:

                    rgb = np.stack([
                        dataset.read(3),
                        dataset.read(2),
                        dataset.read(1)
                    ], axis=-1)

                    # Normalizacja obrazu do 0-255
                    rgb = rgb.astype(np.float32)

                    low = np.nanpercentile(rgb, 2)
                    high = np.nanpercentile(rgb, 98)

                    if high > low:
                        rgb = (rgb - low) / (high - low)
                    else:
                        rgb = np.zeros_like(rgb)

                    rgb = np.nan_to_num(rgb)
                    rgb = np.clip(rgb * 255, 0, 255)
                    rgb = rgb.astype(np.uint8)

                    image = QImage(
                        rgb.data,
                        width,
                        height,
                        3 * width,
                        QImage.Format.Format_RGB888
                    ).copy()

                    pixmap = QPixmap.fromImage(image)

                    pixmap = pixmap.scaled(
                        self.image_label.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation
                    )

                    self.image_label.setPixmap(pixmap)

                else:
                    self.image_label.setText(
                        "Obraz ma mniej niz 3 pasma. "
                        "Nie mozna utworzyc RGB."
                    )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Blad wczytywania",
                f"Nie udalo sie wczytac obrazu:\n{error}"
            )


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
