import numpy as np

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget,
)

from gui.theme import current_theme
from gui.common import button, card, icon, label


MASK_COLOR = np.array([255, 139, 43])


class ImageCanvas(QWidget):
    """Fit the image to the viewport without stretching or modifying its pixels."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 170)
        self.pixmap = QPixmap()
        self.empty = QWidget(self)
        layout = QVBoxLayout(self.empty)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.symbol = label("")
        self.apply_theme(current_theme())
        self.message = label("Drop a satellite image here", "dropTitle")
        self.hint = label("NPZ or GeoTIFF", "dropHint")
        for item in (self.symbol, self.message, self.hint):
            item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(item)
        QVBoxLayout(self).addWidget(self.empty)

    def apply_theme(self, colors):
        self.symbol.setPixmap(icon("image", colors["canvas_icon"], 44).pixmap(44, 44))
        self.update()

    def set_pixels(self, rgb=None, mask=None):
        self.empty.setVisible(rgb is None)
        if rgb is None:
            self.pixmap = QPixmap()
        else:
            if mask is not None:
                rgb = rgb.copy()
                rgb[mask] = 0.4 * rgb[mask] + 0.6 * MASK_COLOR
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888)
            self.pixmap = QPixmap.fromImage(image.copy())
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        colors = current_theme()
        painter.setBrush(QColor(colors["canvas_empty_bg" if self.pixmap.isNull() else "canvas_bg"]))
        painter.drawRoundedRect(self.rect(), 9, 9)
        if self.pixmap.isNull():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(colors["canvas_rings"]), 1.2))
            for x, y in ((0, 0), (self.width(), self.height())):
                painter.save()
                painter.translate(x, y)
                painter.rotate(-28)
                for radius in range(34, 253, 14):
                    painter.drawEllipse(QRectF(-radius, -0.65 * radius, 2 * radius, 1.3 * radius))
                painter.restore()
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            size = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = self.rect()
            target.setSize(size)
            target.moveCenter(self.rect().center())
            painter.drawPixmap(target, self.pixmap)
        painter.end()


class Preview(QWidget):
    open_requested = Signal()
    file_dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.rgb = None
        self.mask = None
        self.setAcceptDrops(True)
        self.open_file = button("Open file", "open")
        self.open_file.clicked.connect(self.open_requested)
        frame, layout = card("Source image", self.open_file)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        self.canvas = ImageCanvas()
        layout.addWidget(self.canvas, 1)
        options = QHBoxLayout()
        self.overlay = QCheckBox("Show cloud and shadow mask (becomes available after running an analysis)")
        self.overlay.toggled.connect(self.redraw)
        self.coverage = label("", "coverage")
        options.addWidget(self.overlay)
        options.addStretch()
        options.addWidget(self.coverage)
        layout.addLayout(options)
        self.mask_hint = label("", "muted")
        self.mask_hint.setWordWrap(True)
        layout.addWidget(self.mask_hint)
        self.filename = label("No image selected", "filename")
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.filename)
        metadata = QHBoxLayout()
        self.fields = []
        for name in ("Format", "Size (px)", "Bands", "CRS"):
            column = QVBoxLayout()
            column.addWidget(label(name, "muted"))
            field = label("—", "field")
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            column.addWidget(field)
            self.fields.append(field)
            metadata.addLayout(column, 2 if name in ("Format", "Bands") else 3)
        layout.addLayout(metadata)
        self.set_mask(None)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        event.acceptProposedAction()
        self.file_dropped.emit(event.mimeData().urls()[0].toLocalFile())

    def display(self, image, rgb):
        self.rgb = rgb
        self.filename.setText(image.file_name)
        self.filename.setToolTip(image.file_path)
        dimensions = f"{image.width} × {image.height}"
        for field, value in zip(self.fields, (image.file_format, dimensions, image.band_count, image.crs or "—")):
            field.setText(str(value))
            field.setToolTip(str(value))
        if rgb is None:
            self.canvas.message.setText("RGB preview unavailable")
            self.canvas.hint.setText("The preview needs at least three bands.")
        self.set_mask(None)

    def set_mask(self, mask):
        self.mask = mask
        self.overlay.setText(
            "Show cloud and shadow mask"
            if mask is not None
            else "Show cloud and shadow mask (available after running an analysis with cloud masking)"
        )
        self.overlay.setChecked(False)
        self.overlay.setEnabled(mask is not None and self.rgb is not None)
        self.coverage.setText(f"{mask.cloud_coverage_ratio:.1%} masked" if mask is not None else "")
        if mask is not None:
            hint = "Orange indicates clouds and shadows in the overlay."
        else:
            hint = "Run a pipeline with cloud masking enabled to view the overlay."
        self.mask_hint.setText(hint if self.rgb is not None else "")
        self.mask_hint.setVisible(self.rgb is not None)
        self.redraw()

    def redraw(self):
        mask = self.mask.mask if self.overlay.isChecked() and self.mask is not None else None
        self.canvas.set_pixels(self.rgb, mask)
