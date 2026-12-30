"""Local planar layout editor. Install the editor extra to launch."""

import argparse
import copy
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QKeySequence, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import components, layout


class Shape(QGraphicsRectItem):
    def __init__(self, editor, rect, color):
        super().__init__(0, 0, rect["width"], rect["height"])
        self.editor = editor
        self.key = rect["id"]
        self.setPos(rect["x"], rect["y"])
        self.setBrush(QColor(color))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setFlag(self.GraphicsItemFlag.ItemIsMovable)
        self.setToolTip(self.key)

    def mousePressEvent(self, event):
        self.editor.select(self.key)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.editor.change(x=self.x(), y=self.y())


class Editor(QMainWindow):
    def __init__(self, design):
        super().__init__()
        self.data = copy.deepcopy(layout.validate(design))
        self.saved = copy.deepcopy(self.data)
        self.history = []
        self.selected = None
        self.items = {}
        self.features = {}
        self.resize(1040, 640)
        self.setWindowTitle("Franklin Nano   /   Layout editor")
        central = QWidget()
        self.setCentralWidget(central)
        body = QHBoxLayout(central)
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setBackgroundBrush(QColor("#0c1525"))
        body.addWidget(self.view, 1)
        panel = QVBoxLayout()
        body.addLayout(panel)
        self.scene.setSceneRect(QRectF(0, 0, design["width"], design["height"]))
        self.scene.addRect(
            self.scene.sceneRect(), QPen(QColor("#427491"), 0), QColor("#18283e")
        )
        panel.addWidget(QLabel("LAYERS"))
        self.layers = []
        for i, layer in enumerate(self.data["layers"]):
            color = ("#45dbbc", "#f8af49", "#b398ff", "#65afff")[i % 4]
            box = QCheckBox(layer["name"])
            box.setChecked(True)
            self.layers.append(box)
            panel.addWidget(box)
            for rect in layer["rectangles"]:
                item = Shape(self, rect, color)
                self.scene.addItem(item)
                self.items[item.key] = item
                self.features[item.key] = rect
                box.toggled.connect(item.setVisible)
            box.toggled.connect(self.check_visible)
        panel.addSpacing(18)
        self.label = QLabel("Select a rectangle")
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        panel.addWidget(self.label)
        form = QFormLayout()
        panel.addLayout(form)
        self.fields = {}
        for key in ("x", "y", "width", "height", "grid"):
            spin = QDoubleSpinBox()
            spin.setDecimals(6)
            spin.setRange(-1e12 if key in ("x", "y") else 0, 1e12)
            spin.setSuffix(" nm")
            self.fields[key] = spin
            form.addRow(key.capitalize(), spin)
        self.fields["grid"].setValue(1.0)
        panel.addWidget(QLabel("Grid 0 disables snapping"))
        for title, fn in [
            ("Apply dimensions", self.apply),
            ("Undo", self.undo),
            ("Save layout as…", self.save_as),
            ("Export SVG…", self.export_svg),
        ]:
            button = QPushButton(title)
            button.clicked.connect(fn)
            panel.addWidget(button)
        panel.addStretch()
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save_as)
        self.statusBar().showMessage(
            "Drag to move   •   Edit dimensions in the panel   •   Ctrl+Z to undo"
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def check_visible(self):
        if self.selected and not self.items[self.selected].isVisible():
            self.select(None)

    def select(self, key):
        if self.selected:
            self.items[self.selected].setPen(QPen(Qt.PenStyle.NoPen))
        self.selected = key
        self.label.setText(key or "Select a rectangle")
        if key:
            self.items[key].setPen(QPen(QColor("white"), 0))
            for k in ("x", "y", "width", "height"):
                self.fields[k].setValue(self.features[key][k])

    def sync(self, key):
        item = self.items[key]
        r = self.features[key]
        item.setRect(0, 0, r["width"], r["height"])
        item.setPos(r["x"], r["y"])
        self.select(key if item.isVisible() else None)

    def change(self, **updates):
        key = self.selected
        if key is None:
            return
        rect = self.features[key]
        old = rect.copy()
        grid = self.fields["grid"].value()
        for k, v in updates.items():
            if v != rect[k]:
                rect[k] = round(v / grid) * grid if grid else v
        try:
            layout.validate(self.data)
        except ValueError as exc:
            rect.update(old)
            self.statusBar().showMessage(str(exc))
        else:
            if old != rect:
                self.history.append((key, old))
                self.statusBar().showMessage(f"Edited {key}")
        self.sync(key)

    def apply(self):
        if self.selected:
            self.change(
                **{
                    k: s.value()
                    for k, s in self.fields.items()
                    if k != "grid"
                    and s.value() != round(self.features[self.selected][k], 6)
                }
            )

    def undo(self):
        if self.history:
            key, previous = self.history.pop()
            self.features[key].update(previous)
            self.sync(key)

    def save_to(self, path):
        if Path(path).suffix.lower() != ".json" or Path(path).name.endswith(
            ".components.json"
        ):
            raise ValueError("Select a flat .json layout file")
        layout.save(self.data, path)
        self.saved = copy.deepcopy(self.data)

    def save_as(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save flattened layout", "layout.json", "JSON (*.json)"
        )
        if filename:
            try:
                self.save_to(filename)
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Save failed", str(exc))

    def export_svg(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export all layers", "preview.svg", "SVG (*.svg)"
        )
        if filename:
            try:
                if Path(filename).suffix.lower() != ".svg":
                    raise ValueError("Choose an .svg file")
                Path(filename).write_text(layout.svg(self.data), encoding="utf-8")
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Export failed", str(exc))

    def closeEvent(self, event):
        if (
            self.saved != self.data
            and QMessageBox.question(
                self,
                "Unsaved changes",
                "Discard changes?",
                defaultButton=QMessageBox.StandardButton.No,
            )
            != QMessageBox.StandardButton.Yes
        ):
            event.ignore()
            return
        event.accept()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--canvas", nargs=2, type=float, help="GDSII width and height in nm")
    args = p.parse_args()
    try:
        if args.source.name.endswith(".components.json"):
            design = components.load(args.source)
        elif args.source.suffix.lower() == ".gds":
            from .gds import import_gds

            if not args.canvas:
                p.error("GDSII requires --canvas WIDTH HEIGHT")
            design = import_gds(args.source, *args.canvas)
        else:
            design = layout.load(args.source)
    except (TypeError, ImportError, OSError, RuntimeError, ValueError) as exc:
        p.error(str(exc))
    app = QApplication(sys.argv[:1])
    win = Editor(design)
    win.show()
    return app.exec()
