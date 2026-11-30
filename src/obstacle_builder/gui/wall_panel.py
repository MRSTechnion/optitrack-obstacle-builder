"""
Wall panel — fine-tune the selected virtual wall (drawn on the floor):
its ends, thickness, height and base; and delete it.

Signals:
    spec_changed(spec: WallSpec)
    delete_requested()
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from ..geometry.hull import WallSpec


def _spin(lo: float, hi: float, suffix: str, decimals: int, step: float, tip: str):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    return s


class WallPanel(QWidget):

    spec_changed     = pyqtSignal(object)    # WallSpec
    delete_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)

        note = QLabel("Virtual wall — for planners only (simulators show it "
                      "but do not collide with it).")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        form.addRow(note)

        def xy(tip):
            x = _spin(-100, 100, " m", 2, 0.05, f"{tip}: x (world)")
            y = _spin(-100, 100, " m", 2, 0.05, f"{tip}: y (world)")
            row = QHBoxLayout()
            row.addWidget(QLabel("x"))
            row.addWidget(x)
            row.addWidget(QLabel("y"))
            row.addWidget(y)
            return x, y, row

        self._x0, self._y0, row0 = xy("Start")
        self._x1, self._y1, row1 = xy("End")
        form.addRow("Start:", row0)
        form.addRow("End:", row1)
        self._thickness = _spin(0.5, 500, " cm", 1, 1.0, "Across the wall")
        self._height = _spin(0.01, 20, " m", 2, 0.1, "From its base up")
        self._base = _spin(-5, 20, " m", 2, 0.1, "Height of its bottom above the floor")
        form.addRow("Thickness:", self._thickness)
        form.addRow("Height:", self._height)
        form.addRow("Base:", self._base)

        delete = QPushButton("Delete wall")
        delete.clicked.connect(self.delete_requested)
        form.addRow(delete)

        self._spins = (self._x0, self._y0, self._x1, self._y1,
                       self._thickness, self._height, self._base)
        for s in self._spins:
            s.valueChanged.connect(self._changed)

    def show_spec(self, spec: WallSpec):
        """Show a wall (no spec_changed)."""
        values = (*spec.start, *spec.end, spec.thickness * 100, spec.height, spec.base)
        for s, v in zip(self._spins, values, strict=True):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def spec(self) -> WallSpec:
        return WallSpec(
            start     = (self._x0.value(), self._y0.value()),
            end       = (self._x1.value(), self._y1.value()),
            thickness = self._thickness.value() / 100,
            height    = self._height.value(),
            base      = self._base.value(),
        )

    def _changed(self, *_):
        self.spec_changed.emit(self.spec())
