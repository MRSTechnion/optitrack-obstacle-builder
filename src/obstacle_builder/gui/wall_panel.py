"""
Panels for the drawn virtual boxes (geometry.virtual) — fine-tune the
selected one, or delete it.

    WallPanel : a wall's ends, thickness, height (or to the ceiling), base
    SlabPanel : a slab's corners, height of its bottom, thickness

Both show which gates cut a hole in it.

Signals (both):
    spec_changed(spec: WallSpec | SlabSpec)
    delete_requested()
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from ..geometry.virtual import SlabSpec, WallSpec

_NOTE = "Virtual — drawn here, not tracked. Solid for planners and simulators."


def _spin(lo: float, hi: float, suffix: str, decimals: int, step: float, tip: str):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    return s


def _xy(tip: str):
    x = _spin(-100, 100, " m", 2, 0.05, f"{tip}: x (world)")
    y = _spin(-100, 100, " m", 2, 0.05, f"{tip}: y (world)")
    row = QHBoxLayout()
    row.addWidget(QLabel("x"))
    row.addWidget(x)
    row.addWidget(QLabel("y"))
    row.addWidget(y)
    return x, y, row


class _BoxPanel(QWidget):
    """Shared by the wall and slab panels: note, holes line, delete button."""

    spec_changed     = pyqtSignal(object)
    delete_requested = pyqtSignal()

    def __init__(self, what: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        note = QLabel(_NOTE)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        self.form.addRow(note)
        self._holes = QLabel()
        self._holes.setWordWrap(True)
        self._what = what
        self._delete = QPushButton(f"Delete {what}")
        self._delete.clicked.connect(self.delete_requested)

    def finish(self):
        self.form.addRow(self._holes)
        self.form.addRow(self._delete)
        for s in self.spins:
            s.valueChanged.connect(self._changed)

    def show_holes(self, gates: list[str]):
        self._holes.setText(f"Holes for: {', '.join(gates)}" if gates else
                            f"No gate in this {self._what} (a gate in it cuts a hole).")
        self._holes.setStyleSheet("" if gates else "color: gray;")

    def _set(self, values):
        for s, v in zip(self.spins, values, strict=True):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _changed(self, *_):
        self.spec_changed.emit(self.spec())


class WallPanel(_BoxPanel):

    def __init__(self, parent: QWidget | None = None):
        super().__init__("wall", parent)
        self._x0, self._y0, row0 = _xy("Start")
        self._x1, self._y1, row1 = _xy("End")
        self.form.addRow("Start:", row0)
        self.form.addRow("End:", row1)
        self._thickness = _spin(0.5, 500, " cm", 1, 1.0, "Across the wall")
        self._height = _spin(0.01, 20, " m", 2, 0.1, "From its base up")
        self._to_ceiling = QCheckBox("To ceiling")
        self._to_ceiling.setToolTip("Reach up to the ceiling (Room boundary → Ceiling)")
        self._to_ceiling.toggled.connect(self._changed)
        height = QHBoxLayout()
        height.addWidget(self._height, stretch=1)
        height.addWidget(self._to_ceiling)
        self._base = _spin(-5, 20, " m", 2, 0.1, "Height of its bottom above the floor")
        self.form.addRow("Thickness:", self._thickness)
        self.form.addRow("Height:", height)
        self.form.addRow("Base:", self._base)
        self.spins = (self._x0, self._y0, self._x1, self._y1,
                      self._thickness, self._height, self._base)
        self.finish()

    def show_spec(self, spec: WallSpec, ceiling: float | None = None):
        """Show a wall (no spec_changed)."""
        self._set((*spec.start, *spec.end, spec.thickness * 100,
                   spec.effective_height(ceiling), spec.base))
        self._to_ceiling.blockSignals(True)
        self._to_ceiling.setChecked(spec.to_ceiling)
        self._to_ceiling.blockSignals(False)
        self._height.setEnabled(not spec.to_ceiling)

    def spec(self) -> WallSpec:
        return WallSpec(
            start      = (self._x0.value(), self._y0.value()),
            end        = (self._x1.value(), self._y1.value()),
            thickness  = self._thickness.value() / 100,
            height     = self._height.value(),
            base       = self._base.value(),
            to_ceiling = self._to_ceiling.isChecked(),
        )

    def _changed(self, *_):
        self._height.setEnabled(not self._to_ceiling.isChecked())
        super()._changed()


class SlabPanel(_BoxPanel):

    def __init__(self, parent: QWidget | None = None):
        super().__init__("slab", parent)
        self._xa, self._ya, row_a = _xy("Corner")
        self._xb, self._yb, row_b = _xy("Opposite corner")
        self.form.addRow("Corner:", row_a)
        self.form.addRow("Opposite:", row_b)
        self._base = _spin(-5, 20, " m", 2, 0.05, "Height of its bottom above the floor")
        self._thickness = _spin(0.5, 500, " cm", 1, 1.0, "Top to bottom")
        self.form.addRow("Height:", self._base)
        self.form.addRow("Thickness:", self._thickness)
        self.spins = (self._xa, self._ya, self._xb, self._yb, self._base, self._thickness)
        self.finish()

    def show_spec(self, spec: SlabSpec, ceiling: float | None = None):
        self._set((*spec.corner_a, *spec.corner_b, spec.base, spec.thickness * 100))

    def spec(self) -> SlabSpec:
        return SlabSpec(
            corner_a  = (self._xa.value(), self._ya.value()),
            corner_b  = (self._xb.value(), self._yb.value()),
            base      = self._base.value(),
            thickness = self._thickness.value() / 100,
        )
