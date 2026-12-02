"""
Panels for the drawn virtual walls (geometry.virtual) — fine-tune the
selected one(s), split one into straight walls, or delete them.

    WallPanel : a wall's points (and Closed), thickness, height (or to the
                ceiling), base. With several walls selected, only the sizes
                show — a field is blank where they differ, and a value set
                there applies to all of them.
    SlabPanel : an old session's slab (slabs are now flat walls)

Both show which gates cut a hole in it.

Signals (WallPanel):
    points_changed(points: list, closed: bool)
    field_changed(field: str, value)   — "thickness" | "height" | "base" | "to_ceiling"
    split_requested()
    delete_requested()
SlabPanel: spec_changed(spec), delete_requested()
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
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
        self._this = f"this {what}"
        self._delete = QPushButton(f"Delete {what}")
        self._delete.clicked.connect(self.delete_requested)

    def finish(self):
        self.form.addRow(self._holes)
        self.form.addRow(self._delete)
        for s in self.spins:
            s.valueChanged.connect(self._changed)

    def show_holes(self, gates: list[str]):
        self._holes.setText(f"Holes for: {', '.join(gates)}" if gates else
                            f"No gate in {self._this} (a gate in it cuts a hole).")
        self._holes.setStyleSheet("" if gates else "color: gray;")

    def _set(self, values):
        for s, v in zip(self.spins, values, strict=True):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _changed(self, *_):
        self.spec_changed.emit(self.spec())


class WallPanel(_BoxPanel):

    points_changed  = pyqtSignal(list, bool)
    field_changed   = pyqtSignal(str, object)
    split_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__("wall", parent)
        # Points: one row each (x, y, remove), then Closed and Split
        self._points_box = QWidget()
        self._points_grid = QGridLayout(self._points_box)
        self._points_grid.setContentsMargins(0, 0, 0, 0)
        self._points_grid.setVerticalSpacing(2)
        self._point_rows: list[tuple] = []
        self._closed = QCheckBox("Closed")
        self._closed.setToolTip("Join the last point back to the first (3+ points)")
        self._closed.toggled.connect(self._points_edited)
        self._split = QPushButton("Split")
        self._split.setToolTip("Make each segment a wall of its own, e.g. to give it its own height")
        self._split.clicked.connect(self.split_requested)
        shape_row = QHBoxLayout()
        shape_row.addWidget(self._closed)
        shape_row.addStretch(1)
        shape_row.addWidget(self._split)
        self._points_label = QLabel("Points:")
        self.form.addRow(self._points_label, self._points_box)
        self._shape_row = QWidget()
        self._shape_row.setLayout(shape_row)
        shape_row.setContentsMargins(0, 0, 0, 0)
        self.form.addRow(self._shape_row)

        self._thickness = _spin(0.5, 500, " cm", 1, 1.0, "Across the wall")
        self._height = _spin(0.01, 20, " m", 2, 0.1, "From its base up")
        self._to_ceiling = QCheckBox("To ceiling")
        self._to_ceiling.setToolTip("Reach up to the ceiling (Room boundary → Ceiling)")
        self._to_ceiling.clicked.connect(self._ceiling_clicked)
        height = QHBoxLayout()
        height.addWidget(self._height, stretch=1)
        height.addWidget(self._to_ceiling)
        self._base = _spin(-5, 20, " m", 2, 0.1, "Height of its bottom above the floor")
        self.form.addRow("Thickness:", self._thickness)
        self.form.addRow("Height:", height)
        self.form.addRow("Base:", self._base)
        self._fields = {"thickness": (self._thickness, 100.0), "height": (self._height, 1.0),
                        "base": (self._base, 1.0)}
        for field, (spin, scale) in self._fields.items():
            spin.valueChanged.connect(
                lambda v, f=field, k=scale: self.field_changed.emit(f, v / k))
        self.spins = ()
        self.finish()

    # -- showing -----------------------------------------------------------

    def show_spec(self, spec: WallSpec, ceiling: float | None = None):
        """Show one wall (no signals)."""
        self.show_specs([spec], ceiling)

    def show_specs(self, specs: list[WallSpec], ceiling: float | None = None):
        """Show one wall, or the sizes of several (blank where they differ)."""
        one = len(specs) == 1
        for w in (self._points_label, self._points_box, self._shape_row):
            w.setVisible(one)
        if one:
            self._show_points(specs[0])
        for field, (spin, scale) in self._fields.items():
            values = {round((s.effective_height(ceiling) if field == "height"
                             else getattr(s, field)) * scale, 6) for s in specs}
            _show_value(spin, values)
        ceilings = {s.to_ceiling for s in specs}
        self._to_ceiling.blockSignals(True)
        self._to_ceiling.setTristate(len(ceilings) > 1)
        self._to_ceiling.setCheckState(Qt.CheckState.PartiallyChecked if len(ceilings) > 1 else
                                       Qt.CheckState.Checked if ceilings == {True} else
                                       Qt.CheckState.Unchecked)
        self._to_ceiling.blockSignals(False)
        self._height.setEnabled(ceilings != {True})
        self._delete.setText("Delete wall" if one else f"Delete {len(specs)} walls")
        self._this = "this wall" if one else "these walls"

    def _show_points(self, spec: WallSpec):
        if len(self._point_rows) != len(spec.points):
            self._make_point_rows(len(spec.points))
        for (x, y, remove), (px, py) in zip(self._point_rows, spec.points, strict=True):
            for spin, v in ((x, px), (y, py)):
                spin.blockSignals(True)
                spin.setValue(v)
                spin.blockSignals(False)
            remove.setEnabled(len(spec.points) > 2)
        self._closed.blockSignals(True)
        self._closed.setChecked(spec.closed)
        self._closed.blockSignals(False)
        self._closed.setEnabled(len(spec.points) >= 3)
        self._split.setEnabled(len(spec.segments()) >= 2)

    def _make_point_rows(self, n: int):
        while self._points_grid.count():
            item = self._points_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._point_rows = []
        for k in range(n):
            x = _spin(-100, 100, " m", 2, 0.05, f"Point {k + 1}: x (world)")
            y = _spin(-100, 100, " m", 2, 0.05, f"Point {k + 1}: y (world)")
            remove = QPushButton("✕")
            remove.setFixedWidth(28)
            remove.setToolTip(f"Remove point {k + 1}")
            remove.clicked.connect(lambda _c=False, i=k: self._remove_point(i))
            for spin in (x, y):
                spin.valueChanged.connect(self._points_edited)
            self._points_grid.addWidget(QLabel(f"{k + 1}"), k, 0)
            self._points_grid.addWidget(QLabel("x"), k, 1)
            self._points_grid.addWidget(x, k, 2)
            self._points_grid.addWidget(QLabel("y"), k, 3)
            self._points_grid.addWidget(y, k, 4)
            self._points_grid.addWidget(remove, k, 5)
            self._point_rows.append((x, y, remove))
        self._points_grid.setColumnStretch(2, 1)
        self._points_grid.setColumnStretch(4, 1)

    # -- editing -----------------------------------------------------------

    def points(self) -> list[tuple[float, float]]:
        return [(x.value(), y.value()) for x, y, _ in self._point_rows]

    def _points_edited(self, *_):
        pts = self.points()
        self.points_changed.emit(pts, self._closed.isChecked() and len(pts) >= 3)

    def _remove_point(self, k: int):
        pts = self.points()
        if len(pts) > 2:
            del pts[k]
            self.points_changed.emit(pts, self._closed.isChecked() and len(pts) >= 3)

    def _ceiling_clicked(self, _checked: bool):
        self._to_ceiling.setTristate(False)             # a choice made: no more "mixed"
        on = self._to_ceiling.checkState() != Qt.CheckState.Unchecked
        self._to_ceiling.setChecked(on)
        self._height.setEnabled(not on)
        self.field_changed.emit("to_ceiling", on)


def _show_value(spin: QDoubleSpinBox, values: set):
    """One value: show it. Several (walls that differ): blank until edited."""
    spin.blockSignals(True)
    if len(values) == 1:
        spin.setSpecialValueText("")
        spin.setValue(next(iter(values)))
    else:
        spin.setSpecialValueText("—")                    # shown at the minimum
        spin.setValue(spin.minimum())
    spin.blockSignals(False)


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
