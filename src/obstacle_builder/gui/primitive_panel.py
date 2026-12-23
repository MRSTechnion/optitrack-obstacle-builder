"""
Panels for loose markers (loose_markers.py) and the cylinders and boxes
placed on them (geometry.primitive).

    GuidePanel     : a guide clicked in the 3D view — make it a cylinder or
                     box, or put the start / goal or a point of interest on
                     it (a POI marker, on an object or above the floor:
                     points only)
    PrimitivePanel : a cylinder's / box's size, height (the session's or its
                     own, or to the ceiling), its marker, delete

Signals:
    GuidePanel.make_requested(kind: str)
    GuidePanel.point_requested(key: str)          # planning.START / GOAL
    GuidePanel.poi_requested()
    PrimitivePanel.spec_changed(spec: PrimitiveSpec)
    PrimitivePanel.ceiling_changed(on: bool)
    PrimitivePanel.delete_requested()
"""

from __future__ import annotations

from dataclasses import replace

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..geometry.hull import DEFAULT_EXTRUDE_HEIGHT_M
from ..geometry.primitive import BOX, CYLINDER, PrimitiveSpec
from ..planning import LABELS, POINTS

_STATIC = ("A loose marker (in no rigid body) — for static obstacles only. "
           "Anything a robot interacts with should be a rigid body.")


def _spin(lo, hi, suffix, decimals, step, tip):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setToolTip(tip)
    return s


class GuidePanel(QWidget):

    make_requested  = pyqtSignal(str)
    point_requested = pyqtSignal(str)
    poi_requested   = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 0, 0, 4)
        self._where = QLabel()
        layout.addWidget(self._where)
        note = QLabel(_STATIC)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        layout.addWidget(note)
        self._make_row = make = QWidget()
        row = QHBoxLayout(make)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Make it a:"))
        for kind, tip in ((CYLINDER, "A cylinder standing on the floor, centred on the marker"),
                          (BOX, "A box standing on the floor, centred on the marker")):
            b = QPushButton(kind.capitalize())
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, k=kind: self.make_requested.emit(k))
            row.addWidget(b)
        layout.addWidget(make)
        row = QHBoxLayout()
        row.addWidget(QLabel("Use as:"))
        self._point_buttons = []
        for key in POINTS:
            b = QPushButton(LABELS[key])
            b.clicked.connect(lambda _c=False, k=key: self.point_requested.emit(k))
            row.addWidget(b)
            self._point_buttons.append((key, b))
        b = QPushButton("POI")
        b.setToolTip("A point of interest on this marker: name it under Path planning "
                     "(it follows the marker, its height too)")
        b.clicked.connect(self.poi_requested)
        row.addWidget(b)
        layout.addLayout(row)

    def show_guide(self, point: tuple, poi_only: bool = False):
        """A guide, or (poi_only) a POI marker: on an object or above the floor."""
        if poi_only:
            self._where.setText(f"POI marker at x {point[0]:.2f}, y {point[1]:.2f}, "
                                f"z {point[2]:.2f} m — on an object or above the floor: "
                                "a start, goal or POI only")
        else:
            self._where.setText(f"Guide at x {point[0]:.2f}, y {point[1]:.2f} m")
        self._where.setWordWrap(True)
        self._make_row.setVisible(not poi_only)
        height = "at the marker's height" if poi_only else "set its height under Path planning"
        for key, b in self._point_buttons:
            b.setToolTip(f"The {LABELS[key].lower()} for path planning, on this marker "
                         f"(it follows the marker; {height})")


class PrimitivePanel(QWidget):

    spec_changed     = pyqtSignal(object)
    ceiling_changed  = pyqtSignal(bool)
    delete_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._spec: PrimitiveSpec | None = None
        self._session_height = DEFAULT_EXTRUDE_HEIGHT_M
        self._form = form = QFormLayout(self)
        form.setContentsMargins(8, 0, 0, 4)

        self._kind = QComboBox()
        self._kind.addItem("Cylinder", CYLINDER)
        self._kind.addItem("Box", BOX)
        form.addRow("Shape:", self._kind)
        self._radius = _spin(1, 500, " cm", 1, 1.0, "The cylinder's radius")
        self._width = _spin(1, 1000, " cm", 1, 1.0, "The box's size along its own x")
        self._depth = _spin(1, 1000, " cm", 1, 1.0, "The box's size along its own y")
        self._yaw = _spin(-180, 180, "°", 1, 5.0, "The box's rotation around z (from x)")
        self._yaw.setWrapping(True)
        form.addRow("Radius:", self._radius)
        form.addRow("Width:", self._width)
        form.addRow("Depth:", self._depth)
        form.addRow("Rotation:", self._yaw)

        self._height = _spin(0.01, 20, " m", 2, 0.1, "From the floor up")
        self._use_session = QCheckBox("Session")
        self._use_session.setToolTip("Use the session's height (Obstacles → Extrude height)")
        height = QHBoxLayout()
        height.setContentsMargins(0, 0, 0, 0)
        height.addWidget(self._height, stretch=1)
        height.addWidget(self._use_session)
        form.addRow("Height:", height)
        self._to_ceiling = QCheckBox("Extend to ceiling")
        self._to_ceiling.setToolTip("Raise it up to the ceiling (Room boundary → Ceiling)")
        form.addRow(self._to_ceiling)

        self._marker = QLabel()
        self._marker.setWordWrap(True)
        form.addRow("Marker:", self._marker)
        note = QLabel(_STATIC)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        form.addRow(note)
        self._delete = QPushButton("Delete")
        self._delete.setToolTip("Remove it (its marker is a guide again)")
        self._delete.clicked.connect(self.delete_requested)
        form.addRow(self._delete)

        self._inputs = (self._kind, self._radius, self._width, self._depth, self._yaw,
                        self._height, self._use_session)
        self._kind.currentIndexChanged.connect(self._changed)
        for s in (self._radius, self._width, self._depth, self._yaw, self._height):
            s.valueChanged.connect(self._changed)
        self._use_session.toggled.connect(self._changed)
        self._to_ceiling.toggled.connect(self._ceiling_toggled)

    def show_spec(self, spec: PrimitiveSpec, to_ceiling: bool = False, seen: bool = True,
                  session_height: float = DEFAULT_EXTRUDE_HEIGHT_M):
        """Show a cylinder / box (no signals)."""
        self._spec, self._session_height = spec, session_height
        for w in (*self._inputs, self._to_ceiling):
            w.blockSignals(True)
        self._kind.setCurrentIndex(self._kind.findData(spec.kind))
        self._radius.setValue(spec.radius * 100)
        self._width.setValue(spec.width * 100)
        self._depth.setValue(spec.depth * 100)
        self._yaw.setValue(spec.yaw_deg)
        self._use_session.setChecked(spec.height is None)
        self._height.setValue(spec.effective_height(session_height))
        self._to_ceiling.setChecked(to_ceiling)
        for w in (*self._inputs, self._to_ceiling):
            w.blockSignals(False)
        x, y = spec.centre
        self._marker.setText(f"x {x:.2f}, y {y:.2f} m — " + (
            "seen" if seen else "not seen (kept where it was last seen)"))
        self._marker.setStyleSheet("" if seen else "color: #e67e22;")
        self._sync()

    def spec(self) -> PrimitiveSpec:
        return replace(
            self._spec,
            kind    = self._kind.currentData(),
            radius  = self._radius.value() / 100,
            width   = self._width.value() / 100,
            depth   = self._depth.value() / 100,
            yaw_deg = self._yaw.value(),
            height  = None if self._use_session.isChecked() else self._height.value(),
        )

    def _sync(self):
        box = self._kind.currentData() == BOX
        self._form.setRowVisible(self._radius, not box)
        for w in (self._width, self._depth, self._yaw):
            self._form.setRowVisible(w, box)
        ceiling = self._to_ceiling.isChecked()
        self._use_session.setEnabled(not ceiling)
        self._height.setEnabled(not ceiling and not self._use_session.isChecked())
        if self._use_session.isChecked():
            self._height.blockSignals(True)
            self._height.setValue(self._session_height)
            self._height.blockSignals(False)

    def _changed(self, *_):
        if self._spec is None:
            return
        self._sync()
        self.spec_changed.emit(self.spec())

    def _ceiling_toggled(self, on: bool):
        self._sync()
        self.ceiling_changed.emit(on)
