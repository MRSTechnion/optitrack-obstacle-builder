"""
Path planning panel — the start and goal (planning.py).

Each of Start and Goal shows where it comes from — tracked (a rigid body
named Start / Goal in Motive), placed (clicked on the floor here), on a
marker (a loose marker's guide, Properties → Start / Goal), or none — and
its x, y, z. Place → click on the floor; a placed point can be edited (on a
marker: z only, x and y follow the marker) and wins over a tracked one;
Clear removes it (back to the tracked one).

Signals:
    place_requested(key: str)
    clear_requested(key: str)
    position_edited(key: str, position: tuple)
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from ..planning import COLOURS, LABELS, MARKER, PLACED, POINTS, TRACKED, PlanningPoint


class PlanningPanel(QWidget):

    place_requested = pyqtSignal(str)
    clear_requested = pyqtSignal(str)
    position_edited = pyqtSignal(str, tuple)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(8, 0, 0, 0)
        grid.setVerticalSpacing(2)
        self._rows: dict[str, dict] = {}
        for r, key in enumerate(POINTS):
            title = QLabel(f"<b style='color:{COLOURS[key]}'>●</b> {LABELS[key]}")
            status = QLabel()
            status.setStyleSheet("color: gray;")
            place = QPushButton("Place")
            place.setToolTip(f"Click on the floor in the 3D view to place the {LABELS[key].lower()}")
            place.clicked.connect(lambda _c=False, k=key: self.place_requested.emit(k))
            clear = QPushButton("Clear")
            clear.setToolTip("Remove the placed point (a tracked one is used again)")
            clear.clicked.connect(lambda _c=False, k=key: self.clear_requested.emit(k))
            spins = []
            xyz = QHBoxLayout()
            for axis in "xyz":
                s = QDoubleSpinBox()
                s.setRange(-100, 100)
                s.setDecimals(2)
                s.setSingleStep(0.05)
                s.setSuffix(" m")
                s.setToolTip(f"{axis} (world). Edit a placed point; a tracked one follows Motive.")
                s.valueChanged.connect(lambda _v, k=key: self._edited(k))
                xyz.addWidget(QLabel(axis))
                xyz.addWidget(s, stretch=1)
                spins.append(s)
            grid.addWidget(title, 2 * r, 0)
            grid.addWidget(status, 2 * r, 1)
            grid.addWidget(place, 2 * r, 2)
            grid.addWidget(clear, 2 * r, 3)
            grid.addLayout(xyz, 2 * r + 1, 0, 1, 4)
            self._rows[key] = {"status": status, "place": place, "clear": clear, "spins": spins}
        grid.setColumnStretch(1, 1)

    def show_points(self, points: dict[str, PlanningPoint], editable: bool = True):
        """Show the start and goal (no position_edited)."""
        for key, row in self._rows.items():
            point = points.get(key)
            source = point.source if point else None
            row["status"].setText({TRACKED: "tracked", PLACED: "placed",
                                   MARKER: "on a marker"}.get(source, "none"))
            row["status"].setToolTip(
                {TRACKED: f"A rigid body named {LABELS[key]} in Motive",
                 PLACED: "Placed here (wins over a tracked one)",
                 MARKER: "On a loose marker: follows it (wins over a tracked one)"}.get(
                    source, f"Not streamed (no rigid body named {LABELS[key]}) and not placed"))
            for axis, spin, v in zip("xyz", row["spins"], point.position if point else (0, 0, 0),
                                     strict=True):
                spin.blockSignals(True)
                spin.setValue(v)
                spin.blockSignals(False)
                spin.setEnabled(editable and (source == PLACED or (source == MARKER and axis == "z")))
            row["place"].setEnabled(editable)
            row["clear"].setEnabled(editable and source in (PLACED, MARKER))

    def _edited(self, key: str):
        self.position_edited.emit(key, tuple(s.value() for s in self._rows[key]["spins"]))
