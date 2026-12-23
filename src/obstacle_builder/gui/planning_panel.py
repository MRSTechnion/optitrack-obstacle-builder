"""
Path planning panel — the start, the goal and points of interest (planning.py).

Each of Start and Goal shows where it comes from — tracked (a rigid body
named Start / Goal in Motive), placed (clicked on the floor here), on a
marker (a loose marker's guide, Properties → Start / Goal), or none — and
its x, y, z. Place → click on the floor; a placed point can be edited (on a
marker: z only, x and y follow the marker) and wins over a tracked one;
Clear removes it (back to the tracked one).

Points of interest (POIs): each one's name, where it comes from (tracked: a
rigid body named POI_<name>; on a marker: a loose marker, Properties → POI)
and where it is. One on a marker can be renamed, and cleared; a tracked one
is renamed in Motive. "POI markers" shows the loose markers that can only
be points (on an object or above the floor) in the 3D view.

Signals:
    place_requested(key: str)
    clear_requested(key: str)
    position_edited(key: str, position: tuple)
    poi_renamed(old: str, new: str)
    poi_cleared(name: str)
    poi_markers_toggled(on: bool)
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..planning import (
    COLOURS,
    LABELS,
    MARKER,
    PLACED,
    POI_COLOUR,
    POINTS,
    TRACKED,
    PlanningPoint,
)

_NO_POIS = ("None. Click a marker in the 3D view → POI, or name a rigid body "
            "POI_<name> in Motive.")


class PlanningPanel(QWidget):

    place_requested = pyqtSignal(str)
    clear_requested = pyqtSignal(str)
    position_edited = pyqtSignal(str, tuple)
    poi_renamed     = pyqtSignal(str, str)
    poi_cleared     = pyqtSignal(str)
    poi_markers_toggled = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 0, 0, 0)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(grid)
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

        head = QHBoxLayout()
        head.setContentsMargins(0, 6, 0, 0)
        head.addWidget(QLabel(f"<b style='color:{POI_COLOUR}'>●</b> Points of interest"),
                       stretch=1)
        self.chk_markers = QCheckBox("POI markers")
        self.chk_markers.setChecked(True)
        self.chk_markers.setToolTip(
            "Show the loose markers on an object or above the floor in the 3D view\n"
            "(not near a rigid body's own markers). They can only be a start, goal\n"
            "or POI — not a guide for walls, cylinders or boxes.")
        self.chk_markers.toggled.connect(self.poi_markers_toggled)
        head.addWidget(self.chk_markers)
        outer.addLayout(head)
        self._no_pois = QLabel(_NO_POIS)
        self._no_pois.setWordWrap(True)
        self._no_pois.setStyleSheet("color: gray;")
        outer.addWidget(self._no_pois)
        self._poi_grid = QGridLayout()
        self._poi_grid.setContentsMargins(0, 0, 0, 0)
        self._poi_grid.setVerticalSpacing(2)
        self._poi_grid.setColumnStretch(0, 1)
        outer.addLayout(self._poi_grid)
        self._poi_rows: list[dict] = []
        self._poi_layout: list[tuple] = []        # (name, source) per row, as built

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

    def show_pois(self, pois: dict[str, PlanningPoint], editable: bool = True):
        """Show the points of interest (name → point); rows are rebuilt only when they change."""
        layout = [(name, p.source) for name, p in pois.items()]
        if layout != self._poi_layout or any(r["editable"] != editable for r in self._poi_rows):
            self._build_poi_rows(layout, editable)
        self._no_pois.setVisible(not pois)
        for row, (name, point) in zip(self._poi_rows, pois.items(), strict=True):
            edit = row["name"]
            if not (edit.hasFocus() and edit.isModified()):    # not while it is typed in
                edit.setText(name)
                edit.setModified(False)
            x, y, z = point.position
            row["where"].setText(f"x {x:.2f}   y {y:.2f}   z {z:.2f} m")

    def _build_poi_rows(self, layout: list[tuple], editable: bool):
        while self._poi_grid.count():
            item = self._poi_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self._poi_rows = []
        for r, (name, source) in enumerate(layout):
            marker = source == MARKER
            edit = QLineEdit(name)
            edit.setReadOnly(not (marker and editable))
            edit.setToolTip("Its name: press Enter to rename it" if marker else
                            "A rigid body named POI_<name> in Motive (rename it there)")
            edit.editingFinished.connect(lambda e=edit, old=name: self._renamed(e, old))
            status = QLabel("on a marker" if marker else "tracked")
            status.setStyleSheet("color: gray;")
            clear = QPushButton("Clear")
            clear.setToolTip("Remove this POI (its marker can be used again)")
            clear.setEnabled(marker and editable)
            clear.clicked.connect(lambda _c=False, n=name: self.poi_cleared.emit(n))
            where = QLabel()
            where.setStyleSheet("color: gray;")
            self._poi_grid.addWidget(edit, 2 * r, 0)
            self._poi_grid.addWidget(status, 2 * r, 1)
            self._poi_grid.addWidget(clear, 2 * r, 2)
            self._poi_grid.addWidget(where, 2 * r + 1, 0, 1, 3)
            clear.setVisible(marker)                  # (once in the panel)
            self._poi_rows.append({"name": edit, "where": where, "editable": editable})
        self._poi_layout = list(layout)

    def _renamed(self, edit: QLineEdit, old: str):
        if edit.isReadOnly() or not edit.isModified():
            return
        edit.setModified(False)
        new = edit.text().strip()
        if new != old:
            self.poi_renamed.emit(old, new)
        else:
            edit.setText(old)

    def _edited(self, key: str):
        self.position_edited.emit(key, tuple(s.value() for s in self._rows[key]["spins"]))
