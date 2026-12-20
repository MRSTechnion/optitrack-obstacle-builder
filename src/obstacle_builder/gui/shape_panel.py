"""
Shape panel — how the selected obstacle is built from its markers.

    Solid    : the convex hull of the markers (default)
    Frame    : a gate, hoop, arch or window — bars along the markers' outline,
               the opening left empty (geometry.hull.build_frame)
    Tunnel   : walls around a passage right through it — markers at the
               corners of both ends; which way it goes is chosen among the
               directions the markers allow, longest first (build_tunnel)
    Extruded : an outline on the floor (a marker at each corner of the
               cross-section), straight up to a height — the session's
               (Obstacles → Extrude height) or its own (build_extruded)

Only the rows of the chosen shape are shown. Sits under the obstacle
table, so the 3D view stays visible; every change is applied at once
(spec_changed).

ExtendPanel: for several obstacles selected at once — only Extend to floor
and Extend to ceiling (ticked, unticked or mixed).

Signals:
    spec_changed(spec: FrameSpec | TunnelSpec | ExtrudeSpec | SOLID)
    ceiling_changed(on: bool)            — extend its top to the ceiling
    floor_changed(on: bool)              — extend its bottom to the floor
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QRadioButton,
    QWidget,
)

from ..geometry.hull import (
    DEFAULT_EXTRUDE_HEIGHT_M,
    SOLID,
    ExtrudeSpec,
    FrameSpec,
    TunnelSpec,
)
from ..geometry.virtual import ON_FLOOR_M

_CEILING_TIP = ("Raise it up to the ceiling (Room boundary → Ceiling), so planners\n"
                "cannot pass over it. A gate keeps its opening: a standing gate is\n"
                "closed above its top bar, a lying one gets a chimney up from its rim.")
_FLOOR_TIP = ("Lower it down to the floor, so it does not float (markers have some\n"
              f"height). On by default when its lowest marker is within {ON_FLOOR_M * 100:.0f} cm\n"
              "of the floor (auto). A gate keeps its opening: a standing gate gets\n"
              "legs below its bottom bar, a lying one a skirt down from its rim.")
_THROUGH_TIP = ("Which way the passage goes: the tunnel's length along that\n"
                "direction, the walls around the other two. Longest first.")


class ShapePanel(QWidget):

    spec_changed    = pyqtSignal(object)    # FrameSpec | TunnelSpec | ExtrudeSpec | SOLID
    ceiling_changed = pyqtSignal(bool)
    floor_changed   = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._form = form = QFormLayout(self)
        form.setContentsMargins(8, 0, 0, 4)
        self._horizontal = False
        self._session_height = DEFAULT_EXTRUDE_HEIGHT_M

        kind = QHBoxLayout()
        self._solid = QRadioButton("Solid")
        self._frame = QRadioButton("Frame")
        self._tunnel = QRadioButton("Tunnel")
        self._extruded = QRadioButton("Extruded")
        self._solid.setToolTip("The space enclosed by the markers (convex hull)")
        self._frame.setToolTip(
            "A gate, hoop, arch or window: bars along the markers' outline,\n"
            "the opening left empty. Markers on the inner edge of the opening,\n"
            "one at each corner, in one plane.")
        self._tunnel.setToolTip(
            "Walls around a passage right through it. A marker at each corner\n"
            "of both ends (a box: 8), on the inner edge of the openings, each\n"
            "with a partner at the other end. The cross-section is convex.")
        self._extruded.setToolTip(
            "An outline on the floor, straight up to a height: a marker at\n"
            "each corner of the cross-section (the markers' heights are\n"
            "ignored). The outline is convex — split an L shape into\n"
            "several rigid bodies.")
        group = QButtonGroup(self)
        for b in (self._solid, self._frame, self._tunnel, self._extruded):
            group.addButton(b)
            kind.addWidget(b)
        self._solid.setChecked(True)
        kind.addStretch()
        form.addRow(kind)

        self._to_ceiling = QCheckBox("Extend to ceiling")
        self._to_ceiling.setToolTip(_CEILING_TIP)
        self._to_ceiling.toggled.connect(self._ceiling_toggled)
        self._to_floor = QCheckBox("Extend to floor")
        self._to_floor.setToolTip(_FLOOR_TIP)
        self._to_floor.toggled.connect(self.floor_changed.emit)
        extend = QHBoxLayout()
        extend.setContentsMargins(0, 0, 0, 0)
        extend.addWidget(self._to_floor)
        extend.addWidget(self._to_ceiling)
        extend.addStretch()
        self._extend_row = QWidget()
        self._extend_row.setLayout(extend)
        form.addRow(self._extend_row)

        # Extruded: its height, or the session's
        self._height = QDoubleSpinBox()
        self._height.setRange(0.01, 20.0)
        self._height.setDecimals(2)
        self._height.setSingleStep(0.1)
        self._height.setSuffix(" m")
        self._height.setValue(DEFAULT_EXTRUDE_HEIGHT_M)
        self._height.setToolTip("From the floor up")
        self._use_session = QCheckBox("Session")
        self._use_session.setChecked(True)
        self._use_session.setToolTip("Use the session's height (Obstacles → Extrude height)")
        height = QHBoxLayout()
        height.addWidget(self._height, stretch=1)
        height.addWidget(self._use_session)
        self._height_row = QWidget()
        self._height_row.setLayout(height)
        height.setContentsMargins(0, 0, 0, 0)
        form.addRow("Height:", self._height_row)

        default = FrameSpec()
        self._width = self._cm_spin(default.width, "Bar size in the frame's plane, outwards "
                                                   "from the markers (the opening's edge)")
        self._depth = self._cm_spin(default.depth, "Bar size across the frame's plane")
        form.addRow("Width:", self._width)
        form.addRow("Depth:", self._depth)

        self._markers_on = QComboBox()
        self._markers_on.addItem("Bar centre", False)
        self._markers_on.addItem("Bar face", True)
        self._markers_on.setToolTip(
            "Across the frame's plane:\n"
            "Bar centre: the depth is centred on the markers.\n"
            "Bar face: the markers are on the front or back of the bars,\n"
            "and the depth extends from them to one side.")
        form.addRow("Markers on:", self._markers_on)

        self._flip = QCheckBox("Flip side")
        self._flip.setToolTip("Extend the depth to the other side of the markers")
        self._open = QCheckBox("Open bottom")
        self._open.setToolTip("Leave out the lowest side, e.g. a gate whose legs stand on the floor")
        checks = QHBoxLayout()
        checks.addWidget(self._flip)
        checks.addWidget(self._open)
        checks.addStretch()
        self._checks_row = QWidget()
        self._checks_row.setLayout(checks)
        checks.setContentsMargins(0, 0, 0, 0)
        form.addRow(self._checks_row)

        # Tunnel: which way through, wall thickness, open bottom
        tunnel = TunnelSpec()
        self._through = QComboBox()
        self._through.setToolTip(_THROUGH_TIP)
        self._thickness = self._cm_spin(tunnel.thickness, "Wall thickness, outwards from the "
                                                          "markers (the passage's edge)")
        self._tunnel_open = QCheckBox("Open bottom")
        form.addRow("Through:", self._through)
        form.addRow("Walls:", self._thickness)
        form.addRow(self._tunnel_open)

        self._frame_widgets = (self._width, self._depth, self._markers_on, self._flip, self._open)
        self._tunnel_widgets = (self._through, self._thickness, self._tunnel_open)
        self._inputs = (self._solid, self._frame, self._tunnel, self._extruded,
                        *self._frame_widgets, *self._tunnel_widgets,
                        self._height, self._use_session)
        self._sync()
        for w in (self._frame, self._tunnel, self._extruded, self._flip, self._open,
                  self._tunnel_open, self._use_session):
            w.toggled.connect(self._changed)
        for spin in (self._width, self._depth, self._height, self._thickness):
            spin.valueChanged.connect(self._changed)
        self._markers_on.currentIndexChanged.connect(self._changed)
        self._through.currentIndexChanged.connect(self._changed)

    @staticmethod
    def _cm_spin(metres: float, tip: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.5, 100.0)
        spin.setDecimals(1)
        spin.setSingleStep(0.5)
        spin.setSuffix(" cm")
        spin.setValue(metres * 100)
        spin.setToolTip(tip)
        return spin

    def show_spec(self, spec, to_ceiling: bool = False, horizontal: bool = False,
                  session_height: float = DEFAULT_EXTRUDE_HEIGHT_M,
                  to_floor: bool = False, floor_auto: bool = False,
                  directions: list[float] = ()):
        """
        Show an obstacle's shape (no signals): a FrameSpec, a TunnelSpec, an
        ExtrudeSpec, or SOLID / None. The other shapes keep their last values.
        horizontal: a flat frame (or a vertical tunnel) — no bottom to leave open.
        directions: the lengths (m) a tunnel through its markers can have,
        longest first (geometry.hull.tunnel_directions) — empty if none.
        session_height: shown for an outline that uses the session's height.
        floor_auto: to_floor is the default (not chosen) — says "(auto)".
        """
        self._horizontal = horizontal
        self._session_height = session_height
        self._to_ceiling.blockSignals(True)
        self._to_ceiling.setChecked(to_ceiling)
        self._to_ceiling.blockSignals(False)
        self._to_floor.blockSignals(True)
        self._to_floor.setChecked(to_floor)
        self._to_floor.setText("Extend to floor (auto)" if floor_auto else "Extend to floor")
        self._to_floor.blockSignals(False)
        for w in self._inputs:
            w.blockSignals(True)
        self._through.clear()
        for i, length in enumerate(directions):
            tag = " (longest)" if i == 0 and len(directions) > 1 else ""
            self._through.addItem(f"{length:.2f} m{tag}")
        if isinstance(spec, TunnelSpec):
            self._tunnel.setChecked(True)
            self._through.setCurrentIndex(min(spec.through, len(directions) - 1))
            self._thickness.setValue(spec.thickness * 100)
            self._tunnel_open.setChecked(spec.open_bottom)
        elif isinstance(spec, FrameSpec):
            self._frame.setChecked(True)
            self._width.setValue(spec.width * 100)
            self._depth.setValue(spec.depth * 100)
            self._markers_on.setCurrentIndex(1 if spec.on_edge else 0)
            self._flip.setChecked(spec.flip)
            self._open.setChecked(spec.open_bottom)
        elif isinstance(spec, ExtrudeSpec):
            self._extruded.setChecked(True)
            self._use_session.setChecked(spec.height is None)
            self._height.setValue(spec.effective_height(session_height))
        else:
            self._solid.setChecked(True)
        for w in self._inputs:
            w.blockSignals(False)
        self._sync()

    def spec(self):
        """The shape currently chosen: FrameSpec, TunnelSpec, ExtrudeSpec or SOLID."""
        if self._tunnel.isChecked():
            return TunnelSpec(
                through     = max(self._through.currentIndex(), 0),
                thickness   = self._thickness.value() / 100,
                open_bottom = self._tunnel_open.isChecked(),
            )
        if self._extruded.isChecked():
            return ExtrudeSpec(None if self._use_session.isChecked() else self._height.value())
        if not self._frame.isChecked():
            return SOLID
        return FrameSpec(
            width       = self._width.value() / 100,
            depth       = self._depth.value() / 100,
            on_edge     = bool(self._markers_on.currentData()),
            flip        = self._flip.isChecked(),
            open_bottom = self._open.isChecked(),
        )

    def _sync(self):
        """Show the rows of the chosen shape; enable what applies."""
        frame, extruded = self._frame.isChecked(), self._extruded.isChecked()
        tunnel = self._tunnel.isChecked()
        for w in (self._width, self._depth, self._markers_on, self._checks_row):
            self._form.setRowVisible(w, frame)
        for w in self._tunnel_widgets:
            self._form.setRowVisible(w, tunnel)
        self._through.setEnabled(self._through.count() > 1)
        self._through.setToolTip(_THROUGH_TIP if self._through.count() else
                                 "The markers do not pair up into two ends: a marker at\n"
                                 "each corner of both ends, each with a partner")
        self._tunnel_open.setEnabled(not self._horizontal)
        self._tunnel_open.setToolTip(
            "A vertical tunnel has no bottom wall" if self._horizontal else
            "Leave out the lowest wall, e.g. for a ground robot")
        self._form.setRowVisible(self._height_row, extruded)
        self._to_floor.setVisible(not extruded)                # an outline starts on the floor
        self._flip.setEnabled(bool(self._markers_on.currentData()))
        self._open.setEnabled(not self._horizontal)
        self._open.setToolTip("A horizontal frame has no bottom side" if self._horizontal else
                              "Leave out the lowest side, e.g. a gate whose legs stand on the floor")
        self._use_session.setEnabled(not self._to_ceiling.isChecked())
        self._height.setEnabled(not self._use_session.isChecked()
                                and not self._to_ceiling.isChecked())
        if self._use_session.isChecked():
            self._height.blockSignals(True)
            self._height.setValue(self._session_height)
            self._height.blockSignals(False)

    def _ceiling_toggled(self, on: bool):
        self._sync()
        self.ceiling_changed.emit(on)

    def _changed(self, *_):
        self._sync()
        self.spec_changed.emit(self.spec())


class ExtendPanel(QWidget):
    """Several obstacles selected: extend them all to the floor / ceiling."""

    ceiling_changed = pyqtSignal(bool)
    floor_changed   = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 0, 0, 4)
        self._to_floor = QCheckBox("Extend to floor")
        self._to_floor.setToolTip(_FLOOR_TIP)
        self._to_ceiling = QCheckBox("Extend to ceiling")
        self._to_ceiling.setToolTip(_CEILING_TIP)
        for box, signal in ((self._to_floor, self.floor_changed),
                            (self._to_ceiling, self.ceiling_changed)):
            box.clicked.connect(lambda _c=False, b=box, s=signal: self._clicked(b, s))
            row.addWidget(box)
        row.addStretch()

    def show_states(self, floor: list[bool], ceiling: list[bool]):
        """
        Each obstacle's to-floor / to-ceiling (no signals); mixed shows as
        partly ticked. An empty `floor` (none can be lowered) disables it.
        """
        for box, states in ((self._to_floor, floor), (self._to_ceiling, ceiling)):
            box.blockSignals(True)
            box.setTristate(len(set(states)) > 1)
            box.setCheckState(Qt.CheckState.PartiallyChecked if len(set(states)) > 1 else
                              Qt.CheckState.Checked if any(states) else Qt.CheckState.Unchecked)
            box.setEnabled(bool(states))
            box.blockSignals(False)

    @staticmethod
    def _clicked(box: QCheckBox, signal):
        on = box.checkState() != Qt.CheckState.Unchecked     # mixed → all on
        box.setTristate(False)
        box.setChecked(on)
        signal.emit(on)
