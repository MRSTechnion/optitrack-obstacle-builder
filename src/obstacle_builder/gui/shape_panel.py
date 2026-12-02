"""
Shape panel — how the selected obstacle is built from its markers.

    Solid : the convex hull of the markers (default)
    Frame : a gate, hoop, arch or window — bars along the markers' outline,
            the opening left empty (geometry.hull.build_frame)

Sits under the obstacle table, so the 3D view stays visible; every change
is applied at once (spec_changed).

Signals:
    spec_changed(spec: FrameSpec | None) — None means Solid
    ceiling_changed(on: bool)            — Solid: extend its top to the ceiling
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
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

from ..geometry.hull import FrameSpec


class ShapePanel(QWidget):

    spec_changed    = pyqtSignal(object)    # FrameSpec | None
    ceiling_changed = pyqtSignal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        form = QFormLayout(self)
        form.setContentsMargins(8, 0, 0, 4)

        kind = QHBoxLayout()
        self._solid = QRadioButton("Solid")
        self._frame = QRadioButton("Frame")
        self._solid.setToolTip("The space enclosed by the markers (convex hull)")
        self._frame.setToolTip(
            "A gate, hoop, arch or window: bars along the markers' outline,\n"
            "the opening left empty. Markers on the inner edge of the opening,\n"
            "one at each corner, in one plane.")
        group = QButtonGroup(self)
        group.addButton(self._solid)
        group.addButton(self._frame)
        self._solid.setChecked(True)
        kind.addWidget(self._solid)
        kind.addWidget(self._frame)
        kind.addStretch()
        form.addRow(kind)

        self._to_ceiling = QCheckBox("Extend to ceiling")
        self._to_ceiling.setToolTip(
            "Raise it up to the ceiling (Room boundary → Ceiling), so planners\n"
            "cannot pass over it. A gate keeps its opening: a standing gate is\n"
            "closed above its top bar, a lying one gets a chimney up from its rim.")
        self._to_ceiling.toggled.connect(self.ceiling_changed)
        form.addRow(self._to_ceiling)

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
        form.addRow(checks)

        self._frame_widgets = (self._width, self._depth, self._markers_on, self._flip, self._open)
        self._sync_enabled()
        for w in (self._frame, self._flip, self._open):
            w.toggled.connect(self._changed)
        for spin in (self._width, self._depth):
            spin.valueChanged.connect(self._changed)
        self._markers_on.currentIndexChanged.connect(self._changed)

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

    def show_spec(self, spec: FrameSpec | None, to_ceiling: bool = False,
                  horizontal: bool = False):
        """
        Show an obstacle's shape (no signals). Solid keeps the last frame
        values. horizontal: a flat frame — it has no bottom to leave open.
        """
        self._horizontal = horizontal
        self._to_ceiling.blockSignals(True)
        self._to_ceiling.setChecked(to_ceiling)
        self._to_ceiling.blockSignals(False)
        widgets = (self._solid, self._frame, *self._frame_widgets)
        for w in widgets:
            w.blockSignals(True)
        (self._frame if spec else self._solid).setChecked(True)
        if spec:
            self._width.setValue(spec.width * 100)
            self._depth.setValue(spec.depth * 100)
            self._markers_on.setCurrentIndex(1 if spec.on_edge else 0)
            self._flip.setChecked(spec.flip)
            self._open.setChecked(spec.open_bottom)
        for w in widgets:
            w.blockSignals(False)
        self._sync_enabled()

    def spec(self) -> FrameSpec | None:
        """The shape currently chosen (None = Solid)."""
        if not self._frame.isChecked():
            return None
        return FrameSpec(
            width       = self._width.value() / 100,
            depth       = self._depth.value() / 100,
            on_edge     = bool(self._markers_on.currentData()),
            flip        = self._flip.isChecked(),
            open_bottom = self._open.isChecked(),
        )

    def _sync_enabled(self):
        for w in self._frame_widgets:
            w.setEnabled(self._frame.isChecked())
        self._flip.setEnabled(self._frame.isChecked() and bool(self._markers_on.currentData()))
        self._open.setEnabled(self._frame.isChecked() and not getattr(self, "_horizontal", False))
        self._open.setToolTip("A horizontal frame has no bottom side" if
                              getattr(self, "_horizontal", False) else
                              "Leave out the lowest side, e.g. a gate whose legs stand on the floor")

    def _changed(self, *_):
        self._sync_enabled()
        self.spec_changed.emit(self.spec())
