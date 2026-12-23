"""
Main application window.

Layout:
    ┌─────────────────────────────┬──────────────────┐
    │  Toolbar (connect / status) │                  │
    ├─────────────────────────────┤                  │
    │                             │   Sidebar        │
    │   3D Viewport               │   - Connection   │
    │   (viewport.py)             │   - Convention   │
    │                             │   - Boundary     │
    │                             │   - Obstacles    │
    │                             │   - Export       │
    └─────────────────────────────┴──────────────────┘

Reconstruct mode (File → Reconstruct setup…, while connected): a saved
session's obstacles are shown where they belong, each live obstacle green
when it is back in place and red when not; the sidebar's Reconstruct group
replaces Obstacles and Export.

The window owns:
  - NatNetConnection (or Mock) instance
  - The latest converted Frame
  - All geometry results (hulls, boundary)
  - All GUI state

Child widgets (Viewport, ObstacleTable) communicate back via signals.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QFile, QSettings, Qt, QThread, QTimer, QUrl, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QAction, QCloseEvent, QDesktopServices, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ..adapters import gazebo
from ..adapters import octomap as octomap_adapter
from ..colours import VIRTUAL_WALL_COLOUR, default_colour, to_rgb
from ..geometry.hull import (
    BOUNDARY_BODY_NAME,
    DEFAULT_EXTRUDE_HEIGHT_M,
    ExtrudeSpec,
    FrameSpec,
    TunnelSpec,
    build_all_hulls,
    build_boundary,
    build_hull,
    frame_is_horizontal,
    tunnel_directions,
)
from ..geometry.primitive import PrimitiveSpec, build_primitive
from ..geometry.transform import convert_frame
from ..geometry.virtual import (
    Opening,
    SlabSpec,
    WallSpec,
    build_box,
    extend_to_ceiling,
    extend_to_floor,
    stands_on_floor,
)
from ..loose_markers import FOLLOW_M, nearest, sort_markers
from ..natnet.client import DEFAULT_SERVER_IP, MockNatNetConnection, NatNetConnection
from ..natnet.types import Frame
from ..planning import COLOURS as PLANNING_COLOURS
from ..planning import (
    LABELS,
    MARKER,
    POI_COLOUR,
    is_reserved,
    planning_points,
    poi_points,
)
from ..reconstruct import (
    ANGLE_TOL_DEG,
    POSITION_TOL_M,
    State,
    check_placement,
    is_complete,
    marker_bodies,
    summary,
    targets_from_session,
)
from ..scene.scene_writer import build_session, export_session, load_session
from .collapsible import CollapsibleSection
from .colour_picker import ColourButton
from .doc_viewer import GUIDES, DocViewer, open_guide
from .export_dialog import ExportDialog, ExportOptions
from .obstacle_table import ObstacleTable
from .placement_table import STATUS_COLOURS, PlacementTable
from .planning_panel import PlanningPanel
from .primitive_panel import GuidePanel, PrimitivePanel
from .shape_panel import ExtendPanel, ShapePanel
from .viewport import Viewport3D
from .wall_panel import SlabPanel, WallPanel

logger = logging.getLogger(__name__)

RESOURCES = Path(__file__).parent / "resources"   # logo and icon


# ---------------------------------------------------------------------------
# Worker thread — NatNet connect + capture runs off the main thread
# so the GUI never freezes
# ---------------------------------------------------------------------------

class _PageStack(QWidget):
    """
    Pages, one shown at a time. Unlike QStackedWidget it is only as tall as
    the shown page (the others are hidden, so they take no room).
    """

    def __init__(self):
        super().__init__()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._current = None

    def addWidget(self, page: QWidget):
        self._layout.addWidget(page)
        page.setVisible(self._current is None)
        if self._current is None:
            self._current = page

    def currentWidget(self) -> QWidget | None:
        return self._current

    def setCurrentWidget(self, page: QWidget):
        for k in range(self._layout.count()):
            w = self._layout.itemAt(k).widget()
            w.setVisible(w is page)
        self._current = page


class _ConnectWorker(QThread):
    """
    Runs NatNetConnection.connect() and capture_frame() in a background
    thread. Emits signals back to the main window on completion.
    """
    connected    = pyqtSignal(bool, str)   # success, message
    frame_ready  = pyqtSignal(object)      # Frame object

    def __init__(self, client, parent=None):
        super().__init__(parent)
        self._client = client

    def run(self):
        ok = self._client.connect()
        if not ok:
            self.connected.emit(False, "Connection failed — check IP and Motive streaming.")
            return
        self.connected.emit(True, "Connected.")

        frame = self._client.capture_frame()
        if frame is None:
            self.connected.emit(False, "Connected but no frame received.")
            return
        self.frame_ready.emit(frame)


class _CaptureWorker(QThread):
    """Re-captures a fresh frame from an already-connected client."""
    frame_ready = pyqtSignal(object)
    failed      = pyqtSignal(str)

    def __init__(self, client, parent=None):
        super().__init__(parent)
        self._client = client

    def run(self):
        frame = self._client.capture_frame()
        if frame is None:
            self.failed.emit("Capture failed — no frame received.")
        else:
            self.frame_ready.emit(frame)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    # Emitted whenever geometry is rebuilt — Viewport subscribes to this
    geometry_updated = pyqtSignal()

    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.setWindowTitle("OptiTrack Obstacle Builder")
        self.setWindowIcon(QIcon(str(RESOURCES / "mrs_icon.png")))
        self.resize(1360, 860)
        # Remembered between runs: export folder and options, open sections
        self._settings = settings or QSettings("MRSTechnion", "optitrack-obstacle-builder")

        # --- State ----------------------------------------------------------
        self._client: NatNetConnection | MockNatNetConnection | None = None
        self._raw_frame:   Frame | None = None   # OptiTrack Y-up frame
        self._world_frame: Frame | None = None   # converted Z-up/Y-up frame
        self._hulls  = {}          # name → HullResult
        self._skipped_bodies: list[str] = []   # streamed bodies with no hull
        # Shapes chosen for obstacles: name → FrameSpec | TunnelSpec | ExtrudeSpec | SOLID
        # (others: a solid hull, or extruded if it is an outline on the floor)
        self._shapes: dict[str, FrameSpec | TunnelSpec | ExtrudeSpec | str] = {}
        self._walls: dict[str, WallSpec | SlabSpec] = {}   # walls and slabs drawn in the tool
        self._fixed_bodies: list = []             # stand-in rigid bodies (poses) of walls,
                                                  # cylinders and boxes
        # Loose markers (in no rigid body; loose_markers.py): the latest steady
        # ones, those shown as guides, the selected guide, and where each rigid
        # body's markers were last seen (a body that loses tracking shows its
        # markers as loose ones: they are not guides)
        self._loose: list[tuple] = []
        self._guides: list[tuple] = []
        self._poi_markers: list[tuple] = []       # on an object / above the floor: points only
        self._selected_guide: tuple | None = None
        self._body_markers: dict[str, np.ndarray] = {}
        # Cylinders / boxes placed on loose markers (name → PrimitiveSpec), and
        # whether each one's marker is seen now
        self._primitives: dict[str, PrimitiveSpec] = {}
        self._primitive_seen: dict[str, bool] = {}
        self._to_ceiling: set[str] = set()        # solid obstacles extended to the ceiling
        # Extended to the floor: chosen per obstacle (name → on), else the
        # default — on when it stands on the floor (name → on, per rebuild)
        self._to_floor: dict[str, bool] = {}
        self._floor_auto: dict[str, bool] = {}
        self._ceiling_from_user = False           # Ceiling edited (else: the cameras' height)
        self._drawing: str | None = None          # "wall" while drawing one
        # Start / goal for path planning: placed in the app (key → xyz), and
        # the current ones (placed, else tracked) — planning.PlanningPoint
        self._placed: dict[str, tuple] = {}
        self._on_marker: set[str] = set()         # placed keys on a loose marker (follow it)
        self._planning: dict = {}
        self._placing: str | None = None          # "start" / "goal" while placing one
        # Points of interest: on loose markers (name → xyz, follows the
        # marker), and the current ones (those + rigid bodies named POI_<name>)
        self._pois: dict[str, tuple] = {}
        self._poi_points: dict = {}
        self._colours: dict[str, str] = {}        # colours chosen in the app (name → #hex)
        self._selected_obstacle: str | None = None   # when exactly one is selected
        self._selection: list[str] = []             # all selected (Ctrl / Shift + click)
        self._boundary = None      # BoundaryResult or None
        # A saved session opened with File → Open session (read-only view)
        self._session = None       # LoadedSession or None
        self._z_up   = True        # current axis convention
        self._worker: QThread | None = None
        # Reconstruct mode: the saved session being rebuilt and its targets
        self._recon_session = None  # LoadedSession or None
        self._recon_targets = {}    # name → reconstruct.Target
        self._placements    = {}    # name → reconstruct.Placement (latest check)
        self._recon_extra_hulls = {}  # live obstacles not in the session: name → hull or None

        # --- Build UI -------------------------------------------------------
        self._build_ui()
        self._build_menu()
        self._update_ui_state()

        # Live-preview timer — updates viewport from latest_frame
        # while connected (10 Hz is plenty for a static scene tool)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(100)
        self._live_timer.timeout.connect(self._on_live_tick)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        """Assemble the main window layout."""
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Toolbar
        toolbar = self._build_toolbar()
        root_layout.addWidget(toolbar)

        # Main area: viewport + sidebar
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(2)

        self._viewport = Viewport3D(self)
        self._viewport.floor_path_picked.connect(self._on_floor_path)
        self._viewport.floor_pick_cancelled.connect(self._on_floor_pick_cancelled)
        self._viewport.floor_point_picked.connect(self._on_floor_point)
        self._viewport.guide_clicked.connect(self._on_guide_clicked)
        splitter.addWidget(self._viewport)

        sidebar = self._build_sidebar()
        splitter.addWidget(sidebar)

        splitter.setStretchFactor(0, 1)   # the 3D view takes any extra space
        splitter.setStretchFactor(1, 0)
        splitter.setCollapsible(1, False)
        splitter.setSizes([1000, 360])    # the sidebar can be dragged wider

        root_layout.addWidget(splitter, stretch=1)

        # Status bar
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status_label = QLabel("Not connected")
        self._status.addWidget(self._status_label)

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(44)
        bar.setObjectName("toolbar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(8)

        # Connection status indicator
        self._status_dot = QLabel("●")
        self._status_dot.setFixedWidth(16)
        self._status_dot.setStyleSheet("color: #c0392b; font-size: 14px;")

        self._connection_label = QLabel("Not connected")
        self._connection_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )

        # Server IP input
        ip_label = QLabel("OptiTrack IP:")
        self._ip_input = QLineEdit(DEFAULT_SERVER_IP)
        self._ip_input.setFixedWidth(130)
        self._ip_input.setPlaceholderText(f"e.g. {DEFAULT_SERVER_IP}")

        self._btn_connect    = QPushButton("Connect")
        self._btn_disconnect = QPushButton("Disconnect")
        self._btn_refresh    = QPushButton("Refresh")

        self._btn_connect.clicked.connect(self._on_connect)
        self._btn_disconnect.clicked.connect(self._on_disconnect)
        self._btn_refresh.clicked.connect(self._on_refresh)

        layout.addWidget(self._status_dot)
        layout.addWidget(self._connection_label)
        layout.addStretch()
        layout.addWidget(ip_label)
        layout.addWidget(self._ip_input)
        layout.addWidget(self._btn_connect)
        layout.addWidget(self._btn_disconnect)
        layout.addWidget(self._btn_refresh)

        return bar

    def _build_sidebar(self) -> QWidget:
        """
        Collapsible sections in a scrolling panel (like Blender's Properties
        editor), with the Export button pinned below them.
        """
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self._convention_group = self._build_convention_group()
        layout.addWidget(self._convention_group)
        # Everything is Z-up (Motive already streams Z-up). The Y-up export
        # option is hidden, not removed: setVisible(True) brings it back.
        # Note: the boundary is built assuming Z-up, so re-enabling Y-up
        # would need build_boundary() to handle it first.
        self._convention_group.setVisible(False)

        self._boundary_group = self._build_boundary_group()
        self._boundary_section = self._section("Room boundary", "boundary", self._boundary_group)
        layout.addWidget(self._boundary_section)

        self._obstacle_table = ObstacleTable(self)
        self._obstacle_table.names_elsewhere = lambda: (
            set(self._pois) | set(self._poi_points) | set(LABELS.values()))
        self._obstacle_table.setMinimumHeight(170)
        self._obstacle_table.selection_changed.connect(self._on_obstacles_selected)
        self._obstacle_table.name_changed.connect(self._on_obstacle_renamed)
        self._obstacle_table.delete_pressed.connect(self._delete_selected_walls)
        self._btn_wall = QPushButton("+ Wall")
        self._btn_wall.setCheckable(True)
        self._btn_wall.setToolTip(
            "Draw a virtual wall: click its points on the floor in the 3D view;\n"
            "double-click or Enter to finish, click the first point to close it\n"
            "(Shift: straight along x or y; Backspace: undo a point; Esc: cancel).\n"
            "Solid for planners and simulators; a gate in it cuts a hole. Make it\n"
            "flat (thicker than it is tall, not to the ceiling) for a plate around\n"
            "a horizontal gate.")
        self._btn_wall.toggled.connect(lambda on: self._on_draw_button("wall", on))
        self._btn_clear_walls = QPushButton("Clear walls")
        self._btn_clear_walls.setToolTip("Delete every wall drawn here (asks first)")
        self._btn_clear_walls.clicked.connect(self._on_clear_walls)
        obstacles = QWidget()
        obs_layout = QVBoxLayout(obstacles)
        obs_layout.setContentsMargins(0, 0, 0, 0)
        self._extrude_spin = QDoubleSpinBox()
        self._extrude_spin.setRange(0.01, 20.0)
        self._extrude_spin.setDecimals(2)
        self._extrude_spin.setSingleStep(0.1)
        self._extrude_spin.setSuffix(" m")
        self._extrude_spin.setValue(DEFAULT_EXTRUDE_HEIGHT_M)
        self._extrude_spin.setToolTip(
            "Height of obstacles drawn as outlines on the floor (markers at the\n"
            "corners of the cross-section; Properties → Extruded). Each can set\n"
            "its own under Properties.")
        self._extrude_spin.valueChanged.connect(lambda _v: self._rebuild_geometry())
        extrude_row = QHBoxLayout()
        extrude_row.addWidget(QLabel("Extrude height:"))
        extrude_row.addWidget(self._extrude_spin, stretch=1)
        self._chk_guides = QCheckBox("Guides")
        self._chk_guides.setChecked(True)
        self._chk_guides.setToolTip(
            "Show loose markers on the floor (in no rigid body, still for 1 s) in the\n"
            "3D view. Drawing a wall snaps to them; click one to place a cylinder or\n"
            "box on it. Guides are not exported.")
        self._chk_guides.toggled.connect(self._viewport.set_guides_visible)
        extrude_row.addWidget(self._chk_guides)
        obs_layout.addLayout(extrude_row)
        obs_layout.addWidget(self._obstacle_table, stretch=1)
        wall_row = QHBoxLayout()
        wall_row.addWidget(self._btn_wall, stretch=1)
        wall_row.addWidget(self._btn_clear_walls)
        obs_layout.addLayout(wall_row)
        self._obstacles_group = self._section("Obstacles", "obstacles", obstacles)
        layout.addWidget(self._obstacles_group, stretch=1)

        # The selected obstacle: its colour, and how it is built (solid /
        # frame) or, for a drawn wall, its size — applied live
        self._colour_button = ColourButton(self)
        self._colour_button.colour_changed.connect(self._on_colour_changed)
        self._shape_panel = ShapePanel(self)
        self._shape_panel.spec_changed.connect(self._on_shape_changed)
        self._shape_panel.ceiling_changed.connect(self._on_to_ceiling)
        self._shape_panel.floor_changed.connect(self._on_to_floor)
        self._extend_panel = ExtendPanel(self)
        self._extend_panel.ceiling_changed.connect(self._on_to_ceiling)
        self._extend_panel.floor_changed.connect(self._on_to_floor)
        self._wall_panel = WallPanel(self)
        self._slab_panel = SlabPanel(self)
        self._wall_panel.points_changed.connect(self._on_wall_points)
        self._wall_panel.field_changed.connect(self._on_wall_field)
        self._wall_panel.split_requested.connect(self._split_selected_wall)
        for panel in (self._wall_panel, self._slab_panel):
            panel.delete_requested.connect(self._delete_selected_walls)
        self._guide_panel = GuidePanel(self)
        self._guide_panel.make_requested.connect(self._on_make_primitive)
        self._guide_panel.point_requested.connect(self._on_guide_point)
        self._guide_panel.poi_requested.connect(self._on_guide_poi)
        self._primitive_panel = PrimitivePanel(self)
        self._primitive_panel.spec_changed.connect(self._on_primitive_changed)
        self._primitive_panel.ceiling_changed.connect(self._on_to_ceiling)
        self._primitive_panel.delete_requested.connect(self._delete_selected_walls)
        self._props_stack = _PageStack()
        for panel in (self._shape_panel, self._wall_panel, self._slab_panel,
                      self._guide_panel, self._primitive_panel, self._extend_panel):
            self._props_stack.addWidget(panel)
        props = QWidget()
        props_layout = QVBoxLayout(props)
        props_layout.setContentsMargins(8, 0, 0, 0)
        self._colour_row = QWidget()
        colour_row = QHBoxLayout(self._colour_row)
        colour_row.setContentsMargins(0, 0, 0, 0)
        colour_row.addWidget(QLabel("Colour:"))
        colour_row.addWidget(self._colour_button, stretch=1)
        props_layout.addWidget(self._colour_row)
        props_layout.addWidget(self._props_stack)
        self._properties = props
        self._props_hint = QLabel("Select an obstacle in the table\n(Ctrl / Shift + click: several).")
        self._props_hint.setStyleSheet("color: gray; padding: 4px 8px;")
        outer = QWidget()                               # the hint, or the selection's properties
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(self._props_hint)
        outer_layout.addWidget(props)
        props.setVisible(False)
        self._shape_section = self._section("Properties", "properties", outer)
        layout.addWidget(self._shape_section)

        # Start and goal for path planning (rigid bodies named Start / Goal,
        # or placed by clicking on the floor)
        self._planning_panel = PlanningPanel(self)
        self._planning_panel.place_requested.connect(self._on_place_point)
        self._planning_panel.clear_requested.connect(self._on_clear_point)
        self._planning_panel.position_edited.connect(self._on_point_edited)
        self._planning_panel.poi_renamed.connect(self._on_poi_renamed)
        self._planning_panel.poi_cleared.connect(self._on_poi_cleared)
        self._planning_panel.poi_markers_toggled.connect(self._viewport.set_poi_markers_visible)
        self._planning_section = self._section("Path planning", "planning", self._planning_panel)
        layout.addWidget(self._planning_section)

        # Shown instead of Obstacles + Shape while reconstructing
        self._recon_group = self._build_reconstruct_group()
        self._recon_group.setVisible(False)
        layout.addWidget(self._recon_group, stretch=1)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._btn_export = QPushButton("Export…")
        self._btn_export.setToolTip("Save the session: STLs (+ OBJs) + scene.json (File → Export scene…)")
        self._btn_export.setFixedHeight(36)
        font = self._btn_export.font()
        font.setBold(True)
        self._btn_export.setFont(font)
        self._btn_export.clicked.connect(self._on_export)

        sidebar = QWidget()
        sidebar.setMinimumWidth(330)
        outer = QVBoxLayout(sidebar)
        outer.setContentsMargins(0, 0, 0, 8)
        outer.addWidget(scroll, stretch=1)
        bottom = QHBoxLayout()
        bottom.setContentsMargins(8, 0, 8, 0)
        bottom.addWidget(self._btn_export)
        outer.addLayout(bottom)
        return sidebar

    def _section(self, title: str, key: str, content: QWidget) -> CollapsibleSection:
        """A collapsible sidebar section that remembers whether it was open."""
        expanded = self._settings.value(f"sidebar/{key}_expanded", True, type=bool)
        section = CollapsibleSection(title, content, expanded=expanded)
        section.toggled.connect(
            lambda on: self._settings.setValue(f"sidebar/{key}_expanded", on))
        return section

    def _build_convention_group(self) -> QGroupBox:
        group = QGroupBox("Coordinate frame")
        layout = QVBoxLayout(group)

        row = QHBoxLayout()
        row.addWidget(QLabel("Axis convention:"))
        self._radio_zup = QRadioButton("Z-up")
        self._radio_yup = QRadioButton("Y-up")
        self._radio_zup.setChecked(True)
        self._radio_zup.toggled.connect(self._on_convention_changed)
        row.addWidget(self._radio_zup)
        row.addWidget(self._radio_yup)
        layout.addLayout(row)

        return group

    def _build_boundary_group(self) -> QWidget:
        group = QWidget()
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 0, 0, 0)

        # Source selector
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Source:"))
        self._boundary_source = QComboBox()
        self._boundary_source.addItem("4 corner cameras", "corners")
        self._boundary_source.addItem("All cameras", "all")
        self._boundary_source.addItem("Interest area", "rigid_body")
        self._boundary_source.setToolTip(
            "4 corner cameras: rectangular room - floor spans the 4 corner cameras.\n"
            "All cameras: any layout (circular rig, fewer cameras) - floor is the\n"
            "outline of all cameras, with one edge (and wall) per outline segment.\n"
            f"Interest area: the outline of a rigid body named '{BOUNDARY_BODY_NAME}'\n"
            "in Motive, with markers on the floor at the area's corners.\n"
            "See README / docs for details."
        )
        self._boundary_source.currentIndexChanged.connect(
            lambda _i: self._rebuild_geometry()
        )
        source_row.addWidget(self._boundary_source)
        layout.addLayout(source_row)

        # Show boundary checkbox
        self._chk_show_boundary = QCheckBox("Show boundary in preview")
        self._chk_show_boundary.setChecked(True)
        self._chk_show_boundary.toggled.connect(self._on_boundary_display_changed)
        layout.addWidget(self._chk_show_boundary)

        # Ceiling: the room's height — boundary walls, drawn walls "to
        # ceiling" and obstacles "extended to ceiling" reach it
        ceiling_row = QHBoxLayout()
        ceiling_row.addWidget(QLabel("Ceiling:"))
        self._ceiling_spin = QDoubleSpinBox()
        self._ceiling_spin.setRange(0.5, 20.0)
        self._ceiling_spin.setValue(3.0)
        self._ceiling_spin.setSingleStep(0.1)
        self._ceiling_spin.setDecimals(2)
        self._ceiling_spin.setSuffix(" m")
        self._ceiling_spin.setToolTip(
            "Height of the room's ceiling. Starts at the corner cameras' height;\n"
            "boundary walls, walls 'to ceiling' and obstacles 'extended to ceiling'\n"
            "reach it.")
        self._ceiling_spin.valueChanged.connect(self._on_ceiling_edited)
        ceiling_row.addWidget(self._ceiling_spin, stretch=1)
        layout.addLayout(ceiling_row)

        # Wall extrusion (up to the ceiling)
        self._chk_walls = QCheckBox("Generate walls (up to the ceiling)")
        self._chk_walls.toggled.connect(self._on_walls_toggled)
        layout.addWidget(self._chk_walls)

        # Wall direction
        direction_row = QHBoxLayout()
        direction_row.addSpacing(20)
        self._radio_outward = QRadioButton("Outward")
        self._radio_inward  = QRadioButton("Inward")
        self._radio_outward.setChecked(True)
        self._radio_outward.setEnabled(False)
        self._radio_inward.setEnabled(False)
        # One toggled signal per switch is enough (both buttons fire); react
        # only to the one becoming checked.
        self._radio_inward.toggled.connect(lambda _c: self._rebuild_geometry())
        direction_row.addWidget(QLabel("Direction:"))
        direction_row.addWidget(self._radio_outward)
        direction_row.addWidget(self._radio_inward)
        layout.addLayout(direction_row)

        return group

    def _build_reconstruct_group(self) -> QGroupBox:
        group = QGroupBox("Reconstruct")
        layout = QVBoxLayout(group)

        self._recon_name = QLabel("")
        self._recon_name.setWordWrap(True)
        layout.addWidget(self._recon_name)

        tol_row = QHBoxLayout()
        tol_row.addWidget(QLabel("Within:"))
        self._recon_pos_tol = QDoubleSpinBox()
        self._recon_pos_tol.setRange(0.5, 50.0)
        self._recon_pos_tol.setDecimals(1)
        self._recon_pos_tol.setSingleStep(0.5)
        self._recon_pos_tol.setValue(POSITION_TOL_M * 100)
        self._recon_pos_tol.setSuffix(" cm")
        self._recon_angle_tol = QDoubleSpinBox()
        self._recon_angle_tol.setRange(0.5, 45.0)
        self._recon_angle_tol.setDecimals(1)
        self._recon_angle_tol.setSingleStep(0.5)
        self._recon_angle_tol.setValue(ANGLE_TOL_DEG)
        self._recon_angle_tol.setSuffix(" °")
        for spin in (self._recon_pos_tol, self._recon_angle_tol):
            spin.valueChanged.connect(lambda _v: self._update_reconstruction())
            tol_row.addWidget(spin)
        layout.addLayout(tol_row)

        self._placement_table = PlacementTable(self)
        self._placement_table.selection_changed.connect(self._on_obstacle_selected)
        layout.addWidget(self._placement_table, stretch=1)

        self._recon_summary = QLabel("")
        self._recon_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self._recon_summary.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 2)
        self._recon_summary.setFont(font)
        layout.addWidget(self._recon_summary)

        self._btn_recon_stop = QPushButton("Stop")
        self._btn_recon_stop.clicked.connect(self._stop_reconstruction)
        layout.addWidget(self._btn_recon_stop)
        return group

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        act_open = QAction("Open session…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.setStatusTip("View a previously exported session (scene.json + STLs)")
        act_open.triggered.connect(self._on_open_session)
        file_menu.addAction(act_open)

        self._act_reconstruct = QAction("Reconstruct setup…", self)
        self._act_reconstruct.setShortcut("Ctrl+R")
        self._act_reconstruct.setStatusTip(
            "Put a saved session's obstacles back in place: green = in place, red = not"
        )
        self._act_reconstruct.triggered.connect(self._on_reconstruct)
        file_menu.addAction(self._act_reconstruct)

        self._act_export = QAction("Export scene…", self)
        self._act_export.setShortcut("Ctrl+S")
        self._act_export.triggered.connect(self._on_export)
        file_menu.addAction(self._act_export)

        act_quit = QAction("Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        # Development aids — not needed for normal use
        dev_menu = menubar.addMenu("Dev")
        self._act_mock = QAction("Load mock scene", self)
        self._act_mock.setCheckable(True)
        self._act_mock.setStatusTip(
            "Toggle built-in sample data (3 obstacles, 4 cameras) to try the tool "
            "without OptiTrack. Not a saved session."
        )
        self._act_mock.toggled.connect(self._on_mock_toggled)
        dev_menu.addAction(self._act_mock)

        help_menu = menubar.addMenu("Help")
        self._doc_viewer = None
        for label, relative in GUIDES:
            act = QAction(label, self)
            act.triggered.connect(lambda _c=False, r=relative: self._open_guide(r))
            help_menu.addAction(act)
        help_menu.addSeparator()
        act_about = QAction("About", self)
        act_about.triggered.connect(self._on_about)
        help_menu.addAction(act_about)

    # ------------------------------------------------------------------
    # UI state management
    # ------------------------------------------------------------------

    def _update_ui_state(self):
        """Enable/disable widgets based on connection and data state."""
        mock        = isinstance(self._client, MockNatNetConnection)
        live        = self._client is not None and not mock
        viewing     = self._session is not None
        recon       = self._recon_session is not None
        has_hulls   = bool(self._hulls)
        worker_busy = self._worker is not None and self._worker.isRunning()

        # Connect also replaces a mock scene / opened session
        self._btn_connect.setEnabled(not live and not worker_busy)
        self._btn_disconnect.setEnabled(live or mock or viewing)
        self._btn_refresh.setEnabled(live and not worker_busy and not recon)
        self._ip_input.setEnabled(not live)
        # A saved session has no markers: nothing to recompute or re-export
        self._btn_export.setEnabled(has_hulls and not viewing and not recon)
        self._act_export.setEnabled(self._btn_export.isEnabled())
        self._convention_group.setEnabled(not viewing and not recon)
        self._boundary_group.setEnabled(not viewing and not recon)
        # Reconstruct needs live poses (Motive, or the mock scene for testing)
        self._act_reconstruct.setEnabled((live or mock) and not worker_busy)
        self._obstacles_group.setVisible(not recon)
        self._btn_export.setVisible(not recon)
        self._recon_group.setVisible(recon)
        # Shape needs markers: a live or mock scene, not a saved session
        self._shape_section.setVisible(not recon)
        self._planning_section.setVisible(not recon)
        self._planning_panel.show_points(self._planning,
                                         editable=(live or mock) and not viewing and not recon)
        self._planning_panel.show_pois(self._poi_points,
                                       editable=(live or mock) and not viewing and not recon)
        # (also when its frame could not be built, to switch it back to solid)
        sel = self._selected_obstacle
        many = len(self._selection) > 1 and all(n in self._hulls for n in self._selection)
        guide = self._selected_guide is not None and not viewing and not recon
        editable = (sel in self._hulls or sel in self._shapes or sel in self._skipped_bodies
                    or sel in self._walls or sel in self._primitives or many or guide)
        shown = editable or (viewing and sel in self._hulls)   # a saved one: shown, read-only
        self._colour_row.setVisible(not guide)
        self._properties.setVisible(shown)
        self._props_hint.setVisible(not shown)
        self._properties.setEnabled(editable and not viewing and not recon)
        if not editable:
            self._shape_panel.show_spec(None)
            self._show_page(self._shape_panel)
        # Walls are drawn on a live (or mock) scene, like the obstacles
        self._btn_wall.setEnabled((live or mock) and not viewing and not recon)
        if not self._btn_wall.isEnabled() and self._btn_wall.isChecked():
            self._btn_wall.setChecked(False)
        self._btn_clear_walls.setEnabled(self._btn_wall.isEnabled() and bool(self._walls))

        # Status dot colour: live green, mock amber, saved session blue
        colour = "#27ae60" if live else "#f39c12" if mock else "#2e86de" if viewing else "#c0392b"
        self._status_dot.setStyleSheet(f"color: {colour}; font-size: 14px;")

    def _set_status(self, message: str):
        self._status_label.setText(message)
        logger.info(message)

    # ------------------------------------------------------------------
    # Slots — toolbar buttons
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _on_connect(self):
        ip = self._ip_input.text().strip()
        if not ip:
            QMessageBox.warning(self, "Missing IP", "Enter the OptiTrack PC IP address.")
            return

        self._clear_scene()   # drop a mock scene / opened session first
        self._client = NatNetConnection(server_ip=ip)
        self._set_status(f"Connecting to {ip}…")
        self._start_worker(_ConnectWorker(self._client))

    @pyqtSlot()
    def _on_disconnect(self):
        self._clear_scene("Disconnected.")

    def _clear_scene(self, status: str | None = None):
        """
        Return to the empty state: disconnect any client (live or mock), close
        an opened session, clear the views, untick Dev → Load mock scene.
        """
        self._live_timer.stop()
        self._end_reconstruction()
        if self._client:
            self._client.disconnect()
            self._client = None
        self._raw_frame      = None
        self._world_frame    = None
        self._hulls          = {}
        self._skipped_bodies = []
        self._selected_obstacle = None
        self._selection      = []
        self._loose, self._guides, self._selected_guide = [], [], None
        self._poi_markers    = []
        self._body_markers   = {}
        self._planning       = {}
        self._poi_points     = {}
        self._boundary       = None
        self._session        = None
        self._obstacle_table.clear()
        self._viewport.clear()
        self._connection_label.setText("Not connected")
        self._act_mock.blockSignals(True)
        self._act_mock.setChecked(False)
        self._act_mock.blockSignals(False)
        if status:
            self._set_status(status)
        self._update_ui_state()

    @pyqtSlot()
    def _on_refresh(self):
        if not self._client:
            return
        self._set_status("Capturing fresh frame…")
        self._start_worker(_CaptureWorker(self._client))

    @pyqtSlot(bool)
    def _on_mock_toggled(self, checked: bool):
        """Dev → Load mock scene is a toggle: ticked = mock scene shown."""
        if checked:
            self._on_load_mock()
        else:
            self._clear_scene("Mock scene removed.")

    @pyqtSlot()
    def _on_load_mock(self):
        """Load the built-in mock scene (test fixture) for offline development."""
        self._clear_scene()
        fixture = Path(__file__).parents[3] / "tests" / "fixtures" / "sample_scene.json"
        if not fixture.exists():
            QMessageBox.warning(
                self, "Mock scene not found",
                f"Could not find:\n{fixture}"
            )
            self._update_ui_state()
            return
        self._client = MockNatNetConnection(str(fixture))
        self._client.connect()
        frame = self._client.capture_frame()
        if frame:
            self._on_frame_ready(frame)
            self._connection_label.setText("Mock scene loaded")
            self._status_dot.setStyleSheet("color: #f39c12; font-size: 14px;")  # amber
            self._set_status("Loaded mock scene (built-in sample data, offline).")
            self._act_mock.blockSignals(True)
            self._act_mock.setChecked(True)
            self._act_mock.blockSignals(False)
        self._update_ui_state()

    @pyqtSlot()
    def _on_open_session(self):
        """File → Open session: show a previously exported session (read-only)."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open session — choose its scene.json", str(Path.home()),
            "Session (scene.json);;JSON files (*.json)",
        )
        if path:
            self.open_session(Path(path))

    def open_session(self, path: Path) -> bool:
        """Load and display a saved session (directory or scene.json)."""
        try:
            session = load_session(path)
        except (OSError, ValueError) as e:
            logger.exception("Could not open session")
            QMessageBox.critical(self, "Could not open session", str(e))
            return False

        self._clear_scene()
        self._session = session
        self._hulls   = dict(session.hulls)
        self._fill_colours(self._hulls)
        self._planning = dict(session.planning)
        self._poi_points = dict(session.pois)
        self._show_pins(self._planning, self._poi_points)
        self._boundary = session.boundary
        self._obstacle_table.update_from_hulls(
            self._hulls, session.bodies, marker_counts=session.marker_counts,
        )
        self._viewport.update_scene(
            self._hulls,
            self._boundary,
            show_boundary = self._chk_show_boundary.isChecked(),
            bodies        = session.bodies,
            cameras       = self._boundary.corner_cameras if self._boundary else [],
        )
        name = session.session_dir.name
        self._connection_label.setText(f"Viewing session: {name}")
        n = len(self._hulls)
        note = ""
        if session.scene.get("convention") == "y_up":
            note = " — saved Y-up, shown as stored (preview assumes Z-up)"
        self._set_status(
            f"Opened {name} — {n} obstacle{'' if n == 1 else 's'} (read-only){note}"
        )
        self._update_ui_state()
        return True

    # ------------------------------------------------------------------
    # Reconstruct mode
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _on_reconstruct(self):
        """File → Reconstruct setup: choose the session to put back in place."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Reconstruct — choose the session's scene.json", str(Path.home()),
            "Session (scene.json);;JSON files (*.json)",
        )
        if path:
            self.start_reconstruction(Path(path))

    def start_reconstruction(self, path: Path) -> bool:
        """
        Show a saved session's obstacles where they belong and compare them
        with the live scene. Needs a connection (or the mock scene).
        """
        if self._client is None:
            QMessageBox.warning(self, "Not connected",
                                "Connect to Motive first: reconstruction compares live poses.")
            return False
        try:
            session = load_session(path)
        except (OSError, ValueError) as e:
            logger.exception("Could not open session")
            QMessageBox.critical(self, "Could not open session", str(e))
            return False

        self._recon_session = session
        self._recon_targets = targets_from_session(session)
        self._recon_extra_hulls = {}
        self._recon_name.setText(f"Session: {session.session_dir.name}")
        self._placement_table.clear_rows()
        self._viewport.set_selected(None)
        self._viewport.update_scene(
            dict(session.hulls), session.boundary,
            show_boundary = self._chk_show_boundary.isChecked(),
            cameras       = session.boundary.corner_cameras if session.boundary else [],
        )
        self._viewport.set_fixed_poses(          # drawn walls stay where they were
            [b for b in session.bodies if session.hulls[b.name].virtual])
        self._viewport.update_poses([])          # live poses come from the next update
        self._viewport.set_targets({
            name: (t.position, t.orientation) for name, t in self._recon_targets.items()
        })
        self._live_timer.start()                 # also for the mock scene
        self._update_ui_state()
        self._update_reconstruction()
        self._set_status(f"Reconstructing {session.session_dir.name}: "
                         f"{len(self._recon_targets)} obstacles")
        return True

    @pyqtSlot()
    def _stop_reconstruction(self):
        """Leave reconstruct mode and return to the live scene."""
        self._end_reconstruction()
        self._rebuild_geometry()
        if not isinstance(self._client, NatNetConnection):
            self._live_timer.stop()              # the mock scene has no live updates
        self._update_ui_state()
        self._set_status("Reconstruction stopped.")

    def _end_reconstruction(self):
        self._recon_session = None
        self._recon_targets = {}
        self._placements    = {}
        self._recon_extra_hulls = {}
        self._viewport.set_targets(None)
        self._viewport.set_pins({})
        self._placement_table.clear_rows()

    def _update_reconstruction(self):
        """Compare the latest live frame with the targets and update the views."""
        if self._recon_session is None or self._client is None:
            return
        latest = self._client.latest_frame
        world = convert_frame(latest) if latest is not None else None
        bodies = world.rigid_bodies if world is not None else []
        loose = [m.as_tuple() for m in world.loose_markers] if world is not None else []
        placements = check_placement(
            self._recon_targets, bodies,
            position_tol = self._recon_pos_tol.value() / 100.0,
            angle_tol    = self._recon_angle_tol.value(),
            loose        = loose,
        )
        self._add_extra_hulls(bodies, placements)
        tracked = [b for b in bodies if b.tracking_valid and (
                   b.name in self._recon_targets or self._recon_extra_hulls.get(b.name))]
        tracked += marker_bodies(self._recon_targets, placements, self._recon_session.bodies)
        self._viewport.update_poses(tracked)
        self._viewport.set_status_colours(
            {name: STATUS_COLOURS[p.state] for name, p in placements.items()})
        self._show_recon_pins(bodies, placements)
        self._placement_table.show_placements(placements)
        self._recon_summary.setText(summary(placements))
        done = is_complete(placements)
        self._recon_summary.setStyleSheet(f"color: {'#27ae60' if done else '#c0392b'};")
        self._placements = placements

    def _show_recon_pins(self, bodies: list, placements: dict):
        """Start / goal while reconstructing: where they belong (dashed) and where they are."""
        pins, guides = {}, []
        live = planning_points(bodies)
        for key, saved in self._recon_session.planning.items():
            name = LABELS[key]
            pins[f"{key}_target"] = (saved.position, to_rgb(PLANNING_COLOURS[key]), True)
            p = placements.get(name)
            now = None
            if saved.source == MARKER:                 # on a loose marker: where it is
                if p is not None and p.move is not None:
                    now = (saved.position[0] - p.move[0], saved.position[1] - p.move[1],
                           saved.position[2])
            elif key in live:
                now = live[key].position
            if now is not None and p is not None:
                pins[key] = (now, STATUS_COLOURS[p.state], False)
                guides.append((now, saved.position))
        live_pois = poi_points(bodies)
        for name, saved in self._recon_session.pois.items():
            pins[f"poi:{name}_target"] = (saved.position, to_rgb(POI_COLOUR), True)
            p = placements.get(name)
            now = None
            if saved.source == MARKER:
                if p is not None and p.move is not None:
                    now = tuple(np.subtract(saved.position, p.move))
            elif name in live_pois:
                now = live_pois[name].position
            if now is not None and p is not None:
                pins[f"poi:{name}"] = (now, STATUS_COLOURS[p.state], False)
                guides.append((now, saved.position))
        self._viewport.set_pins(pins, guides)

    def _add_extra_hulls(self, bodies: list, placements: dict):
        """
        Live obstacles that are not in the session have no saved shape: build
        each one's hull from its live markers, once, and add it to the view.
        """
        live = {b.name: b for b in bodies}
        new = [name for name, p in placements.items()
               if p.state is State.EXTRA and name not in self._recon_extra_hulls]
        if not new:
            return
        for name in new:
            self._recon_extra_hulls[name] = build_hull(live[name])   # None: no hull
        hulls = dict(self._recon_session.hulls)
        hulls.update({n: h for n, h in self._recon_extra_hulls.items() if h is not None})
        self._viewport.update_scene(
            hulls, self._recon_session.boundary,
            show_boundary = self._chk_show_boundary.isChecked(),
        )

    def _current_bodies(self) -> list:
        """Rigid bodies behind the current hulls (live/mock frame or session)."""
        if self._session is not None:
            return self._session.bodies
        frame_bodies = self._world_frame.rigid_bodies if self._world_frame else []
        return [*frame_bodies, *self._fixed_bodies]

    # ------------------------------------------------------------------
    # Worker management
    # ------------------------------------------------------------------

    def _start_worker(self, worker: QThread):
        self._worker = worker
        if isinstance(worker, _ConnectWorker):
            worker.connected.connect(self._on_connect_result)
            worker.frame_ready.connect(self._on_frame_ready)
        elif isinstance(worker, _CaptureWorker):
            worker.frame_ready.connect(self._on_frame_ready)
            worker.failed.connect(lambda msg: self._set_status(msg))
        worker.finished.connect(self._on_worker_finished)
        worker.start()
        self._update_ui_state()

    @pyqtSlot()
    def _on_worker_finished(self):
        self._worker = None
        self._update_ui_state()

    @pyqtSlot(bool, str)
    def _on_connect_result(self, success: bool, message: str):
        if success:
            self._connection_label.setText(
                f"Connected — {self._ip_input.text()}"
            )
            self._live_timer.start()
        else:
            self._client = None
            QMessageBox.critical(self, "Connection failed", message)
        self._set_status(message)
        self._update_ui_state()

    @pyqtSlot(object)
    def _on_frame_ready(self, frame: Frame):
        """
        Called when a new Frame arrives (from worker or mock).
        Converts coordinates, rebuilds geometry, updates all widgets.
        """
        self._raw_frame = frame

        # Convert to world frame
        z_up = self._radio_zup.isChecked()
        self._world_frame = convert_frame(frame, z_up=z_up)
        self._loose = [m.as_tuple() for m in self._world_frame.loose_markers]
        self._remember_body_markers(self._world_frame.rigid_bodies)

        # Rebuild geometry
        self._rebuild_geometry()

        # Count obstacles (bodies that produced a hull), not every streamed
        # body: the "boundary" body and untracked/degenerate bodies are not
        # obstacles.
        n = len(self._hulls)
        status = f"Frame #{frame.frame_number} — {n} obstacle{'' if n == 1 else 's'}"
        if self._skipped_bodies:
            status += f" (skipped: {', '.join(self._skipped_bodies)})"
        self._set_status(status)

    # ------------------------------------------------------------------
    # Geometry pipeline
    # ------------------------------------------------------------------

    def _rebuild_geometry(self):
        """
        Re-run hull and boundary computation from the current world frame.
        Called after a new frame arrives or convention changes.
        """
        if self._world_frame is None:
            return

        # The "boundary" rigid body marks an interest area, never an obstacle
        # (see marker_placement_guide.md).
        boundary_body = next(
            (b for b in self._world_frame.rigid_bodies
             if b.name.lower() == BOUNDARY_BODY_NAME),
            None,
        )
        # Start / goal (rigid bodies named so) are points, not obstacles either
        obstacle_bodies = [
            b for b in self._world_frame.rigid_bodies
            if b is not boundary_body and not is_reserved(b.name)
        ]
        self._follow_points()
        self._planning = planning_points(self._world_frame.rigid_bodies, self._placed,
                                         self._on_marker)
        self._poi_points = poi_points(self._world_frame.rigid_bodies, self._pois)
        self._show_pins(self._planning, self._poi_points)

        self._hulls = build_all_hulls(obstacle_bodies, self._shapes, self._extrude_spin.value())
        # Bodies that could not become obstacles (untracked, too few markers…)
        self._skipped_bodies = [b.name for b in obstacle_bodies if b.name not in self._hulls]

        # Obstacles extended down to the floor (by default those standing on
        # it: the gap is only the markers' height) and up to the ceiling
        frame_bodies = {b.name: b for b in obstacle_bodies}
        self._floor_auto = {}
        for name, hull in self._hulls.items():
            if hull.extrude is None and name in frame_bodies:   # an outline starts on it
                self._floor_auto[name] = auto = stands_on_floor(frame_bodies[name])
                if self._to_floor.get(name, auto):
                    self._hulls[name] = extend_to_floor(hull, frame_bodies[name])
        ceiling = self._ceiling_spin.value()
        for name in self._to_ceiling:
            if name in self._hulls and name in frame_bodies:
                self._hulls[name] = extend_to_ceiling(self._hulls[name], frame_bodies[name], ceiling)

        # Walls and slabs drawn in the tool (not from Motive), with holes where
        # a gate (frame obstacle) or a tunnel stands in them
        openings = [op for name, h in self._hulls.items() if name in frame_bodies
                    if (op := Opening.of(h, frame_bodies[name])) is not None]
        self._fixed_bodies = []
        for name, spec in self._walls.items():
            built = build_box(name, spec, ceiling, openings)
            if built is not None:
                self._hulls[name], body = built
                self._fixed_bodies.append(body)

        # Cylinders and boxes on loose markers: each follows its marker (if
        # seen, within a few cm), else stays where it was last seen
        for name, spec in list(self._primitives.items()):
            marker = nearest(spec.centre, self._loose, FOLLOW_M)
            self._primitive_seen[name] = marker is not None
            if marker is not None:
                spec = self._primitives[name] = replace(spec, centre=marker[:2])
            built = build_primitive(name, spec, self._extrude_spin.value())
            if built is None:
                continue
            hull, body = built
            if name in self._to_ceiling:
                hull = extend_to_ceiling(hull, body, ceiling)
            self._hulls[name] = hull
            self._fixed_bodies.append(body)
        self._fill_colours(self._hulls)
        self._update_guides()

        # Boundary
        wall_height = (
            self._ceiling_spin.value()
            if self._chk_walls.isChecked()
            else None
        )
        wall_in = self._radio_inward.isChecked()

        self._boundary = build_boundary(
            self._world_frame.cameras,
            wall_height_m   = wall_height,
            wall_extrude_in = wall_in,
            mode            = self._boundary_source.currentData(),
            boundary_body   = boundary_body,
        )
        # The ceiling starts at the cameras' height (to the cm, as the field
        # shows it), until it is edited. Compare the rounded value: comparing
        # the raw height with the field would never match (endless rebuild).
        cameras_height = round(self._boundary.room_height_z, 2) if self._boundary else 0.0
        if (not self._ceiling_from_user and cameras_height > 0
                and abs(cameras_height - self._ceiling_spin.value()) > 1e-6):
            self._ceiling_spin.blockSignals(True)
            self._ceiling_spin.setValue(cameras_height)
            self._ceiling_spin.blockSignals(False)
            if abs(self._ceiling_spin.value() - cameras_height) < 1e-6:   # took the value
                self._rebuild_geometry()             # once more, with this ceiling
                return

        # Update child widgets
        bodies = self._current_bodies()
        self._obstacle_table.update_from_hulls(
            self._hulls,
            bodies,
            unbuilt = self._skipped_bodies,
        )
        self._viewport.set_fixed_poses(self._fixed_bodies)
        self._viewport.update_scene(
            self._hulls,
            self._boundary,
            show_boundary = self._chk_show_boundary.isChecked(),
            bodies        = bodies,
            cameras       = self._world_frame.cameras if self._world_frame else None,
        )
        self._selection = [n for n in self._selection
                           if n in self._hulls or n in self._skipped_bodies]
        if self._selection:                                  # keep the selection
            self._obstacle_table.blockSignals(True)
            self._obstacle_table.select_names(self._selection)
            self._obstacle_table.blockSignals(False)
            self._viewport.set_selected(self._selection)
            self._show_properties(self._selection)
        self._update_ui_state()

        self.geometry_updated.emit()

    # ------------------------------------------------------------------
    # Slots — sidebar controls
    # ------------------------------------------------------------------

    @pyqtSlot(bool)
    def _on_convention_changed(self, z_up_checked: bool):
        """Re-convert and rebuild when axis convention switches."""
        if self._raw_frame is None:
            return
        self._z_up = self._radio_zup.isChecked()
        self._world_frame = convert_frame(self._raw_frame, z_up=self._z_up)
        self._rebuild_geometry()

    @pyqtSlot(bool)
    def _on_walls_toggled(self, checked: bool):
        self._radio_outward.setEnabled(checked)
        self._radio_inward.setEnabled(checked)
        self._rebuild_geometry()

    @pyqtSlot(bool)
    def _on_boundary_display_changed(self, checked: bool):
        self._viewport.set_boundary_visible(checked)

    # ------------------------------------------------------------------
    # Slots — obstacle table
    # ------------------------------------------------------------------

    @pyqtSlot(str)
    def _on_obstacle_selected(self, name: str):
        """One obstacle selected (reconstruction's table)."""
        self._on_obstacles_selected([name])

    def _on_obstacles_selected(self, names: list):
        """Highlight the selected obstacle(s) in the viewport, show their properties."""
        if names and self._selected_guide is not None:      # the table wins over a guide
            self._selected_guide = None
            self._viewport.set_guides(self._guides)
        self._selection = list(names)
        self._selected_obstacle = names[0] if len(names) == 1 else None
        self._viewport.set_selected(names)
        if names:
            self._show_properties(names)
        self._update_ui_state()

    def _selected_walls(self) -> list[str]:
        return [n for n in self._selection if n in self._walls]

    def _selected_drawn(self) -> list[str]:
        """Selected objects made in the tool (walls, cylinders, boxes): they can be deleted."""
        return [n for n in self._selection if n in self._walls or n in self._primitives]

    def _show_properties(self, names):
        """
        Fill the Properties section: one obstacle, or several — their colour,
        and, if they are all walls, their sizes.
        """
        names = [names] if isinstance(names, str) else list(names)
        hulls = [self._hulls[n] for n in names if n in self._hulls]
        if hulls and hulls[0].colour:
            self._colour_button.set_colour(hulls[0].colour)
        if len(names) > 1:
            walls = [self._walls[n] for n in names if n in self._walls]
            if len(walls) == len(names):
                self._wall_panel.show_specs(walls, self._ceiling_spin.value())
                self._wall_panel.show_holes(sorted({g for h in hulls for g in h.holes}))
                self._show_page(self._wall_panel)
                self._props_stack.setVisible(True)
            elif not walls:                               # obstacles: to floor / ceiling
                self._extend_panel.show_states(
                    [self._floor_state(n) for n in names if n in self._floor_auto],
                    [n in self._to_ceiling or bool(self._hulls[n].to_ceiling)
                     for n in names if n in self._hulls])
                self._show_page(self._extend_panel)
                self._props_stack.setVisible(True)
            else:
                self._props_stack.setVisible(False)       # mixed kinds: the colour only
            return
        self._props_stack.setVisible(True)
        name = names[0]
        hull = self._hulls.get(name)
        spec = self._primitives.get(name) or (hull.primitive if hull is not None else None)
        if spec is not None:                                  # a cylinder / box
            self._primitive_panel.show_spec(
                spec, to_ceiling=name in self._to_ceiling or bool(hull and hull.to_ceiling),
                seen=self._primitive_seen.get(name, self._session is None),
                session_height=self._extrude_spin.value())
            self._show_page(self._primitive_panel)
            return
        spec = self._walls.get(name) or (hull.wall if hull is not None else None)
        if spec is not None:                                  # a drawn wall / slab
            panel = self._slab_panel if isinstance(spec, SlabSpec) else self._wall_panel
            panel.show_spec(spec, self._ceiling_spin.value())
            panel.show_holes(hull.holes if hull is not None else [])
            self._show_page(panel)
            return
        horizontal = False
        body = next((b for b in self._current_bodies() if b.name == name), None)
        if hull is not None and hull.opening is not None:
            horizontal = body is not None and frame_is_horizontal(body, hull.opening[1])
        self._shape_panel.show_spec(
            (hull.frame or hull.tunnel or hull.extrude) if hull else self._shapes.get(name),
            directions     = ([length for _, length, _ in tunnel_directions(body)]
                              if body is not None and body.markers else []),
            to_ceiling     = name in self._to_ceiling or bool(hull and hull.to_ceiling),
            horizontal     = horizontal,
            session_height = self._extrude_spin.value(),
            to_floor       = self._floor_state(name),
            floor_auto     = name in self._floor_auto and name not in self._to_floor,
        )
        self._show_page(self._shape_panel)

    def _show_page(self, page: QWidget):
        """Show one Properties page."""
        self._props_stack.setCurrentWidget(page)

    def _fill_colours(self, hulls: dict):
        """Give every obstacle its colour: chosen in the app, saved, or by order."""
        for i, (name, hull) in enumerate(hulls.items()):
            if name in self._colours:
                hull.colour = self._colours[name]
            elif not hull.colour:
                hull.colour = VIRTUAL_WALL_COLOUR if hull.virtual else default_colour(i)

    def _on_colour_changed(self, colour: str):
        """Colour picker: the selected obstacles' colour (saved with the session)."""
        if not self._selection or self._session is not None:
            return
        for name in self._selection:
            self._colours[name] = colour
        self._rebuild_geometry()

    # ------------------------------------------------------------------
    # Virtual walls (drawn on the floor)
    # ------------------------------------------------------------------

    def _on_draw_button(self, kind: str, on: bool):
        """+ Wall: start (or stop) drawing one on the floor."""
        if on:
            self._drawing = kind
            self._viewport.start_floor_pick()
            self._set_status("Draw a wall: click its points on the floor; double-click or "
                             "Enter to finish, click the first point to close it (Shift: "
                             "straight, Backspace: undo a point, Esc: cancel).")
        elif self._drawing == kind:
            self._drawing = None
            if self._viewport.picking:
                self._viewport.cancel_floor_pick(notify=False)

    def _on_floor_path(self, points: list, closed: bool):
        """The wall drawn on the floor: add it."""
        self._btn_wall.setChecked(False)
        spec = WallSpec(tuple(points), closed=closed)
        if not spec.segments():
            self._set_status("No wall added: draw it longer.")
            return
        name = self._new_wall_name()
        self._walls[name] = spec
        self._selection, self._selected_obstacle = [name], name
        self._rebuild_geometry()
        self._set_status(f"Added {name} — adjust it under Properties.")

    def _new_wall_name(self, prefix: str = "wall") -> str:
        taken = (set(self._hulls) | set(self._walls) | set(self._primitives)
                 | set(self._skipped_bodies))
        n = 1
        while f"{prefix}_{n}" in taken:
            n += 1
        return f"{prefix}_{n}"

    # ------------------------------------------------------------------
    # Loose markers: guides, and cylinders / boxes placed on them
    # ------------------------------------------------------------------

    def _remember_body_markers(self, bodies: list):
        """Where each tracked rigid body's markers are (kept while it is lost)."""
        for b in bodies:
            if b.tracking_valid and b.markers:
                self._body_markers[b.name] = np.asarray(b.marker_positions, dtype=float)

    def _update_guides(self):
        """
        The loose markers that are guides (on the floor, not a rigid body's,
        on no object) and POI markers (the others, not a rigid body's) — not
        used: by a cylinder / box, as a wall's corner, by a start / goal / POI.
        """
        taken = [(*spec.centre, 0.0) for spec in self._primitives.values()]
        taken += [(*self._placed[k][:2], 0.0) for k in self._on_marker]
        taken += [(*p, 0.0) for spec in self._walls.values() for p in spec.points]
        taken += [(*p[:2], 0.0) for p in self._pois.values()]
        outlines = [n for n in self._body_markers if n.lower() != BOUNDARY_BODY_NAME]
        self._guides, self._poi_markers = sort_markers(
            self._loose, self._body_markers, outlines, taken)
        if self._selected_guide is not None:
            self._selected_guide = nearest(self._selected_guide,
                                           self._guides + self._poi_markers, FOLLOW_M)
        self._viewport.set_guides(self._guides, self._selected_guide, self._poi_markers)

    def _is_poi_marker(self, point) -> bool:
        return point is not None and tuple(point) in self._poi_markers

    def _on_guide_clicked(self, point):
        """A click on a guide in the 3D view (or None: elsewhere)."""
        if self._session is not None or self._recon_session is not None:
            return
        if point is None:
            if self._selected_guide is not None:
                self._selected_guide = None
                self._viewport.set_guides(self._guides)
                self._update_ui_state()
            return
        self._selected_guide = tuple(point)
        self._selection, self._selected_obstacle = [], None
        self._obstacle_table.blockSignals(True)
        self._obstacle_table.clearSelection()
        self._obstacle_table.blockSignals(False)
        self._viewport.set_selected([])
        self._viewport.set_guides(self._guides, self._selected_guide)
        self._guide_panel.show_guide(point, poi_only=self._is_poi_marker(point))
        self._props_stack.setVisible(True)
        self._show_page(self._guide_panel)
        self._update_ui_state()

    def _on_make_primitive(self, kind: str):
        """Guide panel → Cylinder / Box: place one on the selected guide."""
        point = self._selected_guide
        if point is None or self._is_poi_marker(point):
            return
        name = self._new_wall_name(kind)
        self._primitives[name] = PrimitiveSpec(kind, point[:2])
        self._selected_guide = None
        self._selection, self._selected_obstacle = [name], name
        self._rebuild_geometry()
        self._set_status(f"Added {name} on the marker at ({point[0]:.2f}, {point[1]:.2f}) — "
                         "set its size under Properties.")

    def _on_guide_point(self, key: str):
        """Guide panel → Start / Goal: put it on the selected guide (it follows the marker)."""
        point = self._selected_guide
        if point is None:
            return
        raised = self._is_poi_marker(point)            # on an object: at the marker's height
        z = float(point[2]) if raised else self._placed.get(key, (0.0, 0.0, 0.0))[2]
        self._placed[key] = (float(point[0]), float(point[1]), z)
        self._on_marker.add(key)
        self._selected_guide = None
        self._rebuild_geometry()
        self._set_status(f"{LABELS[key]} on the marker at ({point[0]:.2f}, {point[1]:.2f}) — "
                         "set its height under Path planning.")

    def _on_guide_poi(self):
        """Guide panel → POI: a point of interest on the selected marker (it follows it)."""
        point = self._selected_guide
        if point is None:
            return
        name = self._new_poi_name()
        self._pois[name] = tuple(float(v) for v in point)
        self._selected_guide = None
        self._rebuild_geometry()
        self._set_status(f"Added {name} on the marker at ({point[0]:.2f}, {point[1]:.2f}, "
                         f"{point[2]:.2f}) — rename it under Path planning.")

    def _names_in_use(self) -> set[str]:
        """Obstacle, wall, cylinder / box, start / goal and POI names (they must differ)."""
        return (set(self._hulls) | set(self._walls) | set(self._primitives)
                | set(self._skipped_bodies) | set(LABELS.values())
                | set(self._pois) | set(self._poi_points))

    def _new_poi_name(self) -> str:
        taken = {n.lower() for n in self._names_in_use()}
        n = 1
        while f"poi_{n}" in taken:
            n += 1
        return f"POI_{n}"

    def _on_poi_renamed(self, old: str, new: str):
        """Path planning: a POI on a marker renamed (names must differ from all others)."""
        if old not in self._pois:
            return
        if not new:
            problem = "a name is needed"
        elif new.lower() in {n.lower() for n in self._names_in_use() - {old}}:
            problem = f"“{new}” is already used"
        else:
            problem = None
        if problem:
            self._set_status(f"Not renamed: {problem}.")
        else:
            self._pois = {(new if n == old else n): p for n, p in self._pois.items()}
            self._rebuild_geometry()
            self._set_status(f"Renamed '{old}' → '{new}'")
        self._update_ui_state()

    def _on_poi_cleared(self, name: str):
        """Path planning → Clear: remove a POI on a marker (the marker is free again)."""
        if self._pois.pop(name, None) is not None:
            self._rebuild_geometry()
            self._set_status(f"Removed {name}.")

    def _follow_points(self) -> bool:
        """
        Start / goal / POIs on a loose marker: move with it (if seen) — a POI
        its height too. True if one moved.
        """
        moved = False
        for key in self._on_marker:
            x, y, z = self._placed[key]
            m = nearest((x, y), self._loose, FOLLOW_M)
            if m is not None and np.hypot(m[0] - x, m[1] - y) > 0.005:
                self._placed[key] = (m[0], m[1], z)
                moved = True
        for name, p in self._pois.items():
            m = nearest(p, self._loose, FOLLOW_M)
            if m is not None and np.linalg.norm(np.subtract(m, p)) > 0.005:
                self._pois[name] = tuple(m)
                moved = True
        return moved

    def _on_primitive_changed(self, spec: PrimitiveSpec):
        """Primitive panel: the selected cylinder's / box's size (it stays on its marker)."""
        sel = self._selected_obstacle
        if sel in self._primitives:
            self._primitives[sel] = replace(spec, centre=self._primitives[sel].centre)
            self._rebuild_geometry()

    def _refresh_loose(self, world) -> None:
        """
        Live tick: new steady loose markers. Rebuild when a cylinder's / box's
        marker moved or was lost / found, or a start's / goal's moved;
        otherwise only the guides change.
        """
        loose = [m.as_tuple() for m in world.loose_markers]
        self._remember_body_markers(world.rigid_bodies)
        if len(loose) == len(self._loose) and (not loose or np.all(np.linalg.norm(
                np.subtract(np.asarray(loose)[:, None], np.asarray(self._loose)[None]),
                axis=2).min(axis=1) <= 0.005)):
            return                                           # the same markers (a POI: z too)
        self._loose = loose
        changed = False
        for name, spec in self._primitives.items():
            m = nearest(spec.centre, loose, FOLLOW_M)
            if (m is not None) != self._primitive_seen.get(name, False) or (
                    m is not None and np.hypot(m[0] - spec.centre[0], m[1] - spec.centre[1]) > 0.005):
                changed = True
        if changed or self._follow_points():
            self._rebuild_geometry()
        else:
            self._update_guides()

    def _on_to_ceiling(self, on: bool):
        """Shape / extend panel: extend the selected obstacles up to the ceiling."""
        for name in self._selection:
            (self._to_ceiling.add if on else self._to_ceiling.discard)(name)
        self._rebuild_geometry()

    def _on_to_floor(self, on: bool):
        """Shape / extend panel: extend the selected obstacles down to the floor."""
        for name in self._selection:
            if name in self._floor_auto:
                self._to_floor[name] = on
        self._rebuild_geometry()

    def _floor_state(self, name: str) -> bool:
        """Is it extended to the floor (chosen, else the default)?"""
        hull = self._hulls.get(name)
        return self._to_floor.get(name, self._floor_auto.get(name, False)) or bool(
            hull and hull.to_floor)

    def _on_ceiling_edited(self, _value: float):
        self._ceiling_from_user = True
        self._rebuild_geometry()

    # ------------------------------------------------------------------
    # Start / goal for path planning
    # ------------------------------------------------------------------

    def _show_pins(self, points: dict, pois: dict | None = None):
        pins = {k: (p.position, to_rgb(PLANNING_COLOURS[k]), False) for k, p in points.items()}
        pins.update({f"poi:{n}": (p.position, to_rgb(POI_COLOUR), False)
                     for n, p in (pois or {}).items()})
        self._viewport.set_pins(pins)

    def _on_place_point(self, key: str):
        """Path planning → Place: one click on the floor."""
        self._btn_wall.setChecked(False)
        self._placing = key
        self._viewport.start_floor_pick(points=1)
        self._set_status(f"Place the {LABELS[key].lower()}: click on the floor (Esc: cancel).")

    def _on_floor_point(self, point: tuple):
        key, self._placing = self._placing, None
        if key is None:
            return
        z = self._placed.get(key, (0.0, 0.0, 0.0))[2]
        self._placed[key] = (float(point[0]), float(point[1]), z)
        self._on_marker.discard(key)
        self._rebuild_geometry()
        self._set_status(f"{LABELS[key]} placed at ({point[0]:.2f}, {point[1]:.2f}) — "
                         "adjust it under Path planning.")

    def _on_clear_point(self, key: str):
        self._on_marker.discard(key)
        if self._placed.pop(key, None) is not None:
            self._rebuild_geometry()

    def _on_point_edited(self, key: str, position: tuple):
        if key in self._on_marker:                      # x, y follow the marker
            position = (*self._placed[key][:2], position[2])
        if key in self._placed:
            self._placed[key] = tuple(position)
            self._rebuild_geometry()

    def _on_floor_pick_cancelled(self):
        self._placing = None
        self._drawing = None
        self._btn_wall.setChecked(False)
        self._set_status("Drawing cancelled.")

    def _on_wall_points(self, points: list, closed: bool):
        """Wall panel: the selected wall's points edited."""
        sel = self._selected_obstacle
        if sel in self._walls:
            self._walls[sel] = replace(self._walls[sel], points=tuple(points), closed=closed)
            self._rebuild_geometry()

    def _on_wall_field(self, field: str, value):
        """Wall panel: a size set — for every selected wall."""
        names = self._selected_walls()
        for name in names:
            self._walls[name] = replace(self._walls[name], **{field: value})
        if names:
            self._rebuild_geometry()

    def _split_selected_wall(self):
        """Wall panel → Split: one straight wall per segment, all selected."""
        sel = self._selected_obstacle
        spec = self._walls.get(sel)
        if spec is None or len(spec.segments()) < 2:
            return
        names = []
        for k, part in enumerate(spec.split()):
            name = sel if k == 0 else self._new_wall_name()
            self._walls[name] = part
            if sel in self._colours:
                self._colours[name] = self._colours[sel]
            names.append(name)
        self._selection = names
        self._selected_obstacle = None
        self._rebuild_geometry()
        self._set_status(f"Split {sel} into {len(names)} walls: {', '.join(names)}.")

    def _delete_selected_walls(self):
        """Delete the selected walls, cylinders, boxes (Properties → Delete, the Delete key)."""
        names = self._selected_drawn()
        if not names or self._session is not None or self._recon_session is not None:
            return
        self._remove_walls(names)
        self._set_status(f"Deleted {', '.join(names)}.")

    def _on_clear_walls(self):
        """Clear walls: delete every drawn wall, after asking."""
        if not self._walls:
            return
        n = len(self._walls)
        if not self._confirm("Clear walls",
                             f"Delete all {n} wall{'s' if n > 1 else ''} drawn here?\n"
                             "This cannot be undone."):
            return
        self._remove_walls(list(self._walls))
        self._set_status(f"Deleted {n} wall{'s' if n > 1 else ''}.")

    def _remove_walls(self, names: list[str]):
        for name in names:
            self._walls.pop(name, None)
            self._primitives.pop(name, None)
            self._primitive_seen.pop(name, None)
            self._colours.pop(name, None)
            self._to_ceiling.discard(name)
        self._selection = [n for n in self._selection if n not in names]
        if self._selected_obstacle in names:
            self._selected_obstacle = None
        self._viewport.set_selected(self._selection)
        self._rebuild_geometry()

    def _confirm(self, title: str, text: str) -> bool:
        """Ask yes / no (tests replace this)."""
        answer = QMessageBox.question(
            self, title, text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        return answer == QMessageBox.StandardButton.Yes

    def _on_shape_changed(self, spec):
        """Shape panel: build the selected obstacle as a solid, a frame or an outline."""
        sel = self._selected_obstacle
        if sel in self._hulls or sel in self._shapes or sel in self._skipped_bodies:
            self._set_shape(sel, spec)

    def _set_shape(self, name: str, spec: FrameSpec | TunnelSpec | ExtrudeSpec | str):
        """Build `name` as a frame, a tunnel, an extruded outline or SOLID, and redraw."""
        self._shapes[name] = spec
        self._rebuild_geometry()
        if name not in self._hulls:
            if isinstance(spec, TunnelSpec):
                self._set_status(f"'{name}' could not be built as a tunnel — it needs a "
                                 "marker at each corner of both ends, each with a partner "
                                 "at the other end (a box: 8).")
                return
            what = ("a frame" if isinstance(spec, FrameSpec) else
                    "an outline" if isinstance(spec, ExtrudeSpec) else "a solid")
            self._set_status(f"'{name}' could not be built as {what} — see the log "
                             "(3+ markers, not all on a line; a solid needs 4+, not in one plane).")

    @pyqtSlot(str, str)
    def _on_obstacle_renamed(self, old_name: str, new_name: str):
        """
        Rename an obstacle — update hulls dict and viewport.
        The rigid body name in the frame is not changed (it comes from
        Motive), but the export name is updated here.
        """
        if old_name not in self._hulls:
            return
        hull = self._hulls.pop(old_name)
        hull.name = new_name
        self._hulls[new_name] = hull
        for d in (self._shapes, self._walls, self._colours, self._primitives, self._to_floor,
                  self._primitive_seen):
            if old_name in d:
                d[new_name] = d.pop(old_name)
        if old_name in self._to_ceiling:
            self._to_ceiling.discard(old_name)
            self._to_ceiling.add(new_name)
        if self._selected_obstacle == old_name:
            self._selected_obstacle = new_name
        self._selection = [new_name if n == old_name else n for n in self._selection]

        # Also update the rigid body name so scene.json is consistent
        for body in self._current_bodies():
            if body.name == old_name:
                body.name = new_name
                break

        # Pass the bodies so the viewport re-keys its poses to the new name
        # (otherwise the renamed hull would be drawn at the origin)
        self._viewport.update_scene(
            self._hulls,
            self._boundary,
            show_boundary = self._chk_show_boundary.isChecked(),
            bodies        = self._current_bodies(),
        )
        self._set_status(f"Renamed '{old_name}' → '{new_name}'")

    # ------------------------------------------------------------------
    # Slots — live preview tick
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _on_live_tick(self):
        """
        Called at 10 Hz while connected. If the latest frame from the
        client has a new frame number, update the viewport pose display.
        This gives a lightweight live pose preview without re-running
        the full hull pipeline on every tick.
        """
        if not self._client or not self._client.is_connected:
            return
        if self._recon_session is not None:
            self._update_reconstruction()
            return
        latest = self._client.latest_frame
        if latest is None:
            return
        # Only update if frame number changed
        if (self._raw_frame is not None and
                latest.frame_number == self._raw_frame.frame_number):
            return
        # Update poses in viewport without rebuilding hulls
        world = convert_frame(latest, z_up=self._radio_zup.isChecked())
        self._viewport.update_poses(world.rigid_bodies)
        self._show_pins(planning_points(world.rigid_bodies, self._placed, self._on_marker),
                        poi_points(world.rigid_bodies, self._pois))
        self._refresh_loose(world)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _on_export(self):
        """File → Export scene… / Export…: ask where and how, then export."""
        if not self._hulls:
            QMessageBox.warning(self, "Nothing to export",
                                "Connect and capture a frame first.")
            return
        dialog = ExportDialog(self._export_defaults(), self)
        if dialog.exec() != ExportDialog.DialogCode.Accepted:
            return
        opts = dialog.options()
        session_dir = self.export_to(opts, replace=opts.replaces())   # the dialog asked
        if session_dir is None:
            return
        box = QMessageBox(QMessageBox.Icon.Information, "Export complete",
                          f"Session exported to:\n{session_dir}", parent=self)
        open_btn = box.addButton("Open folder", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(session_dir)))

    def _export_defaults(self) -> ExportOptions:
        """The export options remembered from last time (notes start empty)."""
        st = self._settings
        return ExportOptions(
            folder   = Path(st.value("export/folder", str(Path.home()))),
            name     = st.value("export/name", "session"),
            add_time = st.value("export/add_time", True, type=bool),
            gazebo   = st.value("export/gazebo", False, type=bool),
            octomap  = st.value("export/octomap", False, type=bool),
            obj      = st.value("export/obj", False, type=bool),
            scene_obj = st.value("export/scene_obj", False, type=bool),
        )

    def export_to(self, opts: ExportOptions, replace: bool = False) -> Path | None:
        """
        Export the current scene as `opts` says; returns the session folder.
        An existing session of that name is replaced only with replace=True
        (its folder is moved to the Trash).
        """
        problem = opts.problem()
        if not problem and opts.replaces() and not replace:
            problem = f"A session named “{opts.session_name()}” already exists."
        if problem:
            QMessageBox.warning(self, "Cannot export", problem)
            return None
        try:
            session = build_session(
                hulls           = self._hulls,
                boundary        = self._boundary,
                rigid_bodies    = self._current_bodies(),
                planning        = self._planning,
                pois            = self._poi_points,
                obj             = opts.obj,
                scene_obj       = opts.scene_obj,
                z_up            = self._radio_zup.isChecked(),
                wall_height     = (
                    self._ceiling_spin.value()
                    if self._chk_walls.isChecked() else None
                ),
                wall_extrude_in = self._radio_inward.isChecked(),
                notes           = opts.notes,
                ceiling         = self._ceiling_spin.value(),
                extrude_height  = self._extrude_spin.value(),
            )
            session_dir = export_session(
                session, opts.folder, name=opts.session_name(),
                replace=replace, discard=_move_to_trash,
            )
        except Exception as e:
            logger.exception("Export failed")
            QMessageBox.critical(self, "Export failed", str(e))
            return None

        extras = [(opts.gazebo, "Gazebo world", gazebo.write_world),
                  (opts.octomap, "OctoMap", octomap_adapter.write_octomap)]
        for wanted, label, write in extras:
            if not wanted:
                continue
            try:
                write(session_dir)
            except Exception as e:
                logger.exception(f"{label} failed")
                QMessageBox.warning(self, f"{label} not written",
                                    f"The session was saved, but the {label} was not:\n{e}")

        st = self._settings
        st.setValue("export/folder", str(opts.folder))
        st.setValue("export/name", opts.name)
        st.setValue("export/add_time", opts.add_time)
        st.setValue("export/gazebo", opts.gazebo)
        st.setValue("export/octomap", opts.octomap)
        st.setValue("export/obj", opts.obj)
        st.setValue("export/scene_obj", opts.scene_obj)
        self._set_status(f"Exported → {session_dir}")
        return session_dir

    # ------------------------------------------------------------------
    # Menu actions
    # ------------------------------------------------------------------

    @pyqtSlot()
    def _open_guide(self, relative: str):
        if self._doc_viewer is None:
            self._doc_viewer = DocViewer(self)
        open_guide(self._doc_viewer, relative)

    def _on_about(self):
        self._about_box().exec()

    def _about_box(self) -> QMessageBox:
        box = QMessageBox(self)
        box.setWindowTitle("About OptiTrack Obstacle Builder")
        box.setIconPixmap(QPixmap(str(RESOURCES / "mrs_logo.png")).scaledToWidth(
            280, Qt.TransformationMode.SmoothTransformation))
        box.setText("<b>OptiTrack Obstacle Builder</b><br>MRS — Multi-Robot Systems Lab")
        box.setInformativeText(
            "Generates 3D obstacle models from OptiTrack rigid bodies.\n\n"
            "Outputs: STL (optionally OBJ) files + scene.json\n"
            "Coordinate convention: Z-up (default)\n\n"
            "The guides are in the Help menu."
        )
        return box

    # ------------------------------------------------------------------
    # Window lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent):
        """Clean up connection on close."""
        self._live_timer.stop()
        if self._client:
            self._client.disconnect()
        event.accept()


def _move_to_trash(path: Path) -> None:
    """Move a replaced session folder to the system Trash (recoverable)."""
    ok, _ = QFile.moveToTrash(str(path))
    if not ok:
        raise OSError(f"Could not move the old session to the Trash: {path}\n"
                      "Nothing was changed. Choose another name, or remove it yourself.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _avoid_gtk3_wayland_crash(environ=os.environ):
    """
    On GNOME 50 (e.g. Ubuntu 26.04), GTK 3 aborts when it opens a Wayland
    display: it reads a settings key GNOME removed ("antialiasing"). Qt loads
    GTK 3 for the desktop's look, so the app would crash on start. GTK in
    this process uses X11 (XWayland) instead; Qt itself stays on Wayland.
    Only when both are available and the user has not chosen a GTK backend.
    """
    if (sys.platform.startswith("linux") and "GDK_BACKEND" not in environ
            and environ.get("WAYLAND_DISPLAY") and environ.get("DISPLAY")):
        environ["GDK_BACKEND"] = "x11"


def main():
    _avoid_gtk3_wayland_crash()
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt = "%H:%M:%S",
    )

    app = QApplication(sys.argv)
    app.setApplicationName("OptiTrack Obstacle Builder")
    app.setStyle("Fusion")   # consistent look on all platforms

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()