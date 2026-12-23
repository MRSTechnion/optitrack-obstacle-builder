"""
3D OpenGL viewport widget.

Renders:
  - World origin axes (X=red, Y=green, Z=blue)
  - Room boundary floor polygon (blue wireframe + transparent fill)
  - Obstacle convex hulls (coloured, semi-transparent faces + wireframe)
  - Selected obstacle highlighted with brighter colour and outline
  - Camera positions as small dots (optional)
  - Drawing walls (start_floor_pick): clicks on the floor, previewed as a
    line; double-click or Enter finishes, a click on the first point closes
    the loop, Backspace drops the last point; emits floor_path_picked(points,
    closed). With points=1 (placing a start / goal), one click:
    floor_point_picked(point)
  - Guides (set_guides): loose markers on the floor, as small rings; a
    click on one emits guide_clicked(point); drawing a wall snaps to them.
    POI markers (loose markers on objects or above the floor, for points
    only): drawn at their height, picked on screen; also guide_clicked
  - Pins (set_pins): the start and goal for path planning — a pole from
    the floor to the point, a dot and a ring; dashed for a target
  - Reconstruction (set_targets): each obstacle's saved pose as a ghost
    (wireframe), the live obstacle in its status colour, and a line from
    the live obstacle to where it belongs

Navigation:
  - Left-drag   : pan
  - Right-drag  : orbit (rotate around scene centre)
  - Scroll wheel: zoom

The widget is intentionally self-contained — it only knows about
HullResult and BoundaryResult, never about NatNet or the scene writer.
"""

from __future__ import annotations

import math

import numpy as np
from OpenGL.GL import (
    GL_AMBIENT_AND_DIFFUSE,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FILL,
    GL_FRONT_AND_BACK,
    GL_LINE,
    GL_LINE_LOOP,
    GL_LINE_SMOOTH,
    GL_LINE_STIPPLE,
    GL_LINE_STRIP,
    GL_LINES,
    GL_MODELVIEW,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POINTS,
    GL_POLYGON_OFFSET_FILL,
    GL_PROJECTION,
    GL_SRC_ALPHA,
    GL_TRIANGLES,
    glBegin,
    glBlendFunc,
    glClear,
    glClearColor,
    glColor4f,
    glColorMaterial,
    glDisable,
    glEnable,
    glEnd,
    glLineStipple,
    glLineWidth,
    glLoadIdentity,
    glMatrixMode,
    glPointSize,
    glPolygonMode,
    glPolygonOffset,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glTranslatef,
    glVertex3f,
    glViewport,
)
from OpenGL.GLU import gluPerspective
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from scipy.spatial.transform import Rotation

from ..colours import PALETTE, to_rgb
from ..geometry.hull import BoundaryResult, HullResult

# Obstacle colours by order, when an obstacle has none of its own (colours.py)
_COLOURS = [to_rgb(hexstr) for _, hexstr in PALETTE]

_BOUNDARY_COLOUR = (0.302, 0.533, 0.827)   # muted blue
_AXIS_LENGTH     = 0.5                      # metres
_GRID_SIZE       = 3.0                      # half-extent of floor grid
_GRID_STEP       = 0.5                      # grid spacing in metres


def _pan_step(dx: float, dy: float, azimuth_deg: float, scale: float) -> tuple[float, float]:
    """
    Change of the pan point (world X, Y) for a mouse drag of (dx, dy) pixels,
    so the floor moves with the mouse whichever way the camera faces. The
    camera turns by `azimuth_deg` about Z: on screen, right is world
    (cos a, -sin a) and up (away from the viewer) is world (sin a, cos a).
    """
    a = math.radians(azimuth_deg)
    right = (math.cos(a), -math.sin(a))
    up    = (math.sin(a),  math.cos(a))
    return (scale * (-dx * right[0] + dy * up[0]),
            scale * (-dx * right[1] + dy * up[1]))


_FOV_Y_DEG = 45.0     # gluPerspective in resizeGL
_CLOSE_LOOP_M = 0.10  # a click this near the first point closes the wall
_SNAP_M       = 0.08  # a click this near a guide lands on it
_GUIDE_RGB    = (0.35, 0.85, 0.95)
_POI_MARKER_RGB = (0.78, 0.60, 0.92)
_PICK_PX      = 12    # a click this near a POI marker on screen picks it


def floor_point(mx: float, my: float, width: int, height: int, *, azimuth: float,
                elevation: float, distance: float, pan: tuple[float, float],
                floor_z: float = 0.0) -> tuple[float, float] | None:
    """
    Where the mouse at widget pixel (mx, my) points on the floor (z = floor_z),
    for the camera drawn by paintGL; None if the ray misses the floor (the
    view looks up, or the point is behind the camera).
    """
    aspect = width / max(height, 1)
    t = math.tan(math.radians(_FOV_Y_DEG) / 2)
    ndc_x = 2.0 * mx / max(width, 1) - 1.0
    ndc_y = 1.0 - 2.0 * my / max(height, 1)
    ray_eye = np.array([ndc_x * t * aspect, ndc_y * t, -1.0])
    # paintGL: eye = T(0,0,-d) · Rx(-elevation) · Rz(azimuth) · T(-pan) · world
    rot = (Rotation.from_euler("x", -elevation, degrees=True)
           * Rotation.from_euler("z", azimuth, degrees=True))
    origin = rot.inv().apply([0.0, 0.0, distance]) + [pan[0], pan[1], 0.0]
    direction = rot.inv().apply(ray_eye)
    if abs(direction[2]) < 1e-9:
        return None
    s = (floor_z - origin[2]) / direction[2]
    if s <= 0:
        return None
    hit = origin + s * direction
    return float(hit[0]), float(hit[1])


def screen_point(point, width: int, height: int, *, azimuth: float, elevation: float,
                 distance: float, pan: tuple[float, float]) -> tuple[float, float] | None:
    """
    Where the world `point` is drawn by paintGL, in widget pixels (the
    inverse of floor_point); None if it is behind the camera.
    """
    rot = (Rotation.from_euler("x", -elevation, degrees=True)
           * Rotation.from_euler("z", azimuth, degrees=True))
    eye = rot.apply(np.asarray(point, dtype=float) - [pan[0], pan[1], 0.0]) - [0.0, 0.0, distance]
    if eye[2] >= -1e-9:
        return None
    aspect = width / max(height, 1)
    t = math.tan(math.radians(_FOV_Y_DEG) / 2)
    ndc_x = eye[0] / -eye[2] / (t * aspect)
    ndc_y = eye[1] / -eye[2] / t
    return (ndc_x + 1.0) / 2.0 * width, (1.0 - ndc_y) / 2.0 * height


def _to_world(point, position, quaternion) -> tuple[float, float, float]:
    """A body-frame point placed at a (position, quaternion [x, y, z, w]) pose."""
    x, y, z = Rotation.from_quat(quaternion).apply(point) + np.asarray(position)
    return float(x), float(y), float(z)


class Viewport3D(QOpenGLWidget):

    floor_path_picked    = pyqtSignal(list, bool)     # [(x, y), …], closed
    floor_point_picked   = pyqtSignal(tuple)          # (x, y)
    floor_pick_cancelled = pyqtSignal()
    guide_clicked        = pyqtSignal(object)         # (x, y, z) of a guide, or None (elsewhere)

    def __init__(self, parent=None):
        super().__init__(parent)

        # Scene data
        self._hulls:    dict[str, HullResult]   = {}
        self._boundary: BoundaryResult | None = None
        self._show_boundary = True
        self._selected: set[str] = set()

        # World-space pose per obstacle: name → (position, quaternion)
        # position  = (x, y, z)
        # quaternion = (qx, qy, qz, qw)
        self._poses: dict[str, tuple] = {}

        # Colour assignment — stable across updates
        self._colour_map: dict[str, tuple] = {}

        # Reconstruction: target pose per obstacle (name → (position, quaternion))
        # and a status colour per obstacle that overrides the palette. Empty =
        # normal view.
        self._targets: dict[str, tuple] = {}
        self._status_colours: dict[str, tuple] = {}

        # All camera positions (world frame) — drawn as small dim dots; the
        # ones at the boundary polygon's vertices are drawn brighter on top.
        self._cameras: list = []

        # Camera / navigation state
        self._azimuth   =  45.0    # degrees, rotation around Z
        self._elevation =  30.0    # degrees, tilt up from horizontal
        self._distance  =   6.0    # metres from scene centre
        self._pan_x     =   0.0    # pan in world X
        self._pan_y     =   0.0    # pan in world Y

        self._last_mouse: QPoint | None = None
        self._mouse_btn:  Qt.MouseButton | None = None
        self._press_pos:  QPoint | None = None

        # Poses that live updates do not replace (drawn walls): name → pose
        self._fixed_poses: dict[str, tuple] = {}

        # Floor picking (drawing a wall): off, or the points clicked so far
        self._picking = False
        self._pick_points = 0                     # 0: a wall's points; 1: one point

        # Guides: loose markers on the floor (world); the selected one
        self._guides: list[tuple] = []
        self._show_guides = True
        self._selected_guide: tuple | None = None
        self._poi_markers: list[tuple] = []       # on objects / above the floor
        self._show_poi_markers = True

        # Pins: name → (position (x, y, z), rgb, ghost) — start / goal
        self._pins: dict[str, tuple] = {}
        self._pin_guides: list[tuple] = []        # (from, to) lines (reconstruction)
        self._pick_path: list[tuple[float, float]] = []
        self._pick_hover: tuple[float, float] | None = None

        self.setMinimumSize(400, 400)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    # Public API (called by MainWindow)
    # ------------------------------------------------------------------

    def update_scene(
        self,
        hulls:         dict[str, HullResult],
        boundary:      BoundaryResult | None,
        show_boundary: bool = True,
        bodies:        list | None = None,   # list[RigidBody] — for world poses
        cameras:       list | None = None,   # list[CameraInfo] — all cameras
    ):
        """Replace the current scene data and redraw."""
        self._hulls         = hulls
        self._boundary      = boundary
        self._show_boundary = show_boundary

        if cameras is not None:
            self._cameras = list(cameras)

        # Store world-space poses from rigid bodies
        if bodies:
            self._poses = {
                b.name: (b.position.as_tuple(), b.orientation.as_tuple())
                for b in bodies
            }
        self._poses.update(self._fixed_poses)

        # Assign colours — preserve existing assignments on rename
        assigned  = set(self._colour_map.keys())
        new_names = set(hulls.keys())

        for gone in assigned - new_names:
            del self._colour_map[gone]

        idx = len(self._colour_map)
        for name in hulls:
            if name not in self._colour_map:
                self._colour_map[name] = _COLOURS[idx % len(_COLOURS)]
                idx += 1

        self.update()

    def update_poses(self, bodies):
        """
        Lightweight pose update — refreshes world-space poses without
        rebuilding hull geometry. Used by the live tick at 10 Hz.
        """
        self._poses = {
            b.name: (b.position.as_tuple(), b.orientation.as_tuple())
            for b in bodies
        }
        self._poses.update(self._fixed_poses)
        self.update()

    def set_fixed_poses(self, bodies):
        """Poses kept through live updates (drawn walls: they never move)."""
        self._fixed_poses = {
            b.name: (b.position.as_tuple(), b.orientation.as_tuple()) for b in bodies
        }
        self._poses.update(self._fixed_poses)
        self.update()

    # ------------------------------------------------------------------
    # Floor picking (drawing a wall)
    # ------------------------------------------------------------------

    def start_floor_pick(self, points: int = 0):
        """
        Wait for clicks on the floor: a wall's points (previewed as a line)
        until a double-click, Enter, or a click on the first point (closed);
        then emit floor_path_picked. points=1: one click, then
        floor_point_picked.
        """
        self._picking = True
        self._pick_points = points
        self._pick_path = []
        self._pick_hover = None
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocus()
        self.update()

    def cancel_floor_pick(self, notify: bool = True):
        was = self._picking
        self._picking = False
        self._pick_path = []
        self._pick_hover = None
        self.setMouseTracking(False)
        self.unsetCursor()
        self.update()
        if was and notify:
            self.floor_pick_cancelled.emit()

    def finish_floor_path(self, closed: bool = False):
        """Done drawing (double-click, Enter): emit the wall's points, if 2+."""
        if not self._picking or self._pick_points == 1 or len(self._pick_path) < 2:
            return
        path = list(self._pick_path)
        self.cancel_floor_pick(notify=False)
        self.floor_path_picked.emit(path, closed and len(path) >= 3)

    def undo_floor_point(self):
        """Backspace: drop the last point clicked."""
        if self._picking and self._pick_path:
            self._pick_path.pop()
            self.update()

    @property
    def picking(self) -> bool:
        return self._picking

    def _floor_at(self, pos: QPoint, straight: bool) -> tuple[float, float] | None:
        """The floor point under the mouse, to the cm; straight = along x or y from the last point."""
        hit = floor_point(pos.x(), pos.y(), self.width(), self.height(),
                          azimuth=self._azimuth, elevation=self._elevation,
                          distance=self._distance, pan=(self._pan_x, self._pan_y))
        if hit is None:
            return None
        guide = self._guide_near(hit)
        if guide is not None:                       # on a guide: exactly there
            return round(guide[0], 4), round(guide[1], 4)
        x, y = round(hit[0], 2), round(hit[1], 2)
        if straight and self._pick_path:
            sx, sy = self._pick_path[-1]
            if abs(x - sx) >= abs(y - sy):
                y = sy
            else:
                x = sx
        return x, y

    # ------------------------------------------------------------------
    # Guides (loose markers on the floor)
    # ------------------------------------------------------------------

    def set_guides(self, points: list[tuple], selected: tuple | None = None,
                   poi_markers: list[tuple] | None = None):
        """
        Loose markers to show (world (x, y, z)), the selected one (a guide or
        a POI marker), and the POI markers (None: as they were).
        """
        self._guides = [tuple(p) for p in points]
        self._selected_guide = selected
        if poi_markers is not None:
            self._poi_markers = [tuple(p) for p in poi_markers]
        self.update()

    def set_guides_visible(self, visible: bool):
        self._show_guides = visible
        self.update()

    def set_poi_markers_visible(self, visible: bool):
        self._show_poi_markers = visible
        self.update()

    def _clickable(self) -> bool:
        return bool((self._show_guides and self._guides)
                    or (self._show_poi_markers and self._poi_markers))

    def _poi_marker_at(self, pos: QPoint) -> tuple | None:
        """The POI marker drawn nearest to the mouse, if within _PICK_PX."""
        if not self._show_poi_markers or not self._poi_markers:
            return None
        best, best_d = None, _PICK_PX
        for p in self._poi_markers:
            at = screen_point(p, self.width(), self.height(), azimuth=self._azimuth,
                              elevation=self._elevation, distance=self._distance,
                              pan=(self._pan_x, self._pan_y))
            if at is not None and (d := math.hypot(at[0] - pos.x(), at[1] - pos.y())) <= best_d:
                best, best_d = p, d
        return best

    def _guide_near(self, point) -> tuple | None:
        if not self._show_guides or not self._guides:
            return None
        g = min(self._guides, key=lambda q: math.hypot(q[0] - point[0], q[1] - point[1]))
        return g if math.hypot(g[0] - point[0], g[1] - point[1]) <= _SNAP_M else None

    def _guide_click(self, pos: QPoint):
        marker = self._poi_marker_at(pos)
        if marker is not None:
            self.guide_clicked.emit(marker)
            return
        hit = floor_point(pos.x(), pos.y(), self.width(), self.height(),
                          azimuth=self._azimuth, elevation=self._elevation,
                          distance=self._distance, pan=(self._pan_x, self._pan_y))
        self.guide_clicked.emit(self._guide_near(hit) if hit is not None else None)

    def _is_selected(self, g) -> bool:
        s = self._selected_guide
        return s is not None and math.hypot(g[0] - s[0], g[1] - s[1]) < 1e-3 and \
            abs(g[2] - s[2]) < 1e-3

    def _draw_poi_markers(self):
        """POI markers: a ring at the marker's height, a dotted line down to the floor."""
        if not self._show_poi_markers or not self._poi_markers:
            return
        glDisable(GL_DEPTH_TEST)
        glPointSize(7.0)
        glColor4f(*_POI_MARKER_RGB, 1.0)
        glBegin(GL_POINTS)
        for p in self._poi_markers:
            glVertex3f(*p)
        glEnd()
        glLineWidth(1.5)
        for x, y, z in self._poi_markers:
            selected = self._is_selected((x, y, z))
            glColor4f(*((1.0, 1.0, 1.0) if selected else _POI_MARKER_RGB), 0.9)
            r = 0.07 if selected else 0.04
            glBegin(GL_LINE_LOOP)
            for k in range(20):
                a = 2 * math.pi * k / 20
                glVertex3f(x + r * math.cos(a), y + r * math.sin(a), z)
            glEnd()
            if z > 0.02:
                glEnable(GL_LINE_STIPPLE)
                glLineStipple(1, 0x3333)
                glBegin(GL_LINES)
                glVertex3f(x, y, 0.0)
                glVertex3f(x, y, z)
                glEnd()
                glDisable(GL_LINE_STIPPLE)
        glEnable(GL_DEPTH_TEST)

    def _draw_guides(self):
        self._draw_poi_markers()
        if not self._show_guides or not self._guides:
            return
        glDisable(GL_DEPTH_TEST)
        glPointSize(7.0)
        glColor4f(*_GUIDE_RGB, 1.0)
        glBegin(GL_POINTS)
        for x, y, _ in self._guides:
            glVertex3f(x, y, 0.0)
        glEnd()
        glLineWidth(1.5)
        for g in self._guides:
            selected = self._is_selected(g)
            hover = self._picking and self._pick_hover is not None and \
                math.hypot(g[0] - self._pick_hover[0], g[1] - self._pick_hover[1]) < 1e-3
            r = 0.09 if selected or hover else 0.05
            glColor4f(*((1.0, 1.0, 1.0) if selected else _GUIDE_RGB), 0.9)
            glBegin(GL_LINE_LOOP)
            for k in range(20):
                a = 2 * math.pi * k / 20
                glVertex3f(g[0] + r * math.cos(a), g[1] + r * math.sin(a), 0.0)
            glEnd()
        glEnable(GL_DEPTH_TEST)

    def _closes_loop(self, point) -> bool:
        """A click on (near) the first point, with 3+ points: closes the wall."""
        if len(self._pick_path) < 3:
            return False
        fx, fy = self._pick_path[0]
        return math.hypot(point[0] - fx, point[1] - fy) <= _CLOSE_LOOP_M

    def _pick_click(self, pos: QPoint, straight: bool):
        point = self._floor_at(pos, straight)
        if point is None:
            return
        if self._pick_points == 1:
            self.cancel_floor_pick(notify=False)
            self.floor_point_picked.emit(point)
            return
        if self._closes_loop(point):
            self.finish_floor_path(closed=True)
            return
        self._pick_path.append(point)
        self.update()

    def _draw_pick_preview(self):
        """The wall being drawn: its points, and a line on to the mouse."""
        glDisable(GL_DEPTH_TEST)
        glColor4f(*to_rgb("#F1C40F"), 1.0)
        path = list(self._pick_path)
        if self._pick_hover is not None:
            path.append(self._pick_hover)
        glPointSize(9.0)
        glBegin(GL_POINTS)
        for x, y in path:
            glVertex3f(x, y, 0.0)
        glEnd()
        if self._pick_hover is not None and self._closes_loop(self._pick_hover):
            glPointSize(16.0)                       # the first point: click it to close
            glBegin(GL_POINTS)
            glVertex3f(*self._pick_path[0], 0.0)
            glEnd()
        if len(path) >= 2:
            glLineWidth(3.0)
            glBegin(GL_LINE_STRIP)
            for x, y in path:
                glVertex3f(x, y, 0.0)
            glEnd()
        glEnable(GL_DEPTH_TEST)

    def set_pins(self, pins: dict[str, tuple], guides: list[tuple] = ()):
        """
        Pins to draw: name → (position, rgb, ghost). ghost: dashed and hollow
        (where a start / goal belongs, in reconstruction). guides: lines
        (from, to) drawn over everything.
        """
        self._pins = dict(pins)
        self._pin_guides = list(guides)
        self.update()

    def _draw_pins(self):
        for position, rgb, ghost in self._pins.values():
            x, y, z = position
            glColor4f(*rgb, 0.9 if not ghost else 0.8)
            if ghost:
                glEnable(GL_LINE_STIPPLE)
                glLineStipple(2, 0x0F0F)
            glLineWidth(2.5)
            glBegin(GL_LINES)                     # the pole
            glVertex3f(x, y, 0.0)
            glVertex3f(x, y, z)
            glEnd()
            glBegin(GL_LINE_LOOP)                 # a ring on the floor
            for k in range(24):
                a = 2 * math.pi * k / 24
                glVertex3f(x + 0.15 * math.cos(a), y + 0.15 * math.sin(a), 0.002)
            glEnd()
            if ghost:
                glDisable(GL_LINE_STIPPLE)
            glPointSize(8.0 if ghost else 14.0)
            glBegin(GL_POINTS)
            glVertex3f(x, y, z)
            glEnd()
        if self._pin_guides:
            glDisable(GL_DEPTH_TEST)
            glLineWidth(2.5)
            glColor4f(1.0, 1.0, 1.0, 0.9)
            glBegin(GL_LINES)
            for a, b in self._pin_guides:
                glVertex3f(*a)
                glVertex3f(*b)
            glEnd()
            glEnable(GL_DEPTH_TEST)

    def set_targets(self, targets: dict[str, tuple] | None):
        """
        Show where each obstacle belongs (name → (position, quaternion)), or
        None to leave reconstruction. While targets are set, obstacles with
        no live pose (not tracked) are drawn only as their target ghost, and
        hulls that are not targets (extra live obstacles) only when tracked.
        """
        self._targets = dict(targets or {})
        if not self._targets:
            self._status_colours = {}
        self.update()

    def set_status_colours(self, colours: dict[str, tuple]):
        """Per-obstacle RGB colours (0-1) that replace the palette colour."""
        self._status_colours = dict(colours)
        self.update()

    def set_selected(self, names):
        """Highlight the named obstacle(s): a name, a list of names, or None."""
        self._selected = {names} if isinstance(names, str) else set(names or ())
        self.update()

    def set_boundary_visible(self, visible: bool):
        self._show_boundary = visible
        self.update()

    def clear(self):
        self._hulls.clear()
        self._boundary    = None
        self._selected    = set()
        self._colour_map.clear()
        self._poses.clear()
        self._targets.clear()
        self._status_colours.clear()
        self._fixed_poses.clear()
        self._pins.clear()
        self._pin_guides.clear()
        self._guides = []
        self._poi_markers = []
        self._selected_guide = None
        self.update()

    # ------------------------------------------------------------------
    # OpenGL lifecycle
    # ------------------------------------------------------------------

    def initializeGL(self):
        glClearColor(0.13, 0.14, 0.16, 1.0)   # dark background
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_LINE_SMOOTH)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

    def resizeGL(self, w: int, h: int):
        glViewport(0, 0, w, max(h, 1))
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, w / max(h, 1), 0.01, 100.0)
        glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()

        # Apply camera transform
        glTranslatef(0.0, 0.0, -self._distance)
        glRotatef(-self._elevation, 1.0, 0.0, 0.0)
        glRotatef( self._azimuth,   0.0, 0.0, 1.0)
        glTranslatef(-self._pan_x, -self._pan_y, 0.0)

        # Scene elements
        self._draw_grid()
        self._draw_axes()
        self._draw_cameras()

        if self._show_boundary and self._boundary is not None:
            self._draw_boundary(self._boundary)

        for name, hull in self._hulls.items():
            colour    = self._status_colours.get(name) or self._colour(name)
            selected  = name in self._selected
            pose      = self._poses.get(name)
            if name in self._targets:
                self._draw_ghost(hull, colour, self._targets[name])
            if self._targets and pose is None:
                continue                      # reconstructing, not tracked: no live shape
            self._draw_hull(hull, colour, selected)

        # Guide lines last, over everything
        for name, hull in self._hulls.items():
            if name in self._targets and name in self._poses:
                colour = self._status_colours.get(name) or self._colour(name)
                self._draw_guide(hull, colour, self._poses[name], self._targets[name])

        self._draw_pins()
        self._draw_guides()
        if self._picking:
            self._draw_pick_preview()

    def _colour(self, name: str) -> tuple:
        """The obstacle's own colour, else its palette colour."""
        hull = self._hulls.get(name)
        if hull is not None and hull.colour:
            return to_rgb(hull.colour)
        return self._colour_map.get(name, _COLOURS[0])

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_grid(self):
        """Draw a subtle floor grid at Z=0."""
        glLineWidth(0.5)
        glColor4f(0.3, 0.3, 0.3, 0.6)
        glBegin(GL_LINES)
        steps = int(_GRID_SIZE / _GRID_STEP)
        for i in range(-steps, steps + 1):
            x = i * _GRID_STEP
            glVertex3f(x,        -_GRID_SIZE, 0.0)
            glVertex3f(x,         _GRID_SIZE, 0.0)
            glVertex3f(-_GRID_SIZE, x,        0.0)
            glVertex3f( _GRID_SIZE, x,        0.0)
        glEnd()

    def _draw_axes(self):
        """Draw X (red), Y (green), Z (blue) axes at the world origin."""
        glLineWidth(2.0)
        glBegin(GL_LINES)

        glColor4f(0.9, 0.2, 0.2, 1.0)        # X — red
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(_AXIS_LENGTH, 0.0, 0.0)

        glColor4f(0.2, 0.8, 0.2, 1.0)        # Y — green
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(0.0, _AXIS_LENGTH, 0.0)

        glColor4f(0.2, 0.4, 0.9, 1.0)        # Z — blue
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(0.0, 0.0, _AXIS_LENGTH)

        glEnd()

        # Small axis labels as coloured dots at the tips
        glPointSize(5.0)
        glBegin(GL_POINTS)
        glColor4f(0.9, 0.2, 0.2, 1.0); glVertex3f(_AXIS_LENGTH, 0.0, 0.0)
        glColor4f(0.2, 0.8, 0.2, 1.0); glVertex3f(0.0, _AXIS_LENGTH, 0.0)
        glColor4f(0.2, 0.4, 0.9, 1.0); glVertex3f(0.0, 0.0, _AXIS_LENGTH)
        glEnd()

    def _draw_cameras(self):
        """All cameras as small dim dots at their real positions."""
        if not self._cameras:
            return
        r, g, b = _BOUNDARY_COLOUR
        glPointSize(4.0)
        glColor4f(r, g, b, 0.45)
        glBegin(GL_POINTS)
        for cam in self._cameras:
            glVertex3f(cam.position.x, cam.position.y, cam.position.z)
        glEnd()

    def _draw_boundary(self, boundary: BoundaryResult):
        """Draw the room boundary floor polygon and optional walls."""
        r, g, b = _BOUNDARY_COLOUR
        verts = boundary.floor_vertices
        faces = boundary.floor_faces

        # Filled floor — very transparent
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(1.0, 1.0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glColor4f(r, g, b, 0.08)
        self._draw_faces(verts, faces)
        glDisable(GL_POLYGON_OFFSET_FILL)

        # Floor outline
        glLineWidth(1.5)
        glColor4f(r, g, b, 0.7)
        glBegin(GL_LINE_LOOP)
        for pt in verts:
            glVertex3f(pt[0], pt[1], pt[2])
        glEnd()

        # Corner camera positions
        glPointSize(6.0)
        glColor4f(r, g, b, 1.0)
        glBegin(GL_POINTS)
        for cam in boundary.corner_cameras:
            glVertex3f(cam.position.x, cam.position.y, cam.position.z)
        glEnd()

        # Wall panels
        for verts_w, faces_w in boundary.wall_meshes:
            glColor4f(r, g, b, 0.12)
            self._draw_faces(verts_w, faces_w)
            glLineWidth(0.8)
            glColor4f(r, g, b, 0.4)
            self._draw_wireframe(verts_w, faces_w)

    def _draw_hull(
        self,
        hull:     HullResult,
        colour:   tuple,
        selected: bool,
    ):
        """
        Draw one obstacle hull — filled faces + wireframe overlay.

        Hull vertices are in body-local frame (centred at origin).
        We apply the body's world-space pose as a GL matrix transform
        so each obstacle appears at its correct position and orientation.
        """
        r, g, b = colour
        verts   = hull.vertices
        faces   = hull.faces

        glPushMatrix()
        self._apply_body_pose(hull.name)

        # Filled faces — semi-transparent; virtual walls more so (not real)
        fill_alpha = 0.75 if selected else 0.45
        if hull.virtual:
            fill_alpha *= 0.45
        glColor4f(r, g, b, fill_alpha)
        glEnable(GL_POLYGON_OFFSET_FILL)
        glPolygonOffset(1.0, 1.0)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        self._draw_faces(verts, faces)
        glDisable(GL_POLYGON_OFFSET_FILL)

        # Wireframe overlay
        wire_alpha = 1.0 if selected else 0.7
        wire_width = 2.5 if selected else 1.0
        glLineWidth(wire_width)
        glColor4f(
            min(r * 1.3, 1.0),
            min(g * 1.3, 1.0),
            min(b * 1.3, 1.0),
            wire_alpha,
        )
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
        self._draw_faces(verts, faces)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        # Selection outline — bright white halo
        if selected:
            glLineWidth(3.5)
            glColor4f(1.0, 1.0, 1.0, 0.9)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            self._draw_faces(verts, faces)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        glPopMatrix()

    def _draw_ghost(self, hull: HullResult, colour: tuple, pose: tuple):
        """The obstacle at its target pose: a dashed outline, no fill."""
        r, g, b = colour
        glPushMatrix()
        self._apply_pose(pose)
        glEnable(GL_LINE_STIPPLE)
        glLineStipple(2, 0x0F0F)                  # dashes
        glLineWidth(2.0)
        glColor4f(min(r * 1.3, 1.0), min(g * 1.3, 1.0), min(b * 1.3, 1.0), 1.0)
        self._draw_wireframe(hull.vertices, hull.faces)
        glDisable(GL_LINE_STIPPLE)
        glPopMatrix()

    def _draw_guide(self, hull: HullResult, colour: tuple, live: tuple, target: tuple):
        """A line from the live obstacle's centre to its target's centre."""
        centre = np.asarray(hull.vertices, dtype=float).mean(axis=0)
        a, b = (_to_world(centre, *live), _to_world(centre, *target))
        glDisable(GL_DEPTH_TEST)                  # visible through the obstacles
        glLineWidth(2.5)
        glColor4f(1.0, 1.0, 1.0, 0.9)
        glBegin(GL_LINES)
        glVertex3f(*a)
        glVertex3f(*b)
        glEnd()
        glPointSize(9.0)
        glColor4f(*colour, 1.0)
        glBegin(GL_POINTS)
        glVertex3f(*b)                            # where its centre belongs
        glEnd()
        glEnable(GL_DEPTH_TEST)

    def _apply_body_pose(self, name: str):
        """
        Apply the world-space pose of the named body as a GL transform.

        Converts the stored quaternion to an axis-angle representation
        for glRotatef, then applies the translation.

        If no pose is stored for this name (e.g. during mock/fixture use
        before poses are populated) the identity transform is applied and
        the hull renders at the world origin.
        """
        pose = self._poses.get(name)
        if pose is not None:
            self._apply_pose(pose)

    @staticmethod
    def _apply_pose(pose: tuple):
        """Apply a (position, quaternion) pose as a GL transform."""
        position, quaternion = pose
        px, py, pz           = position
        qx, qy, qz, qw       = quaternion

        # Translate to world position
        glTranslatef(px, py, pz)

        # Convert quaternion to axis-angle for glRotatef
        # Clamp qw to [-1, 1] to avoid acos domain errors from float noise
        qw_clamped = max(-1.0, min(1.0, qw))
        angle_rad  = 2.0 * math.acos(qw_clamped)
        angle_deg  = math.degrees(angle_rad)

        sin_half = math.sqrt(max(0.0, 1.0 - qw_clamped * qw_clamped))

        if sin_half < 1e-6:
            # Rotation is negligible — use Z axis as default (no rotation)
            ax, ay, az = 0.0, 0.0, 1.0
        else:
            ax = qx / sin_half
            ay = qy / sin_half
            az = qz / sin_half

        glRotatef(angle_deg, ax, ay, az)

    @staticmethod
    def _draw_faces(vertices: np.ndarray, faces: np.ndarray):
        """Draw filled triangles."""
        glBegin(GL_TRIANGLES)
        for face in faces:
            for idx in face:
                v = vertices[idx]
                glVertex3f(float(v[0]), float(v[1]), float(v[2]))
        glEnd()

    @staticmethod
    def _draw_wireframe(vertices: np.ndarray, faces: np.ndarray):
        """Draw wireframe edges."""
        glBegin(GL_LINES)
        for face in faces:
            for i in range(3):
                v0 = vertices[face[i]]
                v1 = vertices[face[(i + 1) % 3]]
                glVertex3f(float(v0[0]), float(v0[1]), float(v0[2]))
                glVertex3f(float(v1[0]), float(v1[1]), float(v1[2]))
        glEnd()

    # ------------------------------------------------------------------
    # Mouse navigation
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent):
        self._last_mouse = event.pos()
        self._press_pos  = event.pos()
        self._mouse_btn  = event.button()

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._picking:
            straight = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._pick_hover = self._floor_at(event.pos(), straight)
            self.update()
        if self._last_mouse is None:
            return

        dx = event.pos().x() - self._last_mouse.x()
        dy = event.pos().y() - self._last_mouse.y()
        self._last_mouse = event.pos()

        if self._mouse_btn == Qt.MouseButton.RightButton:
            # Orbit
            self._azimuth   += dx * 0.5
            self._elevation  = max(-89.0, min(89.0, self._elevation + dy * 0.5))

        elif self._mouse_btn == Qt.MouseButton.LeftButton:
            # Pan: the scene follows the mouse, along the floor
            px, py = _pan_step(dx, dy, self._azimuth, self._distance * 0.002)
            self._pan_x += px
            self._pan_y += py

        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        # Drawing a wall: a double-click finishes it (its first click placed the point)
        if self._picking and event.button() == Qt.MouseButton.LeftButton:
            self.finish_floor_path()
            return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        # Drawing a wall: a left click (not a drag, which still pans) places a point
        if (self._picking and event.button() == Qt.MouseButton.LeftButton
                and self._press_pos is not None
                and (event.pos() - self._press_pos).manhattanLength() < 5):
            straight = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self._pick_click(event.pos(), straight)
        elif (not self._picking and event.button() == Qt.MouseButton.LeftButton
                and self._press_pos is not None and self._clickable()
                and (event.pos() - self._press_pos).manhattanLength() < 5):
            self._guide_click(event.pos())                  # a click (not a pan) on a guide?
        self._last_mouse = None
        self._press_pos  = None
        self._mouse_btn  = None

    def wheelEvent(self, event: QWheelEvent):
        delta = event.angleDelta().y()
        # Zoom in/out — clamp to reasonable range
        self._distance *= 0.999 ** delta
        self._distance  = max(0.5, min(50.0, self._distance))
        self.update()

    def keyPressEvent(self, event):
        """Reset view on R key. Drawing a wall: Enter finishes, Backspace undoes, Esc cancels."""
        if event.key() == Qt.Key.Key_Escape and self._picking:
            self.cancel_floor_pick()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._picking:
            self.finish_floor_path()
        elif event.key() == Qt.Key.Key_Backspace and self._picking:
            self.undo_floor_point()
        elif event.key() == Qt.Key.Key_R:
            self._azimuth   =  45.0
            self._elevation =  30.0
            self._distance  =   6.0
            self._pan_x     =   0.0
            self._pan_y     =   0.0
            self.update()
        else:
            super().keyPressEvent(event)