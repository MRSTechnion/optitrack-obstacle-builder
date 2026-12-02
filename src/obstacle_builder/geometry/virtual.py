"""
Virtual geometry drawn in the tool — not tracked by Motive, but solid for
planners and simulators alike (they stand in for real walls, which would
block the cameras).

    WallSpec  : a wall standing on the floor between two points
    SlabSpec  : a horizontal plate between two corners, at a height
    Opening   : a gate's opening in the world (from a frame obstacle)

build_box() turns a wall or slab into a box; where a gate sits in it (its
plane roughly parallel to the box's large faces, its centre inside the
box), the gate's opening is cut out. "Box minus openings" is built from
convex pieces — every consumer (MuJoCo, FCL, Gazebo collision) needs those:

    for each side of an opening, the part of the box outside that side and
    inside the sides before it is one convex piece (half-plane clipping);
    together they are exactly the box without the opening.

extend_to_ceiling() lifts a solid obstacle's top to the ceiling: the convex
hull of its points and the same points raised to the ceiling, still convex.

World frame: Z-up, metres.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from ..natnet.types import Quaternion, RigidBody, Vector3
from .hull import HullResult, _extract_hull_mesh

logger = logging.getLogger(__name__)

# Shorter / smaller than this is not built (e.g. two clicks on the same spot)
MIN_WALL_LENGTH_M = 0.01
MIN_SIZE_M = 0.005

# A gate cuts a box when its plane is within this angle of the box's faces
_HOLE_MAX_ANGLE_DEG = 30.0
# …and its centre is within the box, plus half the gate's depth and this
_HOLE_SLACK_M = 0.05

_MIN_PIECE_AREA_M2 = 1e-6


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

@dataclass
class WallSpec:
    """
    A virtual wall: a box standing between two floor points.

    start, end : (x, y) of the wall's centre line ends
    thickness  : across the wall
    height     : from its base up (used when not to_ceiling)
    base       : height of its bottom above the floor
    to_ceiling : reach up to the ceiling instead of `height`
    """
    start:      tuple[float, float]
    end:        tuple[float, float]
    thickness:  float = 0.10
    height:     float = 2.0
    base:       float = 0.0
    to_ceiling: bool  = True

    @property
    def length(self) -> float:
        return float(np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]))

    def effective_height(self, ceiling: float | None) -> float:
        if self.to_ceiling and ceiling is not None and ceiling > self.base:
            return ceiling - self.base
        return self.height

    def box(self, ceiling: float | None):
        """(centre, yaw, size (length, thickness, height)) of the wall's box."""
        (x0, y0), (x1, y1) = self.start, self.end
        h = self.effective_height(ceiling)
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, self.base + h / 2])
        return centre, float(np.arctan2(y1 - y0, x1 - x0)), np.array([self.length, self.thickness, h])

    def to_dict(self, ceiling: float | None = None) -> dict:
        return {"type": "wall", "start": _r(self.start), "end": _r(self.end),
                "thickness": _r(self.thickness), "height": _r(self.effective_height(ceiling)),
                "base": _r(self.base), "to_ceiling": self.to_ceiling}

    @classmethod
    def from_dict(cls, d: dict) -> WallSpec:
        return cls(start=tuple(d["start"]), end=tuple(d["end"]),
                   thickness=d.get("thickness", 0.10), height=d.get("height", 2.0),
                   base=d.get("base", 0.0), to_ceiling=d.get("to_ceiling", False))


@dataclass
class SlabSpec:
    """
    A virtual slab: a horizontal plate between two opposite corners (x, y),
    its bottom at `base` above the floor — e.g. to make planners pass through
    a horizontal gate in it.
    """
    corner_a:  tuple[float, float]
    corner_b:  tuple[float, float]
    base:      float = 1.0
    thickness: float = 0.05

    def box(self, ceiling: float | None = None):
        (xa, ya), (xb, yb) = self.corner_a, self.corner_b
        centre = np.array([(xa + xb) / 2, (ya + yb) / 2, self.base + self.thickness / 2])
        return centre, 0.0, np.array([abs(xb - xa), abs(yb - ya), self.thickness])

    def to_dict(self, ceiling: float | None = None) -> dict:
        return {"type": "slab", "corner_a": _r(self.corner_a), "corner_b": _r(self.corner_b),
                "base": _r(self.base), "thickness": _r(self.thickness)}

    @classmethod
    def from_dict(cls, d: dict) -> SlabSpec:
        return cls(corner_a=tuple(d["corner_a"]), corner_b=tuple(d["corner_b"]),
                   base=d.get("base", 1.0), thickness=d.get("thickness", 0.05))


def spec_from_dict(d: dict) -> WallSpec | SlabSpec | None:
    """The drawn box saved in a scene.json "shape", or None."""
    kind = (d or {}).get("type")
    return WallSpec.from_dict(d) if kind == "wall" else \
        SlabSpec.from_dict(d) if kind == "slab" else None


@dataclass
class Opening:
    """A gate's opening in the world: corners in order, plane normal, bar depth."""
    name:    str
    corners: np.ndarray          # (k, 3) world
    normal:  np.ndarray          # (3,) world, unit
    depth:   float

    @classmethod
    def of(cls, hull: HullResult, body: RigidBody) -> Opening | None:
        """The opening of a frame obstacle at its body's pose, or None."""
        if hull.opening is None or hull.frame is None:
            return None
        corners, normal = hull.opening
        rot = Rotation.from_quat(body.orientation.as_tuple())
        return cls(hull.name, rot.apply(corners) + body.position.as_tuple(),
                   rot.apply(normal), hull.frame.depth)


# ---------------------------------------------------------------------------
# Boxes with openings
# ---------------------------------------------------------------------------

def build_box(
    name:     str,
    spec:     WallSpec | SlabSpec,
    ceiling:  float | None = None,
    openings: list[Opening] = (),
) -> tuple[HullResult, RigidBody] | None:
    """
    A drawn wall or slab: its geometry (body frame: centred, turned by its
    yaw) with the openings of the gates in it cut out, and the stand-in rigid
    body that carries its pose. None if it is too small.
    """
    centre, yaw, size = spec.box(ceiling)
    if isinstance(spec, WallSpec) and spec.length < MIN_WALL_LENGTH_M:
        return None
    if (size < MIN_SIZE_M).any():
        return None
    rot = Rotation.from_euler("z", yaw)
    half = size / 2
    thin = int(np.argmin(size))                        # across the wall / slab
    i, j = [a for a in range(3) if a != thin]           # its face

    outer = np.array([(-half[i], -half[j]), (half[i], -half[j]),
                      (half[i], half[j]), (-half[i], half[j])])
    pieces, cut = [outer], []
    for op in openings:
        hole = _hole_in_box(op, centre, rot, half, thin, i, j)
        if hole is None:
            continue
        cut.append(op.name)
        pieces = [p for piece in pieces for p in _subtract(piece, hole)]

    parts = [_prism(p, half[thin], thin, i, j) for p in pieces
             if _area(p) > _MIN_PIECE_AREA_M2]
    if not parts:
        return None
    vertices = np.vstack([v for v, _ in parts])
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    faces = np.vstack([f + o for (_, f), o in zip(parts, offsets, strict=True)])
    hull = HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = float(sum(_area(p) for p in pieces if _area(p) > _MIN_PIECE_AREA_M2)
                                * size[thin]),
        centroid_offset = np.zeros(3),
        name            = name,
        parts           = parts if cut else None,       # a plain box is convex
        wall            = spec,
        holes           = cut,
    )
    qx, qy, qz, qw = rot.as_quat()
    body = RigidBody(body_id=-1, name=name, position=Vector3(*centre),
                     orientation=Quaternion(qx, qy, qz, qw), markers=[])
    return hull, body


def _hole_in_box(op: Opening, centre, rot, half, thin, i, j) -> np.ndarray | None:
    """The opening as a CCW polygon on the box's face, if the gate is in the box."""
    local = rot.inv().apply(op.corners - centre)
    normal = rot.inv().apply(op.normal)
    if abs(normal[thin]) < np.cos(np.radians(_HOLE_MAX_ANGLE_DEG)):
        return None                                     # not parallel to the face
    c = local.mean(axis=0)
    if abs(c[i]) > half[i] or abs(c[j]) > half[j]:
        return None
    if abs(c[thin]) > half[thin] + op.depth / 2 + _HOLE_SLACK_M:
        return None                                     # beside the box, not in it
    poly = local[:, [i, j]]
    try:
        order = ConvexHull(poly).vertices               # CCW
    except QhullError:
        return None                                     # a degenerate opening
    return poly[order]


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _clip(poly: np.ndarray, a, b, keep_left: bool) -> np.ndarray:
    """Sutherland–Hodgman: the part of convex `poly` left (or right) of a→b."""
    sign = 1.0 if keep_left else -1.0
    out = []
    n = len(poly)
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        dp, dq = sign * _cross(a, b, p), sign * _cross(a, b, q)
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append(p + t * (q - p))
    return np.array(out) if len(out) >= 3 else np.empty((0, 2))


def _subtract(piece: np.ndarray, hole: np.ndarray) -> list[np.ndarray]:
    """Convex `piece` minus convex CCW `hole`, as convex pieces."""
    out, rest = [], piece
    for k in range(len(hole)):
        a, b = hole[k], hole[(k + 1) % len(hole)]
        outside = _clip(rest, a, b, keep_left=False)     # right of a CCW side = outside
        if len(outside) and _area(outside) > _MIN_PIECE_AREA_M2:
            out.append(outside)
        rest = _clip(rest, a, b, keep_left=True)
        if not len(rest):
            break
    return out                                           # what is left is inside the hole


def _area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _prism(poly: np.ndarray, half_thin: float, thin: int, i: int, j: int):
    """A 2D face polygon thickened across the box: (vertices, faces)."""
    pts = []
    for u, v in poly:
        for t in (-half_thin, half_thin):
            p = np.zeros(3)
            p[i], p[j], p[thin] = u, v, t
            pts.append(p)
    pts = np.array(pts)
    return _extract_hull_mesh(pts, ConvexHull(pts))


# ---------------------------------------------------------------------------
# Solid obstacles up to the ceiling
# ---------------------------------------------------------------------------

def extend_to_ceiling(hull: HullResult, body: RigidBody, ceiling: float) -> HullResult:
    """
    The obstacle raised to the ceiling: each convex piece becomes the convex
    hull of its points and the same points at the ceiling height (world Z),
    in the body frame. A solid obstacle becomes a column up to the ceiling;
    a frame keeps its opening — a vertical gate is closed above its top bar,
    a horizontal one gets a chimney up from its rim. A frame's bars with the
    opening above them (whose outside faces down, e.g. a closed gate's bottom
    bar) stay as they are: raising them would fill the opening. Unchanged if
    it already reaches the ceiling, or is a drawn wall.
    """
    if hull.virtual:
        return hull
    rot = Rotation.from_quat(body.orientation.as_tuple())
    pos = np.asarray(body.position.as_tuple())
    if (rot.apply(hull.vertices) + pos)[:, 2].max() >= ceiling - 1e-6:
        return hull

    def lift(vertices):
        world = rot.apply(vertices) + pos
        raised = world.copy()
        raised[:, 2] = np.maximum(raised[:, 2], ceiling)
        local = rot.inv().apply(np.vstack([world, raised]) - pos)
        ch = ConvexHull(local)
        return _extract_hull_mesh(local, ch), float(ch.volume)

    faces_down = _bars_facing_down(hull, rot)
    lifted = [((v, f), float(ConvexHull(v).volume)) if down else lift(v)
              for (v, f), down in zip(hull.convex_parts, faces_down, strict=True)]
    parts = [mesh for mesh, _ in lifted]
    vertices = np.vstack([v for v, _ in parts])
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    faces = np.vstack([f + o for (_, f), o in zip(parts, offsets, strict=True)])
    return HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = float(sum(v for _, v in lifted)),
        centroid_offset = vertices.mean(axis=0),
        name            = hull.name,
        parts           = parts if hull.parts else None,     # a solid stays one convex piece
        frame           = hull.frame,
        colour          = hull.colour,
        opening         = hull.opening,
        to_ceiling      = True,
    )


def _bars_facing_down(hull: HullResult, rot: Rotation) -> list[bool]:
    """
    For each convex piece: is it a frame bar whose outside faces down (the
    opening is above it)? Its side of the opening is the side nearest to it;
    outside is away from the opening's centre, in the frame's plane.
    """
    if hull.opening is None:
        return [False] * len(hull.convex_parts)
    corners, normal = hull.opening
    centre = corners.mean(axis=0)
    k = len(corners)
    out = []
    for verts, _ in hull.convex_parts:
        c = verts.mean(axis=0)
        best, side = np.inf, None
        for i in range(k):
            a, b = corners[i], corners[(i + 1) % k]
            t = np.clip(np.dot(c - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
            d = np.linalg.norm(c - (a + t * (b - a)))
            if d < best:
                best, side = d, (a, b)
        a, b = side
        outward = np.cross(normal, b - a)
        if np.dot(outward, (a + b) / 2 - centre) < 0:
            outward = -outward
        outward = rot.apply(outward / max(np.linalg.norm(outward), 1e-12))
        out.append(outward[2] < -1e-3)
    return out


def _r(v):
    if isinstance(v, (tuple, list, np.ndarray)):
        return [round(float(x), 6) for x in v]
    return round(float(v), 6)
