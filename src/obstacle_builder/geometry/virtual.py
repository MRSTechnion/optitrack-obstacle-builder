"""
Virtual geometry drawn in the tool — not tracked by Motive, but solid for
planners and simulators alike (they stand in for real walls, which would
block the cameras).

    WallSpec  : a wall standing on the floor along a line of points — one
                segment, or several (a segmented wall), optionally closed
    SlabSpec  : a horizontal plate between two corners (old sessions only)
    Opening   : a gate's opening in the world (from a frame obstacle)

build_box() turns a wall into boxes, one per segment, and fills the outside
of each bend with a wedge, so nothing slips through the corner. Where a gate
sits in a segment (its plane roughly parallel to the segment's large faces,
its centre inside it), the gate's opening is cut out. "Box minus openings"
is built from convex pieces — every consumer (MuJoCo, FCL, Gazebo collision)
needs those:

    for each side of an opening, the part of the box outside that side and
    inside the sides before it is one convex piece (half-plane clipping);
    together they are exactly the box without the opening.

extend_to_ceiling() lifts a solid obstacle's top to the ceiling: the convex
hull of its points and the same points raised to the ceiling, still convex.

World frame: Z-up, metres.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from itertools import pairwise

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

# Bends sharper than this are bevelled, not mitred (1 + cos: 0.5 → 120° turn)
_MITRE_MIN = 0.5


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

@dataclass
class WallSpec:
    """
    A virtual wall: boxes standing along a line of floor points.

    points     : (x, y) of the wall's centre line, in order (2 for one segment)
    thickness  : across the wall
    height     : from its base up (used when not to_ceiling)
    base       : height of its bottom above the floor
    to_ceiling : reach up to the ceiling instead of `height`
    closed     : also join the last point back to the first (3+ points)
    """
    points:     tuple[tuple[float, float], ...]
    thickness:  float = 0.10
    height:     float = 2.0
    base:       float = 0.0
    to_ceiling: bool  = True
    closed:     bool  = False

    def __post_init__(self):
        self.points = tuple((float(x), float(y)) for x, y in self.points)

    @classmethod
    def line(cls, start, end, **kw) -> WallSpec:
        """A straight wall from start to end."""
        return cls((tuple(start), tuple(end)), **kw)

    @property
    def start(self) -> tuple[float, float]:
        return self.points[0]

    @property
    def end(self) -> tuple[float, float]:
        return self.points[-1]

    def segments(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """(from, to) of each segment long enough to build, in order."""
        pts = [p for k, p in enumerate(self.points)
               if k == 0 or _dist(p, self.points[k - 1]) >= MIN_WALL_LENGTH_M]
        if self.closed and len(pts) >= 3 and _dist(pts[0], pts[-1]) < MIN_WALL_LENGTH_M:
            pts.pop()
        segs = list(pairwise(pts))
        if self.closed and len(pts) >= 3:
            segs.append((pts[-1], pts[0]))
        return segs

    @property
    def length(self) -> float:
        return float(sum(_dist(a, b) for a, b in self.segments()))

    def effective_height(self, ceiling: float | None) -> float:
        if self.to_ceiling and ceiling is not None and ceiling > self.base:
            return ceiling - self.base
        return self.height

    def split(self) -> list[WallSpec]:
        """One straight wall per segment, the same size (each then edited alone)."""
        return [replace(self, points=(a, b), closed=False) for a, b in self.segments()]

    def to_dict(self, ceiling: float | None = None) -> dict:
        return {"type": "wall", "points": [_r(p) for p in self.points], "closed": self.closed,
                "thickness": _r(self.thickness), "height": _r(self.effective_height(ceiling)),
                "base": _r(self.base), "to_ceiling": self.to_ceiling}

    @classmethod
    def from_dict(cls, d: dict) -> WallSpec:
        points = d.get("points") or (d["start"], d["end"])     # 1.1 had start / end
        return cls(points=tuple(tuple(p) for p in points), closed=d.get("closed", False),
                   thickness=d.get("thickness", 0.10), height=d.get("height", 2.0),
                   base=d.get("base", 0.0), to_ceiling=d.get("to_ceiling", False))


def _dist(a, b) -> float:
    return float(np.hypot(b[0] - a[0], b[1] - a[1]))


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
        """The opening of a frame or tunnel obstacle at its body's pose, or None."""
        if hull.opening is None or (hull.frame is None and hull.tunnel is None):
            return None
        corners, normal = hull.opening
        rot = Rotation.from_quat(body.orientation.as_tuple())
        depth = hull.opening_depth or (hull.frame.depth if hull.frame else 0.0)
        return cls(hull.name, rot.apply(corners) + body.position.as_tuple(),
                   rot.apply(normal), depth)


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
    A drawn wall (or an old session's slab): its geometry with the openings
    of the gates in it cut out, and the stand-in rigid body that carries its
    pose. A wall's pose is that of its first segment (centred, turned by its
    yaw); its other segments and the wedges at its bends are placed relative
    to it. None if it is too small.
    """
    if isinstance(spec, SlabSpec):
        centre, yaw, size = spec.box(ceiling)
        boxes = [(centre, yaw, size)]
    else:
        h = spec.effective_height(ceiling)
        boxes = [_segment_box(a, b, spec.thickness, spec.base, h) for a, b in spec.segments()]
    if not boxes or any((size < MIN_SIZE_M).any() for _, _, size in boxes):
        return None

    centre0, yaw0 = boxes[0][0], boxes[0][1]
    rot0 = Rotation.from_euler("z", yaw0)

    def to_body(vertices, centre, rot):
        return rot0.inv().apply(rot.apply(vertices) + centre - centre0)

    parts, volume, cut = [], 0.0, []
    for centre, yaw, size in boxes:
        rot = Rotation.from_euler("z", yaw)
        pieces, holes, v = _box_pieces(centre, rot, size, openings)
        parts += [(to_body(verts, centre, rot), faces) for verts, faces in pieces]
        volume += v
        cut += [n for n in holes if n not in cut]
    if isinstance(spec, WallSpec):
        for wedge, v in _corner_wedges(spec, ceiling):
            parts.append((to_body(wedge[0], np.zeros(3), Rotation.identity()), wedge[1]))
            volume += v
    if not parts:
        return None

    vertices = np.vstack([v for v, _ in parts])
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    faces = np.vstack([f + o for (_, f), o in zip(parts, offsets, strict=True)])
    hull = HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = float(volume),
        centroid_offset = np.zeros(3),
        name            = name,
        parts           = parts if len(parts) > 1 else None,   # one plain box is convex
        wall            = spec,
        holes           = cut,
    )
    qx, qy, qz, qw = rot0.as_quat()
    body = RigidBody(body_id=-1, name=name, position=Vector3(*centre0),
                     orientation=Quaternion(qx, qy, qz, qw), markers=[])
    return hull, body


def _segment_box(a, b, thickness: float, base: float, height: float):
    """(centre, yaw, size (length, thickness, height)) of one wall segment."""
    (x0, y0), (x1, y1) = a, b
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, base + height / 2])
    return centre, float(np.arctan2(y1 - y0, x1 - x0)), np.array([_dist(a, b), thickness, height])


def _box_pieces(centre, rot: Rotation, size, openings):
    """
    One box (local frame: centred, axes along its size) minus the openings of
    the gates in it: convex (vertices, faces) pieces, the names of the gates
    cut, and its volume.
    """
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
    pieces = [p for p in pieces if _area(p) > _MIN_PIECE_AREA_M2]
    return ([_prism(p, half[thin], thin, i, j) for p in pieces], cut,
            sum(_area(p) for p in pieces) * size[thin])


def _corner_wedges(spec: WallSpec, ceiling: float | None):
    """
    At each bend, the wedge that closes the outside of the corner: up to the
    point where the outer faces meet (a mitred, square corner), or cut off
    (bevelled) at sharp bends, where that point would stick out far. World
    frame; with its volume (the gap it fills, not the overlap inside the bend).
    """
    segs = spec.segments()
    if len(segs) < 2:
        return []
    pairs = list(pairwise(segs))
    if spec.closed and len(segs) >= 3:
        pairs.append((segs[-1], segs[0]))
    h, half_t = spec.effective_height(ceiling), spec.thickness / 2
    out = []
    for (a, v), (_, b) in pairs:
        d1 = np.subtract(v, a) / _dist(a, v)
        d2 = np.subtract(b, v) / _dist(v, b)
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-3:
            continue                                    # (almost) straight on: no gap
        n1, n2 = np.array([-d1[1], d1[0]]), np.array([-d2[1], d2[0]])
        outer = -np.sign(cross) * half_t                # the outside of the bend
        v = np.asarray(v, dtype=float)
        flat = [v, v + outer * n1, v + outer * n2]
        cos = float(np.dot(n1, n2))
        if 1 + cos >= _MITRE_MIN:                       # not too sharp: mitre
            flat.append(v + outer * (n1 + n2) / (1 + cos))
        flat = np.array(flat)
        try:
            area = float(ConvexHull(flat).volume)       # 2D: its area
            pts = np.array([(x, y, z) for x, y in flat for z in (spec.base, spec.base + h)])
            mesh = _extract_hull_mesh(pts, ConvexHull(pts))
        except QhullError:
            continue
        out.append((mesh, area * h))
    return out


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
    return _extend(hull, body, ceiling, up=True)


ON_FLOOR_M = 0.05     # lowest marker this near the floor: it stands on it


def stands_on_floor(body: RigidBody, floor: float = 0.0) -> bool:
    """
    Does the obstacle stand on the floor — its lowest marker (world Z) within
    ON_FLOOR_M of it? Then it is extended to the floor by default: the gap
    under it is only the markers' own height.
    """
    zs = [p[2] for p in body.marker_positions]
    return bool(zs) and min(zs) - floor <= ON_FLOOR_M


def extend_to_floor(hull: HullResult, body: RigidBody, floor: float = 0.0) -> HullResult:
    """
    The obstacle lowered to the floor (world Z = `floor`) — the mirror of
    extend_to_ceiling: a solid obstacle reaches down to the floor (markers
    have some height, so a hull through their centres floats a little); a
    vertical gate is closed below its bottom bar (its legs), a horizontal one
    gets a skirt down from its rim. A frame's bars with the opening below
    them (e.g. a gate's top bar) stay as they are. Unchanged if it already
    reaches the floor, or is a drawn wall.
    """
    return _extend(hull, body, floor, up=False)


def _extend(hull: HullResult, body: RigidBody, z: float, up: bool) -> HullResult:
    """Each convex piece stretched (world Z) up to / down to height z."""
    if hull.virtual:
        return hull
    rot = Rotation.from_quat(body.orientation.as_tuple())
    pos = np.asarray(body.position.as_tuple())
    heights = (rot.apply(hull.vertices) + pos)[:, 2]
    if (heights.max() >= z - 1e-6) if up else (heights.min() <= z + 1e-6):
        return hull

    def stretch(vertices):
        world = rot.apply(vertices) + pos
        moved = world.copy()
        moved[:, 2] = np.maximum(moved[:, 2], z) if up else np.minimum(moved[:, 2], z)
        local = rot.inv().apply(np.vstack([world, moved]) - pos)
        ch = ConvexHull(local)
        return _extract_hull_mesh(local, ch), float(ch.volume)

    # Bars whose outside faces away from z: stretching them would fill the opening
    keep = _bars_facing(hull, rot, down=up)
    stretched = [((v, f), float(ConvexHull(v).volume)) if k else stretch(v)
                 for (v, f), k in zip(hull.convex_parts, keep, strict=True)]
    parts = [mesh for mesh, _ in stretched]
    vertices = np.vstack([v for v, _ in parts])
    offsets = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    faces = np.vstack([f + o for (_, f), o in zip(parts, offsets, strict=True)])
    return replace(
        hull,
        vertices        = vertices,
        faces           = faces,
        volume          = float(sum(v for _, v in stretched)),
        centroid_offset = vertices.mean(axis=0),
        parts           = parts if hull.parts else None,     # a solid stays one convex piece
        **({"to_ceiling": True} if up else {"to_floor": True}),
    )


# A bar faces up / down when its outside points more than this far above /
# below horizontal. Hand-placed markers make a gate's legs or a tunnel's
# side walls lean a degree or so; they still face sideways (and extend),
# while e.g. a chamfered gate's 45° shoulders face up (and are kept).
_FACING_MIN_DEG = 20.0


def _bars_facing(hull: HullResult, rot: Rotation, down: bool) -> list[bool]:
    """
    For each convex piece: is it a frame bar (or tunnel wall) whose outside
    faces down (the opening is above it) — or up, with down=False? Its side
    of the opening is the side nearest to it; outside is away from the
    opening's centre, in the opening's plane. Facing means more than
    _FACING_MIN_DEG below / above horizontal.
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
        limit = np.sin(np.radians(_FACING_MIN_DEG))
        out.append(outward[2] < -limit if down else outward[2] > limit)
    return out


def _r(v):
    if isinstance(v, (tuple, list, np.ndarray)):
        return [round(float(x), 6) for x in v]
    return round(float(v), 6)
