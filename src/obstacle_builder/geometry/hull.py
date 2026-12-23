"""
Geometry reconstruction from marker positions.

Pipeline per rigid body:
    1. Take world-frame marker positions (already converted by transform.py)
    2. Transform markers into body-local frame (centred at origin)
    3. Compute convex hull of local marker positions — or, for a frame
       (a gate, hoop, arch: see build_frame), one bar between each pair of
       neighbouring markers, so the opening stays empty
    4. Export hull as STL, and optionally OBJ (vertices centred at origin,
       body-local axes)

Room boundary pipeline:
    1. Take world-frame camera positions
    2. Auto-detect the 4 corner cameras (largest bounding rectangle)
    3. Project corners onto the floor plane (Z=0)
    4. Optionally extrude upward to create thin wall STLs
    5. Export boundary STL
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from stl import mesh as stl_mesh  # numpy-stl

from ..natnet.types import CameraInfo, RigidBody
from ..planning import is_reserved
from .transform import markers_to_local_frame

logger = logging.getLogger(__name__)

# Minimum number of markers needed to compute a 3D convex hull (non-coplanar)
_MIN_MARKERS_FOR_HULL = 4

# Minimum volume of a valid hull in m³ — below this the hull is degenerate
# (all markers coplanar or nearly so)
_MIN_HULL_VOLUME_M3 = 1e-6

# Wall extrusion default thickness (metres) — thin enough to be a visual
# boundary without being physically significant
_WALL_THICKNESS_M = 0.02


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FrameSpec:
    """
    A frame obstacle (gate, hoop, arch, window): bars along the markers'
    outline instead of a solid hull. The markers lie roughly in one plane,
    one at each corner of the opening, on its inner edge (the outline must
    be convex).

    width       : bar size in the frame's plane (m), outwards from the
                  markers — the opening is exactly the markers' outline
    depth       : bar size across the plane (m)
    on_edge     : the markers are on a face of the bars, not their centre:
                  the depth extends from the markers to one side
    flip        : with on_edge, extend the depth to the other side
    open_bottom : leave out the lowest side (e.g. a gate's legs on the floor)
    """
    width:       float = 0.05
    depth:       float = 0.05
    on_edge:     bool  = False
    flip:        bool  = False
    open_bottom: bool  = False

    def to_dict(self) -> dict:
        return {"type": "frame", **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> FrameSpec:
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


@dataclass
class TunnelSpec:
    """
    A tunnel: walls around a passage that goes right through the obstacle.
    The markers sit on the inner edges of its two end openings — one at
    each corner of each end (a box: 8 markers), each with a partner at the
    other end. The cross-section is convex.

    through     : which way the passage goes, among the directions the
                  markers allow (tunnel_directions), longest first: 0 is
                  the longest — a box has 3, a hexagonal tunnel 1
    thickness   : wall thickness (m), outwards from the markers — the
                  passage is exactly the markers' outline
    open_bottom : leave out the lowest wall (e.g. for a ground robot)
    """
    through:     int   = 0
    thickness:   float = 0.05
    open_bottom: bool  = False

    def to_dict(self) -> dict:
        return {"type": "tunnel", **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> TunnelSpec:
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


# Height of extruded outlines when the session's default is not set (m)
DEFAULT_EXTRUDE_HEIGHT_M = 1.0

# A rigid body whose markers all lie this low and this level is an outline
# on the floor: it is extruded (unless its shape was chosen)
_FLOOR_OUTLINE_MAX_Z_M = 0.10
_FLOOR_OUTLINE_MAX_SPREAD_M = 0.05


@dataclass
class ExtrudeSpec:
    """
    An outline on the floor, extruded straight up: one marker at each corner
    of the obstacle's cross-section (e.g. the corners of a table's footprint).
    The markers' heights are ignored — the obstacle stands from the floor up
    to `height`. The outline is convex: a shape with an inward corner (an L)
    is made of several rigid bodies, one per convex piece.

    height : metres, or None to use the session's default (Height X)
    """
    height: float | None = None

    def effective_height(self, default: float) -> float:
        return self.height if self.height is not None else default

    def to_dict(self, default: float = DEFAULT_EXTRUDE_HEIGHT_M) -> dict:
        return {"type": "extruded", "height": round(float(self.effective_height(default)), 6),
                "session_height": self.height is None}

    @classmethod
    def from_dict(cls, d: dict) -> ExtrudeSpec:
        return cls(None if d.get("session_height") else d.get("height"))


# A shape chosen for a body (name → spec): a frame, an extruded outline, or
# SOLID (a solid hull, even if it lies flat on the floor)
SOLID = "solid"


@dataclass
class HullResult:
    """
    The reconstructed geometry for one rigid body.

    vertices : np.ndarray shape (N, 3) — unique vertices of the convex hull
               in body-local frame, centred at (0,0,0)
    faces    : np.ndarray shape (M, 3) — triangle face indices into vertices
    volume   : float — hull volume in m³ (useful for sanity checking)
    centroid_offset : np.ndarray shape (3,) — offset of the geometric centre
                      from the body origin in body-local frame.
                      Usually close to (0,0,0) but not exactly if markers
                      are asymmetrically placed.
    name     : str — rigid body name, becomes the STL filename
    parts    : convex pieces [(vertices, faces), ...] when the shape is not
               convex (a frame: one per bar); None when the hull itself is.
               vertices/faces are then all the pieces together.
    frame    : the FrameSpec it was built with, or None (a solid hull)
    tunnel   : the TunnelSpec it was built with, or None
    extrude  : the ExtrudeSpec of an extruded floor outline, or None
    primitive: the PrimitiveSpec of a cylinder / box on a loose marker
               (geometry.primitive), or None
    wall     : the WallSpec / SlabSpec of a drawn virtual box (geometry.virtual),
               or None (built from markers)
    colour   : "#RRGGBB" chosen for it, or None (palette by order)
    opening  : a frame's or tunnel's opening — its corners (k, 3) in the
               body frame, in order around it (a tunnel's at mid-length) —
               and its plane's normal (body frame; a tunnel's axis)
    opening_depth : how far the opening goes along its normal: a frame's
               depth, a tunnel's length (m)
    holes    : names of the gates whose openings were cut out of a drawn box
    to_ceiling : extended up to the ceiling (geometry.virtual.extend_to_ceiling)
    to_floor   : extended down to the floor (geometry.virtual.extend_to_floor)
    """
    vertices:        np.ndarray
    faces:           np.ndarray
    volume:          float
    centroid_offset: np.ndarray
    name:            str
    parts:           list[tuple[np.ndarray, np.ndarray]] | None = None
    frame:           FrameSpec | None = None
    tunnel:          TunnelSpec | None = None
    extrude:         ExtrudeSpec | None = None
    primitive:       object | None = None          # PrimitiveSpec
    wall:            object | None = None          # WallSpec | SlabSpec
    colour:          str | None = None
    opening:         tuple[np.ndarray, np.ndarray] | None = None
    opening_depth:   float = 0.0
    holes:           list[str] = field(default_factory=list)
    to_ceiling:      bool = False
    to_floor:        bool = False

    @property
    def virtual(self) -> bool:
        """Drawn in the tool (a keep-out wall for planners), not a real object."""
        return self.wall is not None

    @property
    def convex_parts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The shape as convex pieces: the parts, or the hull itself."""
        return self.parts if self.parts else [(self.vertices, self.faces)]

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box: (min_xyz, max_xyz) in body-local frame."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def dimensions(self) -> np.ndarray:
        """Bounding box size (dx, dy, dz) in metres."""
        lo, hi = self.bounds
        return hi - lo


@dataclass
class BoundaryResult:
    """
    The room boundary geometry.

    floor_vertices : np.ndarray shape (N, 3) — floor polygon at Z=0, CCW from
                     above (N = 4 in "corners" mode)
    floor_faces    : np.ndarray shape (N-2, 3) — triangles for the floor polygon
    wall_meshes    : list of (vertices, faces) per wall panel, or empty list
                     if wall extrusion was not requested
    corner_cameras : list of CameraInfo — the cameras at the polygon vertices
    room_width_x   : float — room width in metres (see build_boundary)
    room_depth_y   : float — room depth in metres (see build_boundary)
    room_height_z  : float — mean height of corner_cameras (ceiling) in metres
    mode           : "corners", "all" or "rigid_body" — how it was built
    """
    floor_vertices:  np.ndarray
    floor_faces:     np.ndarray
    wall_meshes:     list[tuple[np.ndarray, np.ndarray]]
    corner_cameras:  list[CameraInfo]
    room_width_x:    float
    room_depth_y:    float
    room_height_z:   float
    mode:            str = "corners"


# How the floor polygon is built from the cameras (see build_boundary)
BOUNDARY_MODES = ("corners", "all", "rigid_body")

# Name of the rigid body that marks an interest area ("rigid_body" mode).
# Matched case-insensitively; never treated as an obstacle.
BOUNDARY_BODY_NAME = "boundary"



# ---------------------------------------------------------------------------
# Rigid body → convex hull
# ---------------------------------------------------------------------------

def build_hull(body: RigidBody) -> HullResult | None:
    """
    Reconstruct the convex hull geometry for one rigid body from its
    marker positions.

    The body must already be in world (Z-up) frame — call
    transform.convert_frame() before passing it here.

    Returns None if the hull cannot be computed (too few markers,
    degenerate geometry, tracking invalid).
    """
    if not body.tracking_valid:
        logger.warning(
            f"'{body.name}': skipping hull — tracking invalid. "
            "Ensure all markers are visible to the cameras."
        )
        return None

    if body.marker_count < _MIN_MARKERS_FOR_HULL:
        logger.warning(
            f"'{body.name}': only {body.marker_count} markers — "
            f"need at least {_MIN_MARKERS_FOR_HULL} non-coplanar markers "
            "for a valid 3D hull. See docs/marker_placement_guide.md."
        )
        return None

    # Get marker positions in world frame
    world_positions = body.marker_positions   # list of (x, y, z)

    # Transform into body-local frame (centred at origin, body axes)
    body_pos  = body.position.as_tuple()
    body_quat = body.orientation.as_tuple()
    local_pts = markers_to_local_frame(world_positions, body_pos, body_quat)
    # local_pts: np.ndarray shape (N, 3)

    # Check for degenerate input (all points on a line)
    if _is_collinear(local_pts):
        logger.warning(
            f"'{body.name}': all markers appear collinear — "
            "cannot build a 3D hull. Add markers on other faces."
        )
        return None

    # Compute convex hull
    try:
        hull = ConvexHull(local_pts)
    except QhullError as e:
        reason = str(e).strip().splitlines()[0] if str(e).strip() else "degenerate"
        logger.warning(f"'{body.name}': no solid hull ({reason}). Markers may be "
                       "coplanar or too close together — for a gate or hoop, use Properties → Frame.")
        return None

    # Validate volume
    if hull.volume < _MIN_HULL_VOLUME_M3:
        logger.warning(
            f"'{body.name}': hull volume {hull.volume:.2e} m³ is too small "
            "(markers likely coplanar). Add markers on a second face."
        )
        return None

    # Extract unique vertices and re-indexed faces
    vertices, faces = _extract_hull_mesh(local_pts, hull)

    # Geometric centre of the hull in local frame
    # (usually near origin, but offset if markers are asymmetric)
    centroid_offset = vertices.mean(axis=0)

    logger.info(
        f"'{body.name}': hull OK — "
        f"{len(vertices)} vertices, {len(faces)} faces, "
        f"volume={hull.volume*1e6:.1f} cm³, "
        f"dims={np.round(_dimensions(vertices)*100, 1)} cm"
    )

    return HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = hull.volume,
        centroid_offset = centroid_offset,
        name            = body.name,
    )


def build_all_hulls(
    bodies: list[RigidBody],
    shapes: dict[str, FrameSpec | TunnelSpec | ExtrudeSpec | str] | None = None,
    extrude_height: float = DEFAULT_EXTRUDE_HEIGHT_M,
) -> dict[str, HullResult]:
    """
    Build hulls for a list of rigid bodies.
    Returns a dict mapping body name → HullResult.
    Bodies named in `shapes` are built as chosen: a frame (build_frame), a
    tunnel (build_tunnel), an extruded outline (build_extruded, `extrude_height` when it has none of
    its own) or SOLID. Others are solid hulls — except an outline lying on
    the floor (is_floor_outline), which is extruded. Reserved names
    (boundary, start, goal, POI_<name>) are skipped.
    Bodies that fail hull computation are skipped (with a warning logged).
    """
    shapes = shapes or {}
    results = {}
    for body in bodies:
        if is_reserved(body.name):
            continue                     # boundary / start / goal / POI: never obstacles
        spec = shapes.get(body.name)
        if spec is None and is_floor_outline(body):
            spec = ExtrudeSpec()
        if isinstance(spec, FrameSpec):
            result = build_frame(body, spec)
        elif isinstance(spec, TunnelSpec):
            result = build_tunnel(body, spec)
        elif isinstance(spec, ExtrudeSpec):
            result = build_extruded(body, spec, extrude_height)
        else:
            result = build_hull(body)
        if result is not None:
            results[body.name] = result
    return results


# ---------------------------------------------------------------------------
# Rigid body → extruded floor outline
# ---------------------------------------------------------------------------

def is_floor_outline(body: RigidBody) -> bool:
    """3+ markers, all on the floor (low and level): a footprint to extrude."""
    if body.marker_count < 3:
        return False
    z = np.asarray(body.marker_positions, dtype=float)[:, 2]
    return z.max() <= _FLOOR_OUTLINE_MAX_Z_M and np.ptp(z) <= _FLOOR_OUTLINE_MAX_SPREAD_M


def build_extruded(body: RigidBody, spec: ExtrudeSpec,
                   default_height: float = DEFAULT_EXTRUDE_HEIGHT_M) -> HullResult | None:
    """
    An outline on the floor, extruded up: the convex outline of the markers
    seen from above, from the floor (z = 0) up to the spec's height (or
    default_height). The markers' own heights are ignored.

    Returns None if it cannot be built (tracking invalid, fewer than 3
    markers, all on a line seen from above, or no height).
    """
    if not body.tracking_valid:
        logger.warning(f"'{body.name}': skipping outline — tracking invalid.")
        return None
    if body.marker_count < 3:
        logger.warning(f"'{body.name}': an extruded outline needs at least 3 markers, "
                       f"one at each corner (has {body.marker_count}).")
        return None
    height = spec.effective_height(default_height)
    if height <= 0:
        logger.warning(f"'{body.name}': extrude height must be above the floor.")
        return None
    xy = np.asarray(body.marker_positions, dtype=float)[:, :2]
    try:
        outline = ConvexHull(xy)
    except QhullError:
        logger.warning(f"'{body.name}': its markers are on a line seen from above — "
                       "cannot extrude an outline. For a standing gate, use Properties → Frame.")
        return None
    seen_from_above = len(np.unique(np.round(xy, 2), axis=0))   # stacked markers count once
    if len(outline.vertices) < seen_from_above:
        logger.warning(f"'{body.name}': {seen_from_above - len(outline.vertices)} marker(s) inside the "
                       "outline are ignored (the outline is convex: split an L shape into "
                       "rigid bodies).")
    corners = xy[outline.vertices]
    world = np.array([(x, y, z) for x, y in corners for z in (0.0, height)])
    local = markers_to_local_frame(world, body.position.as_tuple(), body.orientation.as_tuple())
    vertices, faces = _extract_hull_mesh(local, ConvexHull(local))
    area = float(outline.volume)                        # 2D: its area
    logger.info(f"'{body.name}': outline extruded — {len(corners)} corners, "
                f"{area:.2f} m², {height:.2f} m high")
    return HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = area * height,
        centroid_offset = vertices.mean(axis=0),
        name            = body.name,
        extrude         = spec,
    )


# ---------------------------------------------------------------------------
# Rigid body → frame (gate, hoop, arch)
# ---------------------------------------------------------------------------

# A frame's markers further than this from their common plane get a warning
_FRAME_PLANE_TOL_M = 0.03


# A frame whose plane is within this angle of the floor is horizontal
_HORIZONTAL_FRAME_DEG = 30.0


def frame_is_horizontal(body: RigidBody, normal_body: np.ndarray) -> bool:
    """True if a frame lies roughly flat (its normal near world Z)."""
    n = Rotation.from_quat(body.orientation.as_tuple()).apply(normal_body)
    return abs(n[2]) > np.cos(np.radians(_HORIZONTAL_FRAME_DEG))


def build_frame(body: RigidBody, spec: FrameSpec) -> HullResult | None:
    """
    Build a frame obstacle: a straight bar between each pair of neighbouring
    markers around the outline, so the opening is empty space.

    The markers are on the inner edge of the opening. They are projected
    onto their best-fit plane and ordered around their outline (it must be
    convex; markers inside it are ignored). Each bar extends outwards from
    the outline by its width, and is lengthened at the corners to meet its
    neighbour in a mitre, so the corners are closed without sticking out.
    With spec.open_bottom, the side whose midpoint is lowest in the world is
    left out, and the bars ending there are not lengthened.

    The plane's normal (the depth direction) is fixed by the markers' layout
    in the body frame, so it stays the same between captures of the same
    rigid body; spec.flip turns the depth to the other side.

    Returns None if the frame cannot be built (tracking invalid, fewer than
    3 markers, or all on a line).
    """
    if not body.tracking_valid:
        logger.warning(f"'{body.name}': skipping frame — tracking invalid.")
        return None
    if body.marker_count < 3:
        logger.warning(f"'{body.name}': a frame needs at least 3 markers "
                       f"(has {body.marker_count}).")
        return None
    if spec.width <= 0 or spec.depth <= 0:
        raise ValueError(f"'{body.name}': frame width and depth must be positive")

    local = markers_to_local_frame(
        body.marker_positions, body.position.as_tuple(), body.orientation.as_tuple())
    world_z = np.asarray(body.marker_positions, dtype=float)[:, 2]

    # Best-fit plane: u, v span it, n is its normal
    centre = local.mean(axis=0)
    _, sv, vt = np.linalg.svd(local - centre)
    if sv[1] < 1e-6:
        logger.warning(f"'{body.name}': frame markers are on a line — cannot build a frame.")
        return None
    u, v, n = vt
    n = n if n[np.argmax(np.abs(n))] > 0 else -n            # same sign every capture
    off_plane = np.abs((local - centre) @ n).max()
    if off_plane > _FRAME_PLANE_TOL_M:
        logger.warning(f"'{body.name}': frame markers are up to {off_plane * 100:.0f} cm "
                       "off their common plane; the frame is flattened onto it.")

    # Order around the outline (CCW in the plane)
    uv = (local - centre) @ np.stack([u, v], axis=1)
    try:
        order = ConvexHull(uv).vertices
    except QhullError:
        logger.warning(f"'{body.name}': frame markers are on a line — cannot build a frame.")
        return None
    if len(order) < len(local):
        logger.warning(f"'{body.name}': {len(local) - len(order)} marker(s) inside the "
                       "frame's outline are ignored (the outline must be convex).")
    corners = centre + uv[order] @ np.stack([u, v])        # projected onto the plane

    k = len(order)
    sides = [(i, (i + 1) % k) for i in range(k)]
    open_bottom = spec.open_bottom and not frame_is_horizontal(body, n)
    if spec.open_bottom and not open_bottom:
        logger.warning(f"'{body.name}': a horizontal frame has no bottom side — "
                       "'open bottom' is ignored.")
    if open_bottom:
        lowest = min(sides, key=lambda e: world_z[order[e[0]]] + world_z[order[e[1]]])
        sides.remove(lowest)
    free_ends = set(lowest) if open_bottom else set()

    # Depth along n: centred on the markers, or from them to one side
    if spec.on_edge:
        sign = -1.0 if spec.flip else 1.0
        d0, d1 = sorted((0.0, sign * spec.depth))
    else:
        d0, d1 = -spec.depth / 2, spec.depth / 2

    parts = _bars(corners, n, spec.width, d0, d1, sides, free_ends)
    logger.info(f"'{body.name}': frame OK — {len(parts)} bars, "
                f"{spec.width * 100:g} × {spec.depth * 100:g} cm")
    return _parts_result(body.name, parts, frame=spec, opening=(corners, n),
                         opening_depth=spec.depth)


def _bars(corners: np.ndarray, n: np.ndarray, width: float, d0: float, d1: float,
          sides: list[tuple[int, int]], free_ends: set[int]) -> list:
    """
    A straight bar along each side (i, j) of the convex outline `corners`
    (in order around it, in the plane normal to n): `width` outwards from
    the outline, from d0 to d1 along n. Bars are lengthened at the corners
    to meet their neighbours in a mitre, except at `free_ends`.
    """
    k = len(corners)

    def unit(i, j):
        return (corners[j] - corners[i]) / np.linalg.norm(corners[j] - corners[i])

    def mitre(i):
        # Lengthening at corner i so neighbouring outer edges meet: w·tan(turn/2)
        cos_turn = np.clip(unit((i - 1) % k, i) @ unit(i, (i + 1) % k), -1.0, 1.0)
        return min(width * np.tan(np.arccos(cos_turn) / 2), 3 * width)

    middle = corners.mean(axis=0)
    parts = []
    for a, b in sides:
        pa, pb = corners[a], corners[b]
        along = unit(a, b)
        out = np.cross(n, along)
        if out @ ((pa + pb) / 2 - middle) < 0:             # outwards, away from the opening
            out = -out
        pa = pa if a in free_ends else pa - along * mitre(a)
        pb = pb if b in free_ends else pb + along * mitre(b)
        box = np.array([
            p + out * w + n * d
            for p in (pa, pb) for w in (0.0, width) for d in (d0, d1)
        ])
        parts.append(_extract_hull_mesh(box, ConvexHull(box)))
    return parts


def _parts_result(name: str, parts: list, **fields) -> HullResult:
    """A HullResult made of convex pieces (a frame's bars, a tunnel's walls)."""
    vertices = np.vstack([pv for pv, _ in parts])
    offsets = np.cumsum([0] + [len(pv) for pv, _ in parts[:-1]])
    faces = np.vstack([pf + o for (_, pf), o in zip(parts, offsets, strict=True)])
    return HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = float(sum(ConvexHull(pv).volume for pv, _ in parts)),
        centroid_offset = vertices.mean(axis=0),
        name            = name,
        parts           = parts,
        **fields,
    )


# ---------------------------------------------------------------------------
# Rigid body → tunnel
# ---------------------------------------------------------------------------

# Markers pair up along a tunnel direction when each one's partner is where
# the direction says, within this share of the tunnel's length (markers are
# placed by hand) — but at least _TUNNEL_PAIR_MIN_TOL_M
_TUNNEL_PAIR_TOL = 0.25
_TUNNEL_PAIR_MIN_TOL_M = 0.02
_TUNNEL_MIN_LENGTH_M = 0.05


def tunnel_directions(body: RigidBody) -> list[tuple[np.ndarray, float, list]]:
    """
    The ways a tunnel can go through the body's markers, longest first:
    (axis — a unit vector in the body frame, length, the marker pairs).

    A direction counts when the markers pair up along it: every marker has
    a partner at the other end of the tunnel, shifted by (about) the same
    vector. A box's 8 corners give its 3 sides; a hexagonal tunnel's 12
    markers give its axis only. Empty if the markers do not pair up.
    """
    local = markers_to_local_frame(
        body.marker_positions, body.position.as_tuple(), body.orientation.as_tuple())
    count = len(local)
    if count < 6 or count % 2:
        return []
    found = []
    for j in range(1, count):
        d = local[j] - local[0]                         # marker 0 to a candidate partner
        if np.linalg.norm(d) < _TUNNEL_MIN_LENGTH_M:
            continue
        pairs = _pair_along(local, d)
        if pairs is None:
            continue
        shift = np.mean([local[q] - local[p] for p, q in pairs], axis=0)
        length = float(np.linalg.norm(shift))
        axis = shift / length
        if axis[np.argmax(np.abs(axis))] < 0:            # same sign every capture
            axis = -axis
        if any(abs(axis @ a) > 0.95 for a, _, _ in found):
            continue
        found.append((axis, length, pairs))
    return sorted(found, key=lambda f: -f[1])


def _pair_along(local: np.ndarray, d: np.ndarray) -> list[tuple[int, int]] | None:
    """Pair each marker p with a marker q ≈ p + d: [(p, q), ...], or None."""
    tol = max(_TUNNEL_PAIR_MIN_TOL_M, _TUNNEL_PAIR_TOL * float(np.linalg.norm(d)))
    free = set(range(len(local)))
    pairs = []
    for i in range(len(local)):
        if i not in free:
            continue
        free.discard(i)
        # The free marker that best completes i's pair, either way round
        best = min(((float(np.linalg.norm(local[q] - local[p] - d)), p, q, k)
                    for k in free for p, q in ((i, k), (k, i))), default=None)
        if best is None or best[0] > tol:
            return None
        _, p, q, k = best
        free.discard(k)
        pairs.append((p, q))
    return pairs


def build_tunnel(body: RigidBody, spec: TunnelSpec) -> HullResult | None:
    """
    Build a tunnel: a wall along each side of its cross-section, the length
    of the tunnel, so the passage through it is empty space. It is a frame
    as deep as the tunnel is long: the cross-section is the markers' pairs
    seen along the axis (spec.through), each pair's middle at mid-length.
    The walls extend outwards from the markers by spec.thickness and meet in
    mitres. With spec.open_bottom, the lowest wall in the world is left out
    (not for a vertical shaft).

    Returns None if it cannot be built (tracking invalid, the markers do not
    pair up into two ends, or the cross-section is a line).
    """
    if not body.tracking_valid:
        logger.warning(f"'{body.name}': skipping tunnel — tracking invalid.")
        return None
    if spec.thickness <= 0:
        raise ValueError(f"'{body.name}': tunnel wall thickness must be positive")
    directions = tunnel_directions(body)
    if not directions:
        logger.warning(f"'{body.name}': a tunnel needs a marker at each corner of both "
                       "ends, each with a partner at the other end (a box: 8 markers).")
        return None
    axis, length, pairs = directions[min(max(spec.through, 0), len(directions) - 1)]

    local = markers_to_local_frame(
        body.marker_positions, body.position.as_tuple(), body.orientation.as_tuple())
    mids = np.array([(local[p] + local[q]) / 2 for p, q in pairs])
    centre = mids.mean(axis=0)
    u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    uv = (mids - centre) @ np.stack([u, v], axis=1)
    try:
        order = ConvexHull(uv).vertices
    except QhullError:
        logger.warning(f"'{body.name}': the tunnel's cross-section is a line — cannot build it.")
        return None
    corners = centre + uv[order] @ np.stack([u, v])         # at mid-length

    k = len(order)
    sides = [(i, (i + 1) % k) for i in range(k)]
    open_bottom = spec.open_bottom and not frame_is_horizontal(body, axis)
    if spec.open_bottom and not open_bottom:
        logger.warning(f"'{body.name}': a vertical tunnel has no bottom wall — "
                       "'open bottom' is ignored.")
    free_ends: set[int] = set()
    if open_bottom:
        world_z = (Rotation.from_quat(body.orientation.as_tuple()).apply(corners)
                   + body.position.as_tuple())[:, 2]
        lowest = min(sides, key=lambda e: world_z[e[0]] + world_z[e[1]])
        sides.remove(lowest)
        free_ends = set(lowest)

    parts = _bars(corners, axis, spec.thickness, -length / 2, length / 2, sides, free_ends)
    logger.info(f"'{body.name}': tunnel OK — {len(parts)} walls, {length:.2f} m long, "
                f"{spec.thickness * 100:g} cm thick")
    return _parts_result(body.name, parts, tunnel=spec, opening=(corners, axis),
                         opening_depth=length)


# ---------------------------------------------------------------------------
# Room boundary
# ---------------------------------------------------------------------------

def build_boundary(
    cameras:         list[CameraInfo],
    wall_height_m:   float | None = None,
    wall_extrude_in: bool = False,
    mode:            str = "corners",
    boundary_body:   RigidBody | None = None,
) -> BoundaryResult | None:
    """
    Build the room boundary (floor polygon at Z=0) from camera positions.

    Modes
    -----
    "corners" (default): a 4-sided floor from the 4 cameras enclosing the
        largest area — the physical corners of a rectangular truss, in any
        orientation. room_width_x / room_depth_y are the rectangle's side
        lengths. Needs >= 4 cameras.
    "all": an N-sided floor — the convex hull (outline) of all cameras.
        Makes no assumption about the room's shape (circular rig, fewer
        cameras, irregular layout). room_width_x / room_depth_y are the
        polygon's extents along X and Y. Needs >= 3 non-collinear cameras.
    "rigid_body": an interest area marked by a rigid body named "boundary"
        (BOUNDARY_BODY_NAME) with markers on the floor at its corners: the
        floor is the outline of those markers (4 markers → quadrilateral,
        more → polygon). Cameras only set room_height_z (their mean height,
        or 0 if there are none). Needs boundary_body with >= 3 visible,
        non-collinear markers.

    Parameters
    ----------
    cameras         : list of CameraInfo in world (Z-up) frame
    wall_height_m   : if not None, generate thin wall panels extruded from
                      the floor boundary up to this height (one per edge)
    wall_extrude_in : True  → extrude inward (toward room centre)
                      False → extrude outward (toward physical walls) [default]
    mode            : "corners", "all" or "rigid_body"
    boundary_body   : the "boundary" rigid body (world frame), for
                      mode="rigid_body"; ignored otherwise

    Returns None if there are too few cameras / markers for the chosen mode.
    """
    if mode not in BOUNDARY_MODES:
        raise ValueError(f"mode must be one of {BOUNDARY_MODES}, got {mode!r}")

    if mode == "rigid_body":
        if boundary_body is None:
            logger.warning(
                f"No '{BOUNDARY_BODY_NAME}' rigid body in the frame — publish it "
                "in Motive to use it as the interest area."
            )
            return None
        marker_xy = np.array([[m.position.x, m.position.y] for m in boundary_body.markers])
        idx = _outline_indices(marker_xy) if len(marker_xy) >= 3 else None
        if idx is None:
            logger.warning(
                f"'{boundary_body.name}' needs at least 3 visible, non-collinear "
                f"markers (has {len(marker_xy)})."
            )
            return None
        corners = []   # not camera-based
        floor_pts = np.array([[*marker_xy[i], 0.0] for i in idx])
    else:
        min_cameras = 4 if mode == "corners" else 3
        if len(cameras) < min_cameras:
            logger.warning(
                f"Only {len(cameras)} cameras available — need at least "
                f"{min_cameras} for the '{mode}' boundary."
            )
            return None

        if mode == "corners":
            corners = _find_corner_cameras(cameras)
            for cam in corners:
                cam.is_corner = True
        else:
            corners = _outline_cameras(cameras)
            if corners is None:
                logger.warning("Cameras are collinear — cannot build a floor polygon.")
                return None

        # Floor projection: use X, Y (Z-up frame). Z=0 is the floor.
        floor_pts = np.array([
            [c.position.x, c.position.y, 0.0]
            for c in corners
        ])

    # Sort into consistent winding order (counter-clockwise from above)
    floor_pts = _sort_polygon_ccw(floor_pts)

    # Triangulate the floor polygon (simple fan from first vertex)
    floor_faces = _triangulate_polygon(len(floor_pts))

    if mode == "corners":
        room_width_x, room_depth_y = _rectangle_dimensions(floor_pts)
    else:
        extent = floor_pts[:, :2].max(axis=0) - floor_pts[:, :2].min(axis=0)
        room_width_x, room_depth_y = float(extent[0]), float(extent[1])
    height_cams   = corners if corners else cameras
    room_height_z = float(np.mean([c.position.z for c in height_cams])) if height_cams else 0.0

    shape = {
        "corners":    "rectangle",
        "all":        f"{len(floor_pts)}-sided polygon",
        "rigid_body": f"interest area, {len(floor_pts)} sides",
    }[mode]
    logger.info(
        f"Boundary ({shape}): {room_width_x:.2f} m × {room_depth_y:.2f} m, "
        f"ceiling height {room_height_z:.2f} m"
    )

    # Optional wall panels
    wall_meshes = []
    if wall_height_m is not None and wall_height_m > 0:
        wall_meshes = _build_walls(floor_pts, wall_height_m, wall_extrude_in)
        direction   = "inward" if wall_extrude_in else "outward"
        logger.info(
            f"Generated {len(wall_meshes)} wall panels "
            f"(height={wall_height_m:.2f} m, "
            f"thickness={_WALL_THICKNESS_M:.3f} m, "
            f"direction={direction})"
        )

    return BoundaryResult(
        floor_vertices = floor_pts,
        floor_faces    = floor_faces,
        wall_meshes    = wall_meshes,
        corner_cameras = corners,
        room_width_x   = room_width_x,
        room_depth_y   = room_depth_y,
        room_height_z  = room_height_z,
        mode           = mode,
    )


def _rectangle_dimensions(floor_pts: np.ndarray) -> tuple[float, float]:
    """
    (width, depth) of a 4-corner floor, measured along its own sides (correct
    even if the truss is rotated relative to Motive's axes): width is the
    mean length of the two sides closer to the X axis, depth of the other two.
    """
    edges   = np.roll(floor_pts[:, :2], -1, axis=0) - floor_pts[:, :2]
    lengths = np.linalg.norm(edges, axis=1)
    x_like  = np.abs(edges[:, 0]) >= np.abs(edges[:, 1])
    if x_like.sum() == 2:
        return float(lengths[x_like].mean()), float(lengths[~x_like].mean())
    # rotated ~45 deg: no clear X/Y sides, use opposite-side pairs
    return float((lengths[0] + lengths[2]) / 2), float((lengths[1] + lengths[3]) / 2)


# ---------------------------------------------------------------------------
# STL export
# ---------------------------------------------------------------------------

def export_stl(vertices: np.ndarray, faces: np.ndarray, path: Path) -> None:
    """
    Write a triangle mesh to an STL file.

    Parameters
    ----------
    vertices : np.ndarray shape (N, 3)
    faces    : np.ndarray shape (M, 3) — indices into vertices
    path     : output file path (parent directory must exist)
    """
    n_faces = len(faces)
    obstacle_mesh = stl_mesh.Mesh(np.zeros(n_faces, dtype=stl_mesh.Mesh.dtype))

    for i, face in enumerate(faces):
        for j in range(3):
            obstacle_mesh.vectors[i][j] = vertices[face[j]]

    obstacle_mesh.save(str(path))
    logger.info(f"Saved STL: {path} ({n_faces} triangles)")


def export_obj(vertices: np.ndarray, faces: np.ndarray, path: Path,
               name: str, material: str | None = None,
               mtllib: str | None = None) -> None:
    """
    Write a triangle mesh to a Wavefront OBJ file: one object `name`, the
    same vertices and faces (and winding) as the STL. With `material` the
    faces use that material from the `mtllib` file next to it.
    """
    export_obj_objects([(name, vertices, faces, material)], path, mtllib, title=name)


def export_obj_objects(objects: list[tuple[str, np.ndarray, np.ndarray, str | None]],
                       path: Path, mtllib: str | None = None, title: str = "") -> None:
    """
    Write several triangle meshes to one OBJ file, each a named object
    (name, vertices, faces, material or None) — e.g. a whole scene.
    """
    lines = [f"# {title}" if title else "# OBJ", ""]
    if mtllib:
        lines.append(f"mtllib {mtllib}")
    offset = 1                                            # OBJ indices start at 1
    n_faces = 0
    for name, vertices, faces, material in objects:
        verts = np.asarray(vertices, dtype=float)
        lines.append(f"o {name}")
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
        if mtllib and material:
            lines.append(f"usemtl {material}")
        lines += [f"f {a + offset} {b + offset} {c + offset}"
                  for a, b, c in np.asarray(faces, dtype=int)]
        offset += len(verts)
        n_faces += len(faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Saved OBJ: {path} ({len(objects)} object(s), {n_faces} triangles)")


def export_hull_stl(result: HullResult, output_dir: Path) -> Path:
    """
    Export a HullResult to an STL file in output_dir.
    Returns the path of the written file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{result.name}.stl"
    export_stl(result.vertices, result.faces, path)
    return path


def export_part_stls(result: HullResult, output_dir: Path) -> list[Path]:
    """
    Export a non-convex shape's convex pieces (a frame's bars), one STL each:
    <name>.part<i>.stl. Returns [] for a convex hull (no parts).
    """
    paths = []
    for i, (verts, faces) in enumerate(result.parts or []):
        path = output_dir / f"{result.name}.part{i}.stl"
        export_stl(verts, faces, path)
        paths.append(path)
    return paths


def export_boundary_stl(result: BoundaryResult, output_dir: Path) -> list[Path]:
    """
    Export the boundary floor polygon and any wall panels to STL files.
    Returns list of paths written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # Floor
    floor_path = output_dir / "boundary.stl"
    export_stl(result.floor_vertices, result.floor_faces, floor_path)
    written.append(floor_path)

    # Walls (one STL per panel)
    for i, (verts, faces) in enumerate(result.wall_meshes):
        wall_path = output_dir / f"boundary_wall_{i}.stl"
        export_stl(verts, faces, wall_path)
        written.append(wall_path)

    return written


# ---------------------------------------------------------------------------
# Internal geometry helpers
# ---------------------------------------------------------------------------

def _extract_hull_mesh(
    points: np.ndarray,
    hull:   ConvexHull,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract a clean (vertices, faces) mesh from a scipy ConvexHull.

    scipy's hull.simplices indexes into the original points array and
    may reference interior points. We re-index to only the hull vertices.
    """
    # hull.vertices: indices of points that are on the convex hull surface
    hull_vertex_indices = hull.vertices
    vertices = points[hull_vertex_indices]

    # hull.simplices: each row is a triangle as indices into points[]
    # Remap to index into our new vertices array
    old_to_new = {old: new for new, old in enumerate(hull_vertex_indices)}
    faces = np.array([
        [old_to_new[i] for i in simplex]
        for simplex in hull.simplices
    ])

    # Ensure consistent outward-facing normals using hull equations
    faces = _fix_winding(vertices, faces, hull)

    return vertices, faces


def _fix_winding(
    vertices: np.ndarray,
    faces:    np.ndarray,
    hull:     ConvexHull,
) -> np.ndarray:
    """
    Ensure all triangle normals point outward from the hull centroid.
    scipy does not guarantee consistent winding order.
    """
    centroid = vertices.mean(axis=0)
    fixed = []
    for face in faces:
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        normal = np.cross(v1 - v0, v2 - v0)
        centre_to_face = v0 - centroid
        if np.dot(normal, centre_to_face) < 0:
            fixed.append([face[0], face[2], face[1]])   # flip winding
        else:
            fixed.append(list(face))
    return np.array(fixed)


def _is_collinear(pts: np.ndarray, tol: float = 1e-6) -> bool:
    """Return True if all points lie on a single line."""
    if len(pts) < 3:
        return True
    v0 = pts[1] - pts[0]
    for p in pts[2:]:
        cross = np.cross(v0, p - pts[0])
        if np.linalg.norm(cross) > tol:
            return False
    return True


def _dimensions(vertices: np.ndarray) -> np.ndarray:
    """Return bounding box dimensions (dx, dy, dz) in metres."""
    return vertices.max(axis=0) - vertices.min(axis=0)


def _find_corner_cameras(cameras: list[CameraInfo]) -> list[CameraInfo]:
    """
    Find the 4 cameras that form the corners of the capture volume.

    Strategy: project all cameras onto the floor plane (X, Y) and pick the
    4 cameras that enclose the largest area. For a rectangular truss these
    are the physical corners, whether or not the truss is aligned with
    Motive's axes. (Taking min/max X and Y instead picks whichever side
    camera sticks out furthest - usually a mid-side camera, not a corner.)

    If cameras are already flagged is_corner=True (e.g. from fixture data),
    those are returned directly.
    """
    # Use pre-flagged corners if available (fixture or previous detection)
    pre_flagged = [c for c in cameras if c.is_corner]
    if len(pre_flagged) == 4:
        return pre_flagged

    floor_positions = np.array([
        [c.position.x, c.position.y]
        for c in cameras
    ])
    return [cameras[i] for i in _four_largest_hull_cameras(floor_positions)]


def _four_largest_hull_cameras(
    floor_positions: np.ndarray,
) -> list[int]:
    """
    Return the indices of the 4 points enclosing the largest quadrilateral.

    The optimal 4 always lie on the convex hull of all points, so only hull
    vertices are searched (a handful, even with many cameras).
    """
    from itertools import combinations

    try:
        candidates = list(ConvexHull(floor_positions).vertices)
    except QhullError:
        candidates = list(range(len(floor_positions)))  # degenerate layout
    if len(candidates) < 4:
        candidates = list(range(len(floor_positions)))

    best_area  = -1.0
    best_combo = candidates[:4]
    for combo in combinations(candidates, 4):
        try:
            h = ConvexHull(floor_positions[list(combo)])
        except QhullError:
            continue  # degenerate quad (collinear/duplicate cameras) - skip it
        if h.volume > best_area:   # ConvexHull.volume = area in 2D
            best_area  = h.volume
            best_combo = list(combo)

    return [int(i) for i in best_combo]


def _outline_indices(xy: np.ndarray) -> list[int] | None:
    """Indices of the 2D points on their convex hull; None if collinear."""
    try:
        return [int(i) for i in ConvexHull(xy).vertices]
    except QhullError:
        return None


def _outline_cameras(cameras: list[CameraInfo]) -> list[CameraInfo] | None:
    """
    Cameras on the convex hull (outline) of the floor projection, i.e. the
    vertices of the "all cameras" floor polygon. None if they are collinear.
    """
    idx = _outline_indices(np.array([[c.position.x, c.position.y] for c in cameras]))
    return None if idx is None else [cameras[i] for i in idx]


def _sort_polygon_ccw(pts: np.ndarray) -> np.ndarray:
    """
    Sort the vertices of a convex floor polygon into counter-clockwise
    winding order (when viewed from above, i.e. from +Z).
    Uses the centroid angle approach.
    """
    centroid = pts[:, :2].mean(axis=0)
    angles   = np.arctan2(
        pts[:, 1] - centroid[1],
        pts[:, 0] - centroid[0],
    )
    order = np.argsort(angles)
    return pts[order]


def _triangulate_polygon(n_vertices: int) -> np.ndarray:
    """
    Fan triangulation of a convex polygon with n_vertices.
    Returns face indices as (N-2, 3) array.
    Triangle fan from vertex 0: (0,1,2), (0,2,3), (0,3,4), ...
    """
    faces = []
    for i in range(1, n_vertices - 1):
        faces.append([0, i, i + 1])
    return np.array(faces)


def _build_walls(
    floor_pts:       np.ndarray,
    wall_height:     float,
    extrude_inward:  bool = False,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Build thin wall panels from the floor boundary polygon.

    Each wall is a rectangular panel between two adjacent floor corners,
    extruded upward by wall_height. The panel has _WALL_THICKNESS_M depth.

    extrude_inward=False (default) → panels grow outward toward physical walls.
    extrude_inward=True            → panels grow inward into the experiment area.

    Returns a list of (vertices, faces) tuples, one per wall panel.
    """
    n = len(floor_pts)
    centroid_xy = floor_pts[:, :2].mean(axis=0)
    walls = []

    for i in range(n):
        p0 = floor_pts[i]
        p1 = floor_pts[(i + 1) % n]

        # Edge direction and perpendicular normal
        edge       = p1[:2] - p0[:2]
        edge_len   = np.linalg.norm(edge)
        if edge_len < 1e-6:
            continue

        edge_unit  = edge / edge_len
        inward     = centroid_xy - p0[:2]
        normal_ccw = np.array([-edge_unit[1], edge_unit[0]])

        # Make normal_ccw point inward first, then flip if outward was requested
        if np.dot(normal_ccw, inward) < 0:
            normal_ccw = -normal_ccw                    # now pointing inward
        if not extrude_inward:
            normal_ccw = -normal_ccw                    # flip to outward

        extrude_3d = np.array([
            normal_ccw[0] * _WALL_THICKNESS_M,
            normal_ccw[1] * _WALL_THICKNESS_M,
            0.0,
        ])

        # 8 vertices of the wall box
        # Outer face (at floor edge): p0_bot, p1_bot, p1_top, p0_top
        # Inner face (inward offset):  p0_bot_in, p1_bot_in, ...
        p0_bot     = p0.copy();             p0_bot[2]     = 0.0
        p1_bot     = p1.copy();             p1_bot[2]     = 0.0
        p0_top     = p0.copy();             p0_top[2]     = wall_height
        p1_top     = p1.copy();             p1_top[2]     = wall_height
        p0_bot_in  = p0_bot  + extrude_3d
        p1_bot_in  = p1_bot  + extrude_3d
        p0_top_in  = p0_top  + extrude_3d
        p1_top_in  = p1_top  + extrude_3d

        verts = np.array([
            p0_bot, p1_bot, p1_top, p0_top,       # 0-3: outer face
            p0_bot_in, p1_bot_in, p1_top_in, p0_top_in,  # 4-7: inner face
        ])

        # 6 faces × 2 triangles each = 12 triangles total
        faces = np.array([
            # Outer face
            [0, 1, 2], [0, 2, 3],
            # Inner face (reversed winding = inward-facing)
            [4, 6, 5], [4, 7, 6],
            # Bottom cap
            [0, 4, 1], [1, 4, 5],
            # Top cap
            [3, 2, 7], [2, 6, 7],
            # Left cap
            [0, 3, 4], [3, 7, 4],
            # Right cap
            [1, 5, 2], [2, 5, 6],
        ])

        walls.append((verts, faces))

    return walls