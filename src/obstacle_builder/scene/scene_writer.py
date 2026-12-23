"""
Scene writer — assembles and exports a complete session.

Takes HullResult and BoundaryResult objects (already in world/Z-up frame)
and writes:

    <output_dir>/
        session_YYYYMMDD_HHMMSS/
            models/
                <name>.stl          one per rigid body
                boundary.stl        floor polygon
                boundary_wall_0.stl  )
                boundary_wall_1.stl  ) only if wall extrusion requested
                ...                  )
                *.obj + materials.mtl   the same meshes as OBJ (optional)
            scene.json
            scene.obj + scene.mtl       the whole scene as one OBJ (optional)

scene.json is the universal interface consumed by all downstream adapters
(Gazebo, ROS 2, Unity, etc.). See docs/scene_json_spec.md for the schema.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from stl import mesh as stl_mesh  # numpy-stl

from .. import planning
from ..colours import default_colour, normalise, to_rgb
from ..geometry.hull import (
    DEFAULT_EXTRUDE_HEIGHT_M,
    BoundaryResult,
    ExtrudeSpec,
    FrameSpec,
    HullResult,
    TunnelSpec,
    _triangulate_polygon,
    export_boundary_stl,
    export_hull_stl,
    export_obj,
    export_obj_objects,
    export_part_stls,
)
from ..geometry.primitive import primitive_from_dict
from ..geometry.virtual import spec_from_dict
from ..natnet.types import CameraInfo, Quaternion, RigidBody, Vector3

logger = logging.getLogger(__name__)

# scene.json schema version — bump when the format changes
# 1.1: optional "shape" and "parts" per model (frame obstacles), "type":
#      "virtual" models (walls and slabs drawn in the tool), "holes",
#      "to_ceiling", "ceiling_m", and "planning" (start / goal)
# 1.2: a wall's "shape" has "points" (and "closed") instead of "start" / "end"
# 1.3: "extruded" shapes (floor outlines) and "extrude_height_m"; "cylinder"
#      and "box" shapes (static obstacles on one loose marker); "to_floor";
#      planning "source": "marker"; "tunnel" shapes
# 1.4: planning "pois" (named points of interest)
# 1.5: "mesh_formats" — ["stl"], or ["stl", "obj"] when OBJs were written too;
#      "scene_obj" — the whole scene as one OBJ, or null
_SCHEMA_VERSION = "1.5"

BOUNDARY_COLOUR = "#4D88D3"          # the room boundary's blue (as in the 3D view)
_MTLLIB = "materials.mtl"
_SCENE_OBJ, _SCENE_MTL = "scene.obj", "scene.mtl"
_VIRTUAL_OPACITY = 0.35              # virtual walls/slabs: see-through, as in Gazebo


# ---------------------------------------------------------------------------
# Session dataclass — everything needed for one export
# ---------------------------------------------------------------------------

@dataclass
class Session:
    """
    All the data for one export session.

    hulls        : dict mapping body name → HullResult
    boundary     : BoundaryResult (room boundary geometry), or None
    rigid_bodies : original RigidBody list (for metadata like marker_count)
    convention   : "z_up" or "y_up" — the coordinate convention used
    wall_height  : wall extrusion height in metres, or None
    wall_extrude_in : True = inward, False = outward
    notes        : optional free-text notes stored in scene.json
    ceiling      : the room's ceiling height (m), or None
    planning     : start / goal for path planning (planning.PlanningPoint), or {}
    pois         : points of interest (name → planning.PlanningPoint), or {}
    extrude_height : the session's height for extruded outlines (m)
    obj          : also write every mesh as OBJ (+ materials.mtl with colours)
    scene_obj    : also write the whole scene as one OBJ (scene.obj + scene.mtl)
    """
    hulls:           dict[str, HullResult]
    boundary:        BoundaryResult | None
    rigid_bodies:    list[RigidBody]
    convention:      str = "z_up"
    wall_height:     float | None = None
    wall_extrude_in: bool = False
    notes:           str = ""
    ceiling:         float | None = None
    planning:        dict = field(default_factory=dict)
    extrude_height:  float = DEFAULT_EXTRUDE_HEIGHT_M
    pois:            dict = field(default_factory=dict)
    obj:             bool = False
    scene_obj:       bool = False


# ---------------------------------------------------------------------------
# Main export function
# ---------------------------------------------------------------------------

def export_session(
    session:    Session,
    output_dir: Path,
    name:       str | None = None,
    *,
    replace:    bool = False,
    discard:    Callable[[Path], None] = shutil.rmtree,
) -> Path:
    """
    Export a complete session to disk, into a folder under output_dir:
        output_dir/session_YYYYMMDD_HHMMSS/      (default)
        output_dir/<name>/                       (name given)

    The session is written to a temporary folder next to it and only takes
    its name once complete, so a failed export leaves nothing behind (and,
    when replacing, the old session untouched).

    Returns the path of the session directory. Raises FileExistsError if a
    folder of that name exists, unless replace=True: the old folder (with
    anything else in it) is then passed to `discard` — deleted by default;
    the GUI moves it to the Trash instead.

    Parameters
    ----------
    session    : Session object with all geometry results
    output_dir : parent directory (created if missing)
    name       : the session folder's name; default session_<date>_<time>
    replace    : replace an existing session folder of that name
    discard    : what to do with the replaced folder
    """
    if name is None:
        name = session_folder_name("session", add_time=True)
    final_dir = Path(output_dir) / name
    if final_dir.exists() and not replace:
        raise FileExistsError(f"Session folder already exists: {final_dir}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f".{name}.", suffix=".partial", dir=final_dir.parent))
    try:
        _write_session(session, work_dir)
        if final_dir.exists():
            discard(final_dir)
            if final_dir.exists():
                raise OSError(f"Could not remove the old session: {final_dir}")
        work_dir.rename(final_dir)
    except BaseException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    logger.info(f"Session saved: {final_dir}")
    return final_dir


def _write_session(session: Session, session_dir: Path) -> None:
    """Write the STLs and scene.json of `session` into the (empty) session_dir."""
    models_dir   = session_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Exporting session to: {session_dir}")

    # --- Export STL files ---------------------------------------------------

    stl_records = []   # list of dicts — becomes the "models" array in scene.json

    # One STL per rigid body hull
    for name, hull in session.hulls.items():
        stl_path     = export_hull_stl(hull, models_dir)
        body         = _find_body(session.rigid_bodies, name)
        marker_count = body.marker_count if body else len(hull.vertices)

        # World-space pose comes from the original rigid body
        # (hull vertices are in body-local frame; pose places them in the world)
        position, quaternion = _get_world_pose(body)

        record = {
            "name":         name,
            "stl":          f"models/{stl_path.name}",
            "position":     _fmt_vec(position),
            "quaternion":   _fmt_quat(quaternion),
            "type":         "virtual" if hull.virtual else "obstacle",
            "marker_count": marker_count,
            "hull_volume_m3":    round(hull.volume, 6),
            "dimensions_m": _fmt_vec(hull.dimensions),
        }
        if hull.frame is not None:
            record["shape"] = {k: (round(v, 6) if isinstance(v, float) else v)
                               for k, v in hull.frame.to_dict().items()}
        if hull.tunnel is not None:
            record["shape"] = {**{k: (round(v, 6) if isinstance(v, float) else v)
                                  for k, v in hull.tunnel.to_dict().items()},
                               "length_m": round(hull.opening_depth, 6)}
        if hull.extrude is not None:
            record["shape"] = hull.extrude.to_dict(session.extrude_height)
        if hull.primitive is not None:
            record["shape"] = hull.primitive.to_dict(session.extrude_height)
        if hull.wall is not None:
            record["shape"] = hull.wall.to_dict(session.ceiling)
        if hull.holes:
            record["holes"] = list(hull.holes)
        if hull.to_ceiling:
            record["to_ceiling"] = True
        if hull.to_floor:
            record["to_floor"] = True
        if hull.colour:
            record["color"] = hull.colour
        if hull.parts:
            # Not convex: its convex pieces too (a frame's bars), for tools
            # that need convex shapes (MuJoCo, FCL)
            record["parts"] = [f"models/{p.name}" for p in export_part_stls(hull, models_dir)]
        stl_records.append(record)

    # Boundary STL(s)
    boundary_record = None
    if session.boundary is not None:
        boundary_paths = export_boundary_stl(session.boundary, models_dir)
        b = session.boundary

        wall_stl_list = []
        if len(boundary_paths) > 1:
            wall_stl_list = [
                f"models/{p.name}"
                for p in boundary_paths[1:]   # first path is floor
            ]

        boundary_record = {
            "stl":          f"models/{boundary_paths[0].name}",
            "type":         "boundary",
            "mode":         {"all": "all_cameras"}.get(b.mode, b.mode),
            "position":     [0.0, 0.0, 0.0],
            "quaternion":   [0.0, 0.0, 0.0, 1.0],
            "room_dimensions": {
                "width_x":  round(b.room_width_x,  4),
                "depth_y":  round(b.room_depth_y,  4),
                "height_z": round(b.room_height_z, 4),
            },
            "wall_extrusion": (
                {
                    "height_m":    round(session.wall_height, 4),
                    "direction":   "inward" if session.wall_extrude_in else "outward",
                    "thickness_m": 0.02,
                    "stl_files":   wall_stl_list,
                }
                if session.wall_height else None
            ),
            "floor_polygon": [
                _fmt_vec(tuple(v)) for v in b.floor_vertices
            ],
            "corner_camera_positions": [
                _fmt_vec(c.position.as_tuple())
                for c in b.corner_cameras
            ],
        }

    if session.obj:
        _write_objs(session, models_dir)
    if session.scene_obj:
        _write_scene_obj(session, session_dir)

    # --- Write scene.json ---------------------------------------------------

    scene = {
        "version":    _SCHEMA_VERSION,
        "convention": session.convention,
        "origin":     "optitrack",
        "units":      "metres",
        "created":    datetime.now().isoformat(timespec="seconds"),
        "notes":      session.notes,
        "ceiling_m":  None if session.ceiling is None else round(session.ceiling, 6),
        "extrude_height_m": round(session.extrude_height, 6),
        "planning":   planning.to_scene(session.planning, session.pois) or None,
        "mesh_formats": ["stl", "obj"] if session.obj else ["stl"],
        "scene_obj":  _SCENE_OBJ if session.scene_obj else None,
        "models":     stl_records,
        "boundary":   boundary_record,
    }

    json_path = session_dir / "scene.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scene, f, indent=2)

    logger.info(f"Wrote scene.json: {json_path}")
    logger.info(
        f"Session complete — "
        f"{len(stl_records)} obstacle(s), "
        f"boundary={'yes' if boundary_record else 'no'}"
    )


def _obj_meshes(session: Session) -> list[tuple[str, str, list, str, float]]:
    """
    Every mesh of the session for OBJ export, as (model name,
    [(name, vertices, faces, is_part)], colour, opacity) per model — the
    model and its parts, then the boundary floor and its walls (already in
    the world).
    """
    meshes = []
    for index, (name, hull) in enumerate(session.hulls.items()):
        colour = normalise(hull.colour or "") or default_colour(index)
        opacity = _VIRTUAL_OPACITY if hull.virtual else 1.0
        pieces = [(name, hull.vertices, hull.faces, False)]
        pieces += [(f"{name}.part{i}", v, f, True) for i, (v, f) in enumerate(hull.parts or [])]
        meshes.append((name, pieces, colour, opacity))
    if session.boundary is not None:
        b = session.boundary
        pieces = [("boundary", b.floor_vertices, b.floor_faces, False)]
        pieces += [(f"boundary_wall_{i}", v, f, False) for i, (v, f) in enumerate(b.wall_meshes)]
        meshes.append(("boundary", pieces, BOUNDARY_COLOUR, 1.0))
    return meshes


def _material_names(meshes) -> list[str]:
    """One material name per model: its name, made safe for .mtl and unique."""
    names: list[str] = []
    for name, *_ in meshes:
        base = "".join(c if c.isalnum() or c in "_-." else "_" for c in name) or "model"
        mat, n = base, 1
        while mat in names:
            n += 1
            mat = f"{base}_{n}"
        names.append(mat)
    return names


def _write_mtl(path: Path, meshes, materials: list[str]) -> None:
    lines = ["# Materials for the OBJ models of this session", ""]
    for mat, (_, _, colour, opacity) in zip(materials, meshes):
        r, g, b = to_rgb(colour)
        lines += [f"newmtl {mat}", f"Kd {r:.4f} {g:.4f} {b:.4f}", f"Ka {r:.4f} {g:.4f} {b:.4f}",
                  "Ks 0.0000 0.0000 0.0000", f"d {opacity:.2f}", "illum 1", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_objs(session: Session, models_dir: Path) -> None:
    """
    Write an OBJ next to every STL (same name, same frame and faces), and
    materials.mtl with one material per model in its colour — the boundary
    in blue, virtual walls see-through, as in Gazebo. A model's parts use
    its material.
    """
    meshes = _obj_meshes(session)
    materials = _material_names(meshes)
    for mat, (_, pieces, _, _) in zip(materials, meshes):
        for name, verts, faces, _ in pieces:
            export_obj(verts, faces, models_dir / f"{name}.obj", name, mat, _MTLLIB)
    _write_mtl(models_dir / _MTLLIB, meshes, materials)


def _write_scene_obj(session: Session, session_dir: Path) -> None:
    """
    Write the whole scene as one OBJ (scene.obj + scene.mtl): each model a
    named object, placed in the world by its pose (as in scene.json), with
    its colour. A model's parts are left out — together they are the model.
    """
    meshes = _obj_meshes(session)
    materials = _material_names(meshes)
    objects = []
    for mat, (name, pieces, _, _) in zip(materials, meshes):
        for piece, verts, faces, is_part in pieces:
            if is_part:
                continue
            if name in session.hulls:
                position, quaternion = _get_world_pose(_find_body(session.rigid_bodies, name))
                verts = Rotation.from_quat(list(quaternion)).apply(np.asarray(verts, dtype=float))
                verts = verts + np.asarray(position, dtype=float)
            objects.append((piece, verts, faces, mat))
    export_obj_objects(objects, session_dir / _SCENE_OBJ, _SCENE_MTL,
                       title="The whole scene, in the world frame (Z up, metres)")
    _write_mtl(session_dir / _SCENE_MTL, meshes, materials)


# ---------------------------------------------------------------------------
# Session builder — convenience function used by the GUI
# ---------------------------------------------------------------------------

def session_folder_name(name: str, add_time: bool, when: datetime | None = None) -> str:
    """e.g. "setupA" → "setupA_20261129_121500" (add_time) or "setupA"."""
    name = name.strip()
    if not add_time:
        return name
    stamp = (when or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"{name}_{stamp}" if name else stamp


def build_session(
    hulls:           dict[str, HullResult],
    boundary:        BoundaryResult | None,
    rigid_bodies:    list[RigidBody],
    z_up:            bool = True,
    wall_height:     float | None = None,
    wall_extrude_in: bool = False,
    notes:           str = "",
    ceiling:         float | None = None,
    planning:        dict | None = None,
    extrude_height:  float = DEFAULT_EXTRUDE_HEIGHT_M,
    pois:            dict | None = None,
    obj:             bool = False,
    scene_obj:       bool = False,
) -> Session:
    """
    Construct a Session from the geometry pipeline outputs.
    Called by the GUI just before export_session().

    Parameters
    ----------
    hulls           : from geometry.hull.build_all_hulls()
    boundary        : from geometry.hull.build_boundary(), or None
    rigid_bodies    : from frame.rigid_bodies (world frame)
    z_up            : True = Z-up convention, False = Y-up
    wall_height     : wall extrusion height in metres, or None
    wall_extrude_in : wall extrusion direction
    notes           : optional user notes
    ceiling         : ceiling height (m) — walls and obstacles may reach it
    planning        : start / goal (planning.planning_points), or None
    extrude_height  : the session's height for extruded outlines (m)
    pois            : points of interest (planning.poi_points), or None
    obj             : also write the meshes as OBJ
    scene_obj       : also write the whole scene as one OBJ
    """
    return Session(
        hulls           = hulls,
        boundary        = boundary,
        rigid_bodies    = rigid_bodies,
        convention      = "z_up" if z_up else "y_up",
        wall_height     = wall_height,
        wall_extrude_in = wall_extrude_in,
        notes           = notes,
        ceiling         = ceiling,
        planning        = dict(planning or {}),
        extrude_height  = extrude_height,
        pois            = dict(pois or {}),
        obj             = obj,
        scene_obj       = scene_obj,
    )


# ---------------------------------------------------------------------------
# scene.json loader — for downstream adapters and testing
# ---------------------------------------------------------------------------

def load_scene(scene_json_path: Path) -> dict:
    """
    Load a scene.json file and return its contents as a dict.

    Used by adapter scripts (Gazebo SDF generator, ROS 2 launcher, etc.)
    and by tests that verify exported output.

    Raises FileNotFoundError if the path does not exist.
    Raises ValueError if the file is not valid JSON or missing required keys.
    """
    if not scene_json_path.exists():
        raise FileNotFoundError(f"scene.json not found: {scene_json_path}")

    with open(scene_json_path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid scene.json: {e}") from e

    _validate_scene(data)
    return data


def _validate_scene(data: dict) -> None:
    """
    Minimal validation of a loaded scene.json.
    Raises ValueError if required top-level keys are missing.
    """
    required = {"version", "convention", "units", "models"}
    missing  = required - data.keys()
    if missing:
        raise ValueError(
            f"scene.json missing required keys: {missing}"
        )

    # Z-up is the standard: every consumer (adapters, collision layer) relies on it
    if data["convention"] != "z_up":
        raise ValueError(
            f"scene.json convention is {data['convention']!r}; only 'z_up' is supported."
        )

    for i, model in enumerate(data.get("models", [])):
        for key in ("name", "stl", "position", "quaternion"):
            if key not in model:
                raise ValueError(
                    f"Model entry {i} ('{model.get('name', '?')}') "
                    f"missing required key: '{key}'"
                )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_body(
    bodies: list[RigidBody],
    name:   str,
) -> RigidBody | None:
    """Return the RigidBody with the given name, or None."""
    for b in bodies:
        if b.name == name:
            return b
    return None


def _get_world_pose(
    body: RigidBody | None,
) -> tuple[tuple, tuple]:
    """
    Extract world-space position and quaternion from a RigidBody.
    Returns identity pose if body is None (should not happen in practice).
    """
    if body is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)

    pos  = body.position.as_tuple()
    quat = body.orientation.as_tuple()
    return pos, quat


def _fmt_vec(v) -> list[float]:
    """Format a 3-element vector as a list of rounded floats."""
    return [round(float(x), 6) for x in v]


def _fmt_quat(q) -> list[float]:
    """Format a 4-element quaternion as a list of rounded floats."""
    return [round(float(x), 6) for x in q]

# ---------------------------------------------------------------------------
# Loading a saved session back (GUI "Open session", adapters)
# ---------------------------------------------------------------------------

@dataclass
class LoadedSession:
    """
    A saved session read back from disk: the same objects the live pipeline
    produces, so it can be shown in the GUI (or used by adapters).

    There are no markers in a saved session, so nothing can be recomputed —
    it is a read-only view of what was exported.

    session_dir   : directory containing scene.json
    scene         : the raw scene.json dict
    hulls         : name → HullResult (from the STLs, body-local frame)
    bodies        : RigidBody per model, carrying only its world pose
    marker_counts : name → marker count recorded at export
    boundary      : BoundaryResult rebuilt from the boundary record, or None
    planning      : start / goal saved with it (planning.PlanningPoint), may be empty
    pois          : points of interest saved with it (name → planning.PlanningPoint)
    """
    session_dir:   Path
    scene:         dict
    hulls:         dict[str, HullResult]
    bodies:        list[RigidBody]
    marker_counts: dict[str, int]
    boundary:      BoundaryResult | None
    planning:      dict = field(default_factory=dict)
    pois:          dict = field(default_factory=dict)


def load_session(path: Path) -> LoadedSession:
    """
    Load an exported session: `path` is the session directory or its
    scene.json. Raises FileNotFoundError / ValueError on missing or invalid
    files (with the offending path in the message).
    """
    path = Path(path)
    scene_path = path / "scene.json" if path.is_dir() else path
    scene = load_scene(scene_path)
    session_dir = scene_path.parent

    hulls:  dict[str, HullResult] = {}
    bodies: list[RigidBody] = []
    marker_counts: dict[str, int] = {}
    for model in scene["models"]:
        name = model["name"]
        verts, faces = _read_stl(session_dir / model["stl"])
        shape = model.get("shape") or {}
        hulls[name] = HullResult(
            vertices        = verts,
            faces           = faces,
            volume          = float(model.get("hull_volume_m3", 0.0)),
            centroid_offset = verts.mean(axis=0),
            name            = name,
            parts           = [_read_stl(session_dir / p) for p in model.get("parts", [])] or None,
            frame           = FrameSpec.from_dict(shape) if shape.get("type") == "frame" else None,
            tunnel          = (TunnelSpec.from_dict(shape) if shape.get("type") == "tunnel"
                               else None),
            opening_depth   = float(shape.get("length_m", 0.0)),
            extrude         = (ExtrudeSpec.from_dict(shape) if shape.get("type") == "extruded"
                               else None),
            primitive       = primitive_from_dict(shape),
            wall            = spec_from_dict(shape),
            holes           = list(model.get("holes", [])),
            to_ceiling      = bool(model.get("to_ceiling", False)),
            to_floor        = bool(model.get("to_floor", False)),
            colour          = normalise(model.get("color", "")),
        )
        bodies.append(RigidBody(
            body_id        = len(bodies),
            name           = name,
            position       = Vector3(*model["position"]),
            orientation    = Quaternion(*model["quaternion"]),
            markers        = [],
            tracking_valid = True,
            mean_error     = 0.0,
        ))
        marker_counts[name] = int(model.get("marker_count", 0))

    boundary = None
    if scene.get("boundary"):
        boundary = _load_boundary(scene["boundary"], session_dir)

    return LoadedSession(
        session_dir   = session_dir,
        scene         = scene,
        hulls         = hulls,
        bodies        = bodies,
        marker_counts = marker_counts,
        boundary      = boundary,
        planning      = planning.from_scene(scene),
        pois          = planning.pois_from_scene(scene),
    )


def _read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an STL into (unique vertices (N, 3), face indices (M, 3))."""
    if not path.exists():
        raise FileNotFoundError(f"STL referenced by scene.json not found: {path}")
    m = stl_mesh.Mesh.from_file(str(path))
    flat = m.vectors.reshape(-1, 3).astype(float)
    verts, inverse = np.unique(flat.round(9), axis=0, return_inverse=True)
    return verts, inverse.reshape(-1, 3)


def _load_boundary(rec: dict, session_dir: Path) -> BoundaryResult:
    """Rebuild a BoundaryResult from a scene.json boundary record."""
    if "floor_polygon" not in rec:
        raise ValueError("scene.json boundary is missing 'floor_polygon'.")
    floor = np.array(rec["floor_polygon"], dtype=float)

    walls = []
    for stl in (rec.get("wall_extrusion") or {}).get("stl_files", []):
        walls.append(_read_stl(session_dir / stl))

    dims = rec.get("room_dimensions", {})
    return BoundaryResult(
        floor_vertices = floor,
        floor_faces    = _triangulate_polygon(len(floor)),
        wall_meshes    = walls,
        corner_cameras = [
            CameraInfo(camera_id=i, name=f"camera_{i}", position=Vector3(*p), is_corner=True)
            for i, p in enumerate(rec.get("corner_camera_positions", []))
        ],
        room_width_x   = float(dims.get("width_x", 0.0)),
        room_depth_y   = float(dims.get("depth_y", 0.0)),
        room_height_z  = float(dims.get("height_z", 0.0)),
        mode           = {"all_cameras": "all"}.get(rec.get("mode", "corners"), rec.get("mode", "corners")),
    )
