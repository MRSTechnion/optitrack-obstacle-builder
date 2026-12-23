"""
Gazebo adapter — turn an exported session into a Gazebo world (SDF).

Reads only the session's scene.json and STLs (the universal contract) and
writes world.sdf next to scene.json:

    session_YYYYMMDD_HHMMSS/
        scene.json
        models/*.stl
        world.sdf          ← written here; mesh URIs are relative to it

so the session folder stays self-contained and can be moved or shared.
Run it with:

    gz sim session_YYYYMMDD_HHMMSS/world.sdf

Generic by design (modern Gazebo: Fortress, Garden, Harmonic, …):
  - SDF 1.8, static models only.
  - No <plugin> elements: Gazebo then loads its default systems (physics,
    scene broadcaster, user commands). Add your own systems by editing the
    world, or include the obstacle models in your own world file.
  - Obstacles: one static model per scene.json model, its STL used as both
    visual and collision, at its world pose.
  - Boundary: the floor polygon as a visual-only overlay (it is the
    floor, not an obstacle) and, if exported, the walls as solid models.
  - Start, goal and points of interest: a ball on a pole, visual only
    (named after them; never collided with).
  - A ground plane at Z = 0 (optional) and a directional light.

With base_world, the obstacles are added to a copy of an existing world
instead, keeping everything in it: physics, plugins, ground, lights. Use it
for simulators that need their own world settings, e.g. CrazySim (which
needs the Imu, AirPressure and Sensors systems for the Crazyflie). The world
is then named after the output file, unless world_name is given.

Gazebo Classic (gazebo11, end-of-life) is not targeted.
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from scipy.spatial.transform import Rotation

from ..colours import PALETTE, default_colour, normalise, to_rgb
from ..planning import COLOURS, POI_COLOUR, POINTS
from ..scene.scene_writer import load_scene

logger = logging.getLogger(__name__)

SDF_VERSION = "1.8"

# Obstacle colours (RGB 0-1), cycled per model
_PALETTE = [to_rgb(hexstr) for _, hexstr in PALETTE]   # by order, when no "color"
_VIRTUAL_ALPHA = 0.35   # virtual walls/slabs: see-through (still solid)
_BOUNDARY_RGBA = (0.30, 0.65, 1.00, 0.35)
_WALL_RGBA     = (0.70, 0.70, 0.75, 1.00)
_FLOOR_LIFT_M  = 0.001   # floor overlay just above the ground plane (no z-fighting)


def write_world(
    session:      Path | str,
    output:       Path | str | None = None,
    *,
    world_name:   str | None = None,
    ground_plane: bool = True,
    boundary:     bool = True,
    base_world:   Path | str | None = None,
) -> Path:
    """
    Write a Gazebo world for an exported session.

    Parameters
    ----------
    session      : session directory, or its scene.json
    output       : world file to write; default <session>/world.sdf
    world_name   : SDF world name; default derived from the session folder
    ground_plane : add a ground plane at Z = 0
    boundary     : add the boundary floor overlay and walls (if exported)
    base_world   : an existing .sdf world to add the obstacles to; its own
                   ground and lights are kept (ground_plane is ignored)

    Returns the path written.
    """
    session = Path(session)
    scene_path = session / "scene.json" if session.is_dir() else session
    scene = load_scene(scene_path)
    session_dir = scene_path.parent
    output = Path(output) if output else session_dir / "world.sdf"

    base = None
    if base_world is not None:
        base = _read_base_world(Path(base_world))
        default_name = _sdf_name(output.stem)
    else:
        default_name = _sdf_name(session_dir.name)

    xml = build_world_xml(
        scene,
        session_dir   = session_dir,
        world_dir     = output.parent,
        world_name    = world_name or default_name,
        ground_plane  = ground_plane,
        boundary      = boundary,
        base          = base,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(xml, encoding="utf-8")
    logger.info(f"Wrote Gazebo world: {output}")
    return output


def build_world_xml(
    scene:        dict,
    *,
    session_dir:  Path,
    world_dir:    Path,
    world_name:   str = "obstacle_scene",
    ground_plane: bool = True,
    boundary:     bool = True,
    base:         ET.Element | None = None,
) -> str:
    """
    Return the SDF world as a string (see write_world). `base` is the root
    <sdf> element of a world to add the obstacles to (it is not modified).
    """
    def uri(rel_stl: str) -> str:
        # Mesh URI relative to the world file; sdformat resolves it against
        # the world file's directory, so the world works from any cwd.
        path = os.path.relpath(session_dir / rel_stl, world_dir)
        return Path(path).as_posix()

    if base is None:
        sdf = ET.Element("sdf", version=SDF_VERSION)
        world = ET.SubElement(sdf, "world", name=world_name)
        _comment(world, f" Generated by obstacle-builder from {scene_path_hint(session_dir)} ")
        _add_light(world)
        if ground_plane:
            _add_ground_plane(world)
        used: set[str] = {"ground_plane", "sun"}
    else:
        sdf = copy.deepcopy(base)
        world = sdf.find("world")
        world.set("name", world_name)
        _comment(world, f" Obstacles below added by obstacle-builder from "
                        f"{scene_path_hint(session_dir)} ")
        used = {el.get("name") for el in world if el.get("name")}
    for i, model in enumerate(scene["models"]):
        name = _unique(_sdf_name(model["name"]), used)
        xyz, rpy = _pose(model["position"], model["quaternion"])
        rgb = model_rgb(model, i)
        virtual = model.get("type") == "virtual"      # drawn in the tool: solid, see-through
        _add_static_mesh_model(
            world, name, xyz, rpy, uri(model["stl"]),
            rgba=(*rgb, _VIRTUAL_ALPHA if virtual else 1.0), collision=True,
            collision_uris=[uri(p) for p in model.get("parts", [])],
        )

    saved = scene.get("planning") or {}
    for key in POINTS:                                  # start / goal
        if key in saved:
            _add_point_marker(world, _unique(key, used), saved[key]["position"],
                              to_rgb(COLOURS[key]))
    for point in saved.get("pois") or []:               # points of interest
        _add_point_marker(world, _unique(_sdf_name(point["name"]), used), point["position"],
                          to_rgb(POI_COLOUR), radius=0.05)

    rec = scene.get("boundary")
    if boundary and rec:
        # Boundary meshes are already in world coordinates: identity pose
        identity = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        lifted   = ((0.0, 0.0, _FLOOR_LIFT_M), (0.0, 0.0, 0.0))
        _add_static_mesh_model(
            world, _unique("boundary_floor", used), *lifted, uri(rec["stl"]),
            rgba=_BOUNDARY_RGBA, collision=False,
        )
        walls = (rec.get("wall_extrusion") or {}).get("stl_files", [])
        for j, stl in enumerate(walls):
            _add_static_mesh_model(
                world, _unique(f"boundary_wall_{j}", used), *identity, uri(stl),
                rgba=_WALL_RGBA, collision=True,
            )

    ET.indent(sdf, space="  ")
    return '<?xml version="1.0" ?>\n' + ET.tostring(sdf, encoding="unicode") + "\n"


def _read_base_world(path: Path) -> ET.Element:
    """Parse a base world, keeping its comments; it must hold one <world>."""
    if not path.exists():
        raise FileNotFoundError(f"Base world not found: {path}")
    try:
        root = ET.parse(path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))).getroot()
    except ET.ParseError as e:
        raise ValueError(f"Base world is not valid XML: {path}: {e}") from e
    if root.tag != "sdf" or len(root.findall("world")) != 1:
        raise ValueError(f"Base world must be an <sdf> file with one <world>: {path}")
    return root


def model_rgb(model: dict, index: int) -> tuple[float, float, float]:
    """A scene.json model's colour: its "color", else the palette by order."""
    colour = normalise(model.get("color", "")) or default_colour(index)
    return to_rgb(colour)


def scene_path_hint(session_dir: Path) -> str:
    return f"{session_dir.name}/scene.json"


# ---------------------------------------------------------------------------
# SDF building blocks
# ---------------------------------------------------------------------------

def _add_static_mesh_model(world, name, xyz, rpy, mesh_uri, *, rgba, collision,
                           collision_uris=()):
    """
    collision_uris: convex pieces to collide with instead of the whole mesh
    (a frame's bars) — physics engines handle convex shapes best.
    """
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = _fmt(*xyz, *rpy)
    link = ET.SubElement(model, "link", name="link")
    if collision:
        for i, col_uri in enumerate(collision_uris or [mesh_uri]):
            col = ET.SubElement(link, "collision",
                                name="collision" if not collision_uris else f"collision_{i}")
            _mesh_geometry(col, col_uri)
    vis = ET.SubElement(link, "visual", name="visual")
    _mesh_geometry(vis, mesh_uri)
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = _fmt(*rgba)
    ET.SubElement(mat, "diffuse").text = _fmt(*rgba)
    if rgba[3] < 1.0:
        ET.SubElement(vis, "transparency").text = _fmt(1.0 - rgba[3])
        ET.SubElement(vis, "cast_shadows").text = "false"


def _add_point_marker(world, name, position, rgb, radius=0.08):
    """Start / goal / POI: a ball on a thin pole down to the floor — seen, never collided with."""
    x, y, z = position
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = _fmt(x, y, 0, 0, 0, 0)
    link = ET.SubElement(model, "link", name="link")
    shapes = [("ball", (0, 0, z), "sphere", {"radius": _fmt(radius)})]
    if z > 0.1:
        shapes.append(("pole", (0, 0, z / 2), "cylinder", {"radius": "0.01", "length": _fmt(z)}))
    for vis_name, (px, py, pz), kind, dims in shapes:
        vis = ET.SubElement(link, "visual", name=vis_name)
        ET.SubElement(vis, "pose").text = _fmt(px, py, pz, 0, 0, 0)
        geom = ET.SubElement(ET.SubElement(vis, "geometry"), kind)
        for tag, text in dims.items():
            ET.SubElement(geom, tag).text = text
        mat = ET.SubElement(vis, "material")
        ET.SubElement(mat, "ambient").text = _fmt(*rgb, 1.0)
        ET.SubElement(mat, "diffuse").text = _fmt(*rgb, 1.0)


def _mesh_geometry(parent, mesh_uri):
    geom = ET.SubElement(parent, "geometry")
    mesh = ET.SubElement(geom, "mesh")
    ET.SubElement(mesh, "uri").text = mesh_uri


def _add_ground_plane(world):
    model = ET.SubElement(world, "model", name="ground_plane")
    ET.SubElement(model, "static").text = "true"
    link = ET.SubElement(model, "link", name="link")
    for tag in ("collision", "visual"):
        el = ET.SubElement(link, tag, name=tag)
        plane = ET.SubElement(ET.SubElement(el, "geometry"), "plane")
        ET.SubElement(plane, "normal").text = "0 0 1"
        ET.SubElement(plane, "size").text = "100 100"
        if tag == "visual":
            mat = ET.SubElement(el, "material")
            ET.SubElement(mat, "ambient").text = "0.8 0.8 0.8 1"
            ET.SubElement(mat, "diffuse").text = "0.8 0.8 0.8 1"


def _add_light(world):
    light = ET.SubElement(world, "light", type="directional", name="sun")
    ET.SubElement(light, "cast_shadows").text = "true"
    ET.SubElement(light, "pose").text = "0 0 10 0 0 0"
    ET.SubElement(light, "diffuse").text = "0.8 0.8 0.8 1"
    ET.SubElement(light, "specular").text = "0.2 0.2 0.2 1"
    ET.SubElement(light, "direction").text = "-0.5 0.1 -0.9"


def _comment(parent, text):
    parent.append(ET.Comment(text))


# ---------------------------------------------------------------------------
# Poses and names
# ---------------------------------------------------------------------------

def _pose(position, quaternion):
    """
    scene.json pose → SDF (x y z, roll pitch yaw). SDF's RPY is fixed-axis
    X-Y-Z (= scipy extrinsic "xyz").
    """
    rot = Rotation.from_quat(quaternion)   # scalar-last, like scene.json
    return list(position), tuple(rot.as_euler("xyz"))


def _fmt(*values) -> str:
    return " ".join(f"{0.0 if abs(v) < 1e-12 else float(v):.6g}" for v in values)


def _sdf_name(name: str) -> str:
    """A safe SDF entity name (letters, digits, _ and -)."""
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return clean or "model"


def _unique(name: str, used: set[str]) -> str:
    candidate, n = name, 1
    while candidate in used:
        n += 1
        candidate = f"{name}_{n}"
    used.add(candidate)
    return candidate


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="obstacle-builder-gazebo",
        description="Write a Gazebo world (world.sdf) for an exported session.",
    )
    parser.add_argument("session", type=Path,
                        help="session directory, or its scene.json")
    parser.add_argument("-o", "--output", type=Path,
                        help="world file to write (default: <session>/world.sdf)")
    parser.add_argument("--name", help="SDF world name (default: from the session folder)")
    parser.add_argument("--no-ground-plane", action="store_true",
                        help="do not add a ground plane")
    parser.add_argument("--no-boundary", action="store_true",
                        help="do not add the boundary floor overlay and walls")
    parser.add_argument("--base-world", type=Path,
                        help="add the obstacles to a copy of this world (keeps its physics, "
                             "plugins, ground and lights); the world is named after the output file")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        path = write_world(
            args.session, args.output,
            world_name   = args.name,
            ground_plane = not args.no_ground_plane,
            boundary     = not args.no_boundary,
            base_world   = args.base_world,
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Run it with:  gz sim {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
