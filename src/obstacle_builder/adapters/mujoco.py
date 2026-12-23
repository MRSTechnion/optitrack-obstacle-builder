"""
MuJoCo adapter — turn an exported session into a MuJoCo scene (MJCF).

    obstacle-builder-mujoco SESSION                 → <session>/mujoco.xml
    obstacle-builder-mujoco SESSION --base-scene scene.xml -o lab.xml

Each obstacle becomes a static body (welded to the world) at its world pose,
with its hull as a mesh geom; exported boundary walls are added the same
way. Static bodies collide with moving ones (drones, robots), not with each
other or the floor.

The meshes are written inline (their vertices, in the XML), so the file has
no mesh files to find and works wherever it is loaded from — including in
simulators that change the compiler's meshdir, such as Crazyflow. MuJoCo
builds the convex hull of the vertices, which is exact here: every hull and
wall panel is convex.

The start, goal and points of interest are sites (named after them): seen,
never in contact.

Without a base scene the file is a complete scene: a floor plane at Z = 0,
a light, and the obstacles. With base_scene, the obstacles are added to a
copy of an existing MJCF scene instead, keeping everything in it (options,
floor, lights, assets) — e.g. Crazyflow's own crazyflow/scene.xml.

Frame: the session's world frame (Z-up, metres, OptiTrack origin).
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..colours import to_rgb
from ..planning import COLOURS, POI_COLOUR
from ..scene.scene_writer import load_session
from .gazebo import _PALETTE, _VIRTUAL_ALPHA, _sdf_name, _unique

logger = logging.getLogger(__name__)

_WALL_RGBA = (0.70, 0.70, 0.75, 0.5)


def write_mjcf(
    session:    Path | str,
    output:     Path | str | None = None,
    *,
    walls:      bool = True,
    floor:      bool = True,
    base_scene: Path | str | None = None,
    model_name: str | None = None,
) -> Path:
    """
    Write a MuJoCo scene (MJCF) for an exported session.

    Parameters
    ----------
    session    : session directory, or its scene.json
    output     : file to write; default <session>/mujoco.xml
    walls      : include the exported boundary walls
    floor      : add a floor plane at Z = 0 (ignored with base_scene,
                 whose own floor is kept)
    base_scene : an existing MJCF scene to add the obstacles to
    model_name : the <mujoco model="..."> name; default from the session
                 folder (or the base scene's own name)

    Returns the path written.
    """
    loaded = load_session(Path(session))
    output = Path(output) if output else loaded.session_dir / "mujoco.xml"

    if base_scene is not None:
        root = copy.deepcopy(_read_base_scene(Path(base_scene)))
        if model_name:
            root.set("model", model_name)
    else:
        root = _new_scene(model_name or loaded.session_dir.name, floor=floor)

    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(_index_before(root, "worldbody"), asset)
    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")
    worldbody.append(ET.Comment(
        f" Obstacles added by obstacle-builder from {loaded.session_dir.name}/scene.json "))

    used = {el.get("name") for el in root.iter() if el.get("name")}
    for i, body in enumerate(loaded.bodies):
        rgba = (*_PALETTE[i % len(_PALETTE)], 1.0)
        hull = loaded.hulls[body.name]
        if hull.colour:
            rgba = (*to_rgb(hull.colour), 1.0)
        if hull.virtual:                          # drawn in the tool: solid, see-through
            rgba = (*rgba[:3], _VIRTUAL_ALPHA)
        parts = [verts for verts, _faces in hull.convex_parts]
        _add_static_body(asset, worldbody, used, body.name, parts,
                         body.position.as_tuple(), body.orientation.as_tuple(), rgba)

    for key, point in loaded.planning.items():    # start / goal: sites, never in contact
        ET.SubElement(worldbody, "site", name=_unique(key, used), type="sphere", size="0.06",
                      pos=_fmt(*point.position), rgba=_fmt(*to_rgb(COLOURS[key]), 1.0))
    for name, point in loaded.pois.items():       # points of interest: sites too
        ET.SubElement(worldbody, "site", name=_unique(name, used), type="sphere", size="0.04",
                      pos=_fmt(*point.position), rgba=_fmt(*to_rgb(POI_COLOUR), 1.0))

    if walls and loaded.boundary is not None:
        for j, (verts, _faces) in enumerate(loaded.boundary.wall_meshes):
            _add_static_body(asset, worldbody, used, f"boundary_wall_{j}", [verts],
                             (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), _WALL_RGBA)

    ET.indent(root, space="  ")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    logger.info(f"Wrote MuJoCo scene: {output}")
    return output


# ---------------------------------------------------------------------------
# MJCF building blocks
# ---------------------------------------------------------------------------

def _new_scene(name: str, *, floor: bool) -> ET.Element:
    root = ET.Element("mujoco", model=name)
    root.append(ET.Comment(" Generated by obstacle-builder "))
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    asset = ET.SubElement(root, "asset")
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", name="sun", pos="0 0 5", dir="0.05 0 -1", directional="true")
    if floor:
        ET.SubElement(asset, "texture", name="floor_grid", type="2d", builtin="checker",
                      rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3", mark="edge",
                      markrgb="0.8 0.8 0.8", width="512", height="512")
        ET.SubElement(asset, "material", name="floor", texture="floor_grid",
                      texuniform="true", texrepeat="2 2")
        ET.SubElement(worldbody, "geom", name="floor", type="plane", size="0 0 0.05",
                      material="floor")
    return root


def _add_static_body(asset, worldbody, used, name, parts, position, quat_xyzw, rgba):
    """
    One static body with a mesh geom per convex part. MuJoCo collides with
    the convex hull of each mesh, so a non-convex obstacle (a frame) must
    come as its convex pieces (its bars) to keep its opening empty.
    """
    name = _unique(_sdf_name(name), used)
    qx, qy, qz, qw = quat_xyzw
    body = ET.SubElement(worldbody, "body", name=name,
                         pos=_fmt(*position), quat=_fmt(qw, qx, qy, qz))   # MuJoCo: w first
    for i, vertices in enumerate(parts):
        suffix = "" if len(parts) == 1 else f"_{i}"
        mesh_name = _unique(f"{name}_hull{suffix}", used)
        verts = np.asarray(vertices, dtype=float)
        ET.SubElement(asset, "mesh", name=mesh_name,
                      vertex=" ".join(f"{v:.6g}" for v in verts.ravel()))
        geom_name = name if len(parts) == 1 else _unique(f"{name}{suffix}", used)
        ET.SubElement(body, "geom", name=geom_name, type="mesh", mesh=mesh_name,
                      rgba=_fmt(*rgba))


def _read_base_scene(path: Path) -> ET.Element:
    if not path.exists():
        raise FileNotFoundError(f"Base scene not found: {path}")
    try:
        root = ET.parse(path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))).getroot()
    except ET.ParseError as e:
        raise ValueError(f"Base scene is not valid XML: {path}: {e}") from e
    if root.tag != "mujoco":
        raise ValueError(f"Base scene must be a MuJoCo <mujoco> file: {path}")
    if root.find("include") is not None:
        raise ValueError(f"Base scenes with <include> are not supported: {path}")
    return root


def _index_before(root: ET.Element, tag: str) -> int:
    for i, child in enumerate(root):
        if child.tag == tag:
            return i
    return len(root)


def _fmt(*values) -> str:
    return " ".join(f"{0.0 if abs(v) < 1e-12 else float(v):.6g}" for v in values)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="obstacle-builder-mujoco",
        description="Write a MuJoCo scene (mujoco.xml) for an exported session.",
    )
    parser.add_argument("session", type=Path, help="session directory, or its scene.json")
    parser.add_argument("-o", "--output", type=Path,
                        help="file to write (default: <session>/mujoco.xml)")
    parser.add_argument("--base-scene", type=Path,
                        help="add the obstacles to a copy of this MJCF scene (keeps its options, "
                             "floor, lights and assets)")
    parser.add_argument("--name", help="model name (default: from the session folder)")
    parser.add_argument("--no-walls", action="store_true", help="do not add boundary walls")
    parser.add_argument("--no-floor", action="store_true", help="do not add a floor plane")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        path = write_mjcf(args.session, args.output, walls=not args.no_walls,
                          floor=not args.no_floor, base_scene=args.base_scene,
                          model_name=args.name)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {path}\nView it with:  python -m mujoco.viewer --mjcf={path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
