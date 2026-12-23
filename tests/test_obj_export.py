"""OBJ export: every STL of a session also as OBJ, with its colour; the whole scene as one OBJ."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from stl import mesh as stl_mesh

from obstacle_builder.colours import default_colour, to_rgb
from obstacle_builder.geometry.hull import FrameSpec, build_boundary, build_frame, build_hull
from obstacle_builder.natnet.types import CameraInfo, Marker, Quaternion, RigidBody, Vector3
from obstacle_builder.scene.scene_writer import build_session, export_session

_BOX = [(x, y, z) for x in (-0.2, 0.2) for y in (-0.1, 0.1) for z in (0.0, 0.5)]
_GATE = [(-0.8, 0, 0.02), (-0.8, 0, 1.2), (-0.4, 0, 1.6),
         (0.4, 0, 1.6), (0.8, 0, 1.2), (0.8, 0, 0.02)]


_YAW = Rotation.from_euler("z", 30, degrees=True)
_BOX_AT = (1.0, 1.0, 0.0)


def _body(name, pts, offset=(0.0, 0.0, 0.0), rot=None) -> RigidBody:
    rot = rot or Rotation.identity()
    pts = rot.apply(np.asarray(pts, dtype=float)) + offset
    return RigidBody(1, name, Vector3(*pts.mean(axis=0)), Quaternion(*rot.as_quat()),
                     [Marker(i, Vector3(*p)) for i, p in enumerate(pts)])


def _session(obj: bool = False, scene_obj: bool = False):
    box = _body("box", _BOX, _BOX_AT, _YAW)                      # turned: the pose matters
    gate = _body("gate", _GATE, (-1.0, 0.0, 0.0))
    hulls = {"box": build_hull(box), "gate": build_frame(gate, FrameSpec())}
    hulls["box"].colour = "#C0392B"
    cameras = [CameraInfo(camera_id=i, name=f"cam{i}", position=Vector3(x, y, 3.0))
               for i, (x, y) in enumerate([(-3, -2), (3, -2), (3, 2), (-3, 2)])]
    boundary = build_boundary(cameras, wall_height_m=2.0)
    return build_session(hulls, boundary, [box, gate], wall_height=2.0,
                         obj=obj, scene_obj=scene_obj)


def _triangles_stl(path):
    return _sorted(stl_mesh.Mesh.from_file(str(path)).vectors)


def _sorted(triangles):
    """Triangles (vertex order kept: the winding) as comparable tuples, to 0.1 mm."""
    return sorted(tuple(tuple(round(float(c), 4) + 0.0 for c in v) for v in t) for t in triangles)


def _read_obj(path):
    """(sorted triangles, {o, usemtl, mtllib}) of a one-object OBJ."""
    objects, mtllib = _read_objects(path)
    (name, (verts, faces, mat)), = objects.items()
    return _sorted([[verts[i] for i in f] for f in faces]), {"o": name, "usemtl": mat, "mtllib": mtllib}


def _read_objects(path):
    """{object name: (its vertices, its faces as indices into them, material)}, mtllib."""
    verts, objects, mtllib, current = [], {}, None, None
    for line in path.read_text().splitlines():
        key, *rest = line.split() or [""]
        if key == "mtllib":
            mtllib = rest[0]
        elif key == "o":
            current = objects[rest[0]] = [len(verts), [], [], None]
        elif key == "v":
            verts.append([float(x) for x in rest])
            current[1].append(verts[-1])
        elif key == "usemtl":
            current[3] = rest[0]
        elif key == "f":
            current[2].append([int(x) - 1 - current[0] for x in rest])
    return {n: (np.array(v), f, m) for n, (_, v, f, m) in objects.items()}, mtllib


def _materials(path):
    mats, current = {}, None
    for line in path.read_text().splitlines():
        key, *rest = line.split() or [""]
        if key == "newmtl":
            current = mats.setdefault(rest[0], {})
        elif key in ("Kd", "d"):
            current[key] = [float(x) for x in rest]
    return mats


def _mesh_paths(scene):
    for m in scene["models"]:
        yield m["stl"]
        yield from m.get("parts", [])
    b = scene["boundary"]
    yield b["stl"]
    yield from b["wall_extrusion"]["stl_files"]


def test_stl_only_by_default(tmp_path):
    d = export_session(_session(obj=False), tmp_path)
    scene = json.loads((d / "scene.json").read_text())
    assert scene["mesh_formats"] == ["stl"]
    assert not list((d / "models").glob("*.obj"))
    assert not (d / "models" / "materials.mtl").exists()


def test_every_stl_has_the_same_mesh_as_obj(tmp_path):
    d = export_session(_session(obj=True), tmp_path)
    scene = json.loads((d / "scene.json").read_text())
    assert scene["version"] == "1.5" and scene["mesh_formats"] == ["stl", "obj"]

    paths = list(_mesh_paths(scene))
    assert any(".part" in p for p in paths) and any("boundary_wall" in p for p in paths)
    assert len(list((d / "models").glob("*.obj"))) == len(paths) == len(list((d / "models").glob("*.stl")))
    for rel in paths:
        obj = (d / rel).with_suffix(".obj")
        tris, info = _read_obj(obj)
        assert tris == _triangles_stl(d / rel), rel                 # same triangles, same winding
        assert info["o"] == obj.stem and info["mtllib"] == "materials.mtl"


def test_obj_materials_have_the_model_colours(tmp_path):
    d = export_session(_session(obj=True), tmp_path)
    mats = _materials(d / "models" / "materials.mtl")
    _, box = _read_obj(d / "models" / "box.obj")
    _, part = _read_obj(d / "models" / "gate.part0.obj")
    _, gate = _read_obj(d / "models" / "gate.obj")
    assert part["usemtl"] == gate["usemtl"] == "gate"
    assert mats["box"]["Kd"] == pytest.approx(to_rgb("#C0392B"), abs=1e-4)          # picked colour
    assert mats["gate"]["Kd"] == pytest.approx(to_rgb(default_colour(1)), abs=1e-4)  # palette, by order
    assert mats["boundary"]["d"] == [1.0]
    assert box["usemtl"] == "box"


def test_no_scene_obj_by_default(tmp_path):
    d = export_session(_session(obj=True), tmp_path)
    assert json.loads((d / "scene.json").read_text())["scene_obj"] is None
    assert not (d / "scene.obj").exists() and not (d / "scene.mtl").exists()


def test_scene_obj_has_every_model_placed_in_the_world(tmp_path):
    d = export_session(_session(scene_obj=True), tmp_path)
    scene = json.loads((d / "scene.json").read_text())
    assert scene["scene_obj"] == "scene.obj" and scene["mesh_formats"] == ["stl"]
    assert not list((d / "models").glob("*.obj"))                  # independent of OBJ models

    objects, mtllib = _read_objects(d / "scene.obj")
    assert mtllib == "scene.mtl" and (d / "scene.mtl").exists()
    assert set(objects) == {"box", "gate", "boundary"} | {f"boundary_wall_{i}" for i in range(4)}

    box, faces, mat = objects["box"]                                # its corners where the markers are
    markers = _YAW.apply(np.array(_BOX, dtype=float)) + _BOX_AT
    assert sorted(map(tuple, box.round(4))) == sorted(map(tuple, markers.round(4)))
    assert len(faces) == 12 and mat == "box"
    assert _materials(d / "scene.mtl")["box"]["Kd"] == pytest.approx(to_rgb("#C0392B"), abs=1e-4)

    # the gate is in the world: its legs reach the floor at x = -1.8 and -0.2
    gate = objects["gate"][0]
    assert gate[:, 2].min() == pytest.approx(0.02, abs=0.06)
    assert gate[:, 0].min() < -1.8 < -0.2 < gate[:, 0].max()

    # signed volume > 0: still closed and facing outwards after the move
    v = box[np.array(faces)]
    assert np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6 > 0
