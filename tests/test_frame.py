"""Frame obstacles (gates, hoops): geometry, sessions, collision and exporters."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obstacle_builder.adapters import gazebo
from obstacle_builder.collision import CollisionWorld, Sphere
from obstacle_builder.geometry.hull import FrameSpec, build_all_hulls, build_frame
from obstacle_builder.natnet.types import Marker, Quaternion, RigidBody, Vector3
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session

# A gate like a drone gate: legs on the floor 1.6 m apart, chamfered top at
# 1.6 m, in the world XZ plane — then yawed 30° and moved, so nothing relies
# on the frame lining up with the world axes.
_GATE = [(-0.8, 0, 0.02), (-0.8, 0, 1.2), (-0.4, 0, 1.6),
         (0.4, 0, 1.6), (0.8, 0, 1.2), (0.8, 0, 0.02)]
_YAW = Rotation.from_euler("z", 30, degrees=True)
_OFFSET = np.array([1.0, -0.5, 0.0])
_OPENING = np.array([0.0, 0.0, 0.8])        # gate frame: the middle of the opening


def _world(p):
    return _YAW.apply(np.asarray(p, dtype=float)) + _OFFSET


def _gate(name="gate", markers=_GATE) -> RigidBody:
    pts = np.array([_world(p) for p in markers])
    return RigidBody(
        1, name, Vector3(*pts.mean(axis=0)), Quaternion(*_YAW.as_quat()),
        [Marker(i, Vector3(*p)) for i, p in enumerate(pts)],
    )


def test_closed_frame_has_a_bar_per_side_and_an_empty_opening(tmp_path):
    body = _gate()
    h = build_frame(body, FrameSpec(width=0.05, depth=0.05))
    assert len(h.parts) == 6 and h.frame == FrameSpec(width=0.05, depth=0.05)
    sides = sum(np.linalg.norm(np.subtract(_GATE[i], _GATE[(i + 1) % 6])) for i in range(6))
    assert h.volume > sides * 0.05 * 0.05                  # bars lengthened at the corners

    world = _collision_world(tmp_path, {"gate": h}, [body])
    assert not world.collides(Sphere(0.3), _world(_OPENING))        # fly through
    assert world.collides(Sphere(0.01), _world((-0.8, 0, 0.6)))      # left leg
    assert world.collides(Sphere(0.01), _world((0.0, 0, 1.6)))       # top bar
    assert world.collides(Sphere(0.01), _world((0.0, 0, 0.02)))      # bottom bar (closed)


def test_open_bottom_leaves_out_the_floor_side(tmp_path):
    body = _gate()
    h = build_frame(body, FrameSpec(open_bottom=True))
    assert len(h.parts) == 5
    world = _collision_world(tmp_path, {"gate": h}, [body])
    assert not world.collides(Sphere(0.01), _world((0.0, 0, 0.02)))
    assert world.collides(Sphere(0.01), _world((-0.8, 0, 0.05)))     # the legs still reach down
    assert min(e[0][2] for e in world.object_extents()) == pytest.approx(0.02, abs=1e-6)  # not extended


def test_width_and_depth_and_marker_side(tmp_path):
    rot = Rotation.from_quat(_gate().orientation.as_tuple())

    def depth_range(spec):
        h = build_frame(_gate(), spec)
        world_y = (rot.apply(h.vertices) + _gate().position.as_tuple() - _OFFSET)
        along_normal = _YAW.inv().apply(world_y)[:, 1]   # gate frame: normal is ±y
        return along_normal.min(), along_normal.max()

    lo, hi = depth_range(FrameSpec(width=0.04, depth=0.10))
    assert (lo, hi) == pytest.approx((-0.05, 0.05), abs=1e-9)        # centred on the markers
    lo, hi = depth_range(FrameSpec(depth=0.10, on_edge=True))
    lo_f, hi_f = depth_range(FrameSpec(depth=0.10, on_edge=True, flip=True))
    assert {round(lo, 9), round(hi, 9)} == {0.0, 0.1} or {round(lo, 9), round(hi, 9)} == {-0.1, 0.0}
    assert (lo_f, hi_f) == pytest.approx((-hi, -lo), abs=1e-9)       # flip: the other side

    # In-plane width: outwards from the markers — the left leg spans x = -0.84 … -0.8
    body = _gate()
    world = _collision_world(tmp_path, {"gate": build_frame(body, FrameSpec(width=0.04))}, [body])
    assert world.point_in_obstacle(_world((-0.801, 0, 0.6)))
    assert world.point_in_obstacle(_world((-0.839, 0, 0.6)))
    assert not world.point_in_obstacle(_world((-0.799, 0, 0.6)))   # the opening starts here
    assert not world.point_in_obstacle(_world((-0.841, 0, 0.6)))


def test_depth_side_is_the_same_every_capture():
    """The normal's sign comes from the body-frame layout, not the marker order."""
    a = build_frame(_gate(), FrameSpec(on_edge=True))
    b = build_frame(_gate(markers=list(reversed(_GATE))), FrameSpec(on_edge=True))
    np.testing.assert_allclose(np.sort(a.vertices, axis=0), np.sort(b.vertices, axis=0), atol=1e-9)


def test_frame_needs_three_markers_off_a_line():
    assert build_frame(_gate(markers=_GATE[:2]), FrameSpec()) is None
    assert build_frame(_gate(markers=[(0, 0, 0), (0.5, 0, 0), (1, 0, 0)]), FrameSpec()) is None
    tri = build_frame(_gate(markers=[(0, 0, 0), (1, 0, 0), (0.5, 0, 1)]), FrameSpec())
    assert len(tri.parts) == 3


def test_build_all_hulls_uses_the_frames():
    body = _gate()
    assert "gate" not in build_all_hulls([body])        # markers in one plane: no solid hull
    hulls = build_all_hulls([body], {"gate": FrameSpec()})
    assert hulls["gate"].frame is not None and len(hulls["gate"].parts) == 6


def test_session_round_trip(tmp_path):
    body = _gate()
    spec = FrameSpec(width=0.03, depth=0.10, on_edge=True, flip=True, open_bottom=True)
    hulls = {"gate": build_frame(body, spec)}
    d = export_session(build_session(hulls, None, [body]), tmp_path)
    scene = json.loads((d / "scene.json").read_text())
    model = scene["models"][0]
    assert scene["version"] == "1.2"
    assert model["shape"] == {"type": "frame", **{k: v for k, v in vars(spec).items()}}
    assert model["parts"] == [f"models/gate.part{i}.stl" for i in range(5)]
    assert all((d / p).exists() for p in model["parts"])

    loaded = load_session(d)
    h = loaded.hulls["gate"]
    assert h.frame == spec and len(h.parts) == 5
    for (v0, _), (v1, _) in zip(hulls["gate"].parts, h.parts, strict=True):
        np.testing.assert_allclose(np.sort(v0, axis=0), np.sort(v1, axis=0), atol=1e-6)


def test_gazebo_collides_with_each_bar(tmp_path):
    body = _gate()
    d = export_session(build_session({"gate": build_frame(body, FrameSpec())}, None, [body]),
                       tmp_path)
    world = ET.parse(gazebo.write_world(d)).getroot()
    link = world.find(".//model[@name='gate']/link")
    cols = link.findall("collision")
    assert [c.get("name") for c in cols] == [f"collision_{i}" for i in range(6)]
    assert cols[0].find(".//uri").text.endswith("gate.part0.stl")
    assert link.find("visual//uri").text.endswith("models/gate.stl")


def test_mujoco_keeps_the_opening_empty(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from obstacle_builder.adapters import mujoco as adapter
    body = _gate()
    d = export_session(build_session({"gate": build_frame(body, FrameSpec())}, None, [body]),
                       tmp_path)
    model = mujoco.MjModel.from_xml_path(str(adapter.write_mjcf(d, floor=False)))
    assert model.ngeom == 6
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # A probe ray through the opening, along the gate's normal, hits nothing
    start = _world(_OPENING) - _YAW.apply((0, 1, 0))
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, start, _YAW.apply((0, 1, 0)), None, 1, -1, geomid)
    assert dist == -1
    start = _world((-0.82, 0, 0.6)) - _YAW.apply((0, 1, 0))                   # into the leg
    assert mujoco.mj_ray(model, data, start, _YAW.apply((0, 1, 0)), None, 1, -1, geomid) > 0


def _collision_world(tmp_path, hulls, bodies) -> CollisionWorld:
    d = export_session(build_session(hulls, None, bodies), tmp_path)
    return CollisionWorld.from_session(d)


def test_corners_are_mitred_and_the_opening_is_the_outline(tmp_path):
    """A square window: the opening is exactly the markers' square, the outer corners square."""
    square = [(-0.5, 0, 0.5), (0.5, 0, 0.5), (0.5, 0, 1.5), (-0.5, 0, 1.5)]
    body = _gate("window", square)
    world = _collision_world(tmp_path, {"window": build_frame(body, FrameSpec(width=0.1))}, [body])
    inside = world.point_in_obstacle
    assert not inside(_world((-0.495, 0, 1.0))) and not inside(_world((0.0, 0, 1.495)))
    assert inside(_world((-0.595, 0, 1.595)))                          # outer corner filled
    assert not inside(_world((-0.605, 0, 1.5))) and not inside(_world((-0.5, 0, 1.605)))
