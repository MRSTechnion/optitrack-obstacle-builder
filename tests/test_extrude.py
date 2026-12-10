"""Outlines on the floor, extruded up to a height (Properties → Extruded)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obstacle_builder.geometry.hull import (
    SOLID,
    ExtrudeSpec,
    FrameSpec,
    build_all_hulls,
    build_extruded,
    is_floor_outline,
)
from obstacle_builder.geometry.virtual import extend_to_ceiling
from obstacle_builder.natnet.types import Marker, Quaternion, RigidBody, Vector3
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session

# A 1 × 0.6 m table footprint, markers on the floor (a little uneven, as taped)
_TABLE = [(1.0, 1.0, 0.012), (2.0, 1.0, 0.015), (2.0, 1.6, 0.010), (1.0, 1.6, 0.014)]


def _body(name, points, yaw_deg=0.0, roll_deg=0.0):
    rot = Rotation.from_euler("zx", [yaw_deg, roll_deg], degrees=True)
    pts = np.asarray(points, dtype=float)
    return RigidBody(1, name, Vector3(*pts.mean(axis=0)), Quaternion(*rot.as_quat()),
                     [Marker(i, Vector3(*p)) for i, p in enumerate(pts)])


def _world(hull, body):
    rot = Rotation.from_quat(body.orientation.as_tuple())
    return rot.apply(hull.vertices) + body.position.as_tuple()


def test_an_outline_on_the_floor_is_extruded_by_default():
    body = _body("table", _TABLE, yaw_deg=30, roll_deg=2)     # any rigid body pose
    assert is_floor_outline(body)
    hull = build_all_hulls([body], extrude_height=0.75)["table"]
    assert hull.extrude == ExtrudeSpec()                       # the session's height
    world = _world(hull, body)
    np.testing.assert_allclose(world.min(axis=0), (1.0, 1.0, 0.0), atol=1e-9)
    np.testing.assert_allclose(world.max(axis=0), (2.0, 1.6, 0.75), atol=1e-9)
    assert hull.volume == pytest.approx(0.6 * 0.75)


def test_own_height_solid_and_frame_win():
    body = _body("table", _TABLE)
    own = build_all_hulls([body], {"table": ExtrudeSpec(0.4)}, extrude_height=0.75)["table"]
    assert _world(own, body)[:, 2].max() == pytest.approx(0.4)
    solid = build_all_hulls([body], {"table": SOLID})["table"]          # chosen: as the markers are
    assert solid.extrude is None and solid.dimensions[2] < 0.01         # a thin slab
    assert build_all_hulls([body], {"table": FrameSpec()})["table"].frame is not None


def test_not_floor_outlines():
    hoop = _body("hoop", [(x, y, 1.5) for x, y, _ in _TABLE])            # lying flat, up high
    gate = _body("gate", [(0, 0, 0.0), (1, 0, 0.0), (1, 0, 1.0), (0, 0, 1.0)])
    cube = _body("cube", [(x, y, z) for x in (0, 0.3) for y in (0, 0.3) for z in (0, 0.3)])
    assert not any(is_floor_outline(b) for b in (hoop, gate, cube))
    hulls = build_all_hulls([hoop, cube])
    assert "hoop" not in hulls and hulls["cube"].extrude is None
    line = _body("line", [(0, 0, 0.01), (1, 0, 0.01), (2, 0, 0.02)])
    assert build_extruded(line, ExtrudeSpec()) is None                  # on a line from above


def test_an_l_shape_is_convex():
    l_shape = _TABLE + [(1.5, 1.3, 0.01)]                               # a marker inside: ignored
    hull = build_extruded(_body("t", l_shape), ExtrudeSpec(1.0))
    assert hull.volume == pytest.approx(0.6)


def test_extruded_to_the_ceiling():
    body = _body("table", _TABLE)
    hull = extend_to_ceiling(build_extruded(body, ExtrudeSpec()), body, 3.0)
    assert _world(hull, body)[:, 2].max() == pytest.approx(3.0)
    assert hull.extrude == ExtrudeSpec() and hull.to_ceiling


def test_session_round_trip(tmp_path):
    bodies = [_body("table", _TABLE), _body("box", [(x + 3, y, z) for x, y, z in _TABLE])]
    hulls = build_all_hulls(bodies, {"box": ExtrudeSpec(0.4)}, extrude_height=0.8)
    d = export_session(build_session(hulls, None, bodies, extrude_height=0.8), tmp_path)
    scene = json.loads((d / "scene.json").read_text())
    models = {m["name"]: m for m in scene["models"]}
    assert scene["extrude_height_m"] == 0.8
    assert models["table"]["shape"] == {"type": "extruded", "height": 0.8, "session_height": True}
    assert models["box"]["shape"] == {"type": "extruded", "height": 0.4, "session_height": False}
    loaded = load_session(d)
    assert loaded.hulls["table"].extrude == ExtrudeSpec()
    assert loaded.hulls["box"].extrude == ExtrudeSpec(0.4)
