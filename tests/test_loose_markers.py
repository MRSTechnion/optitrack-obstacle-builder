"""Loose markers: steady ones, guides, and cylinders / boxes placed on them."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obstacle_builder.geometry.primitive import BOX, CYLINDER, PrimitiveSpec, build_primitive
from obstacle_builder.geometry.virtual import extend_to_ceiling
from obstacle_builder.loose_markers import StableMarkers, guide_points, nearest
from obstacle_builder.natnet.types import Vector3
from obstacle_builder.reconstruct import (
    State,
    check_placement,
    marker_bodies,
    targets_from_session,
)
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session


def _world(hull, body):
    rot = Rotation.from_quat(body.orientation.as_tuple())
    return rot.apply(hull.vertices) + body.position.as_tuple()


# ---------------------------------------------------------------------------
# Steady markers and guides
# ---------------------------------------------------------------------------

def test_only_markers_still_for_a_second_count():
    s = StableMarkers()
    floor, hand = (1.0, 2.0, 0.01), (1.1, 2.0, 0.15)
    assert s.update(0.0, {7: floor, 8: hand}) == []
    assert s.update(0.5, {7: floor}) == []                       # the hand's reflection is gone
    assert s.update(1.0, {7: (1.0003, 2.0, 0.01)}) == [(1.0003, 2.0, 0.01)]   # jitter is fine
    assert s.update(1.1, {7: (1.05, 2.0, 0.01)}) == []           # moved 5 cm: start again
    assert s.update(2.2, {7: (1.05, 2.0, 0.01)}) == [(1.05, 2.0, 0.01)]
    assert s.update(2.3, {9: (1.05, 2.0, 0.01)}) == []           # hidden, back with a new ID
    assert len(s.update(3.3, {9: (1.05, 2.0, 0.01)})) == 1


def test_guides_are_floor_markers_of_no_rigid_body():
    table = np.array([(0, 0, 0.01), (1, 0, 0.01), (1, 1, 0.01), (0, 1, 0.01)], dtype=float)
    plate = np.array([(3, 3, 0.02), (3.1, 3, 0.02), (3, 3.1, 0.02)])
    loose = [(2.0, 2.0, 0.01),          # a guide
             (2.0, 2.0, 0.15),          # too high (a hand)
             (1.01, 1.0, 0.01),         # next to a table marker
             (0.5, 0.5, 0.0),           # inside the table's outline
             (1.02, 0.5, 0.0),          # just outside its edge (within 3 cm)
             (3.05, 3.02, 0.02),        # inside the plate (lost tracking: its marker)
             (4.0, 0.0, 0.0)]           # taken by a cylinder
    guides = guide_points(loose, {"table": table, "plate": plate}, taken=[(4.0, 0.0, 0.0)])
    assert guides == [(2.0, 2.0, 0.01)]
    big = guide_points([(0.5, 0.5, 0.0)], {"boundary": table * 5}, outlines=[])
    assert big == [(0.5, 0.5, 0.0)]                              # the boundary's outline: not counted


def test_nearest_seen_from_above():
    loose = [(0.0, 0.0, 0.05), (1.0, 0.0, 0.0)]
    assert nearest((0.02, 0.0), loose, 0.03) == (0.0, 0.0, 0.05)
    assert nearest((0.5, 0.0), loose, 0.03) is None
    assert nearest((0.0, 0.0), [], 1.0) is None


# ---------------------------------------------------------------------------
# Cylinders and boxes
# ---------------------------------------------------------------------------

def test_cylinder_and_box_stand_on_their_marker():
    cyl, body = build_primitive("c", PrimitiveSpec(CYLINDER, (1.0, 2.0), radius=0.2), 0.8)
    w = _world(cyl, body)
    np.testing.assert_allclose(w.min(axis=0), (0.8, 1.8, 0.0), atol=0.01)
    np.testing.assert_allclose(w.max(axis=0), (1.2, 2.2, 0.8), atol=1e-9)
    assert cyl.volume == pytest.approx(np.pi * 0.04 * 0.8, rel=0.01)
    assert body.marker_count == 1 and body.markers[0].position.as_tuple() == (1.0, 2.0, 0.0)

    spec = PrimitiveSpec(BOX, (0.0, 0.0), width=1.0, depth=0.2, yaw_deg=90, height=0.5)
    box, body = build_primitive("b", spec, 0.8)
    w = _world(box, body)
    np.testing.assert_allclose(w.min(axis=0), (-0.1, -0.5, 0.0), atol=1e-9)   # turned 90°
    np.testing.assert_allclose(w.max(axis=0), (0.1, 0.5, 0.5), atol=1e-9)
    tall = extend_to_ceiling(box, body, 3.0)
    assert _world(tall, body)[:, 2].max() == pytest.approx(3.0) and tall.primitive == spec
    assert build_primitive("x", PrimitiveSpec(CYLINDER, (0, 0), radius=0.0)) is None


def _session(tmp_path, specs):
    hulls, bodies = {}, []
    for name, spec in specs.items():
        hulls[name], body = build_primitive(name, spec, 0.8)
        bodies.append(body)
    return export_session(build_session(hulls, None, bodies, extrude_height=0.8), tmp_path)


def test_session_round_trip(tmp_path):
    cyl = PrimitiveSpec(CYLINDER, (1.0, 2.0), radius=0.2)
    box = PrimitiveSpec(BOX, (-1.0, 0.5), width=0.6, depth=0.3, yaw_deg=30, height=0.4)
    d = _session(tmp_path, {"cylinder_1": cyl, "box_1": box})
    models = {m["name"]: m for m in json.loads((d / "scene.json").read_text())["models"]}
    assert models["cylinder_1"]["type"] == "obstacle" and models["cylinder_1"]["marker_count"] == 1
    assert models["cylinder_1"]["shape"] == {"type": "cylinder", "marker": [1.0, 2.0],
                                             "radius": 0.2, "height": 0.8,
                                             "session_height": True}
    assert models["box_1"]["shape"]["yaw_deg"] == 30 and models["box_1"]["shape"]["height"] == 0.4
    loaded = load_session(d)
    assert loaded.hulls["cylinder_1"].primitive == cyl
    assert loaded.hulls["box_1"].primitive == box


def test_reconstruct_by_the_nearest_loose_marker(tmp_path):
    d = _session(tmp_path, {"cylinder_1": PrimitiveSpec(CYLINDER, (1.0, 2.0)),
                            "cylinder_2": PrimitiveSpec(CYLINDER, (1.3, 2.0))})
    session = load_session(d)
    targets = targets_from_session(session)
    assert targets["cylinder_1"].on_marker and targets["cylinder_1"].position_only
    loose = [(1.005, 2.0, 0.012), (1.42, 2.0, 0.01), (5.0, 5.0, 0.0)]
    p = check_placement(targets, [], loose=loose)
    assert p["cylinder_1"].state is State.PLACED                  # within 2 cm
    assert p["cylinder_2"].state is State.MISPLACED               # its marker 12 cm off
    np.testing.assert_allclose(p["cylinder_2"].move, (-0.12, 0.0, 0.0), atol=1e-9)
    assert list(p) == ["cylinder_1", "cylinder_2"]
    drawn = {b.name: b.position.as_tuple() for b in marker_bodies(targets, p, session.bodies)}
    assert drawn["cylinder_2"][:2] == pytest.approx((1.42, 2.0))
    missing = check_placement(targets, [], loose=[(1.0, 2.0, 0.0)])
    assert {n: q.state for n, q in missing.items()} == {"cylinder_1": State.PLACED,
                                                        "cylinder_2": State.MISSING}


# ---------------------------------------------------------------------------
# NatNet: loose markers in the frames
# ---------------------------------------------------------------------------

def test_client_frames_carry_steady_loose_markers():
    from obstacle_builder.geometry.transform import convert_frame
    from obstacle_builder.natnet.client import NatNetConnection
    c = NatNetConnection(server_ip="127.0.0.1")
    c._loose_markers = [(1.0, 2.0, 0.01)]                        # Motive streams Z-up
    world = convert_frame(c._build_frame({"frame_number": 3}))
    assert world.loose_markers[0].as_tuple() == pytest.approx((1.0, 2.0, 0.01))


def test_mock_scene_has_loose_markers():
    from obstacle_builder.geometry.transform import convert_frame
    from obstacle_builder.natnet.client import MockNatNetConnection
    c = MockNatNetConnection("tests/fixtures/sample_scene.json")
    c.connect()
    world = convert_frame(c.capture_frame())
    assert Vector3(2.0, -1.5, 0.01) in world.loose_markers and len(world.loose_markers) == 6


def test_a_taken_marker_is_hidden_whatever_its_height():
    loose = [(1.0, 1.0, 0.06), (2.0, 2.0, 0.01)]              # one 6 cm up (on a base)
    taken = [(1.0, 1.0, 0.0), (2.0, 2.0)]                     # used: x, y (z ignored)
    assert guide_points(loose, {}, taken=taken[:1]) == [(2.0, 2.0, 0.01)]
    assert guide_points(loose, {}, taken=[taken[1]]) == [(1.0, 1.0, 0.06)]
