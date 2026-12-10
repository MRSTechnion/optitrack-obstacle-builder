"""Drawn walls and slabs with holes for gates, and obstacles up to the ceiling."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obstacle_builder.collision import CollisionWorld, Sphere
from obstacle_builder.geometry.hull import FrameSpec, build_all_hulls, build_frame
from obstacle_builder.geometry.virtual import (
    Opening,
    SlabSpec,
    WallSpec,
    _area,
    _subtract,
    build_box,
    extend_to_ceiling,
    extend_to_floor,
    stands_on_floor,
)
from obstacle_builder.natnet.types import Marker, Quaternion, RigidBody, Vector3
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session

CEILING = 3.0


def _body(name, points, yaw_deg=0.0):
    rot = Rotation.from_euler("z", yaw_deg, degrees=True)
    pts = np.asarray(points, dtype=float)
    return RigidBody(1, name, Vector3(*pts.mean(axis=0)), Quaternion(*rot.as_quat()),
                     [Marker(i, Vector3(*p)) for i, p in enumerate(pts)])


# A 1 m square vertical gate in the plane y = 2, from z = 0.5 to 1.5
_VGATE = [(-0.5, 2.0, 0.5), (0.5, 2.0, 0.5), (0.5, 2.0, 1.5), (-0.5, 2.0, 1.5)]
# A 0.8 m square horizontal gate (a hoop lying flat) at z = 1.5
_HGATE = [(1.6, -0.4, 1.5), (2.4, -0.4, 1.5), (2.4, 0.4, 1.5), (1.6, 0.4, 1.5)]


def _scene(tmp_path, walls: dict, gates=(("vgate", _VGATE),), to_ceiling=None):
    """Export a session with frame gates and drawn boxes; return its collision world."""
    bodies = [_body(n, pts) for n, pts in gates]
    hulls = build_all_hulls(bodies, {n: FrameSpec(width=0.05, depth=0.05) for n, _ in gates})
    openings = [Opening.of(hulls[b.name], b) for b in bodies]
    for name, spec in walls.items():
        hull, body = build_box(name, spec, CEILING, openings)
        hulls[name] = hull
        bodies.append(body)
    d = export_session(build_session(hulls, None, bodies, ceiling=CEILING), tmp_path)
    return d, hulls, CollisionWorld.from_session(d)


def test_subtract_a_hole_leaves_convex_pieces_of_the_rest():
    outer = np.array([(-2, -1), (2, -1), (2, 1), (-2, 1)], dtype=float)
    hole = np.array([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)], dtype=float)
    pieces = _subtract(outer, hole)
    assert len(pieces) == 4
    assert sum(_area(p) for p in pieces) == pytest.approx(8.0 - 1.0)
    triangle = np.array([(0, 0), (1, 0), (0, 1)], dtype=float)            # a hole outside
    assert sum(_area(p) for p in _subtract(outer, triangle + 5)) == pytest.approx(8.0)


def test_wall_through_a_vertical_gate_gets_its_hole(tmp_path):
    wall = WallSpec.line((-2.0, 2.0), (2.0, 2.0), thickness=0.1)     # along the gate
    _, hulls, world = _scene(tmp_path, {"wall_1": wall})
    assert hulls["wall_1"].holes == ["vgate"] and hulls["wall_1"].parts
    assert not world.collides(Sphere(0.3), (0.0, 2.0, 1.0))                 # through the gate
    assert world.collides(Sphere(0.05), (1.5, 2.0, 1.0))                   # beside it: wall
    assert world.collides(Sphere(0.05), (0.0, 2.0, 2.5))                   # above it, to the ceiling
    assert world.collides(Sphere(0.05), (0.0, 2.0, 0.2))                   # below it
    assert not world.collides(Sphere(0.05), (2.5, 2.0, 1.0))               # past the wall's end


def test_wall_across_or_beside_a_gate_has_no_hole(tmp_path):
    across = WallSpec.line((0.0, 0.0), (0.0, 4.0))                   # perpendicular
    beside = WallSpec.line((-2.0, 3.0), (2.0, 3.0))                   # parallel, 1 m away
    _, hulls, _ = _scene(tmp_path, {"across": across, "beside": beside})
    assert hulls["across"].holes == [] and hulls["across"].parts is None
    assert hulls["beside"].holes == []


def test_two_gates_in_one_wall(tmp_path):
    other = [(x + 2.0, y, z) for x, y, z in _VGATE]
    wall = WallSpec.line((-1.5, 2.0), (3.5, 2.0))
    _, hulls, world = _scene(tmp_path, {"wall_1": wall}, gates=(("g1", _VGATE), ("g2", other)))
    assert sorted(hulls["wall_1"].holes) == ["g1", "g2"]
    assert not world.collides(Sphere(0.3), (0.0, 2.0, 1.0))
    assert not world.collides(Sphere(0.3), (2.0, 2.0, 1.0))
    assert world.collides(Sphere(0.05), (1.0, 2.0, 1.0))                   # between them


def test_slab_with_a_horizontal_gate(tmp_path):
    slab = SlabSpec(corner_a=(0.5, -1.5), corner_b=(3.5, 1.5), base=1.475, thickness=0.05)
    _, hulls, world = _scene(tmp_path, {"slab_1": slab}, gates=(("hgate", _HGATE),))
    assert hulls["slab_1"].holes == ["hgate"]
    assert not world.collides(Sphere(0.3), (2.0, 0.0, 1.5))                 # up through the hoop
    assert world.collides(Sphere(0.05), (1.0, 1.0, 1.5))                   # the slab around it
    assert not world.collides(Sphere(0.05), (1.0, 1.0, 2.0))               # above the slab


def test_open_bottom_is_ignored_for_a_horizontal_frame():
    h = build_frame(_body("hgate", _HGATE), FrameSpec(open_bottom=True))
    assert len(h.parts) == 4                                               # still closed


def test_wall_to_ceiling_follows_the_ceiling():
    wall = WallSpec.line((0, 0), (1, 0), base=0.5, height=1.0)        # to_ceiling by default
    hull, body = build_box("w", wall, ceiling=2.5)
    top = (Rotation.from_quat(body.orientation.as_tuple()).apply(hull.vertices)
           + body.position.as_tuple())[:, 2]
    assert (top.min(), top.max()) == pytest.approx((0.5, 2.5))
    wall.to_ceiling = False
    hull, body = build_box("w", wall, ceiling=2.5)
    assert hull.dimensions[2] == pytest.approx(1.0)


def test_extend_to_ceiling():
    cube = [(x, y, z) for x in (0, 0.4) for y in (0, 0.4) for z in (0, 0.4)]
    body = _body("box", cube, yaw_deg=20)
    hull = build_all_hulls([body])["box"]
    tall = extend_to_ceiling(hull, body, CEILING)
    rot = Rotation.from_quat(body.orientation.as_tuple())
    world = rot.apply(tall.vertices) + body.position.as_tuple()
    assert world[:, 2].min() == pytest.approx(0.0) and world[:, 2].max() == pytest.approx(CEILING)
    assert tall.to_ceiling and tall.volume == pytest.approx(0.4 * 0.4 * CEILING, rel=1e-6)
    assert extend_to_ceiling(tall, body, 1.0) is tall                       # already above it


def test_extend_to_floor():
    cube = [(x, y, z) for x in (0, 0.4) for y in (0, 0.4) for z in (0.02, 0.42)]   # 2 cm up
    body = _body("box", cube, yaw_deg=20)
    hull = build_all_hulls([body])["box"]
    low = extend_to_floor(hull, body)
    rot = Rotation.from_quat(body.orientation.as_tuple())
    world = rot.apply(low.vertices) + body.position.as_tuple()
    assert world[:, 2].min() == pytest.approx(0.0) and world[:, 2].max() == pytest.approx(0.42)
    assert low.to_floor and not low.to_ceiling
    assert low.volume == pytest.approx(0.4 * 0.4 * 0.42, rel=1e-6)
    assert extend_to_floor(low, body) is low                                 # already on it
    both = extend_to_ceiling(low, body, CEILING)                             # a full column
    assert both.to_floor and both.to_ceiling
    assert both.volume == pytest.approx(0.4 * 0.4 * CEILING, rel=1e-6)


def test_stands_on_floor():
    assert stands_on_floor(_body("low", [(0, 0, 0.04), (1, 0, 0.3), (0, 1, 0.3)]))
    assert not stands_on_floor(_body("high", [(0, 0, 0.06), (1, 0, 0.3), (0, 1, 0.3)]))


def test_frames_to_the_floor_keep_their_opening():
    vbody, hbody = _body("vgate", _VGATE), _body("hgate", _HGATE)
    spec = FrameSpec(width=0.05, depth=0.05)
    hulls = {b.name: extend_to_floor(build_frame(b, spec), b) for b in (vbody, hbody)}
    world = CollisionWorld()
    for name, body in (("vgate", vbody), ("hgate", hbody)):
        for verts, _ in hulls[name].convex_parts:
            world.add_convex(name, verts, body.position.as_tuple(), body.orientation.as_tuple())
    # Standing gate (bottom bar at 0.5 m): closed below it, the opening still free
    assert world.collides(Sphere(0.05), (0.0, 2.0, 0.2))
    assert not world.collides(Sphere(0.3), (0.0, 2.0, 1.0))
    assert not world.collides(Sphere(0.05), (0.0, 2.0, 1.8))               # nothing above it
    # Lying hoop: a skirt down from its rim, open in the middle
    assert not world.collides(Sphere(0.3), (2.0, 0.0, 0.5))
    assert world.collides(Sphere(0.02), (1.6, 0.0, 0.5))                    # the skirt


def test_session_round_trip(tmp_path):
    wall = WallSpec.line((-2.0, 2.0), (2.0, 2.0))
    slab = SlabSpec(corner_a=(0.5, -1.5), corner_b=(3.5, 1.5), base=1.475)
    d, hulls, _ = _scene(tmp_path, {"wall_1": wall, "slab_1": slab},
                         gates=(("vgate", _VGATE), ("hgate", _HGATE)))
    scene = json.loads((d / "scene.json").read_text())
    models = {m["name"]: m for m in scene["models"]}
    assert scene["ceiling_m"] == CEILING
    assert models["wall_1"]["holes"] == ["vgate"] and models["wall_1"]["parts"]
    assert models["wall_1"]["shape"]["to_ceiling"] and models["wall_1"]["shape"]["height"] == 3.0
    assert models["slab_1"]["shape"]["type"] == "slab" and models["slab_1"]["holes"] == ["hgate"]
    loaded = load_session(d)
    assert loaded.hulls["slab_1"].wall == slab and loaded.hulls["wall_1"].holes == ["vgate"]
    assert len(loaded.hulls["wall_1"].parts) == len(hulls["wall_1"].parts)


def test_flat_wall_around_a_horizontal_gate(tmp_path):
    """A wall thicker than it is tall, turned any way, works as a plate: the hoop cuts it."""
    plate = WallSpec.line((1.0, -1.0), (3.0, 1.0), thickness=2.0, height=0.05,
                     base=1.475, to_ceiling=False)                 # diagonal, 2 m wide
    _, hulls, world = _scene(tmp_path, {"plate": plate}, gates=(("hgate", _HGATE),))
    assert hulls["plate"].holes == ["hgate"]
    assert not world.collides(Sphere(0.3), (2.0, 0.0, 1.5))                 # up through the hoop
    assert world.collides(Sphere(0.05), (1.5, 0.5, 1.5))                   # the plate around it


def test_frames_to_the_ceiling_keep_their_opening():
    vbody, hbody = _body("vgate", _VGATE), _body("hgate", _HGATE)
    spec = FrameSpec(width=0.05, depth=0.05)
    hulls = {b.name: extend_to_ceiling(build_frame(b, spec), b, CEILING) for b in (vbody, hbody)}
    from obstacle_builder.collision import CollisionWorld
    world = CollisionWorld()
    for name, body in (("vgate", vbody), ("hgate", hbody)):
        for verts, _ in hulls[name].convex_parts:
            world.add_convex(name, verts, body.position.as_tuple(), body.orientation.as_tuple())
    # Standing gate: closed above its top bar, the opening still free
    assert world.collides(Sphere(0.05), (0.0, 2.0, 2.5))
    assert not world.collides(Sphere(0.3), (0.0, 2.0, 1.0))
    assert not world.collides(Sphere(0.05), (1.5, 2.0, 2.5))               # not beside it
    # Lying hoop: a chimney up from its rim, open in the middle
    assert not world.collides(Sphere(0.3), (2.0, 0.0, 2.5))
    assert world.collides(Sphere(0.02), (1.6, 0.0, 2.5))                    # the chimney wall
    assert hulls["hgate"].frame is not None and hulls["hgate"].opening is not None
