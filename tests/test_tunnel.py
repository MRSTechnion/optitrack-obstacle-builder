"""Tunnels: walls around a passage through a rigid body marked at both ends."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obstacle_builder.collision import CollisionWorld, Sphere
from obstacle_builder.geometry.hull import (
    TunnelSpec,
    build_all_hulls,
    build_tunnel,
    tunnel_directions,
)
from obstacle_builder.geometry.virtual import Opening, WallSpec, build_box, extend_to_floor
from obstacle_builder.natnet.types import Marker, Quaternion, RigidBody, Vector3
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session


def _body(name, points, yaw_deg=0.0):
    rot = Rotation.from_euler("z", yaw_deg, degrees=True)
    pts = np.asarray(points, dtype=float)
    return RigidBody(1, name, Vector3(*pts.mean(axis=0)), Quaternion(*rot.as_quat()),
                     [Marker(i, Vector3(*p)) for i, p in enumerate(pts)])


def _box(size=(0.6, 0.8, 0.6), centre=(0.0, 0.0, 1.0), yaw_deg=0.0, jitter=0.0, seed=1):
    """A box's 8 corners (world), turned by yaw, each moved up to `jitter` (hand-placed)."""
    half = np.asarray(size) / 2
    corners = np.array([(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    corners = Rotation.from_euler("z", yaw_deg, degrees=True).apply(corners) + centre
    rng = np.random.default_rng(seed)
    return corners + rng.uniform(-jitter, jitter, corners.shape)


def _world(hull, body):
    w = CollisionWorld()
    for verts, _ in hull.convex_parts:
        w.add_convex(body.name, verts, body.position.as_tuple(), body.orientation.as_tuple())
    return w


def test_a_box_has_three_directions_longest_first():
    body = _body("t", _box(yaw_deg=30, jitter=0.03))              # markers placed by hand
    dirs = tunnel_directions(body)
    assert [round(length, 1) for _, length, _ in dirs] == [0.8, 0.6, 0.6]
    assert all(len(pairs) == 4 for _, _, pairs in dirs)


def test_tunnel_passage_is_free_and_walls_are_solid():
    body = _body("t", _box(yaw_deg=30))                            # 0.8 m long, along yaw 30° + y
    hull = build_tunnel(body, TunnelSpec(thickness=0.05))
    assert hull is not None and len(hull.parts) == 4 and hull.tunnel is not None
    assert hull.opening_depth == pytest.approx(0.8)
    world = _world(hull, body)
    along = Rotation.from_euler("z", 30, degrees=True).apply([0, 1, 0])
    side = Rotation.from_euler("z", 30, degrees=True).apply([1, 0, 0])
    centre = np.array([0.0, 0.0, 1.0])
    for t in (-0.6, 0.0, 0.6):                                     # in, through and out of it
        assert not world.collides(Sphere(0.25), centre + t * along)
    assert world.collides(Sphere(0.01), centre + 0.325 * side)     # a side wall (0.30–0.35)
    assert world.collides(Sphere(0.01), centre + [0, 0, 0.325])    # the roof
    assert world.collides(Sphere(0.01), centre - [0, 0, 0.325])    # the floor


def test_choose_the_direction_and_open_bottom():
    body = _body("t", _box())
    long, short = (build_tunnel(body, TunnelSpec(through=t)) for t in (0, 2))
    assert long.opening_depth == pytest.approx(0.8) and short.opening_depth == pytest.approx(0.6)
    assert build_tunnel(body, TunnelSpec(through=9)).opening_depth == pytest.approx(0.6)  # last
    open_ = build_tunnel(body, TunnelSpec(open_bottom=True))
    assert len(open_.parts) == 3
    world = _world(open_, body)
    assert not world.collides(Sphere(0.01), (0.0, 0.0, 0.675))      # no floor wall
    assert world.collides(Sphere(0.01), (0.0, 0.0, 1.325))          # the roof stays


def test_vertical_shaft_has_no_bottom_to_leave_open():
    body = _body("t", _box(size=(0.6, 0.6, 1.2)))
    hull = build_tunnel(body, TunnelSpec(open_bottom=True))         # longest: vertical
    assert len(hull.parts) == 4                                     # open bottom ignored
    assert not _world(hull, body).collides(Sphere(0.25), (0.0, 0.0, 1.0))


def test_hexagonal_tunnel_has_one_direction():
    ring = [(0.4 * np.cos(a), 0.4 * np.sin(a)) for a in np.radians(np.arange(0, 360, 60))]
    pts = [(x, y0, z + 1.0) for y0 in (-0.5, 0.5) for x, z in ring]
    body = _body("hex", pts)
    dirs = tunnel_directions(body)
    assert len(dirs) == 1 and dirs[0][1] == pytest.approx(1.0)
    hull = build_tunnel(body, TunnelSpec())
    assert len(hull.parts) == 6
    assert not _world(hull, body).collides(Sphere(0.3), (0.0, 0.0, 1.0))


def test_markers_that_do_not_pair_up_are_not_a_tunnel():
    rng = np.random.default_rng(3)
    body = _body("blob", rng.uniform(-0.5, 0.5, (8, 3)) + (0, 0, 1))
    assert tunnel_directions(body) == []
    assert build_tunnel(body, TunnelSpec()) is None
    assert tunnel_directions(_body("odd", _box()[:7])) == []


def test_tunnel_to_the_floor_keeps_its_passage():
    body = _body("t", _box())                                       # 0.7–1.3 m up
    hull = extend_to_floor(build_tunnel(body, TunnelSpec()), body)
    world = _world(hull, body)
    assert hull.to_floor and world.collides(Sphere(0.01), (0.0, 0.0, 0.3))   # filled below
    assert not world.collides(Sphere(0.25), (0.0, 0.0, 1.0))                 # still open
    assert not world.collides(Sphere(0.01), (0.0, 0.0, 1.5))                 # not above


def test_a_wall_gets_a_hole_for_a_tunnel_through_it():
    body = _body("t", _box())                                       # passage along y
    hull = build_tunnel(body, TunnelSpec())
    wall, _ = build_box("wall_1", WallSpec.line((-2.0, 0.0), (2.0, 0.0), height=2.0),
                        3.0, [Opening.of(hull, body)])
    assert wall.holes == ["t"]


def test_session_round_trip(tmp_path):
    body = _body("Tunnel_01", _box())
    hulls = build_all_hulls([body], {"Tunnel_01": TunnelSpec(through=1, thickness=0.04)})
    d = export_session(build_session(hulls, None, [body]), tmp_path)
    model = json.loads((d / "scene.json").read_text())["models"][0]
    assert model["shape"] == {"type": "tunnel", "through": 1, "thickness": 0.04,
                              "open_bottom": False, "length_m": pytest.approx(0.6)}
    assert len(model["parts"]) == 4
    loaded = load_session(d).hulls["Tunnel_01"]
    assert loaded.tunnel == TunnelSpec(through=1, thickness=0.04)
    assert loaded.opening_depth == pytest.approx(0.6)


def _leaning_box(lean_deg=1.0):
    """The box's corners turned about its own axis (y) by lean_deg: hand-placed, not square."""
    pts = _box() - (0.0, 0.0, 1.0)
    return Rotation.from_euler("y", lean_deg, degrees=True).apply(pts) + (0.0, 0.0, 1.0)


def test_open_bottom_tunnel_to_the_floor_and_ceiling_extends_both_sides():
    """Side walls leaning a degree still face sideways: both legs reach the floor."""
    from obstacle_builder.geometry.virtual import extend_to_ceiling
    body = _body("t", _leaning_box())
    hull = build_tunnel(body, TunnelSpec(open_bottom=True))
    low = _world(extend_to_floor(hull, body), body)
    for x in (-0.325, 0.325):                                       # each side wall, below it
        assert low.collides(Sphere(0.01), (x, 0.0, 0.3))
    assert not low.collides(Sphere(0.2), (0.0, 0.0, 0.4))           # open under the passage
    high = _world(extend_to_ceiling(hull, body, 3.0), body)
    for x in (-0.325, 0.0, 0.325):                                  # both sides and the roof
        assert high.collides(Sphere(0.01), (x, 0.0, 2.0))


def test_a_gates_sloping_shoulders_still_keep_the_opening():
    """A chamfered gate's 45° shoulders face up: extending to the floor keeps them."""
    from obstacle_builder.geometry.hull import FrameSpec, build_frame
    gate = [(-0.5, 0.0, 0.3), (0.5, 0.0, 0.3), (0.5, 0.0, 1.0), (0.3, 0.0, 1.2),
            (-0.3, 0.0, 1.2), (-0.5, 0.0, 1.0)]
    body = _body("gate", gate)
    hull = extend_to_floor(build_frame(body, FrameSpec(open_bottom=True)), body)
    world = _world(hull, body)
    assert not world.collides(Sphere(0.04), (0.4, 0.0, 0.95))       # under a shoulder: open
    assert world.collides(Sphere(0.01), (0.525, 0.0, 0.1))          # the legs reach the floor
    assert world.collides(Sphere(0.01), (-0.525, 0.0, 0.1))
