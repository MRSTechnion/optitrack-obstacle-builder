"""Virtual walls drawn in the tool, object colours, and floor picking.

(Slabs, holes and the ceiling: test_virtual.py.)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obstacle_builder.adapters import gazebo
from obstacle_builder.collision import CollisionWorld, Sphere
from obstacle_builder.colours import PALETTE, default_colour, normalise, to_rgb
from obstacle_builder.geometry.virtual import WallSpec, build_box
from obstacle_builder.gui.viewport import _FOV_Y_DEG, floor_point
from obstacle_builder.reconstruct import targets_from_session
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session

_SPEC = WallSpec(start=(1.0, 0.0), end=(1.0, 2.0), thickness=0.2, height=1.5, base=0.1,
                 to_ceiling=False)


def _wall_session(tmp_path, colour="#123456"):
    hull, body = build_box("wall_1", _SPEC)
    hull.colour = colour
    return export_session(build_session({"wall_1": hull}, None, [body]), tmp_path)


def test_wall_box_and_pose():
    hull, body = build_box("wall_1", _SPEC)
    assert hull.virtual and hull.wall == _SPEC
    assert hull.volume == pytest.approx(2.0 * 0.2 * 1.5)
    rot = Rotation.from_quat(body.orientation.as_tuple())
    world = rot.apply(hull.vertices) + body.position.as_tuple()
    np.testing.assert_allclose(world.min(axis=0), (0.9, 0.0, 0.1), atol=1e-9)
    np.testing.assert_allclose(world.max(axis=0), (1.1, 2.0, 1.6), atol=1e-9)
    assert build_box("w", WallSpec(start=(0, 0), end=(0, 0.001))) is None    # too short


def test_wall_session_round_trip_and_consumers(tmp_path):
    d = _wall_session(tmp_path)
    model = json.loads((d / "scene.json").read_text())["models"][0]
    assert model["type"] == "virtual" and model["color"] == "#123456"
    assert model["shape"] == {"type": "wall", "start": [1.0, 0.0], "end": [1.0, 2.0],
                              "thickness": 0.2, "height": 1.5, "base": 0.1,
                              "to_ceiling": False}
    loaded = load_session(d)
    assert loaded.hulls["wall_1"].wall == _SPEC and loaded.hulls["wall_1"].colour == "#123456"

    # Planners: solid
    world = CollisionWorld.from_session(loaded)
    assert world.collides(Sphere(0.05), (1.0, 1.0, 1.0))
    assert not world.collides(Sphere(0.05), (1.0, 1.0, 0.03))          # under its base
    # Reconstruction: nothing to put back
    assert targets_from_session(loaded) == {}

    # Gazebo: solid (it stands in for a real wall), in its colour, see-through
    link = ET.parse(gazebo.write_world(d)).getroot().find(".//model[@name='wall_1']/link")
    assert link.find("collision") is not None
    assert link.find("visual/material/diffuse").text.startswith("0.0705882 0.203922 0.337255")
    assert float(link.find("visual/transparency").text) > 0.5


def test_mujoco_wall_is_solid_and_see_through(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from obstacle_builder.adapters import mujoco as adapter
    model = mujoco.MjModel.from_xml_path(str(adapter.write_mjcf(_wall_session(tmp_path))))
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wall_1")
    assert model.geom_contype[gid] == 1 and model.geom_conaffinity[gid] == 1
    np.testing.assert_allclose(model.geom_rgba[gid][:3], to_rgb("#123456"), atol=1e-6)
    assert model.geom_rgba[gid][3] < 0.5


def test_colours():
    assert normalise("1d9e75") == "#1D9E75" and normalise(" #1D9E75 ") == "#1D9E75"
    assert normalise("#12345") is None and normalise("red") is None
    assert to_rgb("#FF8000") == pytest.approx((1.0, 128 / 255, 0.0))
    assert default_colour(0) == PALETTE[0][1] and default_colour(len(PALETTE)) == PALETTE[0][1]
    with pytest.raises(ValueError):
        to_rgb("nope")


@pytest.mark.parametrize(("azimuth", "elevation", "pan"),
                         [(45.0, 30.0, (0.0, 0.0)), (-120.0, 60.0, (1.5, -2.0)), (10.0, 15.0, (0.3, 0.7))])
def test_floor_point_inverts_the_camera(azimuth, elevation, pan):
    """A floor point projected with paintGL's camera comes back from its pixel."""
    w, h, d = 1000, 700, 6.0
    target = np.array([pan[0] + 0.8, pan[1] - 0.4, 0.0])
    rot = (Rotation.from_euler("x", -elevation, degrees=True)
           * Rotation.from_euler("z", azimuth, degrees=True))
    eye = rot.apply(target - [pan[0], pan[1], 0.0]) + [0.0, 0.0, -d]
    t = np.tan(np.radians(_FOV_Y_DEG) / 2)
    ndc = eye[:2] / (-eye[2] * t * np.array([w / h, 1.0]))
    mx, my = (ndc[0] + 1) * w / 2, (1 - ndc[1]) * h / 2
    hit = floor_point(mx, my, w, h, azimuth=azimuth, elevation=elevation, distance=d, pan=pan)
    np.testing.assert_allclose(hit, target[:2], atol=1e-9)


def test_floor_point_misses_above_the_horizon():
    # The view's elevation is its tilt from straight down: at 85° it looks
    # almost level, and the top of a 45° view is above the horizon
    assert floor_point(500, 5, 1000, 700, azimuth=0, elevation=85, distance=6,
                       pan=(0, 0)) is None
    assert floor_point(500, 650, 1000, 700, azimuth=0, elevation=85, distance=6,
                       pan=(0, 0)) is not None
