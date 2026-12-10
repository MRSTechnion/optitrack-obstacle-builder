"""Start and goal for path planning: tracked or placed, saved, exported, reconstructed."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from obstacle_builder.adapters import gazebo, ros2
from obstacle_builder.geometry.hull import build_all_hulls, build_boundary
from obstacle_builder.geometry.transform import convert_frame
from obstacle_builder.natnet.client import MockNatNetConnection
from obstacle_builder.natnet.types import Frame, Vector3
from obstacle_builder.planning import PlanningPoint, is_reserved, planning_points
from obstacle_builder.reconstruct import State, check_placement, targets_from_session
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session

FIXTURE = Path(__file__).parent / "fixtures" / "sample_scene.json"
START, GOAL = (-2.2, -1.4, 0.02), (2.3, 1.3, 1.2)      # in the mock scene


@pytest.fixture
def world():
    client = MockNatNetConnection(str(FIXTURE))
    client.connect()
    return convert_frame(client.capture_frame())


@pytest.fixture
def session_dir(world, tmp_path):
    points = planning_points(world.rigid_bodies, {"goal": (0.5, 0.5, 1.0)})   # goal placed
    s = build_session(build_all_hulls(world.rigid_bodies), build_boundary(world.cameras),
                      world.rigid_bodies, planning=points)
    return export_session(s, tmp_path)


def test_reserved_names_are_not_obstacles(world):
    assert is_reserved("Start") and is_reserved("GOAL") and is_reserved("boundary")
    assert not is_reserved("start_line")
    hulls = build_all_hulls(world.rigid_bodies)
    assert "Start" not in hulls and "Goal" not in hulls and len(hulls) == 3


def test_tracked_placed_and_untracked(world):
    points = planning_points(world.rigid_bodies)
    assert points["start"] == PlanningPoint(pytest.approx(START), "tracked")
    assert points["goal"].position == pytest.approx(GOAL)
    placed = planning_points(world.rigid_bodies, {"start": (1.0, 2.0, 0.5)})
    assert placed["start"] == PlanningPoint((1.0, 2.0, 0.5), "placed")      # placed wins
    lost = [replace(b, tracking_valid=False) if b.name == "Goal" else b for b in world.rigid_bodies]
    assert "goal" not in planning_points(lost)
    assert list(planning_points(world.rigid_bodies)) == ["start", "goal"]


def test_session_round_trip(session_dir):
    scene = json.loads((session_dir / "scene.json").read_text())
    assert scene["planning"]["start"]["source"] == "tracked"
    assert scene["planning"]["start"]["position"] == pytest.approx(START)
    assert scene["planning"]["goal"] == {"position": [0.5, 0.5, 1.0], "source": "placed"}
    assert all(m["name"] not in ("Start", "Goal") for m in scene["models"])
    loaded = load_session(session_dir)
    assert loaded.planning["goal"] == PlanningPoint((0.5, 0.5, 1.0), "placed")


def test_reconstruct_start_by_position(world, session_dir):
    targets = targets_from_session(load_session(session_dir))
    assert targets["Start"].position_only and "Goal" not in targets   # a placed goal: nothing to put back
    p = check_placement(targets, world.rigid_bodies)
    assert p["Start"].state is State.PLACED
    moved = [replace(b, position=Vector3(b.position.x + 0.1, b.position.y, b.position.z))
             if b.name == "Start" else b for b in world.rigid_bodies]
    p = check_placement(targets, moved)
    assert p["Start"].state is State.MISPLACED
    np.testing.assert_allclose(p["Start"].move, (-0.1, 0.0, 0.0), atol=1e-9)
    assert "Goal" not in p                                              # reserved: never extra


def test_start_on_a_loose_marker(world, tmp_path):
    points = planning_points(world.rigid_bodies, {"start": (2.0, -1.5, 0.3)}, {"start"})
    assert points["start"] == PlanningPoint((2.0, -1.5, 0.3), "marker")    # wins too
    s = build_session(build_all_hulls(world.rigid_bodies), build_boundary(world.cameras),
                      world.rigid_bodies, planning=points)
    d = export_session(s, tmp_path)
    loaded = load_session(d)
    assert loaded.planning["start"].source == "marker"
    targets = targets_from_session(loaded)
    assert targets["Start"].on_marker and targets["Start"].position_only
    p = check_placement(targets, world.rigid_bodies, loose=[(2.01, -1.5, 0.01)])
    assert p["Start"].state is State.PLACED                  # by the marker, not the body
    p = check_placement(targets, world.rigid_bodies, loose=[(2.2, -1.5, 0.01)])
    assert p["Start"].state is State.MISPLACED
    np.testing.assert_allclose(p["Start"].move, (-0.2, 0.0, 0.0), atol=1e-9)
    assert ros2.scene_content(d).tracked_points == {"goal"}       # not followed live


def test_gazebo_markers_never_collide(session_dir):
    root = ET.parse(gazebo.write_world(session_dir)).getroot()
    for name, (x, y, z) in (("start", START), ("goal", (0.5, 0.5, 1.0))):
        model = root.find(f".//model[@name='{name}']")
        assert model is not None and model.find(".//collision") is None
        ball = model.find("link/visual[@name='ball']/pose").text.split()
        assert [float(v) for v in ball[:3]] == pytest.approx([0, 0, z])
        assert [float(v) for v in model.find("pose").text.split()[:2]] == pytest.approx([x, y])


def test_mujoco_sites(session_dir):
    mujoco = pytest.importorskip("mujoco")
    from obstacle_builder.adapters import mujoco as adapter
    model = mujoco.MjModel.from_xml_path(str(adapter.write_mjcf(session_dir)))
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "start")
    np.testing.assert_allclose(model.site_pos[sid], START, atol=1e-6)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "goal") >= 0


def test_ros2_content_and_live_tracking(session_dir, world):
    c = ros2.scene_content(session_dir)
    assert c.planning["goal"] == (0.5, 0.5, 1.0) and c.tracked_points == {"start"}
    tracker = ros2.LivePoseTracker({"Start": (START, (0, 0, 0, 1))})
    moved_body = [replace(b, name="START", position=Vector3(0.0, 0.0, 0.02))
                  for b in world.rigid_bodies if b.name == "Start"]
    moved = tracker.update(Frame(frame_number=1, timestamp=0.0, rigid_bodies=moved_body))
    assert moved["Start"][0] == pytest.approx((0.0, 0.0, 0.02))      # any case


try:
    import rclpy  # noqa: F401
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False


@pytest.mark.skipif(not HAVE_ROS, reason="ROS 2 (rclpy) not sourced")
def test_ros2_start_goal_topics(session_dir):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import SingleThreadedExecutor

    from obstacle_builder.adapters.ros2_node import LATCHED, ObstacleNode
    rclpy.init()
    try:
        node = ObstacleNode(ros2.scene_content(session_dir), "map", moveit=False)
        got = {"start": [], "goal": []}
        listener = rclpy.create_node("test_listener")
        for key, msgs in got.items():
            listener.create_subscription(PoseStamped, f"/obstacle_builder/{key}",
                                         msgs.append, LATCHED)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        ex.add_node(listener)
        deadline = time.monotonic() + 5.0
        while not all(got.values()) and time.monotonic() < deadline:
            ex.spin_once(timeout_sec=0.05)
        listener.destroy_node()
        node.destroy_node()
    finally:
        rclpy.shutdown()
    p = got["goal"][0].pose.position
    assert (p.x, p.y, p.z) == pytest.approx((0.5, 0.5, 1.0))
    assert got["start"][0].header.frame_id == "map"
