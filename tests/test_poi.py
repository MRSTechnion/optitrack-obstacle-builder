"""Points of interest: tracked or on a marker (also on objects), saved, exported, reconstructed."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from obstacle_builder.adapters import gazebo, ros2
from obstacle_builder.geometry.hull import build_all_hulls, build_boundary
from obstacle_builder.geometry.transform import convert_frame
from obstacle_builder.loose_markers import sort_markers
from obstacle_builder.natnet.client import MockNatNetConnection
from obstacle_builder.natnet.types import Vector3
from obstacle_builder.planning import (
    PlanningPoint,
    is_poi_name,
    is_reserved,
    poi_points,
    pois_from_scene,
    to_scene,
)
from obstacle_builder.reconstruct import State, check_placement, targets_from_session
from obstacle_builder.scene.scene_writer import build_session, export_session, load_session

FIXTURE = Path(__file__).parent / "fixtures" / "sample_scene.json"
# Loose markers of the mock scene that can only be points: inside pillar_1's
# outline, and 15 cm above the floor
ON_PILLAR, RAISED = (-0.1, -0.05, 0.005), (0.0, -1.5, 0.15)
DOCK = (1.0, 2.0, 0.3)                                   # a rigid body named POI_dock


@pytest.fixture
def world():
    client = MockNatNetConnection(str(FIXTURE))
    client.connect()
    w = convert_frame(client.capture_frame())
    start = next(b for b in w.rigid_bodies if b.name == "Start")
    w.rigid_bodies.append(replace(start, name="POI_dock", position=Vector3(*DOCK), markers=[]))
    return w


def test_poi_rigid_bodies_are_not_obstacles(world):
    assert is_poi_name("POI_dock") and is_poi_name(" poi_Shelf ") and is_reserved("Poi_x")
    assert not is_poi_name("POI_") and not is_poi_name("poi") and not is_poi_name("point_1")
    assert "POI_dock" not in build_all_hulls(world.rigid_bodies)


def test_tracked_and_on_a_marker(world):
    pois = poi_points(world.rigid_bodies, {"shelf": RAISED})
    assert pois == {"POI_dock": PlanningPoint(DOCK, "tracked"),
                    "shelf": PlanningPoint(RAISED, "marker")}
    lost = [replace(b, tracking_valid=False) for b in world.rigid_bodies]
    assert poi_points(lost) == {}
    assert poi_points(world.rigid_bodies, {"POI_dock": RAISED})["POI_dock"].source == "marker"


def test_scene_format():
    pois = {"shelf": PlanningPoint((1.0, 2.0, 0.75), "marker")}
    scene = {"planning": to_scene({}, pois)}
    assert scene["planning"] == {"pois": [{"name": "shelf", "position": [1.0, 2.0, 0.75],
                                           "source": "marker"}]}
    assert pois_from_scene(scene) == pois
    assert pois_from_scene({}) == {} and pois_from_scene({"planning": None}) == {}
    assert to_scene({}) == {}                                    # none: no "pois" key


def test_markers_on_objects_and_above_the_floor_are_poi_markers():
    table = np.array([[0, 0, 0.7], [1, 0, 0.7], [1, 1, 0.7], [0, 1, 0.7]], dtype=float)
    loose = [(0.5, 0.5, 0.75),        # on the table: a POI marker
             (0.5, 0.5, 0.01),        # under it, on the floor: inside its outline
             (3.0, 3.0, 1.2),         # in the air
             (3.0, 0.0, 0.01),        # on the floor: a guide
             (1.0, 1.01, 0.7)]        # one of the table's own (lost tracking): neither
    guides, pois = sort_markers(loose, {"table": table})
    assert guides == [(3.0, 0.0, 0.01)]
    assert pois == [(0.5, 0.5, 0.75), (0.5, 0.5, 0.01), (3.0, 3.0, 1.2)]
    guides, pois = sort_markers(loose, {"table": table}, taken=[(3.0, 3.0, 0.0)])
    assert (3.0, 3.0, 1.2) not in pois                           # used by a POI


def test_session_round_trip_and_reconstruction(world, tmp_path):
    pois = poi_points(world.rigid_bodies, {"shelf": RAISED})
    s = build_session(build_all_hulls(world.rigid_bodies), build_boundary(world.cameras),
                      world.rigid_bodies, pois=pois)
    d = export_session(s, tmp_path)
    scene = json.loads((d / "scene.json").read_text())
    assert scene["version"] == "1.5"
    assert [p["name"] for p in scene["planning"]["pois"]] == ["POI_dock", "shelf"]
    assert all(m["name"] != "POI_dock" for m in scene["models"])
    loaded = load_session(d)
    assert loaded.pois == pois

    targets = targets_from_session(loaded)
    assert targets["shelf"].on_marker and targets["shelf"].match_z
    assert not targets["POI_dock"].on_marker
    p = check_placement(targets, world.rigid_bodies, loose=[RAISED])
    assert p["shelf"].state is State.PLACED and p["POI_dock"].state is State.PLACED
    lower = (RAISED[0], RAISED[1], 0.01)                         # the same x, y: on the floor
    p = check_placement(targets, world.rigid_bodies, loose=[lower])
    assert p["shelf"].state is State.MISPLACED                   # its height counts
    np.testing.assert_allclose(p["shelf"].move, (0.0, 0.0, 0.14), atol=1e-9)
    moved = [replace(b, position=Vector3(1.1, 2.0, 0.3)) if b.name == "POI_dock" else b
             for b in world.rigid_bodies]
    p = check_placement(targets, moved, loose=[RAISED])
    assert p["POI_dock"].state is State.MISPLACED
    assert "POI_dock" not in check_placement({}, world.rigid_bodies)   # reserved: never extra


@pytest.fixture
def session_dir(world, tmp_path):
    pois = poi_points(world.rigid_bodies, {"shelf 2": RAISED})
    s = build_session(build_all_hulls(world.rigid_bodies), build_boundary(world.cameras),
                      world.rigid_bodies, pois=pois)
    return export_session(s, tmp_path)


def test_gazebo_shows_pois(session_dir):
    root = ET.parse(gazebo.write_world(session_dir)).getroot()
    for name, (x, y, z) in (("POI_dock", DOCK), ("shelf_2", RAISED)):
        model = root.find(f".//model[@name='{name}']")
        assert model is not None and model.find(".//collision") is None
        ball = model.find("link/visual[@name='ball']/pose").text.split()
        assert [float(v) for v in ball[:3]] == pytest.approx([0, 0, z])
        assert [float(v) for v in model.find("pose").text.split()[:2]] == pytest.approx([x, y])
    assert root.find(".//model[@name='pois']") is None


def test_mujoco_sites(session_dir):
    mujoco = pytest.importorskip("mujoco")
    from obstacle_builder.adapters import mujoco as adapter
    model = mujoco.MjModel.from_xml_path(str(adapter.write_mjcf(session_dir)))
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "shelf 2")
    np.testing.assert_allclose(model.site_pos[sid], RAISED, atol=1e-6)


def test_ros2_content_and_topic_names(session_dir):
    c = ros2.scene_content(session_dir)
    assert c.pois == {"POI_dock": pytest.approx(DOCK), "shelf 2": pytest.approx(RAISED)}
    assert c.tracked_pois == {"POI_dock"}
    assert ros2.topic_name("shelf 2") == "shelf_2"
    assert ros2.topic_name("  Dock-A (left) ") == "Dock_A_left"
    assert ros2.topic_name("2nd") == "_2nd" and ros2.topic_name("→") == "poi"


try:
    import rclpy  # noqa: F401
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False


@pytest.mark.skipif(not HAVE_ROS, reason="ROS 2 (rclpy) not sourced")
def test_ros2_poi_topics(session_dir):
    import time

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import SingleThreadedExecutor

    from obstacle_builder.adapters.ros2_node import LATCHED, ObstacleNode
    rclpy.init()
    try:
        node = ObstacleNode(ros2.scene_content(session_dir), "map", moveit=False)
        got = {"POI_dock": [], "shelf_2": []}
        listener = rclpy.create_node("test_listener")
        for topic, msgs in got.items():
            listener.create_subscription(PoseStamped, f"/obstacle_builder/pois/{topic}",
                                         msgs.append, LATCHED)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        ex.add_node(listener)
        deadline = time.monotonic() + 5.0
        while not all(got.values()) and time.monotonic() < deadline:
            ex.spin_once(timeout_sec=0.05)
        names = [m.text for m in node.markers().markers if m.ns == "poi_names"]
        listener.destroy_node()
        node.destroy_node()
    finally:
        rclpy.shutdown()
    p = got["shelf_2"][0].pose.position
    assert (p.x, p.y, p.z) == pytest.approx(RAISED)
    assert got["POI_dock"] and names == ["POI_dock", "shelf 2"]


# ---------------------------------------------------------------------------
# The 3D view: a raised marker is picked where it is drawn
# ---------------------------------------------------------------------------

def test_screen_point_is_the_inverse_of_floor_point():
    pytest.importorskip("PyQt6.QtWidgets")
    from obstacle_builder.gui.viewport import floor_point, screen_point
    cam = {"azimuth": 30.0, "elevation": 40.0, "distance": 8.0, "pan": (0.5, -0.2)}
    for mx, my in ((400, 300), (120, 500), (700, 80)):
        hit = floor_point(mx, my, 800, 600, **cam)
        assert screen_point((*hit, 0.0), 800, 600, **cam) == pytest.approx((mx, my), abs=1e-6)
    above = screen_point((0.5, -0.2, 1.0), 800, 600, **cam)
    floor = screen_point((0.5, -0.2, 0.0), 800, 600, **cam)
    assert above[1] < floor[1]                                   # higher up: drawn above


# ---------------------------------------------------------------------------
# In the app (headless)
# ---------------------------------------------------------------------------

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app, tmp_path_factory):
    from PyQt6.QtCore import QSettings

    from obstacle_builder.gui.main_window import MainWindow
    settings = QSettings(str(tmp_path_factory.mktemp("settings") / "s.ini"),
                         QSettings.Format.IniFormat)
    w = MainWindow(settings)
    w._act_mock.trigger()
    yield w
    w._clear_scene()
    w.deleteLater()


def test_poi_markers_shown_and_toggled(win):
    assert win._poi_markers == [ON_PILLAR, RAISED]
    assert win._viewport._poi_markers == [ON_PILLAR, RAISED]
    assert ON_PILLAR not in win._guides and RAISED not in win._guides
    win._planning_panel.chk_markers.setChecked(False)
    assert not win._viewport._show_poi_markers


def test_a_poi_on_a_raised_marker(win, tmp_path):
    from obstacle_builder.gui.export_dialog import ExportOptions
    win._viewport.guide_clicked.emit(RAISED)
    panel = win._guide_panel
    assert win._props_stack.currentWidget() is panel and panel._make_row.isHidden()
    win._guide_panel.make_requested.emit("cylinder")            # not on a POI marker
    assert win._primitives == {}
    panel.poi_requested.emit()
    assert win._pois == {"POI_1": RAISED} and win._poi_markers == [ON_PILLAR]
    assert win._poi_points["POI_1"] == PlanningPoint(RAISED, "marker")
    assert "poi:POI_1" in win._viewport._pins
    rows = win._planning_panel._poi_rows
    assert len(rows) == 1 and rows[0]["name"].text() == "POI_1"
    assert not win._planning_panel._no_pois.isVisibleTo(win._planning_panel)

    win._planning_panel.poi_renamed.emit("POI_1", "wall_left")   # an obstacle's name: no
    assert list(win._pois) == ["POI_1"] and "Not renamed" in win._status_label.text()
    assert rows[0]["name"].text() == "POI_1"
    win._planning_panel.poi_renamed.emit("POI_1", "shelf")
    assert list(win._pois) == ["shelf"]
    assert win._planning_panel._poi_rows[0]["name"].text() == "shelf"

    frame = win._client.latest_frame                             # it is lifted 5 cm
    frame.loose_markers[5] = Vector3(0.0, 0.20, 1.5)             # (native Y-up)
    win._refresh_loose(convert_frame(frame))
    assert win._pois["shelf"] == pytest.approx((0.0, -1.5, 0.20))

    d = win.export_to(ExportOptions(tmp_path, name="p", add_time=False))
    saved = json.loads((d / "scene.json").read_text())["planning"]["pois"]
    assert saved == [{"name": "shelf", "position": pytest.approx([0.0, -1.5, 0.2]),
                      "source": "marker"}]
    assert win.start_reconstruction(d)
    assert win._placements["shelf"].state is State.PLACED
    assert "poi:shelf_target" in win._viewport._pins
    win._end_reconstruction()

    win._planning_panel.poi_cleared.emit("shelf")
    assert win._pois == {} and RAISED[:2] in [p[:2] for p in win._poi_markers]


def test_start_on_a_marker_on_an_object_takes_its_height(win):
    win._viewport.guide_clicked.emit(ON_PILLAR)
    win._guide_panel.point_requested.emit("goal")
    assert win._planning["goal"] == PlanningPoint(ON_PILLAR, "marker")
    win._viewport.guide_clicked.emit(RAISED)
    win._guide_panel.point_requested.emit("start")
    assert win._planning["start"].position == pytest.approx(RAISED)
    assert win._poi_markers == []


def test_a_tracked_poi(win):
    frame = win._client.latest_frame
    start = next(b for b in frame.rigid_bodies if b.name == "Start")
    frame.rigid_bodies.append(replace(start, name="POI_dock", body_id=99))
    win._on_frame_ready(frame)
    assert "POI_dock" not in win._hulls
    assert win._poi_points["POI_dock"].source == "tracked"
    row = win._planning_panel._poi_rows[0]
    assert row["name"].isReadOnly()
    win._viewport.guide_clicked.emit(RAISED)
    win._guide_panel.poi_requested.emit()
    assert list(win._poi_points) == ["POI_dock", "POI_1"]
    win._planning_panel.poi_renamed.emit("POI_1", "poi_DOCK")    # any case: taken
    assert list(win._pois) == ["POI_1"]


def test_an_obstacle_cannot_take_a_pois_name(win):
    win._viewport.guide_clicked.emit(RAISED)
    win._guide_panel.poi_requested.emit()
    table = win._obstacle_table
    row = table._name_to_row["wall_left"]
    table.item(row, 1).setText("poi_1")                          # any case: taken
    assert "wall_left" in win._hulls and table.item(row, 1).text() == "wall_left"
    table.item(row, 1).setText("wall_main")
    assert "wall_main" in win._hulls
