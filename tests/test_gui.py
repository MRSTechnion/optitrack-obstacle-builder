"""
GUI behaviour tests (headless: Qt offscreen platform). No hardware.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from scipy.spatial.transform import Rotation

QtWidgets = pytest.importorskip("PyQt6.QtWidgets")

from obstacle_builder.geometry.hull import SOLID
from obstacle_builder.gui.main_window import MainWindow
from obstacle_builder.scene.scene_writer import build_session, export_session


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path_factory):
    from PyQt6.QtCore import QSettings
    return QSettings(str(tmp_path_factory.mktemp("settings") / "s.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def win(app, settings):
    w = MainWindow(settings)
    yield w
    w._clear_scene()
    w.deleteLater()


def test_mock_scene_is_a_toggle(win):
    win._act_mock.trigger()
    assert win._act_mock.isChecked()
    assert len(win._hulls) == 3
    win._act_mock.trigger()
    assert not win._act_mock.isChecked()
    assert win._hulls == {}
    assert win._client is None


def test_disconnect_unticks_mock(win):
    win._act_mock.trigger()
    assert win._btn_disconnect.isEnabled()
    win._btn_disconnect.click()
    assert not win._act_mock.isChecked()
    assert win._hulls == {}


def _export_mock(win, tmp_path):
    win._act_mock.trigger()
    session = build_session(win._hulls, win._boundary, win._world_frame.rigid_bodies)
    return export_session(session, tmp_path)


def test_open_session_is_read_only_view(win, tmp_path):
    session_dir = _export_mock(win, tmp_path)
    assert win.open_session(session_dir)
    assert not win._act_mock.isChecked()                   # mock replaced
    assert len(win._hulls) == 3
    assert not win._btn_export.isEnabled()
    assert not win._boundary_group.isEnabled()
    assert not win._convention_group.isEnabled()
    assert session_dir.name in win._connection_label.text()
    win._btn_disconnect.click()                            # closes the session
    assert win._session is None
    assert win._boundary_group.isEnabled()


def test_mock_replaces_open_session(win, tmp_path):
    session_dir = _export_mock(win, tmp_path)
    win.open_session(session_dir)
    win._act_mock.trigger()
    assert win._session is None
    assert win._act_mock.isChecked()
    assert win._btn_export.isEnabled()


def test_open_session_bad_path_keeps_current_scene(win, tmp_path, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a, **k: None)
    win._act_mock.trigger()
    assert not win.open_session(tmp_path / "nope")
    assert win._act_mock.isChecked()
    assert len(win._hulls) == 3


def test_rename_keeps_pose_in_viewport(win):
    win._act_mock.trigger()
    old = next(iter(win._hulls))
    pose = win._viewport._poses[old]
    win._on_obstacle_renamed(old, "renamed")
    assert "renamed" in win._viewport._poses
    assert win._viewport._poses["renamed"] == pose


@pytest.mark.parametrize("with_gazebo", [False, True])
def test_export_optionally_writes_gazebo_world(win, tmp_path, with_gazebo):
    from obstacle_builder.gui.export_dialog import ExportOptions
    win._act_mock.trigger()
    win.export_to(ExportOptions(tmp_path, gazebo=with_gazebo))
    session_dir = next(tmp_path.glob("session_*"))
    assert (session_dir / "scene.json").exists()
    assert (session_dir / "world.sdf").exists() == with_gazebo


@pytest.mark.parametrize("with_obj", [False, True])
def test_export_optionally_writes_obj_models(win, tmp_path, with_obj):
    from obstacle_builder.gui.export_dialog import ExportDialog, ExportOptions
    win._act_mock.trigger()
    win.export_to(ExportOptions(tmp_path, obj=with_obj))
    models = next(tmp_path.glob("session_*")) / "models"
    stls, objs = list(models.glob("*.stl")), list(models.glob("*.obj"))
    assert stls and len(objs) == (len(stls) if with_obj else 0)
    assert win._export_defaults().obj == with_obj                     # remembered
    assert ExportDialog(win._export_defaults(), win).options().obj == with_obj


def test_export_optionally_writes_the_scene_as_one_obj(win, tmp_path):
    from obstacle_builder.gui.export_dialog import ExportDialog, ExportOptions
    win._act_mock.trigger()
    win.export_to(ExportOptions(tmp_path, scene_obj=True))
    session_dir = next(tmp_path.glob("session_*"))
    assert (session_dir / "scene.obj").exists() and (session_dir / "scene.mtl").exists()
    assert ExportDialog(win._export_defaults(), win).options().scene_obj      # remembered


def test_export_dialog_is_never_squeezed(win, tmp_path):
    """With a large font too (labels were cut off): the dialog is as wide as its contents."""
    from PyQt6.QtGui import QFont

    from obstacle_builder.gui.export_dialog import ExportDialog, ExportOptions
    dialog = ExportDialog(ExportOptions(tmp_path), win)
    font = QFont(dialog.font())
    font.setPointSize(16)
    dialog.setFont(font)
    dialog.show()
    dialog.resize(200, 100)
    assert dialog.width() >= dialog.layout().minimumSize().width() > 520
    dialog.close()


def test_axis_option_hidden_and_z_up(win, tmp_path):
    from obstacle_builder.gui.export_dialog import ExportOptions
    assert win._convention_group.isHidden()          # isVisible() is False for any unshown window
    assert win._radio_zup.isChecked()
    win._act_mock.trigger()
    win.export_to(ExportOptions(tmp_path))
    import json
    scene = json.loads(next(tmp_path.glob("session_*/scene.json")).read_text())
    assert scene["convention"] == "z_up"


def test_export_optionally_writes_octomap(win, tmp_path):
    from obstacle_builder.gui.export_dialog import ExportOptions
    win._act_mock.trigger()
    win.export_to(ExportOptions(tmp_path, octomap=True))
    assert (next(tmp_path.glob("session_*")) / "octomap.bt").exists()


# ---------------------------------------------------------------------------
# Reconstruct mode (with the mock scene as the "live" scene)
# ---------------------------------------------------------------------------

def _shifted_session(win, tmp_path, *, shift=0.0, rename=None):
    """
    A session exported from the mock scene, edited to stand for a setup where
    the first obstacle was elsewhere (shift, metres in x) or had another name.
    The mock's live poses never change, so editing the target is the test.
    """
    import json
    session_dir = _export_mock(win, tmp_path)
    scene_path = session_dir / "scene.json"
    scene = json.loads(scene_path.read_text())
    scene["models"][0]["position"][0] += shift
    if rename:
        scene["models"][0]["name"] = rename
    scene_path.write_text(json.dumps(scene))
    return session_dir, scene["models"][0]["name"]


def test_reconstruct_needs_a_connection(win, tmp_path, monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: None)
    session_dir = _export_mock(win, tmp_path)
    win._clear_scene()
    assert not win._act_reconstruct.isEnabled()
    assert not win.start_reconstruction(session_dir)
    win.open_session(session_dir)                         # a saved session is not live
    assert not win._act_reconstruct.isEnabled()


def test_reconstruct_all_in_place(win, tmp_path):
    session_dir = _export_mock(win, tmp_path)
    assert win._act_reconstruct.isEnabled()
    assert win.start_reconstruction(session_dir)
    assert not win._recon_group.isHidden()
    assert win._obstacles_group.isHidden() and win._btn_export.isHidden()
    assert not win._btn_refresh.isEnabled() and not win._btn_export.isEnabled()
    assert win._recon_summary.text() == "All 3 in place"
    assert set(win._viewport._targets) == set(win._hulls)
    assert win._live_timer.isActive()


def test_reconstruct_shows_moved_obstacle_red(win, tmp_path):
    from obstacle_builder.gui.placement_table import STATUS_COLOURS
    from obstacle_builder.reconstruct import State
    session_dir, name = _shifted_session(win, tmp_path, shift=0.10)
    win.start_reconstruction(session_dir)
    assert win._placements[name].state is State.MISPLACED
    assert win._recon_summary.text() == "2 / 3 in place"
    assert win._viewport._status_colours[name] == STATUS_COLOURS[State.MISPLACED]
    row = win._placement_table._names.index(name)
    assert win._placement_table.item(row, 2).text() == "10.0"
    assert "+x 10 cm" in win._placement_table.item(row, 2).toolTip()   # move it back to +x


def test_reconstruct_tolerance_is_live(win, tmp_path):
    from obstacle_builder.reconstruct import State
    session_dir, name = _shifted_session(win, tmp_path, shift=0.03)
    win.start_reconstruction(session_dir)
    assert win._placements[name].state is State.MISPLACED          # 3 cm > 2 cm
    win._recon_pos_tol.setValue(5.0)
    assert win._placements[name].state is State.PLACED
    assert win._recon_summary.text() == "All 3 in place"


def test_reconstruct_missing_obstacle_drawn_as_target_only(win, tmp_path):
    from obstacle_builder.reconstruct import State
    session_dir, name = _shifted_session(win, tmp_path, rename="not_streamed")
    win.start_reconstruction(session_dir)
    assert win._placements[name].state is State.MISSING
    assert name in win._viewport._targets and name not in win._viewport._poses
    row = win._placement_table._names.index(name)
    assert win._placement_table.item(row, 2).text() == "—"


def test_reconstruct_shows_live_obstacle_not_in_session(win, tmp_path):
    """Renaming in the session leaves the live body unmatched: shown amber, listed."""
    from obstacle_builder.gui.placement_table import STATUS_COLOURS
    from obstacle_builder.reconstruct import State
    session_dir, _ = _shifted_session(win, tmp_path, rename="not_streamed")
    win.start_reconstruction(session_dir)
    extra = [n for n, p in win._placements.items() if p.state is State.EXTRA]
    assert len(extra) == 1
    name = extra[0]                                    # the renamed obstacle's live body
    assert name in win._viewport._hulls and name in win._viewport._poses
    assert name not in win._viewport._targets
    assert win._viewport._status_colours[name] == STATUS_COLOURS[State.EXTRA]
    assert win._placement_table._names[-1] == name
    assert win._recon_summary.text() == "2 / 3 in place · 1 extra"


def test_reconstruct_demo_example_shows_every_state(win):
    """examples/reconstruct_demo (README) against the mock scene."""
    from obstacle_builder.reconstruct import State
    demo = Path(__file__).parents[1] / "examples" / "reconstruct_demo"
    win._act_mock.trigger()
    assert win.start_reconstruction(demo / "scene.json")
    assert {n: p.state for n, p in win._placements.items()} == {
        "wall_left": State.MISPLACED, "crate": State.MISSING,
        "ramp_a": State.PLACED, "pillar_1": State.EXTRA,
    }
    assert win._recon_summary.text() == "1 / 3 in place · 1 extra"


def test_reconstruct_stop_and_disconnect(win, tmp_path):
    session_dir = _export_mock(win, tmp_path)
    win.start_reconstruction(session_dir)
    win._btn_recon_stop.click()
    assert win._recon_session is None and win._viewport._targets == {}
    assert win._recon_group.isHidden() and not win._obstacles_group.isHidden()
    assert len(win._hulls) == 3 and win._btn_export.isEnabled()
    assert not win._live_timer.isActive()                           # mock: no live updates
    win.start_reconstruction(session_dir)
    win._btn_disconnect.click()
    assert win._recon_session is None and win._recon_group.isHidden()


# ---------------------------------------------------------------------------
# Viewport navigation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("azimuth", [0.0, 45.0, 90.0, 180.0, -135.0])
def test_pan_moves_the_scene_with_the_mouse(azimuth):
    """Whichever way the camera faces, a drag right/down moves the scene right/down."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from obstacle_builder.gui.viewport import _pan_step

    elevation = 30.0
    # paintGL: eye = Rx(-elevation) · Rz(azimuth) · (world - pan)
    view = (Rotation.from_euler("x", -elevation, degrees=True)
            * Rotation.from_euler("z", azimuth, degrees=True))

    def on_screen(pan):            # where the world origin appears (eye x right, eye y up)
        return view.apply(-np.array([*pan, 0.0]))[:2]

    start = on_screen((0.0, 0.0))
    right = on_screen(_pan_step(10, 0, azimuth, 0.01)) - start
    down  = on_screen(_pan_step(0, 10, azimuth, 0.01)) - start
    assert right[0] > 0 and right[1] == pytest.approx(0, abs=1e-9)
    assert down[1] < 0 and down[0] == pytest.approx(0, abs=1e-9)


def test_lab_logo_and_icon(win):
    from obstacle_builder.gui.main_window import RESOURCES
    assert not win.windowIcon().isNull()
    box = win._about_box()
    assert not box.iconPixmap().isNull()
    assert "Multi-Robot Systems Lab" in box.text()
    assert {p.name for p in RESOURCES.glob("*.png")} == {"mrs_icon.png", "mrs_logo.png"}


def test_help_menu_opens_the_guides(win):
    from obstacle_builder.gui.doc_viewer import GUIDES, REPO_ROOT
    for label, relative in GUIDES:
        assert (REPO_ROOT / relative).is_file(), relative
        win._open_guide(relative)
        text = win._doc_viewer._browser.toPlainText()
        first_heading = next(line for line in (REPO_ROOT / relative).read_text().splitlines()
                             if line.startswith("# "))
        assert first_heading[2:] in text, label
        assert win._doc_viewer.windowTitle()
    win._doc_viewer.close()


@pytest.mark.parametrize(("env", "expected"), [
    ({"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}, "x11"),
    ({"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0", "GDK_BACKEND": "wayland"}, "wayland"),
    ({"WAYLAND_DISPLAY": "wayland-0"}, None),           # no XWayland: leave GTK alone
    ({"DISPLAY": ":0"}, None),                          # X11 session: nothing to do
])
def test_gtk3_wayland_workaround(monkeypatch, env, expected):
    from obstacle_builder.gui import main_window
    monkeypatch.setattr(main_window.sys, "platform", "linux")
    main_window._avoid_gtk3_wayland_crash(env)
    assert env.get("GDK_BACKEND") == expected


# ---------------------------------------------------------------------------
# Obstacle shape (solid / frame)
# ---------------------------------------------------------------------------

def test_shape_panel_builds_a_frame_and_back(win, tmp_path):
    from obstacle_builder.geometry.hull import FrameSpec
    win._act_mock.trigger()
    panel = win._shape_panel
    assert not panel.isEnabled()                             # nothing selected
    win._obstacle_table.select_by_name("ramp_a")
    assert panel.isEnabled() and panel.spec() == SOLID

    panel._frame.setChecked(True)                            # applied at once
    assert win._hulls["ramp_a"].frame == FrameSpec() and win._hulls["ramp_a"].parts
    panel._open.setChecked(True)
    panel._depth.setValue(10.0)
    spec = FrameSpec(depth=0.10, open_bottom=True)
    assert win._hulls["ramp_a"].frame == spec
    assert win._obstacle_table.item(win._obstacle_table._name_to_row["ramp_a"], 0).text() == "□"
    assert win._selected_obstacle == "ramp_a" and panel.isEnabled()

    win._obstacle_table.select_by_name("pillar_1")           # the panel follows the selection
    assert panel.spec() == SOLID
    win._obstacle_table.select_by_name("ramp_a")
    assert panel.spec() == spec

    win._obstacle_table.item(win._obstacle_table._name_to_row["ramp_a"], 1).setText("gate")
    assert win._shapes == {"gate": spec}                     # the shape follows a rename

    import json
    session_dir = export_session(
        build_session(win._hulls, win._boundary, win._world_frame.rigid_bodies), tmp_path)
    model = next(m for m in json.loads((session_dir / "scene.json").read_text())["models"]
                 if m["name"] == "gate")
    assert model["shape"]["type"] == "frame" and model["parts"]

    win.open_session(session_dir)                            # saved: shown, not editable
    assert win._hulls["gate"].frame == spec
    win._obstacle_table.select_by_name("gate")
    assert panel.spec() == spec and not panel.isEnabled()


def test_shape_panel_back_to_solid(win):
    win._act_mock.trigger()
    win._obstacle_table.select_by_name("ramp_a")
    win._shape_panel._frame.setChecked(True)
    win._shape_panel._solid.setChecked(True)
    assert win._shapes == {"ramp_a": SOLID} and win._hulls["ramp_a"].frame is None


def test_export_names_remembered_options_and_no_overwrite(win, tmp_path, settings, monkeypatch):
    from obstacle_builder.gui.export_dialog import ExportDialog, ExportOptions
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: None)
    win._act_mock.trigger()
    assert win._act_export.isEnabled() and win._btn_export.isEnabled()

    opts = ExportOptions(tmp_path, name="setupA", add_time=False, notes="gate test", gazebo=True)
    session_dir = win.export_to(opts)
    assert session_dir == tmp_path / "setupA"
    import json
    assert json.loads((session_dir / "scene.json").read_text())["notes"] == "gate test"
    assert win.export_to(opts) is None                       # not replaced unless asked
    assert opts.problem() is None and opts.replaces()

    # Replace: the new session takes the name, the old folder goes to the Trash
    trashed = []
    from obstacle_builder.gui import main_window
    monkeypatch.setattr(main_window, "_move_to_trash",      # not the real Trash in tests
                        lambda path: (trashed.append(path), shutil.rmtree(path)))
    (session_dir / "my_notes.txt").write_text("mine")
    again = win.export_to(ExportOptions(tmp_path, name="setupA", add_time=False), replace=True)
    assert again == session_dir and trashed == [session_dir]
    assert not (again / "my_notes.txt").exists() and not (again / "world.sdf").exists()
    assert json.loads((again / "scene.json").read_text())["notes"] == ""
    assert not list(tmp_path.glob(".*partial"))               # no temporary folder left

    stamped = win.export_to(ExportOptions(tmp_path, name="setupA", add_time=True))
    assert stamped.name.startswith("setupA_2") and len(stamped.name) == len("setupA_20261129_121500")

    # The dialog opens with what was used last (notes start empty)
    d = ExportDialog(win._export_defaults())
    o = d.options()
    assert (o.folder, o.name, o.add_time, o.gazebo, o.notes) == (tmp_path, "setupA", True, False, "")
    d._add_time.setChecked(False)
    assert d._buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).isEnabled()
    assert "Replaces the existing session" in d._preview.text()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",       # "Replace?" → No
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.No)
    d.accept()
    assert d.result() != ExportDialog.DialogCode.Accepted       # stays open
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes)
    d.accept()
    assert d.result() == ExportDialog.DialogCode.Accepted
    d._name.setText("bad/name")
    assert "cannot start with . or contain" in d._preview.text()


def test_sidebar_sections_collapse_and_are_remembered(app, settings):
    w = MainWindow(settings)
    assert w._boundary_section.is_expanded()
    w._boundary_section.set_expanded(False)
    assert w._boundary_group.isHidden()
    w2 = MainWindow(settings)                                # next run
    assert not w2._boundary_section.is_expanded()
    assert w2._obstacles_group.is_expanded()
    for x in (w, w2):
        x.deleteLater()


def test_flat_gate_is_listed_and_can_become_a_frame(win):
    """Markers in one plane give no solid: the body is listed (greyed) so it can be a frame."""
    from obstacle_builder.natnet.types import Marker, Quaternion, RigidBody, Vector3
    win._act_mock.trigger()
    pts = [(-0.8, 1, 0.02), (-0.8, 1, 1.2), (0.8, 1, 1.2), (0.8, 1, 0.02)]
    win._world_frame.rigid_bodies.append(RigidBody(
        9, "flat_gate", Vector3(0, 1, 0.6), Quaternion(0, 0, 0, 1),
        [Marker(i, Vector3(*p)) for i, p in enumerate(pts)]))
    win._rebuild_geometry()
    assert "flat_gate" not in win._hulls and "flat_gate" in win._skipped_bodies
    row = win._obstacle_table._name_to_row["flat_gate"]
    assert win._obstacle_table.item(row, 3).text() == "—"
    win._obstacle_table.select_by_name("flat_gate")
    assert win._shape_panel.isEnabled()
    win._shape_panel._frame.setChecked(True)
    assert win._hulls["flat_gate"].frame is not None
    assert win._obstacle_table.item(win._obstacle_table._name_to_row["flat_gate"], 0).text() == "□"


# ---------------------------------------------------------------------------
# Virtual walls and colours
# ---------------------------------------------------------------------------

def _draw_wall(win, *points, close=False):
    """Click the points on the floor, as a user does, then Enter (or click the first: close)."""
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtGui import QKeyEvent

    from obstacle_builder.gui import viewport as vp
    real = vp.floor_point
    clicks = iter([*points, points[0]] if close else points)
    vp.floor_point = lambda *a, **k: next(clicks)
    try:
        win._btn_wall.setChecked(True)
        assert win._viewport.picking
        for _ in range(len(points) + close):
            win._viewport._pick_click(QPoint(10, 10), straight=False)
        if win._viewport.picking:
            win._viewport.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return,
                                                  Qt.KeyboardModifier.NoModifier))
    finally:
        vp.floor_point = real


def test_draw_edit_colour_and_delete_a_wall(win, tmp_path):
    from obstacle_builder.colours import VIRTUAL_WALL_COLOUR
    from obstacle_builder.geometry.virtual import WallSpec
    win._act_mock.trigger()
    assert win._btn_wall.isEnabled()
    _draw_wall(win, (0.5, -1.0), (0.5, 1.0))
    assert not win._btn_wall.isChecked() and not win._viewport.picking
    assert "wall_1" in win._walls and win._hulls["wall_1"].virtual
    assert win._selected_obstacle == "wall_1"
    assert win._props_stack.currentWidget() is win._wall_panel
    assert win._hulls["wall_1"].colour == VIRTUAL_WALL_COLOUR
    row = win._obstacle_table._name_to_row["wall_1"]
    assert win._obstacle_table.item(row, 0).text() == "▦"
    assert win._obstacle_table.item(row, 2).text() == "—"
    assert win._viewport._poses["wall_1"][0] == pytest.approx((0.5, 0.0, 1.55))   # to the 3.1 m ceiling

    win._wall_panel._to_ceiling.click()                            # fine-tune: off
    win._wall_panel._height.setValue(1.0)
    assert win._walls["wall_1"].height == pytest.approx(1.0)
    win._colour_button.picker._pick("#00ff00")
    assert win._hulls["wall_1"].colour == "#00FF00"

    win._viewport.update_poses([])                                 # a live tick: walls stay
    assert "wall_1" in win._viewport._poses

    win._obstacle_table.select_by_name("ramp_a")                   # obstacle colours too
    assert win._props_stack.currentWidget() is win._shape_panel
    win._colour_button.picker._pick("#123456")
    assert win._hulls["ramp_a"].colour == "#123456"

    from obstacle_builder.gui.export_dialog import ExportOptions
    d = win.export_to(ExportOptions(tmp_path, name="w", add_time=False))
    import json
    models = {m["name"]: m for m in json.loads((d / "scene.json").read_text())["models"]}
    assert models["wall_1"]["type"] == "virtual" and models["wall_1"]["color"] == "#00FF00"
    assert models["ramp_a"]["color"] == "#123456" and models["ramp_a"]["type"] == "obstacle"

    win._obstacle_table.select_by_name("wall_1")
    win._wall_panel.delete_requested.emit()
    assert "wall_1" not in win._walls and "wall_1" not in win._hulls

    win.open_session(d)                                            # saved: shown, read-only
    assert win._hulls["wall_1"].wall == WallSpec(((0.5, -1.0), (0.5, 1.0)), 0.1, 1.0, 0.0, False)
    assert not win._btn_wall.isEnabled()


def test_wall_drawing_cancel_and_too_short(win):
    win._act_mock.trigger()
    win._btn_wall.setChecked(True)
    win._viewport.cancel_floor_pick()                              # Esc
    assert not win._btn_wall.isChecked()
    _draw_wall(win, (1.0, 1.0), (1.0, 1.0))                        # same point twice
    assert win._walls == {}


def test_properties_hint_and_colour_popup(win):
    win._act_mock.trigger()
    assert not win._props_hint.isHidden() and win._properties.isHidden()   # nothing selected
    win._obstacle_table.select_by_name("ramp_a")
    assert win._props_hint.isHidden() and not win._properties.isHidden()
    button = win._colour_button
    assert button.colour() == win._hulls["ramp_a"].colour
    button.open_popup()
    assert button._popup.isVisible()
    button.picker._pick("#8E44AD")                                 # a swatch
    assert not button._popup.isVisible()                           # picking closes it
    assert win._hulls["ramp_a"].colour == "#8E44AD" and "#8E44AD" in button.text()
    assert win._obstacle_table.colour_for("ramp_a") == "#8E44AD"   # the row's colour


# ---------------------------------------------------------------------------
# Ceiling, slabs, holes, extend to ceiling
# ---------------------------------------------------------------------------

def test_ceiling_starts_at_the_cameras_and_drives_walls(win):
    win._act_mock.trigger()
    assert win._ceiling_spin.value() == pytest.approx(3.1)        # mock corner cameras
    _draw_wall(win, (0.5, -1.0), (0.5, 1.0))
    assert win._hulls["wall_1"].dimensions[2] == pytest.approx(3.1)
    win._ceiling_spin.setValue(2.5)                                # edited: walls follow
    assert win._hulls["wall_1"].dimensions[2] == pytest.approx(2.5)
    win._chk_walls.setChecked(True)                                # boundary walls too
    heights = [v[:, 2].max() for v, _ in win._boundary.wall_meshes]
    assert heights and max(heights) == pytest.approx(2.5)
    win._btn_refresh.setEnabled(True)
    win._rebuild_geometry()                                        # stays as edited
    assert win._ceiling_spin.value() == pytest.approx(2.5)


def test_extend_obstacles_and_frames_to_the_ceiling(win):
    from scipy.spatial.transform import Rotation
    win._act_mock.trigger()
    assert not hasattr(win, "_btn_slab")                           # walls do it (see test_virtual)

    def top(name):
        body = next(b for b in win._current_bodies() if b.name == name)
        world = (Rotation.from_quat(body.orientation.as_tuple()).apply(win._hulls[name].vertices)
                 + body.position.as_tuple())
        return world[:, 2].max()

    win._obstacle_table.select_by_name("pillar_1")
    panel = win._shape_panel
    panel._to_ceiling.setChecked(True)
    assert win._hulls["pillar_1"].to_ceiling and "pillar_1" in win._to_ceiling
    assert top("pillar_1") == pytest.approx(win._ceiling_spin.value())

    win._obstacle_table.select_by_name("ramp_a")                   # a frame, too
    panel._frame.setChecked(True)
    assert panel._to_ceiling.isEnabled()
    panel._to_ceiling.setChecked(True)
    hull = win._hulls["ramp_a"]
    assert hull.frame is not None and hull.to_ceiling and hull.parts
    assert top("ramp_a") == pytest.approx(win._ceiling_spin.value())


# ---------------------------------------------------------------------------
# Start and goal for path planning
# ---------------------------------------------------------------------------

def test_start_goal_tracked_placed_and_exported(win, tmp_path):
    from obstacle_builder.gui import viewport as vp
    from obstacle_builder.gui.export_dialog import ExportOptions
    win._act_mock.trigger()
    assert "Start" not in win._hulls and "Goal" not in win._hulls       # not obstacles
    assert win._planning["start"].source == "tracked"
    assert set(win._viewport._pins) == {"start", "goal"}
    row = win._planning_panel._rows["start"]
    assert row["status"].text() == "tracked" and not row["spins"][0].isEnabled()

    real, vp.floor_point = vp.floor_point, lambda *a, **k: (1.0, -0.5)
    try:
        row["place"].click()                                          # one click on the floor
        assert win._viewport.picking and win._viewport._pick_points == 1
        from PyQt6.QtCore import QPoint
        win._viewport._pick_click(QPoint(5, 5), straight=False)
    finally:
        vp.floor_point = real
    assert win._planning["start"].position == (1.0, -0.5, 0.0)
    assert row["status"].text() == "placed" and row["spins"][2].isEnabled()
    row["spins"][2].setValue(0.3)                                     # its own height
    assert win._planning["start"].position == (1.0, -0.5, pytest.approx(0.3))
    assert win._viewport._pins["start"][0] == (1.0, -0.5, pytest.approx(0.3))

    import json
    d = win.export_to(ExportOptions(tmp_path, name="p", add_time=False))
    saved = json.loads((d / "scene.json").read_text())["planning"]
    assert saved["start"] == {"position": [1.0, -0.5, 0.3], "source": "placed"}
    assert saved["goal"]["source"] == "tracked"

    row["clear"].click()                                              # back to the tracked one
    assert win._planning["start"].source == "tracked"

    win.open_session(d)                                               # saved: shown, read-only
    assert win._planning["start"].position == (1.0, -0.5, 0.3)
    assert not row["place"].isEnabled()


def test_reconstruct_shows_start_and_goal_pins(win, tmp_path):
    from obstacle_builder.gui.export_dialog import ExportOptions
    from obstacle_builder.reconstruct import State
    win._act_mock.trigger()
    d = win.export_to(ExportOptions(tmp_path, name="r", add_time=False))
    assert win.start_reconstruction(d)
    assert win._placements["Start"].state is State.PLACED
    assert win._placements["Goal"].state is State.PLACED
    pins = win._viewport._pins
    assert pins["start_target"][2] and not pins["start"][2]           # dashed target + live
    assert win._recon_summary.text() == "All 5 in place"


def test_ceiling_from_cameras_not_on_a_whole_cm(win, monkeypatch):
    """Regression: cameras at 3.0634 m (field shows 3.06) must not rebuild endlessly."""
    from obstacle_builder.geometry import hull as hull_mod
    real = hull_mod.build_boundary

    def boundary_at(*a, **k):
        b = real(*a, **k)
        if b is not None:
            b.room_height_z = 3.0634
        return b
    from obstacle_builder.gui import main_window
    monkeypatch.setattr(main_window, "build_boundary", boundary_at)
    calls = []
    original = win._rebuild_geometry
    def counted():
        calls.append(1)
        return original()
    monkeypatch.setattr(win, "_rebuild_geometry", counted)
    win._act_mock.trigger()
    assert win._ceiling_spin.value() == pytest.approx(3.06)
    calls.clear()
    win._boundary_source.setCurrentIndex(1)                        # another rebuild
    assert len(calls) <= 2


# ---------------------------------------------------------------------------
# Segmented walls, selecting several, clearing
# ---------------------------------------------------------------------------

def _key(win, key):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QKeyEvent
    win._viewport.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, key,
                                          Qt.KeyboardModifier.NoModifier))


def test_draw_a_segmented_wall_undo_double_click_and_close(win):
    from PyQt6.QtCore import QPoint, Qt

    from obstacle_builder.gui import viewport as vp
    win._act_mock.trigger()
    real = vp.floor_point
    clicks = iter([(0, 0), (1, 0), (5, 5), (1, 1)])
    vp.floor_point = lambda *a, **k: next(clicks)
    try:
        win._btn_wall.setChecked(True)
        for _ in range(3):
            win._viewport._pick_click(QPoint(1, 1), straight=False)
        _key(win, Qt.Key.Key_Backspace)                            # (5, 5) was a mistake
        win._viewport._pick_click(QPoint(1, 1), straight=False)
        assert win._viewport._pick_path == [(0, 0), (1, 0), (1, 1)]
        win._viewport.finish_floor_path()                          # a double-click
    finally:
        vp.floor_point = real
    spec = win._walls["wall_1"]
    assert spec.points == ((0, 0), (1, 0), (1, 1)) and not spec.closed
    assert len(win._hulls["wall_1"].parts) == 3                    # 2 segments, 1 corner

    _draw_wall(win, (2, 0), (3, 0), (3, 1), close=True)            # click the first point again
    assert win._walls["wall_2"].closed and len(win._walls["wall_2"].segments()) == 3
    _draw_wall(win, (4, 0))                                        # one point, Enter: nothing yet
    assert win._viewport.picking and "wall_3" not in win._walls
    _key(win, Qt.Key.Key_Escape)


def test_edit_points_closed_and_split(win):
    win._act_mock.trigger()
    _draw_wall(win, (0, 0), (2, 0), (2, 2))
    panel = win._wall_panel
    assert not panel._points_box.isHidden() and len(panel._point_rows) == 3
    panel._point_rows[2][1].setValue(3.0)                          # point 3: y
    assert win._walls["wall_1"].points[2] == (2.0, 3.0)
    panel._closed.setChecked(True)
    assert win._walls["wall_1"].closed
    panel._point_rows[1][2].click()                                # remove point 2
    assert win._walls["wall_1"].points == ((0, 0), (2, 3))
    assert not win._walls["wall_1"].closed and len(panel._point_rows) == 2
    assert not panel._point_rows[0][2].isEnabled() and not panel._split.isEnabled()

    _draw_wall(win, (0, -1), (1, -1), (1, -2))
    win._colour_button.picker._pick("#8E44AD")
    panel._split.click()
    assert win._selection == ["wall_2", "wall_3"]
    assert win._walls["wall_2"].points == ((0, -1), (1, -1))
    assert win._walls["wall_3"].points == ((1, -1), (1, -2))
    assert win._hulls["wall_3"].colour == "#8E44AD"
    assert panel._points_box.isHidden() and panel._delete.text() == "Delete 2 walls"


def test_select_several_walls_edit_colour_and_delete(win):
    from PyQt6.QtCore import Qt
    win._act_mock.trigger()
    _draw_wall(win, (0, 0), (1, 0))
    _draw_wall(win, (0, 1), (1, 1))
    win._obstacle_table.select_names(["wall_2"])
    win._wall_panel._thickness.setValue(30)                       # wall_2: 30 cm
    win._wall_panel._to_ceiling.click()                            # wall_2: not to the ceiling
    win._obstacle_table.select_names(["wall_1", "wall_2"])
    panel = win._wall_panel
    assert win._selection == ["wall_1", "wall_2"] and win._viewport._selected == {"wall_1", "wall_2"}
    assert panel._thickness.text() == "—"                          # they differ
    assert panel._to_ceiling.checkState() == Qt.CheckState.PartiallyChecked
    panel._thickness.setValue(20)
    assert [win._walls[n].thickness for n in ("wall_1", "wall_2")] == pytest.approx([0.2, 0.2])
    assert panel._thickness.text().startswith("20")                # now the same
    panel._to_ceiling.click()
    assert all(win._walls[n].to_ceiling for n in ("wall_1", "wall_2"))

    win._obstacle_table.select_names(["wall_1", "ramp_a"])         # different kinds: colour only
    assert not win._properties.isHidden() and win._props_stack.isHidden()
    win._colour_button.picker._pick("#00ff00")
    assert win._hulls["wall_1"].colour == win._hulls["ramp_a"].colour == "#00FF00"
    win._obstacle_table.delete_pressed.emit()                      # the Delete key
    assert "wall_1" not in win._walls and "ramp_a" in win._hulls   # tracked ones stay
    assert win._selection == ["ramp_a"]


def test_clear_walls_asks_first(win, monkeypatch):
    win._act_mock.trigger()
    assert not win._btn_clear_walls.isEnabled()                    # nothing to clear
    _draw_wall(win, (0, 0), (1, 0))
    _draw_wall(win, (0, 1), (1, 1), (2, 2))
    assert win._btn_clear_walls.isEnabled()
    asked = []
    monkeypatch.setattr(win, "_confirm", lambda title, text: asked.append(text) or False)
    win._btn_clear_walls.click()
    assert "all 2 walls" in asked[0] and len(win._walls) == 2      # cancelled
    monkeypatch.setattr(win, "_confirm", lambda title, text: True)
    win._btn_clear_walls.click()
    assert win._walls == {} and not any(h.virtual for h in win._hulls.values())
    assert "ramp_a" in win._hulls and not win._btn_clear_walls.isEnabled()


def _top(win, name):
    """The obstacle's highest point in the world."""
    from scipy.spatial.transform import Rotation
    body = next(b for b in win._current_bodies() if b.name == name)
    rot = Rotation.from_quat(body.orientation.as_tuple())
    return (rot.apply(win._hulls[name].vertices) + body.position.as_tuple())[:, 2].max()


def test_extruded_outline_session_height_and_override(win, tmp_path):
    from obstacle_builder.geometry.hull import ExtrudeSpec
    win._act_mock.trigger()
    win._obstacle_table.select_by_name("ramp_a")
    panel = win._shape_panel
    assert not panel._form.isRowVisible(panel._height_row)        # Solid: no height row
    panel._extruded.setChecked(True)
    assert panel._form.isRowVisible(panel._height_row)
    assert not panel._form.isRowVisible(panel._width)             # no frame rows
    assert win._hulls["ramp_a"].extrude == ExtrudeSpec()
    assert _top(win, "ramp_a") == pytest.approx(1.0)
    row = win._obstacle_table._name_to_row["ramp_a"]
    assert win._obstacle_table.item(row, 0).text() == "⇡"

    win._extrude_spin.setValue(0.6)                                # the session's height
    assert _top(win, "ramp_a") == pytest.approx(0.6)
    assert panel._height.value() == pytest.approx(0.6) and not panel._height.isEnabled()
    panel._use_session.setChecked(False)                           # its own
    panel._height.setValue(0.3)
    assert win._shapes["ramp_a"] == ExtrudeSpec(0.3)
    win._extrude_spin.setValue(0.9)
    assert _top(win, "ramp_a") == pytest.approx(0.3)

    panel._to_ceiling.setChecked(True)                             # up to the ceiling
    assert _top(win, "ramp_a") == pytest.approx(3.1)
    assert not panel._height.isEnabled()

    from obstacle_builder.gui.export_dialog import ExportOptions
    d = win.export_to(ExportOptions(tmp_path, name="x", add_time=False))
    import json
    scene = json.loads((d / "scene.json").read_text())
    assert scene["extrude_height_m"] == 0.9
    model = next(m for m in scene["models"] if m["name"] == "ramp_a")
    assert model["shape"]["type"] == "extruded" and model["to_ceiling"]


# ---------------------------------------------------------------------------
# Loose markers: guides, cylinders and boxes
# ---------------------------------------------------------------------------

_GUIDES = [(-1.5, 1.5, 0.01), (-0.5, 1.5, 0.01), (2.0, -1.5, 0.01)]     # in the mock scene


def test_guides_cylinder_box_and_delete(win, tmp_path):
    win._act_mock.trigger()
    assert win._guides == _GUIDES and win._viewport._guides == _GUIDES   # 3 of 6 loose markers
    win._viewport.guide_clicked.emit(_GUIDES[2])                 # click on one
    assert win._selected_guide == _GUIDES[2]
    assert win._props_stack.currentWidget() is win._guide_panel
    assert not win._properties.isHidden() and win._colour_row.isHidden()

    win._guide_panel.make_requested.emit("cylinder")
    assert win._selected_obstacle == "cylinder_1" and win._selected_guide is None
    assert win._guides == _GUIDES[:2]                            # taken: no longer a guide
    panel = win._primitive_panel
    assert win._props_stack.currentWidget() is panel and not win._colour_row.isHidden()
    assert "seen" in panel._marker.text() and not panel._form.isRowVisible(panel._width)
    panel._radius.setValue(25)
    hull = win._hulls["cylinder_1"]
    assert hull.dimensions[:2] == pytest.approx((0.5, 0.5), abs=0.01)
    assert _top(win, "cylinder_1") == pytest.approx(1.0)          # the session's height
    row = win._obstacle_table._name_to_row["cylinder_1"]
    assert win._obstacle_table.item(row, 0).text() == "○"
    assert win._obstacle_table.item(row, 2).text() == "1"

    win._viewport.guide_clicked.emit(_GUIDES[0])
    win._guide_panel.make_requested.emit("box")
    panel._kind.setCurrentIndex(panel._kind.findData("box"))     # (already a box)
    assert panel._form.isRowVisible(panel._yaw)
    panel._yaw.setValue(45)
    panel._use_session.setChecked(False)
    panel._height.setValue(0.4)
    assert win._primitives["box_1"].yaw_deg == 45 and win._primitives["box_1"].height == 0.4
    assert win._primitives["box_1"].centre == (-1.5, 1.5)        # still on its marker
    panel._to_ceiling.setChecked(True)
    assert _top(win, "box_1") == pytest.approx(3.1)

    from obstacle_builder.gui.export_dialog import ExportOptions
    d = win.export_to(ExportOptions(tmp_path, name="p", add_time=False))
    import json
    models = {m["name"]: m for m in json.loads((d / "scene.json").read_text())["models"]}
    assert models["cylinder_1"]["shape"]["radius"] == 0.25
    assert models["box_1"]["shape"]["type"] == "box" and models["box_1"]["to_ceiling"]

    win._obstacle_table.select_names(["cylinder_1", "box_1"])
    win._obstacle_table.delete_pressed.emit()                    # the Delete key
    assert win._primitives == {} and win._guides == _GUIDES      # guides again


def test_wall_points_snap_to_guides(win):
    win._act_mock.trigger()
    _draw_wall(win, (-1.47, 1.53), (-0.52, 1.46))               # near the two guides
    assert win._walls["wall_1"].points == ((-1.5, 1.5), (-0.5, 1.5))
    assert [g[:2] for g in win._guides] == [(2.0, -1.5)]          # used ones are hidden
    win._remove_walls(["wall_1"])
    assert len(win._guides) == 3                                  # and back with the wall gone
    win._chk_guides.setChecked(False)                             # hidden: no snapping
    _draw_wall(win, (-1.47, 1.53), (-0.52, 1.46))
    assert win._walls["wall_1"].points == ((-1.47, 1.53), (-0.52, 1.46))


def test_clicking_elsewhere_or_the_table_drops_the_guide(win):
    win._act_mock.trigger()
    win._viewport.guide_clicked.emit(_GUIDES[0])
    win._viewport.guide_clicked.emit(None)                        # the floor, no guide
    assert win._selected_guide is None and not win._props_hint.isHidden()
    win._viewport.guide_clicked.emit(_GUIDES[0])
    win._obstacle_table.select_by_name("ramp_a")
    assert win._selected_guide is None and win._props_stack.currentWidget() is win._shape_panel


def test_cylinder_follows_its_marker_and_reconstructs(win, tmp_path):
    from obstacle_builder.geometry.transform import convert_frame
    from obstacle_builder.natnet.types import Vector3
    win._act_mock.trigger()
    win._viewport.guide_clicked.emit(_GUIDES[2])
    win._guide_panel.make_requested.emit("cylinder")
    frame = win._client.latest_frame                               # the marker moves 2 cm
    frame.loose_markers[2] = Vector3(2.02, 0.01, 1.5)              # (native Y-up)
    win._refresh_loose(convert_frame(frame))
    assert win._primitives["cylinder_1"].centre == pytest.approx((2.02, -1.5))
    frame.loose_markers[2] = Vector3(9.0, 0.01, 9.0)               # gone (far away)
    win._refresh_loose(convert_frame(frame))
    assert not win._primitive_seen["cylinder_1"]
    assert win._primitives["cylinder_1"].centre == pytest.approx((2.02, -1.5))   # kept
    frame.loose_markers[2] = Vector3(2.0, 0.01, 1.5)               # back
    win._refresh_loose(convert_frame(frame))

    from obstacle_builder.gui.export_dialog import ExportOptions
    d = win.export_to(ExportOptions(tmp_path, name="r", add_time=False))
    assert win.start_reconstruction(d)
    assert win._recon_targets["cylinder_1"].on_marker
    assert win._placements["cylinder_1"].state.value == "placed"
    assert win._recon_summary.text() == "All 6 in place"          # 3 obstacles, start, goal, it


def test_start_on_a_marker_follows_it_and_reconstructs(win, tmp_path):
    import json

    from obstacle_builder.geometry.transform import convert_frame
    from obstacle_builder.gui.export_dialog import ExportOptions
    from obstacle_builder.natnet.types import Vector3
    win._act_mock.trigger()
    win._viewport.guide_clicked.emit(_GUIDES[2])
    win._guide_panel.point_requested.emit("start")                 # Start, on the marker
    assert win._planning["start"].source == "marker"
    assert win._planning["start"].position[:2] == (2.0, -1.5)
    assert win._guides == _GUIDES[:2] and win._selected_guide is None
    row = win._planning_panel._rows["start"]
    assert row["status"].text() == "on a marker"
    assert [s.isEnabled() for s in row["spins"]] == [False, False, True]   # z only
    row["spins"][2].setValue(0.5)
    assert win._planning["start"].position == pytest.approx((2.0, -1.5, 0.5))

    frame = win._client.latest_frame                               # the marker moves 2 cm
    frame.loose_markers[2] = Vector3(2.02, 0.01, 1.5)              # (native Y-up)
    win._refresh_loose(convert_frame(frame))
    assert win._planning["start"].position == pytest.approx((2.02, -1.5, 0.5))
    frame.loose_markers[2] = Vector3(2.0, 0.01, 1.5)               # back
    win._refresh_loose(convert_frame(frame))

    d = win.export_to(ExportOptions(tmp_path, name="s", add_time=False))
    saved = json.loads((d / "scene.json").read_text())["planning"]["start"]
    assert saved["source"] == "marker"
    assert win.start_reconstruction(d)
    assert win._recon_targets["Start"].on_marker
    assert win._placements["Start"].state.value == "placed"
    assert win._recon_summary.text() == "All 5 in place"          # 3 obstacles, start, goal


def test_placing_or_clearing_the_start_leaves_the_marker(win):
    win._act_mock.trigger()
    win._viewport.guide_clicked.emit(_GUIDES[2])
    win._guide_panel.point_requested.emit("start")
    win._planning_panel.clear_requested.emit("start")              # Clear: back to tracked
    assert win._planning["start"].source == "tracked" and win._guides == _GUIDES
    win._viewport.guide_clicked.emit(_GUIDES[2])
    win._guide_panel.point_requested.emit("goal")
    win._placing = "goal"
    win._on_floor_point((0.3, 0.4, 0.0))                           # Place: on the floor
    assert win._planning["goal"].source == "placed" and win._guides == _GUIDES


# ---------------------------------------------------------------------------
# Extend to floor
# ---------------------------------------------------------------------------

def _lift(win, name, dz):
    """Raise a mock obstacle (its pose and markers) by dz."""
    from dataclasses import replace as _replace

    from obstacle_builder.natnet.types import Vector3
    bodies = win._world_frame.rigid_bodies
    i = next(k for k, b in enumerate(bodies) if b.name == name)
    b = bodies[i]
    up = lambda v: Vector3(v.x, v.y, v.z + dz)
    bodies[i] = _replace(b, position=up(b.position),
                         markers=[_replace(m, position=up(m.position)) for m in b.markers])


def _bottom(win, name):
    body = next(b for b in win._current_bodies() if b.name == name)
    world = (Rotation.from_quat(body.orientation.as_tuple()).apply(win._hulls[name].vertices)
             + body.position.as_tuple())
    return world[:, 2].min()


def test_extend_to_floor_by_default_and_by_choice(win, tmp_path):
    import json

    from PyQt6.QtCore import Qt

    from obstacle_builder.gui.export_dialog import ExportOptions
    win._act_mock.trigger()
    _lift(win, "pillar_1", 0.03)                                  # markers 3 cm up: on the floor
    _lift(win, "ramp_a", 0.20)                                    # 20 cm up: not
    win._rebuild_geometry()
    assert _bottom(win, "pillar_1") == pytest.approx(0.0) and win._hulls["pillar_1"].to_floor
    assert _bottom(win, "ramp_a") == pytest.approx(0.20) and not win._hulls["ramp_a"].to_floor

    win._obstacle_table.select_by_name("pillar_1")
    panel = win._shape_panel
    assert panel._to_floor.isChecked() and panel._to_floor.text() == "Extend to floor (auto)"
    panel._to_floor.setChecked(False)                             # chosen: off
    assert _bottom(win, "pillar_1") == pytest.approx(0.03)
    assert panel._to_floor.text() == "Extend to floor"

    win._obstacle_table.select_by_name("ramp_a")
    assert not panel._to_floor.isChecked()
    panel._to_floor.setChecked(True)                              # chosen: on
    assert _bottom(win, "ramp_a") == pytest.approx(0.0)

    win._obstacle_table.select_names(["pillar_1", "ramp_a"])      # several: on / off for all
    ext = win._extend_panel
    assert win._props_stack.currentWidget() is ext
    assert ext._to_floor.checkState() == Qt.CheckState.PartiallyChecked
    ext._to_floor.click()                                         # mixed → all on
    assert win._hulls["pillar_1"].to_floor and win._hulls["ramp_a"].to_floor
    ext._to_ceiling.click()
    assert win._hulls["pillar_1"].to_ceiling and win._hulls["ramp_a"].to_ceiling

    d = win.export_to(ExportOptions(tmp_path, name="f", add_time=False))
    models = {m["name"]: m for m in json.loads((d / "scene.json").read_text())["models"]}
    assert models["ramp_a"]["to_floor"] and models["ramp_a"]["to_ceiling"]
    assert "to_floor" not in models["wall_left"]                  # on the floor: unchanged
    from obstacle_builder.scene.scene_writer import load_session
    assert load_session(d).hulls["ramp_a"].to_floor


def test_an_outline_has_no_extend_to_floor(win):
    win._act_mock.trigger()
    win._obstacle_table.select_by_name("ramp_a")
    win._shape_panel._extruded.setChecked(True)
    assert win._shape_panel._to_floor.isHidden()


def test_tunnel_shape_and_its_direction(win, tmp_path):
    import json

    from obstacle_builder.gui.export_dialog import ExportOptions
    win._act_mock.trigger()
    win._obstacle_table.select_by_name("wall_left")               # a 0.9 × 0.1 × 0.8 m box
    panel = win._shape_panel
    panel._tunnel.setChecked(True)
    hull = win._hulls["wall_left"]
    assert hull.tunnel is not None and hull.opening_depth == pytest.approx(0.9)   # the longest
    assert [panel._through.itemText(i) for i in range(panel._through.count())] == [
        "0.90 m (longest)", "0.80 m", "0.10 m"]
    assert panel._form.isRowVisible(panel._through) and not panel._form.isRowVisible(panel._width)
    panel._through.setCurrentIndex(2)                              # through its 10 cm: a window
    hull = win._hulls["wall_left"]
    assert hull.tunnel.through == 2 and hull.opening_depth == pytest.approx(0.1)
    row = win._obstacle_table._name_to_row["wall_left"]
    assert win._obstacle_table.item(row, 0).text() == "⊓"

    d = win.export_to(ExportOptions(tmp_path, name="t", add_time=False))
    models = {m["name"]: m for m in json.loads((d / "scene.json").read_text())["models"]}
    assert models["wall_left"]["shape"]["type"] == "tunnel"
    assert models["wall_left"]["shape"]["through"] == 2
