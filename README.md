# OptiTrack Obstacle Builder

[![CI](https://github.com/MRSTechnion/optitrack-obstacle-builder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MRSTechnion/optitrack-obstacle-builder/actions/workflows/ci.yml)

Reads rigid bodies from an OptiTrack/Motive system via NatNet 4.x, reconstructs
3D geometry from marker positions, and exports STL models + a `scene.json` pose
file for use in Gazebo, ROS 2, Unity, or any other simulator.

## Requirements

- Python 3.10 or newer
- OptiTrack Motive 3.x with NatNet 4.x streaming enabled
- Host PC connected to the OptiTrack PC via Ethernet

## Setup

```bash
git clone https://github.com/MRSTechnion/optitrack-obstacle-builder
cd optitrack-obstacle-builder
python -m venv .venv

# Ubuntu / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate

pip install -e .
```

## Run

```bash
obstacle-builder
```

Or directly:

```bash
python scripts/run.py
```

- **File → Open session…** (Ctrl+O) — view a previously exported session:
  pick its `scene.json`. The obstacles and boundary are shown as saved; it is
  read-only (a saved session has no markers, so nothing can be recomputed or
  re-exported). *Disconnect* closes it.
- **Dev → Load mock scene** — tick to load built-in sample data (3 obstacles,
  4 cameras) and try the tool without OptiTrack; untick to remove it. It is
  not a saved session.

- **Export…** (bottom of the sidebar, or File → Export scene…, Ctrl+S) — save
  the session: choose the folder (remembered), a name (with the date and time
  added unless you untick it), optional notes saved in `scene.json`, and
  whether to also write OBJ models, the whole scene as one OBJ, a Gazebo
  world and an OctoMap. To update a session,
  export again under its name: after you confirm, the new session replaces
  it and the old folder (with anything you added to it) goes to the Trash.
  The new session is complete before the old one is moved, so a failed
  export changes nothing.

The sidebar's sections (Room boundary, Obstacles, Shape) collapse by clicking
their title, and the sidebar scrolls and can be dragged wider.

Connecting to OptiTrack, opening a session and the mock scene replace each
other — only one is shown at a time. The dot in the toolbar shows which:
green = live OptiTrack, amber = mock scene, blue = saved session.

## Motive setup

Before connecting, check these in Motive:

- **Publish only the relevant rigid bodies.** In the Assets pane, enable
  streaming only for the rigid bodies that are obstacles for this session
  (plus `boundary`, if you mark an interest area, `Start` / `Goal` for
  path planning and `POI_<name>` points of interest — see below). Every other published rigid body with visible
  markers becomes an obstacle in the export.
- **Empty rigid bodies are ignored.** A rigid body that is published but has no
  visible markers (e.g. a drone's asset while the drone is not in the volume)
  is silently left out. The same applies to a real obstacle whose markers are
  all occluded at capture time, so if an obstacle is missing, check that
  Motive can see its markers.
- **A rigid body needs 3+ markers.** Motive lets you define one from fewer,
  but never tracks it, so it is left out. Trained Markersets (Motive 3
  assets) are ignored.
- **Streaming:** Settings → Streaming → enable NatNet, transmission type
  **Multicast** (with Unicast selected in the tool, no frames arrive while
  Motive multicasts). *Bitstream Version* 4.1 or 4.0 both work: Motive
  always reports the newest version it supports, but streams the one set
  there — and another client (e.g. a ROS driver) may change it. The tool
  reads the layout Motive actually sends and logs it on connect, e.g.
  "Motive streams NatNet 4.0".
- **Network:** the tool connects to Motive at **192.168.77.1**, its address
  on the lab's MRS network. Connect this computer to that network, or type
  another address in the toolbar's *OptiTrack IP* field (`--server-ip` for
  the ROS 2 node). The default is `DEFAULT_SERVER_IP` in
  `src/obstacle_builder/natnet/client.py`.
- **Up Axis:** leave Settings → Streaming → Up Axis at **Z Axis** (the lab's
  configuration). The tool expects Z-up from Motive; if this setting is ever
  changed, obstacles appear rotated 90° relative to the floor (see
  `DEFAULT_STREAM_UP_AXIS` in `src/obstacle_builder/natnet/client.py`).

The rigid body names in Motive become the obstacle names and STL file names
(they can be renamed in the tool before export).

## Start and goal (path planning)

Rigid bodies named **Start** and **Goal** in Motive (any case) are, like
`boundary`, never obstacles: the tool keeps only their position, as the
start and goal for path planning. Make each a small plate with 3 markers,
defined as a rigid body. They appear in the 3D view as a pin — green for
Start, red for Goal — and in the **Path planning** section of the sidebar,
which says where each comes from:

- **tracked** — the rigid body is streamed by Motive;
- **placed** — press **Place** and click on the floor in the 3D view (no
  markers needed); then edit its x, y, z;
- **on a marker** — click a guide (a loose marker on the floor, see
  [Loose markers](#loose-markers-guides-cylinders-and-boxes)), then
  **Start** or **Goal** under Properties. x and y follow the marker; set z
  under Path planning. On a POI marker (on an object or above the floor),
  z starts at the marker's height;
- **none** — none of these.

A placed point, or one on a marker, wins over a tracked one; **Clear**
removes it (the tracked one is used again).

**Prefer a rigid body.** A Start / Goal rigid body is known by its name and
followed live (by `--live` in ROS 2 too). A single marker is known only by
its position: it can be confused with another loose marker near it, its
point is lost while it is hidden, and it is exported as a fixed point.
Use a marker for a quick setup; use a rigid body when the start or goal
moves or must be reliable.

Position only (no heading): x and y matter most; z is saved too, and can
be set for a placed point. They are saved in `scene.json` (`"planning"`)
and exported as markers that never collide (Gazebo), sites (MuJoCo) and
`PoseStamped` topics (ROS 2); the OMPL example uses them when `--start` /
`--goal` are left out. Reconstruction guides tracked ones back into place
like obstacles (by position), and ones on a marker by the loose marker
nearest their saved place.

### Points of interest

A **point of interest** (POI) is a named point a robot or planner may need
to know about: a charger, a shelf, a checkpoint. POIs are not ordered and
are never obstacles. They are listed under **Path planning → Points of
interest** and shown in the 3D view as purple pins. Each one is either:

- **tracked** — a rigid body named **POI_\<name\>** in Motive (any case,
  e.g. `POI_charger`), followed live like the start and goal. Rename it in
  Motive;
- **on a marker** — click a loose marker in the 3D view, then **POI**
  under Properties. It is named `POI_1`, `POI_2`, …: type another name in
  its box and press Enter (names must differ from all obstacles and
  points). It follows the marker, its height included; **Clear** removes
  it.

A POI marks something real, so it cannot be placed by clicking on the
floor: it should be checked in the room. As with the start and goal, a
rigid body is more reliable than a single marker.

**POI markers.** A loose marker on an object (inside a rigid body's
outline seen from above) or above the floor is not a guide, but it can
still be a point: a POI marker. It shows in the 3D view as a light purple
ring at its height, with a dotted line down to the floor (**POI markers**
under Path planning hides them). Clicking one offers only **Start**,
**Goal** and **POI**. A marker within 3 cm of a rigid body's own markers
is never used: that is how the tool tells apart a rigid body that briefly
loses tracking. Keep a POI marker a few centimetres away from the body's
markers, which also keeps Motive from taking it for one of them.

POIs are saved in `scene.json` (`"planning"` → `"pois"`) and exported as
markers that never collide (Gazebo), sites (MuJoCo) and one `PoseStamped`
topic each (ROS 2). Reconstruction checks tracked ones by name and ones on
a marker by the loose marker nearest their saved place — height included,
so a POI moved from a table to the floor below shows as out of place.

## Outlines on the floor (extruded obstacles)

For a 2D map of the room — obstacles marked by their footprint on the
floor — put **one marker at each corner of the obstacle's cross-section**,
on the floor, and define them in Motive as one rigid body. The tool
extrudes the outline straight up from the floor to **Extrude height**
(above the Obstacles table, 1 m by default). The markers' own heights are
ignored. A rigid body whose markers all lie on the floor (within 10 cm of
it, and level) is extruded automatically; any other can be under
**Properties → Extruded**. Extruded obstacles show a ⇡ in the table.

Each obstacle can have its own height: untick *Session* next to its
**Height** under Properties. *Extend to ceiling* raises it to the ceiling
instead.

The outline is **convex**: markers inside it are ignored. For an L shape
(or any shape with an inward corner), make one rigid body per convex
piece, e.g. two rectangles. To keep it a solid hull as the markers are
(e.g. a thin mat), choose **Solid**.

## Loose markers: guides, cylinders and boxes

A single marker on the floor that belongs to no rigid body is a **loose
marker**. Motive cannot track one marker as a rigid body and gives it no
name (its ID changes whenever it is hidden), so the tool knows it by its
position only. Use loose markers for **static** things; anything a robot
interacts with should be a proper rigid body (3+ markers).

- **Guides.** Loose markers on the floor show in the 3D view as small
  rings (**Guides** next to *Extrude height* hides them). Drawing a wall
  snaps a click near a guide onto it, so walls can follow markers laid on
  the floor. A guide used as a wall's corner, or by a cylinder or box, is
  no longer shown. Guides are not exported and not reconstructed.
- **Cylinder or box.** Click a guide, then **Cylinder** or **Box** under
  Properties: an obstacle standing on the floor, centred on the marker —
  *Radius*, or *Width*, *Depth* and *Rotation* (around z), and *Height*
  (the session's *Extrude height*, its own, or *Extend to ceiling*). It is a
  normal obstacle (○ / ▭ in the table): exported, coloured, reconstructed
  by finding a loose marker near its saved place. It follows its marker if
  that moves a little (within 3 cm), and stays where it was last seen if
  the marker is hidden. **Delete** (or the Delete key) makes the marker a
  guide again.
- **Start, goal or POI.** Click a guide, then **Start**, **Goal** or
  **POI**: a point for path planning, on the marker (see
  [Start and goal](#start-and-goal-path-planning) and
  [Points of interest](#points-of-interest) — a rigid body is more
  reliable).

A loose marker counts only once it has stayed still for a second, below
10 cm, and not next to (or inside the outline of) a rigid body — so a hand
near the markers, or a rigid body that briefly loses tracking (its markers
then stream as loose ones), does not make guides. A still marker on an
object or above the floor is a
[POI marker](#points-of-interest) instead: for points only.

## Gates and hoops (frame obstacles)

An obstacle is normally **solid**: the space its markers enclose. For a gate,
hoop, arch or window, whose opening must stay free, select it in the
Obstacles table and choose **Frame** under **Properties**. The
obstacle becomes a bar between each pair of neighbouring markers around its
outline, and the opening is empty space. Frames show a □ in the table.

- **Width / Depth:** the bars' size in the frame's plane and across it. The width extends **outwards** from the markers, so the opening is
  exactly the markers' outline.
- **Markers on:** *Bar centre* centres the depth on the markers; *Bar face*
  is for markers stuck on the front or back of the bars, so the depth
  extends from them to one side. **Flip side** chooses which side.
- **Open bottom:** leaves out the lowest side, e.g. a gate whose legs
  stand on the floor. Otherwise the outline is closed (a hoop, a window).

A frame can face any way: a **horizontal gate** (lying flat, flown through
upwards) is built the same way, with its markers in a horizontal plane;
*Open bottom* does not apply to it. To make planners go through a gate
rather than around it, draw a wall through it, or extend it to the ceiling
(see *Virtual walls*).

Place one marker at each corner of the **opening, on its inner edge**, all in
about one plane; the outline must be convex (a rectangle, arch, hoop,
trapezoid, not an L). Changes apply at once and show in the 3D view. The shape is saved in the
session and used by every export (each bar is a separate convex part, so
MuJoCo, Gazebo and the collision layer keep the opening free). See
`docs/marker_placement_guide.md`.

### Tunnels

For a tunnel — a passage right through an obstacle — choose **Tunnel**
under Properties. It is one rigid body with a marker at each corner of
**both** ends, on the inner edge of the openings (a box: 8 markers). The
tool builds a wall along each side of the cross-section, the length of the
tunnel, so the passage is free space. Tunnels show a ⊓ in the table.

- **Through:** which way the passage goes. A box could be gone through
  three ways, so the tool lists each with its length, longest first (the
  default); pick another if the tunnel is shorter than it is wide. A
  vertical one is a shaft, e.g. for a drone. A tunnel with another
  cross-section (e.g. hexagonal) has one way through.
- **Walls:** their thickness, outwards from the markers, so the passage is
  exactly the markers' outline.
- **Open bottom:** leaves out the lowest wall, e.g. for a ground robot.

A tunnel behaves like a frame: each wall is a convex part in every export,
*Extend to floor / ceiling* keep the passage free, a drawn wall gets a hole
where a tunnel goes through it, and reconstruction puts it back like any
obstacle.

## Virtual walls

Real walls inside the capture volume would block the cameras, so draw them
instead. Virtual walls are **solid for everything** — planners and
simulators — and only look see-through, to tell them from tracked
obstacles.

Press **+ Wall** (under the Obstacles table), then click the wall's points
on the floor in the 3D view — two for a straight wall, more for a wall
that bends (one object, its corners closed). **Double-click** or press
**Enter** to finish; click the **first point** again to close it into a
loop (e.g. a pen around a table). Hold **Shift** to keep a segment straight
along x or y; **Backspace** removes the last point; **Esc** cancels;
dragging still pans the view. A new wall is 10 cm thick and reaches the
ceiling. Walls show a ▦ in the table.

Select a wall to fine-tune it under **Properties**: its points, *Closed*,
thickness, height (or *To ceiling*) and base. All its segments share one
size; **Split** makes each segment a wall of its own, e.g. to give one
segment another height.

**Several at once.** Ctrl- or Shift-click rows in the table to select
several objects: a colour applies to all of them, and if they are all walls,
so do Thickness, Height, *To ceiling* and Base (a field is blank where they
differ). **Delete wall(s)**, or the **Delete** key in the table, removes the
selected walls (tracked obstacles stay: they come from Motive). **Clear
walls** removes every drawn wall, after asking.

**A flat wall is a plate.** Untick *To ceiling* and make the wall thinner
than it is thick — e.g. Height 5 cm, Thickness 2 m, Base 1.45 m — to get a
horizontal plate, at any angle (it turns with the line you drew).

**Gates cut holes.** When a gate (a frame obstacle) stands in a wall — or
lies in a flat wall — the wall gets a hole the shape of the gate's opening,
so a planner must go through the gate. Draw the wall across the corridor
where the gate is: the hole follows the gate, and the wall ends where you
drew it (other corridors stay open). Properties lists the gates that cut it.
A gate counts as in it when its plane is roughly parallel to the wall's
large faces (within 30°) and its centre is inside the wall.

Walls are saved as `"type": "virtual"` and used by every export (collision
checks, OctoMap, ROS 2 markers and MoveIt, Gazebo, MuJoCo). Reconstruction
draws them but does not check them (Motive cannot see them).

### Down to the floor, up to the ceiling

Markers sit a little above the surface they are on, so an obstacle built
from them floats 1–2 cm above the floor. **Extend to floor** (under
Properties) lowers its bottom to the floor. It is on by default — shown as
*(auto)* — for every obstacle whose lowest marker is within 5 cm of the
floor, and off for those higher up (a hoop on a stand, something hanging);
tick or untick it to choose. A standing gate gets legs below its bottom
bar, a lying hoop a skirt down from its rim; the opening stays free.
Extruded outlines, cylinders, boxes and walls start on the floor already.

Tick **Extend to ceiling** so planners cannot pass over an obstacle. A solid obstacle becomes a column up to the
ceiling. A gate keeps its opening: a standing gate is closed above its top
bar, and a lying hoop gets a chimney from its rim up to the ceiling (so the
way through is up the chimney). With corridor walls up to its sides, a
standing gate extended to the ceiling leaves only its opening free.

With several obstacles selected, Properties shows both options for all of
them at once (partly ticked when they differ; a click ticks them all).

## Colours

Select an obstacle (or a wall) and pick its colour under **Properties**: a
swatch, a hex code (e.g. `#1D9E75`), or **Custom…**. Colours are saved in
the session (`"color"`) and used by the 3D view, Gazebo, MuJoCo and RViz.
Obstacles without a chosen colour get the palette in order; virtual walls
are yellow. The room boundary keeps its own blue.

## Room boundary

The boundary is the floor of the area the obstacles live in, at Z = 0.
Choose how it is built with *Room boundary → Source*:

| Source | Floor shape | Use it when |
|---|---|---|
| **4 corner cameras** (default) | Rectangle through the 4 corner cameras — the 4 cameras enclosing the largest area, i.e. the physical corners even if the truss is rotated relative to Motive's axes. | The cameras sit on a rectangular truss, like the lab's. |
| **All cameras** | Polygon: the outline of all cameras (N sides; cameras inside the outline are ignored). | The room has no 4 real corners — circular rig, fewer cameras, irregular layout. |
| **Interest area** | Polygon: the outline of the markers of a rigid body named `boundary`, placed on the floor at the area's corners (4 markers → rectangle). | You only want part of the room. See `docs/marker_placement_guide.md`. |

Other boundary options:

- **Ceiling** — the room's height. It starts at the corner cameras' height
  and can be changed; boundary walls, drawn walls *to ceiling* and obstacles
  *extended to ceiling* reach it, and it is saved in `scene.json`.
- **Generate walls** — a thin wall panel on every floor edge, up to the
  ceiling, extruded **Outward** (toward the physical walls, default) or
  **Inward** (into the area). Changes apply immediately.
- **Show boundary in preview** — display only. The boundary (and walls, if
  enabled) is always included in the export.

All cameras are shown in the 3D preview as small dots; the ones at the
boundary's corners are highlighted. After changing rigid bodies in Motive
(e.g. adding the `boundary` body), press **Refresh**.

See `docs/scene_json_spec.md` for how the boundary is stored.

## Reconstruct a setup

To rebuild an experiment setup from a saved session, connect to Motive
and choose **File → Reconstruct setup…** (Ctrl+R), then the session's
`scene.json`. Each obstacle is shown twice:

![Reconstructing a setup: one obstacle in place, one to move, one not tracked, one not in the session](docs/images/reconstruct.png)

- **dashed outline**: where it was when the session was exported
- **solid shape**: where it is now, **green** when it is back in place,
  **red** when not, with a white line to where it belongs

An obstacle that Motive does not track right now is shown only as a grey
dashed outline. A tracked rigid body that is not in the session (e.g. an
obstacle added since) is shown in **amber** and listed as *not in session*:
remove it to match the setup.

The sidebar lists each obstacle with how far to move it (cm) and turn it
(°). Hover over the distance for the direction, e.g. `+x 12 cm, -y 3 cm`.
**Within** sets when an obstacle counts as in place (default 2 cm and 2°),
and the summary shows e.g. `2 / 3 in place` (or `All 3 in place · 1 extra`). **Stop** returns to the live
view.

Distances are measured at the obstacle's centre. Obstacles are matched by
rigid body name and drawn with the saved shapes, so each obstacle must be
the **same rigid body** in Motive as when it was exported: same name, same
markers, same pivot. Keep the Motive project or its rigid body assets
between sessions.

Cylinders and boxes on a loose marker have no rigid body: each is matched to
the loose marker nearest its saved one (within 50 cm), by position only.
Drawn walls are not checked — they come back exactly as they were drawn.

Without Motive, **Dev → Load mock scene** works as a stand-in for the live
scene. To try the mode out, load it and reconstruct
`examples/reconstruct_demo/scene.json`, a session saved from the mock scene
and then edited to show every state, as in the picture above.

## Use in Gazebo

Turn an exported session into a Gazebo world:

```bash
obstacle-builder-gazebo ~/scenes/session_20261112_103000
gz sim ~/scenes/session_20261112_103000/world.sdf
```

Or tick **Gazebo world** under *Also write* in the Export dialog to get it with every
export. `world.sdf` is written into the session folder (mesh paths are relative, so
the folder can be moved or shared). Every obstacle is a static model whose
STL is used for both the look and the collisions; the boundary floor is
drawn semi-transparent (not solid) and exported walls are solid. The
start and goal, if any, are a green and a red ball on a thin pole, seen but
never collided with. A ground plane and a light are added. No Gazebo plugins are set, so Gazebo uses its
defaults.

**Add the obstacles to an existing world.** Simulators that need their own
world settings (physics, sensor plugins, ground) work with `--base-world`. It
writes a copy of that world with the obstacles and walls added and
everything else kept. The world is named after the output file (`--name`
to change it).

```bash
obstacle-builder-gazebo SESSION --base-world my_sim/worlds/default.sdf -o my_sim/worlds/lab.sdf
```

Mesh paths in the new world point back to the session folder, so keep the
session where it is (or write the world again).

*Example: CrazySim (Crazyflie SITL).* CrazySim needs the sensor systems in
its own default world, picks worlds by name from its `worlds/` folder, and
expects the world name to equal the file name:

```bash
W=crazyflie-firmware/tools/crazyflie-simulation/simulator_files/gazebo/worlds
obstacle-builder-gazebo SESSION --base-world $W/crazysim_default.sdf -o $W/lab.sdf
cd crazyflie-firmware
bash tools/crazyflie-simulation/simulator_files/gazebo/launch/sitl_singleagent.sh -m crazyflie -x 0 -y 0 -w lab
```

The other CrazySim launch scripts accept `-w` too. Place the drone with
`-x`/`-y` in a free spot: the coordinates are the OptiTrack frame.

If the launch prints `Service call timed out`, the drone was not spawned,
and cflib gets "Connection refused". The scripts give Gazebo only 0.3 s to
answer. Spawn the drone by hand while the simulation runs:

```bash
gz service -s /world/lab/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean --timeout 5000 \
    --req 'sdf_filename: "/tmp/crazyflie_0.sdf", pose: {position: {x:-2, y:1.2, z: 0.5}}, name: "crazyflie_0", allow_renaming: 1'
```

For a lasting fix, change `--timeout 300` to `--timeout 5000` in CrazySim's
`sitl_*.sh` scripts.

Options: `-o FILE` (write elsewhere), `--name` (world name),
`--no-ground-plane`, `--no-boundary`, `--base-world FILE`. Works with modern
Gazebo (Fortress, Garden, Harmonic, …). From Python:
`obstacle_builder.adapters.gazebo.write_world()`.

## Use in MuJoCo (e.g. Crazyflow)

Turn a session into a MuJoCo scene (MJCF):

```bash
obstacle-builder-mujoco ~/scenes/session_20261112_103000         # → mujoco.xml
python -m mujoco.viewer --mjcf=$HOME/scenes/session_20261112_103000/mujoco.xml
```

Every obstacle (and exported wall) becomes a static body at its pose, with
its hull as a collision mesh. The meshes are written into the XML itself,
so the file works wherever it is loaded from. The scene also gets a floor
plane and a light. The start and goal, if any, are `site`s named `start`
and `goal` (points that never collide). To add the obstacles to an existing
scene instead and keep its options, floor and look, pass
`--base-scene FILE -o OUT.xml`.

*Example: Crazyflow.* Load it as the simulation scene, starting from
Crazyflow's own `scene.xml`:

```bash
CF=$(python -c "import importlib.util as u, pathlib; print(pathlib.Path(u.find_spec('crazyflow').origin).parent)")
obstacle-builder-mujoco SESSION --base-scene $CF/scene.xml -o lab.xml
```

```python
from pathlib import Path
from crazyflow.sim import Sim

sim = Sim(xml_path=Path("lab.xml"))   # a Path: Crazyflow does not accept a str
sim.reset()
...
sim.contacts()        # True for drones touching an obstacle, a wall or the floor
```

The obstacles are used for contacts and rendering. As in all Crazyflow
scenes, they don't push the drone back. Crazyflow needs Python 3.11 or
newer, so install it in a separate environment if you also use ROS 2 Humble
(3.10). The `obstacle-builder-mujoco` step can run in either.

Options: `--no-walls`, `--no-floor`, `--name`. From Python:
`obstacle_builder.adapters.mujoco.write_mjcf()`.

## Use as an OctoMap (3D occupancy map)

OctoMap is the standard 3D map for robots that plan in 3D — drones in
particular. Turn a session into one:

```bash
obstacle-builder-octomap ~/scenes/session_20261112_103000      # → octomap.bt
```

Or tick **OctoMap** under *Also write* in the Export dialog. The map is written into
the session folder, in the session's frame (Z-up, metres, OptiTrack origin),
with 5 cm voxels (`-r` to change). Each voxel is:

| State | Where |
|---|---|
| occupied | overlaps an obstacle or an exported wall (partly covered voxels count, so obstacles are never thinner than they are), and one voxel layer under the floor |
| free | the rest of the room, inside the boundary from floor to ceiling |
| unknown | everything else |

Options: `--no-floor`, `--no-free-space` (leave the room unknown),
`--no-walls`, `-o FILE`. From Python: `obstacle_builder.adapters.octomap.write_octomap()`.

Serve it in ROS 2 with `octomap_server` (topics `octomap_binary`,
`octomap_full`, `occupied_cells_vis_array` for RViz, …):

```bash
ros2 run octomap_server octomap_server_node --ros-args \
    -p octomap_path:=$HOME/scenes/session_20261112_103000/octomap.bt \
    -p frame_id:=map
```

`frame_id` must name the TF frame that matches the OptiTrack origin in your
setup.

To view it in RViz, add the **OccupancyGrid** display from
`octomap_rviz_plugins` (`sudo apt install ros-<distro>-octomap-rviz-plugins`)
and set:

- Topic `/octomap_full`, Durability Policy **Transient Local**. The map is
  published once, so a Volatile subscriber never receives it.
- **Voxel Rendering**: Occupied, Free or All Voxels. Voxel Coloring Z-Axis
  makes the height easier to read.

Use OccupancyGrid, not OccupancyMap: OccupancyMap shows a flattened 2D
projection. The server's `free_cells_vis_array` markers are fully
transparent (octomap_server 2.3.1), so the free space shows only in the
OccupancyGrid display.

Planners that read `.bt` files (e.g. many drone planners) can load
the file directly. `obstacle-builder-ros2` (below) also publishes it, with
no `octomap_server` needed.

## Use in ROS 2

`obstacle-builder-ros2` publishes a session to ROS 2: the obstacles for
RViz, as MoveIt collision objects, and its OctoMap.

```bash
source /opt/ros/humble/setup.bash             # before running, in every terminal
obstacle-builder-ros2 ~/scenes/session_20261112_103000
obstacle-builder-ros2 ~/scenes/session_20261112_103000 --live   # follow Motive
```

| Topic | Type | What |
|---|---|---|
| `/obstacle_builder/markers` | `visualization_msgs/MarkerArray` | obstacle hulls with their names, boundary walls, floor outline |
| `/planning_scene` | `moveit_msgs/PlanningScene` (diff) | each obstacle and wall as a collision object (mesh), for MoveIt's `move_group` |
| `/obstacle_builder/octomap` | `octomap_msgs/Octomap` | the session's `octomap.bt`, if it was written |
| `/obstacle_builder/start`, `/obstacle_builder/goal` | `geometry_msgs/PoseStamped` | the start and goal for path planning, if the session has them (position; orientation is identity); `--live` follows tracked ones |
| `/obstacle_builder/pois/<name>` | `geometry_msgs/PoseStamped` | each point of interest, the same way; its name made a valid topic name (e.g. `shelf 2` → `pois/shelf_2`), and drawn with its name in the markers |

Everything is in the frame given by `--frame-id` (default `map`), which
must match the OptiTrack origin in your TF tree.

- **Markers and OctoMap are latched** (transient local). In RViz, set
  the display's Durability Policy to Transient Local. View the OctoMap with
  the OccupancyGrid display, as described above.
- **MoveIt** gets the scene again whenever a new subscriber appears, so
  `move_group` can start before or after this node. The MoveIt output needs
  `moveit_msgs` (`sudo apt install ros-<distro>-moveit-msgs`); without it,
  only the MoveIt output is skipped.
- **`--live`** connects to Motive (`--server-ip`) and moves each obstacle to
  the live pose of the rigid body with the same name, at up to `--rate` Hz
  (default 10). Shapes stay as exported. The OctoMap still shows the saved
  poses.

Options: `--no-walls`, `--no-moveit`, `--no-octomap`. ROS arguments go
after `--ros-args`, for example `--ros-args -r __ns:=/lab`.

`rclpy` comes from ROS, not from pip. Create the virtual environment with
the Python of your ROS distribution (3.10 for Humble, 3.12 for Jazzy), and
source ROS before running.

## Use in a planner (3D collision checks)

```python
from obstacle_builder.collision import CollisionWorld, Sphere

world = CollisionWorld.from_session("session_20261112_103000", floor=True)
world.collides(Sphere(0.25), (1.0, 0.5, 1.2))          # is the pose free?
world.segment_free((0, 0, 1), (2, 1, 1), radius=0.25)  # is the straight move free?
```

The obstacles (and exported walls) are solid 3D objects for any robot shape
(sphere, box, cylinder, capsule): collision, clearance distance, exact
straight-line moves, room bounds. Works with OMPL or any other planner —
see `docs/collision.md` for the full guide, the safety-margin advice, a C++
(FCL) recipe, and `examples/ompl_planning.py`, a tested OMPL template for a
drone and a ground robot (`pip install -e ".[ompl]"`, Linux / macOS).
OMPL has no Python 3.14 wheels yet: on 3.14, run the example from a
Python 3.13 environment (see `docs/collision.md`).

## Coordinate convention

| Property | Value |
|---|---|
| Up axis | Z |
| World origin | OptiTrack origin |
| Units | metres |
| Quaternion format | scalar-last `[qx, qy, qz, qw]` |

See `docs/scene_json_spec.md` for the full `scene.json` schema.

## Obstacle placement guideline

See `docs/marker_placement_guide.md` for how to place reflective markers
on physical obstacles so the tool can reconstruct their geometry.

Obstacles are built from the marker centres, so they are accurate to about
a marker's height (1–2 cm). They would float slightly above the floor,
since the lowest markers sit a little above it; *Extend to floor* (on by
default for obstacles standing on the floor) closes that gap. See the
guide's *Accuracy* section.

## Output structure

Each export creates a session folder inside the directory you choose, named
`<name>_YYYYMMDD_HHMMSS` (default name `session`), or just `<name>` with
*Add date and time* unticked:

```text
<chosen directory>/
└── session_YYYYMMDD_HHMMSS/
    ├── scene.json              world poses + metadata for every model
    ├── scene.obj, scene.mtl    the whole scene as one OBJ (only with "Also write: Whole scene as one OBJ")
    ├── models/
    │   ├── <obstacle>.stl      one per obstacle: convex hull, body-local frame
    │   ├── boundary.stl        floor polygon of the room boundary
    │   ├── boundary_wall_N.stl wall panels (only with "Generate walls")
    │   ├── *.obj               every STL above as OBJ too (only with "Also write: OBJ models")
    │   └── materials.mtl       the OBJ models' colours (only with "Also write: OBJ models")
    ├── world.sdf               Gazebo world (only with "Also write: Gazebo world")
    ├── octomap.bt              3D occupancy map (only with "Also write: OctoMap")
    └── mujoco.xml              MuJoCo scene (only from obstacle-builder-mujoco)
```

The STLs are centred on each body's origin; `scene.json` places them in the
world. See `docs/scene_json_spec.md`.

**OBJ models.** Tick *OBJ models* under *Also write* to get each mesh as OBJ as
well, next to its STL with the same name (`models/<obstacle>.obj`, its parts,
the boundary and its walls), for tools that prefer OBJ (Blender, Unity, Isaac
Sim, …). They are the same meshes, in the same body-local Z-up frame, plus
each model's colour in `models/materials.mtl` (virtual walls see-through).

**The whole scene as one OBJ.** Tick *Whole scene as one OBJ* to get
`scene.obj` (with `scene.mtl`): every model already placed in the room, one
named object each (obstacles, virtual walls, the boundary floor and walls),
in its colour — to open the whole setup in one go, e.g. to view or render it.
The positions are baked into the vertices, so each object's origin is the
room's origin; a model's convex parts are left out (the model itself is
there). For per-model poses use `scene.json` with the per-model files.

When importing either, set the up axis to Z (Blender's OBJ import defaults
to Y up).

## Supported platforms

Tested (CI) on **Ubuntu** with Python 3.10, 3.11 and 3.12 — e.g. Ubuntu
22.04 with ROS 2 Humble. macOS and Windows are not tested: they may work,
but nothing checks it.