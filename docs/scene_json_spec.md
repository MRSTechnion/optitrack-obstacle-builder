# scene.json specification

Every export session produces a `scene.json` alongside the STL files (and,
optionally, the same meshes as OBJ).
This file is the universal interface between the tool and any downstream
consumer (Gazebo, ROS 2, Unity, custom scripts).

## Coordinate convention

| Property | Value |
|---|---|
| Up axis | Z |
| World origin | OptiTrack origin |
| Units | metres |
| Quaternion order | scalar-last `[qx, qy, qz, qw]` |

This is the frame Motive uses with *Streaming → Up Axis = Z*. All positions,
orientations and meshes in a session use it. The
`convention` field is always `"z_up"`; readers reject anything else.

## Schema

```json
{
  "version": "1.5",
  "convention": "z_up",
  "origin": "optitrack",
  "units": "metres",
  "created": "2024-11-10T14:32:00",
  "mesh_formats": ["stl"],
  "scene_obj": null,
  "models": [
    {
      "name": "wall_left",
      "stl": "models/wall_left.stl",
      "position": [1.2, 0.5, 0.0],
      "quaternion": [0.0, 0.0, 0.0, 1.0],
      "type": "obstacle",
      "marker_count": 8,
      "color": "#378ADD"
    }
  ],
  "boundary": {
    "stl": "models/boundary.stl",
    "type": "boundary",
    "mode": "corners",
    "position": [0.0, 0.0, 0.0],
    "quaternion": [0.0, 0.0, 0.0, 1.0],
    "room_dimensions": {
      "width_x": 6.0,
      "depth_y": 4.0,
      "height_z": 3.1
    },
    "wall_extrusion": null,
    "floor_polygon": [
      [-3.0, -2.0, 0.0],
      [ 3.0, -2.0, 0.0],
      [ 3.0,  2.0, 0.0],
      [-3.0,  2.0, 0.0]
    ],
    "corner_camera_positions": [
      [-3.0, -2.0, 3.1],
      [ 3.0, -2.0, 3.1],
      [ 3.0,  2.0, 3.1],
      [-3.0,  2.0, 3.1]
    ]
  }
}
```

## Mesh formats (`mesh_formats`, `scene_obj`, version 1.5)

`mesh_formats` lists the formats every mesh is written in: `["stl"]`, or
`["stl", "obj"]` when *OBJ models* was ticked on export. The paths in
`scene.json` name the STLs; with `"obj"` each one has an OBJ twin of the
same name — `models/wall_left.stl` → `models/wall_left.obj`, and the same for
`parts`, the boundary's `stl` and its `stl_files`. An OBJ holds the same
triangles (same frame, same winding) as its STL, as one object named after
the file, with a material from `models/materials.mtl`: the model's colour
(`color`, else the palette by order), see-through (`d 0.35`) for virtual
models, blue for the boundary. A model's parts use its material.
Files without `mesh_formats` (before 1.5) have STLs only.

`scene_obj` is `"scene.obj"` when *Whole scene as one OBJ* was ticked, else
`null`. That file, next to `scene.json`, holds every model placed in the
world (positions and orientations from `scene.json` applied to the
vertices), one object per model named after it, plus `boundary` and
`boundary_wall_<i>`; parts are left out. Its materials are in `scene.mtl`
next to it, the same as `materials.mtl`. It does not depend on
`mesh_formats`.

## Frame and tunnel obstacles (`shape`, `parts`)

A model built as a frame (a gate or hoop; version 1.1) has two more keys:

```json
"shape": {"type": "frame", "width": 0.05, "depth": 0.05,
          "on_edge": false, "flip": false, "open_bottom": true},
"parts": ["models/gate.part0.stl", "models/gate.part1.stl", "..."]
```

- `shape` — how it was built: bar `width` (in the frame's plane, outwards
  from the markers, which mark the opening's edge) and `depth` (across it)
  in metres; `on_edge` = markers on a face of the bars
  (the depth extends to one side, the other with `flip`); `open_bottom` =
  the lowest side left out.
- `parts` — its convex pieces, one STL per bar, in the same body frame as
  `stl`. `stl` is the whole frame (all bars, not convex): use it to draw the
  obstacle, and the parts wherever a convex shape is needed (MuJoCo, FCL,
  most physics engines), so the opening stays free.

A **tunnel** (version 1.3) has `parts` too — one per wall — and

```json
"shape": {"type": "tunnel", "through": 0, "thickness": 0.05,
          "open_bottom": false, "length_m": 0.8}
```

`through` is which way the passage goes, among the directions its markers
allow, longest first (0 = longest); `thickness` is the walls' (outwards
from the markers, which mark the passage's edge); `open_bottom` = the
lowest wall left out; `length_m` is the tunnel's length (informative).

Models without `shape` are solid convex hulls. Readers of version 1.0
files need no change.

## Extruded outlines (`shape`, `extrude_height_m`)

A model built from an outline on the floor (version 1.3) has

```json
"shape": {"type": "extruded", "height": 0.8, "session_height": true}
```

It stands from the floor (z = 0) up to `height` metres; its STL is that
prism (convex). `session_height` says whether it used the session's height
— `extrude_height_m` at the top level — rather than one of its own. With
`"to_ceiling": true` it was raised to the ceiling.

## Cylinders and boxes on a loose marker (`shape`)

A static obstacle placed on a single loose marker (version 1.3):

```json
"shape": {"type": "cylinder", "marker": [1.0, 2.0], "radius": 0.2,
          "height": 0.8, "session_height": true}
"shape": {"type": "box", "marker": [-1.0, 0.5], "width": 0.6, "depth": 0.3,
          "yaw_deg": 30.0, "height": 0.4, "session_height": false}
```

It stands from the floor up to `height`, centred on its marker's (x, y):
a cylinder of `radius` (its STL is a 32-sided prism), or a box of `width`
× `depth` (along its own x and y) turned `yaw_deg` around z. Its pose is
the centre of that shape, and its `marker_count` is 1. Read the STL like
any model, or build a native cylinder / box from these values.

## Colours and virtual walls (`color`, `"type": "virtual"`)

Every model has a `color` (`"#RRGGBB"`), chosen in the tool or given by the
palette. Use it to draw the obstacle; readers that do not care can ignore it.

A model with `"type": "virtual"` is a wall drawn in the tool, not
tracked by Motive (real walls would block the cameras). Treat it as solid
everywhere — planning and physics; the obstacle-builder exports draw it
see-through to tell it apart. It has no markers (`marker_count` 0) and its
`shape` says how it was drawn, in the world frame:

```json
"shape": {"type": "wall", "points": [[1.0, 0.0], [1.0, 2.0], [2.5, 2.0]],
          "closed": false, "thickness": 0.1, "height": 3.1, "base": 0.0,
          "to_ceiling": true}
"shape": {"type": "slab", "corner_a": [0.5, -1.5], "corner_b": [3.5, 1.5],
          "base": 1.475, "thickness": 0.05}
```

A wall's `points` are the (x, y) points of its centre line, in order: two
for a straight wall, more for one that bends (`closed`: the last point also
joins the first). Every segment has the same `thickness` and stands from
`base` up to `base + height` (`to_ceiling`: it was drawn to reach the
ceiling; `height` is then the height it got); the outside of each bend is
filled (mitred, or cut off at bends sharper than 120°). Version 1.1 wrote
`start` and `end` instead of `points` (a straight wall). A `slab` (from
earlier versions of the tool) is the rectangle with corners `corner_a`,
`corner_b`, from `base` up `thickness`.

`holes` lists the gates whose openings were cut out of it. A wall with
holes or bends has `parts` (its convex pieces), like a frame. Its STL and
pose are written like any model (a wall's pose is that of its first
segment).

## Start and goal (`planning`)

```json
"planning": {"start": {"position": [-2.2, -1.4, 0.02], "source": "tracked"},
             "goal":  {"position": [ 2.3,  1.3, 1.2],  "source": "placed"}}
```

The start and goal for path planning, world frame, metres; either may be
missing, and `planning` is `null` when there are none. `source` is
`tracked` (a rigid body named Start / Goal in Motive), `placed` (clicked
in the tool) or `marker` (on a single loose marker: x and y are the
marker's, z was set in the tool; a fixed point, not followed live). Position only: x and y matter most; use your own height if z
does not suit your robot. They are not models: no STL, never obstacles.

### Points of interest (`planning.pois`, version 1.4)

```json
"planning": {"pois": [{"name": "POI_charger", "position": [1.0, 2.0, 0.3],  "source": "tracked"},
                      {"name": "shelf",       "position": [0.4, 1.5, 0.75], "source": "marker"}]}
```

Named points a robot or planner may need, in no particular order; the key
is missing when there are none. `name` is unique within the session (and
differs from every model's name). `source` is `tracked` (a rigid body named
`POI_<name>` in Motive; `name` is the rigid body's name) or `marker` (a
single loose marker, its height included; a fixed point, not followed
live). Not models either: no STL, never obstacles. Readers of earlier
versions can skip the key: `start` and `goal` are unchanged.

## Ceiling and floor (`ceiling_m`, `to_ceiling`, `to_floor`)

`ceiling_m` (top level) is the room's ceiling height in metres, or `null`. A
model with `"to_ceiling": true` is a solid obstacle whose top was raised to
the ceiling when it was exported (its STL includes the raised part; for a
frame, each bar not below its opening is raised, so the opening stays free).

`"to_floor": true` likewise: its bottom was lowered to the floor (z = 0) —
the STL includes it; for a frame, each bar not above its opening. Absent
when the obstacle already reached the floor.

## The `boundary` object

The floor of the capture volume, built from the camera positions projected
onto Z = 0. `boundary` is `null` if there were too few cameras.

| Field | Meaning |
|---|---|
| `mode` | How the floor was built: `corners`, `all_cameras` or `rigid_body` — see below. |
| `stl` | Floor polygon mesh (body-local = world, so the pose is identity). |
| `floor_polygon` | The floor polygon's vertices, counter-clockwise seen from above (+Z), at Z = 0. 4 entries in `corners` mode, N in `all_cameras` / `rigid_body` mode. |
| `room_dimensions.width_x`, `depth_y` | `corners`: the rectangle's side lengths (correct even if the truss is rotated relative to the OptiTrack axes). `all_cameras` / `rigid_body`: the polygon's extent along X and Y. |
| `room_dimensions.height_z` | Mean height of the cameras at the polygon's vertices (≈ ceiling). In `rigid_body` mode: mean height of all cameras (0 if none). |
| `wall_extrusion` | `null`, or the optional wall panels: one STL per polygon edge, `thickness_m` thick, extruded `outward` (toward the physical walls) or `inward`. |
| `corner_camera_positions` | The cameras at the polygon's vertices (world frame, at their real height). Empty in `rigid_body` mode. |

### Modes

- **`corners`** (default) — for a rectangular truss. The tool picks the 4
  cameras that enclose the largest floor area (the physical corners, in any
  orientation) and the floor is that quadrilateral.
- **`all_cameras`** — for any other layout: a circular rig, fewer cameras,
  an irregular room. The floor is the outline (convex hull) of all cameras,
  an N-sided polygon; cameras inside the outline are ignored. No assumption
  is made about the room's shape.
- **`rigid_body`** — an interest area: the outline of the markers of a rigid
  body named `boundary`, placed on the floor at the area's corners (see
  `marker_placement_guide.md`). 4 markers give a quadrilateral, more give a
  polygon. Not tied to the cameras.

Selected in the GUI under *Room boundary → Source*: *4 corner cameras*
(`corners`), *All cameras* (`all_cameras`), *Interest area* (`rigid_body`).

## Loading a session in Python

`obstacle_builder.scene.scene_writer.load_session(path)` (session directory or
its `scene.json`) returns the hulls (vertices + faces from the STLs, body-local
frame), each model's world pose, and the boundary (floor polygon, walls,
corner cameras) — the same objects the tool works with. The GUI's
*File → Open session* uses it; adapters can too.

## Consuming scene.json in ROS 2

`obstacle-builder-ros2 <session>` publishes the session. The README
lists the topics.

| scene.json | ROS 2 |
|---|---|
| each `models[]` entry | a `TRIANGLE_LIST` marker (ns `obstacles`) and a name label (ns `names`); a `moveit_msgs/CollisionObject` with `id` = `name`, `pose` = `position` + `quaternion`, the STL as its mesh |
| `boundary.wall_extrusion.stl_files` | markers (ns `walls`) and collision objects `boundary_wall_N`, in the world frame |
| `boundary.floor_polygon` | a closed `LINE_STRIP` marker (ns `boundary`) |
| `octomap.bt` next to scene.json | `octomap_msgs/Octomap` (binary) |
| `planning.start`, `planning.goal` | `~/start`, `~/goal` (`PoseStamped`), and a sphere with a label (ns `planning`, `planning_names`) |
| `planning.pois[]` | `~/pois/<name>` (`PoseStamped`; the name made a valid topic name), and a sphere with its name (ns `pois`, `poi_names`) |

To build your own messages, note that `quaternion` is `[x, y, z, w]`,
the same order as `geometry_msgs/Quaternion`'s fields.

## Consuming scene.json in Gazebo

`obstacle-builder-gazebo <session>` (or `adapters.gazebo.write_world()`)
writes `world.sdf` next to `scene.json`, with mesh URIs relative to it — the
session folder stays self-contained. `gz sim <session>/world.sdf` runs it.

| scene.json | world.sdf |
|---|---|
| each `models[]` entry | a static `<model>` named after it (sanitised to letters, digits, `_`, `-`; made unique), its STL as both `<visual>` and `<collision>` mesh, `<pose>` = `position` + `quaternion` as fixed-axis roll-pitch-yaw |
| `boundary.stl` | `boundary_floor`: visual only (semi-transparent, 1 mm above the ground) — the floor is not an obstacle |
| `boundary.wall_extrusion.stl_files` | `boundary_wall_N`: solid static models |
| `planning.start`, `planning.goal`, `planning.pois[]` | a static `<model>` named after it (`start`, `goal`, the POI's name sanitised): a ball on a pole down to the floor, visual only |

Also added: a ground plane at Z = 0 and a directional light. The world has no
`<plugin>` elements, so Gazebo loads its default systems; it is SDF 1.8, for
modern Gazebo (Fortress / Garden / Harmonic and later). Gazebo Classic is not
targeted.With `--base-world FILE`, the same models are added to a copy of that world
instead. Its physics, plugins, ground and lights are kept, and no ground
plane or light is added.

## Consuming scene.json in MuJoCo

`obstacle-builder-mujoco <session>` (or `adapters.mujoco.write_mjcf()`)
writes `mujoco.xml` next to `scene.json`.

| scene.json | mujoco.xml |
|---|---|
| each `models[]` entry | a `<body>` in the world body (static) named after it, `pos` = `position`, `quat` = `quaternion` reordered to MuJoCo's `w x y z`; one mesh `<geom>` whose `<mesh>` lists the STL's vertices inline (MuJoCo uses their convex hull, which is the hull itself) |
| `boundary.wall_extrusion.stl_files` | `boundary_wall_N` bodies, the same way, in the world frame |
| `boundary.stl` | not used. The floor polygon is the planning area, not a solid. |
| `planning.start`, `planning.goal`, `planning.pois[]` | a `<site>` (sphere) named `start`, `goal` or the POI's name: seen, never in contact |

Also added: a floor plane at Z = 0 and a light. With `--base-scene FILE`,
the bodies and meshes are added to a copy of that scene, and its own
options, floor and assets are kept.
