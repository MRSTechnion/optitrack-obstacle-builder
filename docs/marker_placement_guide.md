# Marker placement guide

This guide defines how to attach reflective markers to physical obstacles
so the tool can reconstruct their 3D geometry automatically.

## Core principle

The tool computes a convex hull from the marker positions. The hull
becomes the obstacle's collision and visual geometry. For this to work,
markers must cover the outer corners and edges of the obstacle — not
the flat faces.

## Rules

### Minimum markers per shape

| Shape | Min markers | Placement |
|---|---|---|
| Box / wall | 8 | One per corner |
| Thin wall | 8 | One per corner, on both faces — 4 on one face are coplanar and give no hull |
| Cylinder / pillar | 6 | 3 around top ring + 3 around base ring |
| Ramp / wedge | 6 | Corners of both triangular faces |
| Irregular shape | 6+ | All outer corners, at least 3 non-collinear per face |

### Accuracy: the hull follows the marker centres

The hull passes through the centres of the markers, not the obstacle's
surface. A marker's centre sits about its own height off the surface it
is mounted on (roughly 1–2 cm for common markers on a base), so the hull
is within about that much of the real object, and:

- **Obstacles would float slightly above the floor.** The lowest markers
  are never at floor level, so the bottom of the hull is a little above
  `z = 0`. The tool extends an obstacle down to the floor (*Extend to
  floor*) by default when its lowest marker is within 5 cm of it; for an
  obstacle that really is off the floor, keep its lowest markers higher
  than that, or untick it.
- **Faces with markers are pushed out** by the marker height, and **corners
  without a marker are cut off**.

For planning and collision checks, keep a safety margin of at least a
marker's height around obstacles.

### Placement rules

1. **Corners only** — place markers at vertices, not on flat surfaces.
   A marker in the middle of a face does not add geometry information.

2. **No collinear markers on a single edge** — three markers in a line
   contribute no volume to the hull. Use corners.

3. **Minimum 4 non-coplanar markers** — if all markers are on one plane,
   the hull has zero volume. Obstacles need markers on at least two faces.

4. **Secure the markers firmly** — any movement between capture and export
   will distort the reconstructed shape. Use adhesive mounts or clips.

5. **Avoid marker occlusion** — cameras must see at least 3 markers at all
   times. Place markers on the sides facing the camera ring, not on the
   bottom face of the obstacle.

## Frames: gates, hoops, arches

A convex hull always fills the space between the markers, so a gate built
as a solid would have no opening. Build it as a **frame** instead (in the
tool: select it, then **Properties → Frame**), and place the markers differently:

- **One marker at each corner of the opening, on its inner edge** (the side
  facing the hole), e.g. a gate with a chamfered top: the two feet, the two
  shoulders and the two top corners (6 markers). A hoop: 6–8 markers around
  the inside of the ring. The bars' width is built **outwards** from the
  markers, so the opening is exactly the markers' outline.
- **All in about one plane** (within ~3 cm). Coplanar markers are what a
  frame needs, unlike a solid obstacle.
- **The outline must be convex.** Markers inside it are ignored; an L- or
  S-shaped frame cannot be built.
- **At least 3 markers**, not all on a line.

The bars run straight between neighbouring markers, so a curved hoop
becomes a polygon: more markers follow the curve more closely. Markers on
the front or back face of the bars are easier to attach than at their
centre: choose *Markers on: Bar face* (and *Flip side* if the depth comes
out on the wrong side).

## Tunnels

A tunnel is one rigid body marked at **both ends** (in the tool:
**Properties → Tunnel**):

- **One marker at each corner of each end's opening, on its inner edge**,
  so a box-shaped tunnel has 8 markers. The walls are built **outwards**
  from them, so the passage is exactly their outline.
- **Each marker has a partner at the other end**, shifted the same way: the
  two ends are the same shape, facing each other. The tool tolerates hand
  placement (a few centimetres), but the more square the markers, the
  straighter the walls.
- **The cross-section must be convex** (a rectangle, hexagon, …).
- Then choose which way it goes through (*Through*): a box's markers allow
  three ways, listed by length.

## Outlines on the floor (extruded obstacles)

To map obstacles by their footprint — a 2D map extruded to a height —
markers go on the floor instead of on the obstacle:

- **One marker at each corner of the cross-section**, on the floor, e.g. 4
  for a table's footprint. Their heights are ignored: the obstacle stands
  from the floor up to *Extrude height* (or its own height).
- **At least 3 markers**, not all on a line.
- **The outline must be convex.** For an L shape, use one rigid body per
  convex piece (two rectangles); markers inside an outline are ignored.
- A round obstacle becomes a polygon: more markers around it follow the
  curve more closely.

A rigid body whose markers all lie on the floor is extruded automatically;
an obstacle with real height should have markers at its top as well (and
is built as a solid).

## Single markers: cylinders, boxes and guides (static only)

For a static round or rectangular obstacle, one marker on the floor at the
centre of its footprint is enough: in the tool, click it (a guide) and make
it a **Cylinder** or a **Box**, then set its size. Nothing is defined in
Motive — a single marker cannot be a rigid body there. Markers laid on the
floor along a planned wall work as **guides** for drawing it.

- Keep them **on the floor** (below 10 cm) and **away from rigid bodies**
  (more than 3 cm from their markers, outside their outlines).
- Use them only for things that stay put. Anything a robot may push or
  move should be a rigid body, so it is tracked with its orientation.

## Defining the rigid body in Motive

1. Place the obstacle in the capture area with markers attached.
2. In Motive, select all markers belonging to one obstacle.
3. Right-click → Create Rigid Body.
4. Name the rigid body clearly (e.g. `wall_left`, `pillar_1`).
   This name becomes the STL filename and the key in `scene.json`.
5. Repeat for each obstacle.

## Start and goal markers (optional)

For path planning, mark the start and goal with a small plate each — 3
markers in a triangle, a few centimetres apart — defined in Motive as a
rigid body named **Start** or **Goal**. The tool uses only its position
(the rigid body's pivot): put the pivot where the robot should start or
end, e.g. at the plate's centre. For a drone, raise the plate on a stand to
give the height, or set z in the app.

A single loose marker on the floor can also mark the start or goal (click
its guide, then **Start** or **Goal**). The plate is more reliable: a rigid
body is known by its name and followed live, while a single marker is known
only by its position — keep it well away from other loose markers, and use
it only for a start or goal that does not move.

## Points of interest (optional)

A point of interest (POI) is a named point — a charger, a shelf, a
checkpoint. Mark it the same way as the start and goal:

- **A small plate** (3 markers) defined in Motive as a rigid body named
  **POI_\<name\>**, e.g. `POI_charger`, with its pivot at the point. The
  most reliable choice: known by its name and followed live.
- **A single marker**, anywhere it is seen: on the floor, on an obstacle,
  or on a stand. In the tool, click it, then **POI**, and give it a name.
  Its height is the marker's own.

A single marker on an obstacle must stay **more than 3 cm from the
obstacle's own markers**. Closer, the tool takes it for one of them (a
rigid body that loses tracking streams its markers as loose ones), and
Motive may too. A marker on an obstacle or above the floor is never a
guide: it can only be a start, goal or POI.

## Interest area markers (optional)

To limit the boundary to part of the room (an "interest area") instead of
the whole camera volume:

1. Place markers **on the floor** at the corners of the area — 4 for a
   rectangle, more for any other convex shape. Markers inside the area are
   ignored; only the outline counts.
2. In Motive, select them and create a rigid body named exactly `boundary`
   (case-insensitive), and make sure it is published.
3. In the tool, set *Room boundary → Source* to *Interest area*, and press
   *Refresh* if the tool was already connected.

The `boundary` rigid body is never exported as an obstacle, whichever source
is selected. Its markers must be visible at capture time (at least 3, not in
a line).