"""
Start and goal for path planning.

Like the boundary, they are reserved rigid body names in Motive: bodies named
"Start" and "Goal" (any case) are never obstacles — the tool keeps only their
position. A small plate with 3+ markers, defined as a rigid body, marks each.
They can also be placed in the app — by clicking on the floor, or on a
loose marker (loose_markers.py: the point then follows that marker); a
point placed in the app wins over a tracked one of the same name.

Saved in scene.json as

    "planning": {"start": {"position": [x, y, z], "source": "tracked"},
                 "goal":  {"position": [x, y, z], "source": "placed"}}

source: "tracked" (a rigid body), "placed" (clicked on the floor) or
"marker" (on a loose marker: x, y are the marker's, z is set in the app).

Position only (no heading): x and y matter most; z is saved too, and a user
may set another height for their robot.

No Qt here: the GUI, the session writer, reconstruction and the exporters use
the same functions.
"""

from __future__ import annotations

from dataclasses import dataclass

from .natnet.types import RigidBody

START, GOAL = "start", "goal"
TRACKED, PLACED, MARKER = "tracked", "placed", "marker"     # sources
POINTS = (START, GOAL)                      # keys, in display order
LABELS = {START: "Start", GOAL: "Goal"}
COLOURS = {START: "#27AE60", GOAL: "#E74C3C"}   # green, red

# Rigid body names that are never obstacles (matched case-insensitively)
RESERVED_NAMES = frozenset({"boundary", START, GOAL})


def is_reserved(name: str) -> bool:
    """A rigid body name that marks something other than an obstacle."""
    return name.strip().lower() in RESERVED_NAMES


@dataclass(frozen=True)
class PlanningPoint:
    position: tuple[float, float, float]     # world, Z-up, metres
    source:   str = TRACKED                  # TRACKED (Motive), PLACED or MARKER (in the app)

    def to_dict(self) -> dict:
        return {"position": [round(float(v), 6) for v in self.position], "source": self.source}

    @classmethod
    def from_dict(cls, d: dict) -> PlanningPoint:
        x, y, z = d["position"]
        return cls((float(x), float(y), float(z)), d.get("source", TRACKED))


def tracked_points(bodies: list[RigidBody]) -> dict[str, PlanningPoint]:
    """Start / goal from the tracked rigid bodies named so (any case)."""
    out = {}
    for b in bodies:
        key = b.name.strip().lower()
        if key in POINTS and b.tracking_valid:
            out[key] = PlanningPoint(b.position.as_tuple(), TRACKED)
    return out


def planning_points(
    bodies: list[RigidBody],
    placed: dict[str, tuple[float, float, float]] | None = None,
    on_marker: set[str] | frozenset = frozenset(),
) -> dict[str, PlanningPoint]:
    """
    Start and goal: placed in the app if so (on a loose marker for the keys
    in `on_marker`), else tracked, else absent.
    """
    out = tracked_points(bodies)
    for key, pos in (placed or {}).items():
        out[key] = PlanningPoint(tuple(float(v) for v in pos),
                                 MARKER if key in on_marker else PLACED)
    return {k: out[k] for k in POINTS if k in out}


def to_scene(points: dict[str, PlanningPoint]) -> dict:
    return {k: p.to_dict() for k, p in points.items()}


def from_scene(scene: dict) -> dict[str, PlanningPoint]:
    """The start / goal saved in a scene.json (empty if none)."""
    saved = scene.get("planning") or {}
    return {k: PlanningPoint.from_dict(saved[k]) for k in POINTS if k in saved}
