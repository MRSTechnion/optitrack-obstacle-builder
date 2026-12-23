"""
Setup reconstruction — compare a saved session with the live scene.

To rebuild an experiment setup, each obstacle is put back where it was when
the session was exported. Obstacles are matched to live rigid bodies by
name, and each one is:

    placed     — within the position and angle tolerances of its saved pose
    misplaced  — tracked, but further than a tolerance from it
    missing    — not streamed, or not tracked, right now
    extra      — tracked live, but not in the session (e.g. an obstacle
                 added since): it should not be there

The start and goal for path planning (planning.py), when they were tracked
at export, are targets too — by position only (they are points). So are
cylinders and boxes on a loose marker (geometry.primitive), and a start or
goal on one: matched to the loose marker nearest their saved one (within
SEARCH_M), seen from above. Points of interest too: a tracked one (a rigid
body named POI_<name>) by its name, one on a marker by the nearest marker —
its height counts, as a POI may be on an object.

Distances are measured at the centre of the obstacle's hull, not at the
rigid body's pivot, so "move 12 cm" is about the object itself. The saved
hull is used for both poses: the obstacle's rigid body in Motive must be
the same one as at export (same markers, same pivot) — e.g. the same Motive
project, or the rigid body re-created from the same assets.

No Qt here: the GUI and scripts use the same functions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
from scipy.spatial.transform import Rotation

from .natnet.types import RigidBody, Vector3
from .planning import LABELS, MARKER, POINTS, TRACKED, is_reserved
from .scene.scene_writer import LoadedSession

POSITION_TOL_M = 0.02     # default: 2 cm
SEARCH_M       = 0.50     # a loose marker this near is a cylinder's / box's
ANGLE_TOL_DEG  = 2.0      # default: 2°


class State(str, Enum):
    PLACED    = "placed"
    MISPLACED = "misplaced"
    MISSING   = "missing"
    EXTRA     = "not in session"


@dataclass(frozen=True)
class Target:
    """Where an obstacle belongs: its saved pose and the hull centre (body frame)."""
    name:        str
    position:    tuple[float, float, float]
    orientation: tuple[float, float, float, float]      # qx, qy, qz, qw
    centre:      np.ndarray                              # hull centre, body frame
    position_only: bool = False                         # a point (start / goal): no angle
    on_marker:   bool = False                            # on a loose marker (cylinder, box, point)
    match_z:     bool = False                            # on a marker, height too (a POI)

    def centre_world(self, position=None, orientation=None) -> np.ndarray:
        """The hull centre in the world, at the saved pose or the given one."""
        p = self.position if position is None else position
        q = self.orientation if orientation is None else orientation
        return Rotation.from_quat(q).apply(self.centre) + np.asarray(p)


@dataclass(frozen=True)
class Placement:
    """How far an obstacle is from its saved pose."""
    name:      str
    state:     State
    move:      np.ndarray | None = None   # world-frame vector to its target (m)
    angle_deg: float | None = None        # rotation still needed (degrees)

    @property
    def distance(self) -> float | None:
        return None if self.move is None else float(np.linalg.norm(self.move))


def targets_from_session(session: LoadedSession) -> dict[str, Target]:
    """
    One Target per tracked obstacle of a saved session. Virtual walls (drawn
    in the tool, not tracked) are left out: there is nothing to put back.
    """
    targets = {
        body.name: Target(
            name        = body.name,
            position    = body.position.as_tuple(),
            orientation = body.orientation.as_tuple(),
            centre      = np.asarray(session.hulls[body.name].vertices, dtype=float).mean(axis=0),
        )
        for body in session.bodies
        if not session.hulls[body.name].virtual and session.hulls[body.name].primitive is None
    }
    for body in session.bodies:                         # cylinders / boxes: their marker
        spec = session.hulls[body.name].primitive
        if spec is not None:
            targets[body.name] = Target(body.name, (*spec.centre, 0.0), (0.0, 0.0, 0.0, 1.0),
                                        np.zeros(3), position_only=True, on_marker=True)
    for key, point in getattr(session, "planning", {}).items():
        if point.source in (TRACKED, MARKER):           # a placed one has nothing to put back
            name = LABELS[key]
            targets[name] = Target(name, tuple(point.position), (0.0, 0.0, 0.0, 1.0),
                                   np.zeros(3), position_only=True,
                                   on_marker=point.source == MARKER)
    for name, point in getattr(session, "pois", {}).items():
        if name not in targets:                         # (names are unique when exported)
            marker = point.source == MARKER
            targets[name] = Target(name, tuple(point.position), (0.0, 0.0, 0.0, 1.0),
                                   np.zeros(3), position_only=True, on_marker=marker,
                                   match_z=marker)
    return targets


def check_placement(
    targets:      dict[str, Target],
    bodies:       list[RigidBody],
    position_tol: float = POSITION_TOL_M,
    angle_tol:    float = ANGLE_TOL_DEG,
    loose:        list[tuple] = (),
) -> dict[str, Placement]:
    """
    Compare live rigid bodies (world frame, Z-up) with the targets; a
    cylinder's or box's target with the loose markers (world, Z-up) — the
    nearest one free, seen from above (x, y only: a marker's height says
    nothing about where the obstacle stands).
    Returns a Placement for every target, in the targets' order, then one
    (EXTRA) for every tracked live body that is not a target. Reserved
    bodies (boundary, and start / goal when not targets) are left out.
    """
    live = {b.name: b for b in bodies}
    for b in bodies:                                    # "start" / "START" → "Start"
        key = b.name.strip().lower()
        if key in POINTS:
            live[LABELS[key]] = b
    out = {}
    free = [np.asarray(p, dtype=float) for p in loose]
    for name, t in sorted(targets.items(), key=lambda kv: _nearest_loose(kv[1], free)[1]):
        if not t.on_marker:
            continue
        i, d = _nearest_loose(t, free)
        if i is None or d > SEARCH_M:
            out[name] = Placement(name, State.MISSING)
            continue
        marker = free.pop(i)
        move = np.array([t.position[0] - marker[0], t.position[1] - marker[1],
                         t.position[2] - marker[2] if t.match_z else 0.0])
        ok = np.linalg.norm(move) <= position_tol
        out[name] = Placement(name, State.PLACED if ok else State.MISPLACED, move, 0.0)
    for name, t in targets.items():
        if t.on_marker:
            continue
        body = live.get(name)
        if body is None or not body.tracking_valid:
            out[name] = Placement(name, State.MISSING)
            continue
        pos, quat = body.position.as_tuple(), body.orientation.as_tuple()
        move = t.centre_world() - t.centre_world(pos, quat)
        if t.position_only:
            move = np.asarray(t.position) - np.asarray(pos)
            angle = 0.0
        else:
            turn = Rotation.from_quat(quat).inv() * Rotation.from_quat(t.orientation)
            angle = float(np.degrees(turn.magnitude()))
        ok = np.linalg.norm(move) <= position_tol and angle <= angle_tol
        out[name] = Placement(name, State.PLACED if ok else State.MISPLACED, move, angle)
    for b in bodies:
        if (b.name not in targets and b.tracking_valid
                and not is_reserved(b.name)):
            out[b.name] = Placement(b.name, State.EXTRA)
    return {**{n: out[n] for n in targets}, **{n: p for n, p in out.items() if n not in targets}}


def _nearest_loose(t: Target, free: list) -> tuple[int | None, float]:
    if not t.on_marker or not free:
        return None, np.inf
    d = [float(np.hypot(p[0] - t.position[0], p[1] - t.position[1])) for p in free]
    i = int(np.argmin(d))
    return i, d[i]


def marker_bodies(targets: dict[str, Target], placements: dict[str, Placement],
                  session_bodies: list[RigidBody]) -> list[RigidBody]:
    """
    Stand-in rigid bodies for the cylinders and boxes whose loose marker is
    seen: their saved pose, moved to where the marker is now (to draw them).
    """
    saved = {b.name: b for b in session_bodies}
    out = []
    for name, t in targets.items():
        p = placements.get(name)
        if not t.on_marker or p is None or p.move is None or name not in saved:
            continue
        b = saved[name]
        x, y, z = b.position.as_tuple()
        out.append(replace(b, position=Vector3(x - p.move[0], y - p.move[1], z),
                           tracking_valid=True))
    return out


def is_complete(placements: dict[str, Placement]) -> bool:
    """True when every target is in place and nothing extra is in the scene."""
    return all(p.state is State.PLACED for p in placements.values())


def summary(placements: dict[str, Placement]) -> str:
    """e.g. "2 / 3 in place" (or "All 3 in place"), then e.g. "· 1 extra"."""
    states = [p.state for p in placements.values()]
    extra = states.count(State.EXTRA)
    n = len(states) - extra
    k = states.count(State.PLACED)
    text = f"All {n} in place" if n and k == n else f"{k} / {n} in place"
    return f"{text} · {extra} extra" if extra else text


def describe_move(move: np.ndarray) -> str:
    """The move as short directions, largest first, e.g. "+x 12 cm, -y 3 cm"."""
    parts = [(abs(v), f"{'+' if v > 0 else '-'}{axis} {abs(v) * 100:.0f} cm")
             for axis, v in zip("xyz", move, strict=True) if abs(v) >= 0.005]
    return ", ".join(text for _, text in sorted(parts, reverse=True)) or "—"
