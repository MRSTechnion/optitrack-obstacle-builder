"""
Loose markers — single markers on the floor that belong to no rigid body.

Motive cannot track a rigid body of one marker, and gives a loose
(unlabelled) marker no name; its ID changes every time it is hidden and
seen again (tested: a covered marker came back within 1–3 mm, with a new
ID). So a loose marker is known by its position only, and used for static
things only:

    guides     — shown in the 3D view; drawing a wall snaps to them. Not
                 exported, not reconstructed.
    primitives — a cylinder or box placed on one (geometry.primitive): a
                 static obstacle, identified by its marker's position.
    points     — the start / goal, or a named point of interest (planning.py)

A marker on an object (inside a rigid body's outline seen from above) or
above the floor is not a guide, but can still be a point: a POI marker.

Anything a robot interacts with should be a proper rigid body.

Filters, so only real floor markers count:

    StableMarkers : a marker counts once it has stayed still (within 1 cm)
                    for 1 s — e.g. a hand's reflections last < 0.2 s
    guide_points  : on the floor (below 10 cm), and not near a rigid body's
                    markers or inside its outline (a rigid body that loses
                    tracking shows its markers as loose ones for a while)
    sort_markers  : the guides, and the POI markers — the others that are not
                    near a rigid body's markers (that filter is kept: it is
                    what tells a lost body's markers apart)

No Qt here: the NatNet client, the GUI and reconstruction share it.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

STABLE_AFTER_S = 1.0          # still this long before a loose marker counts
STILL_M        = 0.01         # …moving less than this meanwhile
FLOOR_MAX_Z_M  = 0.10         # guides are on the floor
NEAR_BODY_M    = 0.03         # this close to a rigid body's marker: its own
FOLLOW_M       = 0.03         # a primitive follows its marker within this


class StableMarkers:
    """
    Loose markers that have stayed still for STABLE_AFTER_S. Fed every frame
    with the visible loose markers (Motive ID → position); an ID is only
    used while it stays visible (Motive gives a new one after it is hidden).
    """

    def __init__(self, after_s: float = STABLE_AFTER_S, still_m: float = STILL_M):
        self._after, self._still = after_s, still_m
        self._seen: dict[int, tuple[float, np.ndarray]] = {}   # id → (since, where)

    def update(self, now: float, markers: dict[int, tuple]) -> list[tuple[float, float, float]]:
        """The stable ones among `markers` (positions as given)."""
        seen = {}
        out = []
        for mid, pos in markers.items():
            p = np.asarray(pos, dtype=float)
            since, where = self._seen.get(mid, (now, p))
            if np.linalg.norm(p - where) > self._still:          # it moved: start again
                since, where = now, p
            seen[mid] = (since, where)
            if now - since >= self._after:
                out.append(tuple(float(v) for v in p))
        self._seen = seen
        return out


def sort_markers(
    loose:     list[tuple],
    body_markers: dict[str, np.ndarray],
    outlines:  list[str] | None = None,
    taken:     list[tuple] = (),
    max_z:     float = FLOOR_MAX_Z_M,
    near:      float = NEAR_BODY_M,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """
    The loose markers (world, Z-up) that are guides, and those that are POI
    markers. Neither is within `near` of any rigid body's markers
    (body_markers: name → (N, 3) last seen positions) or of a point already
    `taken` (by a cylinder, box, wall corner, start / goal, POI), seen from
    above — as they follow their marker (nearest), whatever its height.
    A guide is also on the floor and not inside the outline seen from above
    of the bodies named in `outlines` (default: all); the others are POI
    markers.
    """
    guides, pois = [], []
    names = list(body_markers) if outlines is None else outlines
    hulls = [h for n in names if n in body_markers
             if (h := _outline(body_markers[n])) is not None]
    others = [np.asarray(m, dtype=float).reshape(-1, 3) for m in body_markers.values()]
    used = np.asarray(taken, dtype=float).reshape(-1, len(taken[0]))[:, :2] if len(taken) else None
    for p in loose:
        q = np.asarray(p, dtype=float)
        if any(len(m) and np.linalg.norm(m - q, axis=1).min() <= near for m in others):
            continue
        if used is not None and np.linalg.norm(used - q[:2], axis=1).min() <= near:
            continue
        on_object = any(np.all(h.equations[:, :2] @ q[:2] + h.equations[:, 2] <= near)
                        for h in hulls)
        (pois if q[2] > max_z or on_object else guides).append(tuple(float(v) for v in q))
    return guides, pois


def guide_points(
    loose:     list[tuple],
    body_markers: dict[str, np.ndarray],
    outlines:  list[str] | None = None,
    taken:     list[tuple] = (),
    max_z:     float = FLOOR_MAX_Z_M,
    near:      float = NEAR_BODY_M,
) -> list[tuple[float, float, float]]:
    """The guides of sort_markers (on the floor, on no object, free)."""
    return sort_markers(loose, body_markers, outlines, taken, max_z, near)[0]


def _outline(markers: np.ndarray):
    xy = np.asarray(markers, dtype=float).reshape(-1, 3)[:, :2]
    if len(xy) < 3:
        return None
    try:
        return ConvexHull(xy)
    except QhullError:
        return None


def nearest(point, loose: list[tuple], within: float) -> tuple | None:
    """The loose marker nearest to `point` seen from above, if within `within`."""
    if not loose:
        return None
    pts = np.asarray(loose, dtype=float)
    d = np.linalg.norm(pts[:, :2] - np.asarray(point, dtype=float)[:2], axis=1)
    i = int(np.argmin(d))
    return tuple(float(v) for v in pts[i]) if d[i] <= within else None
