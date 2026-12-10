"""
Static obstacles placed on a single loose marker (loose_markers.py): a
cylinder or a box standing on the floor, the marker at the centre of its
footprint. Motive cannot track one marker as a rigid body, so these are for
static things only — anything a robot interacts with should be a proper
rigid body.

    PrimitiveSpec : its kind and size, and where its marker is (x, y)
    build_primitive() → (HullResult, stand-in RigidBody carrying its pose)

A cylinder is a 32-sided prism (convex), like every other obstacle a mesh,
so every exporter handles it; scene.json also records the shape, for
readers that prefer a native cylinder or box.

World frame: Z-up, metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ..natnet.types import Marker, Quaternion, RigidBody, Vector3
from .hull import DEFAULT_EXTRUDE_HEIGHT_M, HullResult, _extract_hull_mesh

CYLINDER, BOX = "cylinder", "box"
_SIDES = 32                       # a cylinder's sides


@dataclass
class PrimitiveSpec:
    """
    kind     : "cylinder" or "box"
    centre   : (x, y) of its marker — the centre of its footprint
    radius   : a cylinder's radius (m)
    width    : a box's size along its own x (m), before the rotation
    depth    : a box's size along its own y (m)
    yaw_deg  : a box's rotation around z (degrees)
    height   : from the floor up (m), or None for the session's height
    """
    kind:    str
    centre:  tuple[float, float]
    radius:  float = 0.15
    width:   float = 0.40
    depth:   float = 0.40
    yaw_deg: float = 0.0
    height:  float | None = None

    def __post_init__(self):
        self.centre = (float(self.centre[0]), float(self.centre[1]))

    def effective_height(self, default: float) -> float:
        return self.height if self.height is not None else default

    def to_dict(self, default: float = DEFAULT_EXTRUDE_HEIGHT_M) -> dict:
        d = {"type": self.kind, "marker": [round(v, 6) for v in self.centre]}
        if self.kind == CYLINDER:
            d["radius"] = round(self.radius, 6)
        else:
            d.update(width=round(self.width, 6), depth=round(self.depth, 6),
                     yaw_deg=round(self.yaw_deg, 6))
        d.update(height=round(self.effective_height(default), 6),
                 session_height=self.height is None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> PrimitiveSpec:
        return cls(kind=d["type"], centre=tuple(d["marker"]),
                   radius=d.get("radius", 0.15), width=d.get("width", 0.40),
                   depth=d.get("depth", 0.40), yaw_deg=d.get("yaw_deg", 0.0),
                   height=None if d.get("session_height") else d.get("height"))


def primitive_from_dict(d: dict) -> PrimitiveSpec | None:
    """The primitive saved in a scene.json "shape", or None."""
    return PrimitiveSpec.from_dict(d) if (d or {}).get("type") in (CYLINDER, BOX) else None


def build_primitive(
    name: str,
    spec: PrimitiveSpec,
    default_height: float = DEFAULT_EXTRUDE_HEIGHT_M,
) -> tuple[HullResult, RigidBody] | None:
    """
    The obstacle (body frame: centred, turned by its rotation) and a stand-in
    rigid body that carries its pose and its one marker. None if a size is
    not positive.
    """
    h = spec.effective_height(default_height)
    if h <= 0 or (spec.radius if spec.kind == CYLINDER else min(spec.width, spec.depth)) <= 0:
        return None
    if spec.kind == CYLINDER:
        a = np.linspace(0, 2 * np.pi, _SIDES, endpoint=False)
        ring = np.stack([spec.radius * np.cos(a), spec.radius * np.sin(a)], axis=1)
        footprint_area = 0.5 * _SIDES * spec.radius ** 2 * np.sin(2 * np.pi / _SIDES)
        yaw = 0.0
    else:
        w, d = spec.width / 2, spec.depth / 2
        ring = np.array([(-w, -d), (w, -d), (w, d), (-w, d)])
        footprint_area = spec.width * spec.depth
        yaw = np.radians(spec.yaw_deg)
    pts = np.array([(x, y, z) for x, y in ring for z in (-h / 2, h / 2)])
    vertices, faces = _extract_hull_mesh(pts, ConvexHull(pts))
    hull = HullResult(
        vertices        = vertices,
        faces           = faces,
        volume          = float(footprint_area * h),
        centroid_offset = np.zeros(3),
        name            = name,
        primitive       = spec,
    )
    qx, qy, qz, qw = Rotation.from_euler("z", yaw).as_quat()
    x, y = spec.centre
    body = RigidBody(body_id=-1, name=name, position=Vector3(x, y, h / 2),
                     orientation=Quaternion(qx, qy, qz, qw),
                     markers=[Marker(0, Vector3(x, y, 0.0))])
    return hull, body
