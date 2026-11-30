"""
Object colours — one palette for the app, the session and every exporter.

Each obstacle has a colour ("#RRGGBB"): picked in the app (a swatch below,
or any hex code), else the palette in order. It is saved in scene.json
("color") and used by the 3D view, Gazebo, MuJoCo and RViz. Drawn virtual
walls default to amber; the room boundary keeps its own blue.

No Qt here: the adapters use it too.
"""

from __future__ import annotations

import re

# (name, hex) — the swatches offered in the app, and the default order
PALETTE: list[tuple[str, str]] = [
    ("Blue",   "#378ADD"),
    ("Orange", "#D85A30"),
    ("Green",  "#1D9E75"),
    ("Purple", "#8E44AD"),
    ("Amber",  "#E67E22"),
    ("Teal",   "#16A085"),
    ("Red",    "#C0392B"),
    ("Pink",   "#D35490"),
    ("Yellow", "#F1C40F"),
    ("Grey",   "#7F8C8D"),
]

VIRTUAL_WALL_COLOUR = "#F1C40F"      # drawn walls: yellow, see-through in simulators

_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")


def default_colour(index: int) -> str:
    """The palette colour for the index-th object (cycles)."""
    return PALETTE[index % len(PALETTE)][1]


def normalise(text: str) -> str | None:
    """'#1d9e75' / '1D9E75' → '#1D9E75'; None if it is not a 6-digit hex colour."""
    m = _HEX.match(text.strip())
    return f"#{m.group(1).upper()}" if m else None


def to_rgb(colour: str) -> tuple[float, float, float]:
    """'#RRGGBB' → (r, g, b), 0-1."""
    hexstr = normalise(colour)
    if hexstr is None:
        raise ValueError(f"Not a #RRGGBB colour: {colour!r}")
    return tuple(int(hexstr[i:i + 2], 16) / 255 for i in (1, 3, 5))
