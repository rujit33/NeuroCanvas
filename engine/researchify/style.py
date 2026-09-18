"""ALL magic numbers for the Researchify renderer live here."""
from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple


def _parse_hex(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def mix_hex(a: str, b: str, t: float) -> str:
    """Linear mix of two #rrggbb colors; t=0 -> a, t=1 -> b."""
    try:
        ra, ga, ba = _parse_hex(a)
        rb, gb, bb = _parse_hex(b)
    except (ValueError, IndexError):
        return b
    return "#{:02x}{:02x}{:02x}".format(
        round(ra + (rb - ra) * t), round(ga + (gb - ga) * t), round(ba + (bb - ba) * t))


_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def safe_color(value: object, fallback: str) -> str:
    """Colors arrive from the client payload and land in SVG attributes and
    draw.io style strings, so only a literal #rrggbb is ever passed through."""
    v = str(value or "").strip()
    return v if _HEX_COLOR.match(v) else fallback


def group_colors(color: Optional[str]) -> Tuple[str, str]:
    """(pastel fill, solid stroke) for a group box from its base color."""
    base = safe_color(color, GROUP_BASE)
    return mix_hex(base, "#ffffff", GROUP_LIGHTEN), base


# ---- page (fit-to-A4) ----
PAGE_WIDTH = 794  # A4 @96dpi
PAGE_HEIGHT = 1123  # A4 @96dpi
MARGIN = 57  # printable-area inset (~15mm); also the diagram's edge margin
MIN_SCALE = 0.1
MAX_SCALE = 2.5
PAGE_BG = "#ffffff"

# ---- canvas / layout ----
RANK_GAP = 40  # vertical step between ranks
PEER_GAP = 96  # horizontal step between same-rank peers

# ---- blocks ----
BLOCK_W = 180
BLOCK_H = 64
BLOCK_RADIUS = 10
BLOCK_STROKE = 2

# ---- group boxes ----
GROUP_PAD = 24
TITLE_H = 30
GROUP_RADIUS = 14
GROUP_STROKE = 2
GROUP_BASE = "#e879f9"  # draw.io-pastel vibe solid group color
GROUP_LIGHTEN = 0.8  # mix toward white for the group fill
GROUP_FILL = mix_hex(GROUP_BASE, "#ffffff", GROUP_LIGHTEN)

# ---- type ----
FONT_FAMILY = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_GROUP_TITLE = 15
FONT_BLOCK_LABEL = 13
FONT_DIM = 11

# ---- edges ----
EDGE_STROKE = 2
ARROW_LEN = 10
ARROW_HALF = 5
EDGE_LABEL_PAD = 4
EDGE_LABEL_K = 0.6  # ~avg glyph width / font size for the sans stack
EDGE_LABEL_DX = 9  # shape label sits just right of the vertical run

# ---- palette ----
NEUTRAL_FILL = "#e8eaf0"
NEUTRAL_STROKE = "#9aa1b5"
GROUP_TITLE_COLOR = "#374151"
TEXT_COLOR = "#111827"
DIM_COLOR = "#4b5563"


def fmt_dims(d: object) -> Optional[str]:
    """Port of frontend fmtDims: drop the traced batch dim, join rest with x.

    Figure style uses x and appends the flattened total, e.g. 8x14x14 -> 1568.
    """
    if not isinstance(d, (list, tuple)) or len(d) == 0:
        return None
    try:
        nums: List[int] = [int(v) for v in d]  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    rest: Sequence[int] = nums[1:] if len(nums) > 1 else nums
    head = "x".join(str(v) for v in rest)
    if len(rest) > 1:
        return f"{head} -> {math.prod(rest)}"
    return head


def darken(hex_color: str, factor: float = 0.62) -> str:
    """Darker same-hue stroke for a fill hex; neutral fallback on bad input."""
    try:
        r, g, b = _parse_hex(hex_color)
    except (ValueError, IndexError):
        return NEUTRAL_STROKE
    return "#{:02x}{:02x}{:02x}".format(int(r * factor), int(g * factor), int(b * factor))
