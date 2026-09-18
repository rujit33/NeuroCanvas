"""SVG -> PNG via cairosvg (optional dep). The SVG path never depends on this."""
from __future__ import annotations


def svg_to_png(svg: str, scale: float = 2.0) -> bytes:
    # TODO: raise the PNG resolution multiplier once A4 output is eyeballed
    # in print (cairosvg renders the fixed 794x1123 viewBox times scale).
    try:
        import cairosvg
    except ImportError as e:
        raise RuntimeError(
            "PNG export needs 'pip install cairosvg' — SVG export always works"
        ) from e
    return bytes(cairosvg.svg2png(bytestring=svg.encode("utf-8"), scale=scale))
