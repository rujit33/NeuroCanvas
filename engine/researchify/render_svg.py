"""Pure SVG string builder — no I/O, no FastAPI."""
from __future__ import annotations

from typing import Dict, List, Optional
from xml.sax.saxutils import escape

from researchify import style as S
from researchify.schema import RNode


def attr(value: object) -> str:
    """Escape a value destined for an XML attribute. saxutils.escape leaves
    quotes alone, which is enough to break out of one."""
    return escape(str(value), {'"': "&quot;", "'": "&apos;"})


def block_display_label(n: RNode) -> str:
    if n.data.label:
        return n.data.label
    return f"{n.data.kind or 'block'} ({n.id})"


def edge_shape_label(source: str, target: str, shapes: Dict[str, Dict]) -> str:
    """Label for one wire. Callers must pass the ORIGINAL endpoints, not the
    remapped ones: remapping changes which box the arrow touches, never the
    tensor, and a collapsed group has no entry in `shapes`."""
    # prefer the original source's output shape, else the target's input
    # shape (same tensor on a valid DAG), else an explicit unknown marker.
    txt = S.fmt_dims(shapes.get(source, {}).get("out"))
    if txt is None:
        txt = S.fmt_dims(shapes.get(target, {}).get("in"))
    return txt or "?"


def _fit_view(content: tuple) -> tuple:
    """Uniform fit-to-A4: scale + centering translate for the <g> wrapper."""
    # ponytail: single-page scaling may shrink large graphs to fit;
    # pagination is out of scope, intentional.
    x0, y0, x1, y1 = content
    bw, bh = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    print_w, print_h = S.PAGE_WIDTH - 2 * S.MARGIN, S.PAGE_HEIGHT - 2 * S.MARGIN
    s = min(print_w / bw, print_h / bh)
    s = min(max(s, S.MIN_SCALE), S.MAX_SCALE)
    tx = S.MARGIN + (print_w - bw * s) / 2 - x0 * s
    ty = S.MARGIN + (print_h - bh * s) / 2 - y0 * s
    return s, tx, ty


def render_svg(visible: List[str], by_id: Dict[str, RNode],
               group_of: Dict[str, Optional[str]], tops: List[str],
               lay: Dict, shapes: Dict[str, Dict]) -> str:
    """Render laid-out visible nodes (+ group boxes, elbow edges) to fixed-A4 SVG."""
    pos = lay["pos"]
    boxes = lay["boxes"]
    s, tx, ty = _fit_view(lay["content"])
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{S.PAGE_WIDTH}" height="{S.PAGE_HEIGHT}" '
           f'viewBox="0 0 {S.PAGE_WIDTH} {S.PAGE_HEIGHT}" font-family="{S.FONT_FAMILY}">'
           f'<g transform="translate({tx:.1f},{ty:.1f}) scale({s:.4f})">']
    for t in tops:
        if t not in boxes:
            continue
        x, y, w, h = boxes[t]
        title = by_id[t].data.name or t
        fill, stroke = S.group_colors(by_id[t].data.color)
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                   f'rx="{S.GROUP_RADIUS}" fill="{attr(fill)}" stroke="{attr(stroke)}" '
                   f'stroke-width="{S.GROUP_STROKE}"/>')
        out.append(f'<text x="{x + S.GROUP_PAD:.1f}" y="{y + S.TITLE_H - 9:.1f}" '
                   f'font-size="{S.FONT_GROUP_TITLE}" font-weight="600" '
                   f'fill="{S.GROUP_TITLE_COLOR}">{escape(title)}</text>')
    for d in lay["edge_paths"]:
        out.append(f'<path d="{d}" fill="none" stroke="{S.NEUTRAL_STROKE}" '
                   f'stroke-width="{S.EDGE_STROKE}"/>')
    pairs = lay.get("pairs", [])
    origins = lay.get("origins") or pairs
    heads = lay.get("edge_heads") or [
        (pos[t][0] + S.BLOCK_W / 2, pos[t][1], 1) for _, t in pairs]
    for (osrc, otgt), (ax, ay), (cx, hy, hdir) in zip(origins, lay.get("edge_label_at", []), heads):
        # apex on the block edge the wire actually enters, tail away from it
        tail = hy - S.ARROW_LEN * hdir
        out.append(f'<polygon points="{cx:.1f},{hy:.1f} {cx - S.ARROW_HALF:.1f},{tail:.1f} '
                   f'{cx + S.ARROW_HALF:.1f},{tail:.1f}" fill="{S.NEUTRAL_STROKE}"/>')
        txt = edge_shape_label(osrc, otgt, shapes)
        lx = ax + S.EDGE_LABEL_DX
        tw = len(txt) * S.FONT_DIM * S.EDGE_LABEL_K + 2 * S.EDGE_LABEL_PAD
        th = S.FONT_DIM + 2 * S.EDGE_LABEL_PAD
        out.append(f'<rect x="{lx - S.EDGE_LABEL_PAD:.1f}" y="{ay - th / 2:.1f}" '
                   f'width="{tw:.1f}" height="{th:.1f}" fill="{S.PAGE_BG}"/>')
        out.append(f'<text x="{lx:.1f}" y="{ay:.1f}" text-anchor="start" dominant-baseline="middle" '
                   f'font-size="{S.FONT_DIM}" fill="{S.DIM_COLOR}">{escape(txt)}</text>')
    for v in visible:
        x, y = pos[v]
        n = by_id[v]
        fill = S.safe_color(n.data.color, S.NEUTRAL_FILL)
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{S.BLOCK_W}" height="{S.BLOCK_H}" '
                   f'rx="{S.BLOCK_RADIUS}" fill="{attr(fill)}" stroke="{attr(S.darken(fill))}" '
                   f'stroke-width="{S.BLOCK_STROKE}"/>')
        out.append(f'<text x="{x + S.BLOCK_W / 2:.1f}" y="{y + S.BLOCK_H / 2:.1f}" text-anchor="middle" '
                   f'dominant-baseline="middle" font-size="{S.FONT_BLOCK_LABEL}" font-weight="500" '
                   f'fill="{S.TEXT_COLOR}">{escape(block_display_label(n))}</text>')
    out.append("</g></svg>")
    return "".join(out)
