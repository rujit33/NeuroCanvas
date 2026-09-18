"""Top-down rank layout over the visible graph.

Reuses the engine's order_graph on the visible graph — no second topo sort.
rank = 1 + max(rank of predecessors), 0 for sources; rank maps to VERTICAL
position (y grows downward) and nodes sharing a rank spread HORIZONTALLY in
topo-sort order. Ports: incoming -> top-center, outgoing -> bottom-center, so
elbows run vertical-then-horizontal-then-vertical (rank strictly increases
along edges, hence targets sit below sources). Each depth-1 group's children
get the same rank-based sub-layout in the group's local frame.

Packing: rows pack members by MEASURED widths (cumulative x + gap, then the
row is centered), and rank rows start below the tallest box above — so no two
boxes ever overlap, at root or inside groups.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from graph import Edge as _E
from graph import Graph as _G
from graph import Node as _N
from graph import order_graph
from researchify import style as S
from researchify.schema import RNode


def _edge_path(x1: float, y1: float, x2: float, y2: float) -> str:
    # Elbow connector: out of the source's bottom edge, into the target's
    # top edge. Used when the target really is below the source.
    # ponytail: no curve-avoidance — the SVG stays editable in
    # Inkscape/Illustrator/draw.io, so authors nudge connectors there (v1 scope).
    my = (y1 + y2) / 2
    return f"M {x1:.1f} {y1:.1f} V {my:.1f} H {x2:.1f} V {y2:.1f}"


def _back_edge_path(x1: float, y1: float, x2: float, y2_bottom: float) -> str:
    """Connector for a target that does NOT sit below its source.

    A group box spans several ranks, so a wire can legitimately run upward.
    Drawing it with the normal elbow sent the line straight through the target
    block while still stamping a downward arrowhead on it — the figure lied
    about the direction of the data. This routes below both blocks and enters
    the target's bottom edge, where the arrowhead then points up.
    """
    lane = max(y1, y2_bottom) + S.RANK_GAP / 2
    return f"M {x1:.1f} {y1:.1f} V {lane:.1f} H {x2:.1f} V {y2_bottom:.1f}"


def _pack_row(members: List[str], widths: Dict[str, float],
              x_origin: float, total_w: float) -> Dict[str, float]:
    """Cumulative-x packing of one row, centered within total_w."""
    row_w = sum(widths[v] for v in members) + S.PEER_GAP * (len(members) - 1)
    x = x_origin + (total_w - row_w) / 2 if members else x_origin
    out: Dict[str, float] = {}
    for v in members:
        out[v] = x
        x += widths[v] + S.PEER_GAP
    return out


def layout_visible(visible: List[str], pairs: List[Tuple[str, str]],
                   by_id: Dict[str, RNode], group_of: Dict[str, Optional[str]],
                   tops: List[str],
                   origins: Optional[List[Tuple[str, str]]] = None) -> Dict:
    """Return {pos, ranks, order, boxes, edge_paths, edge_label_at, edge_heads,
    pairs, origins, content, width, height}.

    `origins` runs parallel to `pairs` and carries each wire's pre-remap
    endpoints, so renderers can label it with the shape the original source
    actually produced.

    pos maps visible id -> (x, y) top-left; boxes maps top-level group id ->
    (x, y, w, h); edge_paths / edge_label_at run parallel to pairs (label
    anchors sit on each edge's first vertical run); content is the raw
    diagram bbox (x0, y0, x1, y1) the renderer fit-to-A4 scales.
    """
    topo = [n.id for n in order_graph(_G(
        nodes=[_N(id=v, type="linear", params={}) for v in visible],
        edges=[_E(id="", source=s, target=t) for s, t in pairs],
    ))]
    topo_index = {v: i for i, v in enumerate(topo)}
    preds: Dict[str, List[str]] = {v: [] for v in visible}
    for s, t in pairs:
        preds[t].append(s)
    ranks: Dict[str, int] = {}
    for v in topo:
        ranks[v] = 1 + max((ranks[p] for p in preds[v]), default=-1)

    children_of = {t: [v for v in visible if group_of.get(v) == t] for t in tops}
    root_items = [v for v in visible if group_of.get(v) is None]

    def topo_key(v: str) -> int:
        return topo_index[v]

    # ---- group sub-layouts first (root rows need measured box sizes) ----
    # sub[t] = (kid -> (lx, ly) local coords, box_w, box_h, anchor_rank)
    sub: Dict[str, Tuple[Dict[str, Tuple[float, float]], float, float, int]] = {}
    for t in tops:
        kids = children_of[t]
        if not kids:
            continue
        kidset = set(kids)
        # Reading-order grid only when every child shares one rank: with mixed
        # ranks the grid ignores them, and a child laid out near the box top can
        # end up above a lower-ranked block outside the box.
        if len({ranks[v] for v in kids}) > 1:
            rows: Dict[int, List[str]] = {}
            for v in kids:
                rows.setdefault(ranks[v], []).append(v)
            for members in rows.values():
                members.sort(key=topo_key)
            total = max(sum(S.BLOCK_W for _ in m) + S.PEER_GAP * (len(m) - 1)
                        for m in rows.values())
            placed: Dict[str, Tuple[float, float]] = {}
            rmin = min(rows)
            for r, members in rows.items():
                for v, x in _pack_row(members, {m: float(S.BLOCK_W) for m in members},
                                      0.0, total).items():
                    placed[v] = (x, S.TITLE_H + S.GROUP_PAD +
                                 (r - rmin) * (S.BLOCK_H + S.RANK_GAP))
            span = (max(rows) - rmin) * (S.BLOCK_H + S.RANK_GAP) + S.BLOCK_H
            sub[t] = (placed, total + 2 * S.GROUP_PAD,
                      S.TITLE_H + S.GROUP_PAD + span + S.GROUP_PAD, rmin)
        else:
            # Grid fallback: reading order (top-to-bottom, left-to-right)
            # by children's original canvas position, ceil(sqrt(n)) columns.
            xs = sorted(kids, key=lambda v: (by_id[v].position.y, by_id[v].position.x,
                                             topo_key(v)))
            ncols = max(1, math.ceil(math.sqrt(len(xs))))
            placed = {v: ((i % ncols) * (S.BLOCK_W + S.PEER_GAP),
                          S.TITLE_H + S.GROUP_PAD +
                          (i // ncols) * (S.BLOCK_H + S.RANK_GAP))
                      for i, v in enumerate(xs)}
            grid_w = ncols * S.BLOCK_W + (ncols - 1) * S.PEER_GAP
            grid_h = ((len(xs) - 1) // ncols) * (S.BLOCK_H + S.RANK_GAP) + S.BLOCK_H
            sub[t] = (placed, grid_w + 2 * S.GROUP_PAD,
                      S.TITLE_H + S.GROUP_PAD + grid_h + S.GROUP_PAD,
                      min(ranks[v] for v in kids))

    # ---- root rows: blocks + anchored boxes, packed by measured widths ----
    widths: Dict[str, float] = {v: float(S.BLOCK_W) for v in root_items}
    for t, (_, w, _, _) in sub.items():
        widths[t] = w
    anchor = {v: ranks[v] for v in root_items}
    for t, (_, _, _, rmin) in sub.items():
        anchor[t] = rmin
    order_key = {v: topo_key(v) for v in root_items}
    for t in sub:
        order_key[t] = min(topo_key(v) for v in children_of[t])
    rows: Dict[int, List[str]] = {}
    for v in root_items:
        rows.setdefault(ranks[v], []).append(v)
    for t in sub:
        rows.setdefault(anchor[t], []).append(t)
    for members in rows.values():
        members.sort(key=lambda v: order_key[v])
    total = max((sum(widths[v] for v in m) + S.PEER_GAP * (len(m) - 1)
                 for m in rows.values()), default=0.0)

    pos: Dict[str, Tuple[float, float]] = {}
    boxes: Dict[str, Tuple[float, float, float, float]] = {}
    cursor = float(S.MARGIN)
    for r in sorted(rows):
        members = rows[r]
        xs = _pack_row(members, widths, float(S.MARGIN), total)
        height = S.BLOCK_H
        for v in members:
            if v in sub:
                placed, w, h, _ = sub[v]
                bx = xs[v]
                boxes[v] = (bx, cursor, w, h)
                for k, (lx, ly) in placed.items():
                    pos[k] = (bx + S.GROUP_PAD + lx, cursor + ly)
                height = max(height, h)
            else:
                pos[v] = (xs[v], cursor)
        cursor += height + S.RANK_GAP

    edge_paths = []
    edge_label_at = []
    edge_heads = []  # (x, y, direction) — +1 enters the top, -1 enters the bottom
    for s, t in pairs:
        sx, sy = pos[s]
        tx, ty = pos[t]
        x1, y1 = sx + S.BLOCK_W / 2, sy + S.BLOCK_H
        x2 = tx + S.BLOCK_W / 2
        if ty > y1:
            y2 = ty
            edge_paths.append(_edge_path(x1, y1, x2, y2))
            edge_label_at.append((x1, (y1 + (y1 + y2) / 2) / 2))
            edge_heads.append((x2, y2, 1))
        else:
            y2 = ty + S.BLOCK_H
            edge_paths.append(_back_edge_path(x1, y1, x2, y2))
            edge_label_at.append((x1, y1 + S.RANK_GAP / 4))
            edge_heads.append((x2, y2, -1))

    xs0 = min(([x for x, _ in pos.values()] + [x for x, _, _, _ in boxes.values()]),
              default=float(S.MARGIN))
    ys0 = min(([y for _, y in pos.values()] + [y for _, y, _, _ in boxes.values()]),
              default=float(S.MARGIN))
    xs1 = max(([x + S.BLOCK_W for x, _ in pos.values()] +
               [x + w for x, _, w, _ in boxes.values()]), default=0.0)
    ys1 = max(([y + S.BLOCK_H for _, y in pos.values()] +
               [y + h for _, y, _, h in boxes.values()]), default=0.0)
    return {"pos": pos, "ranks": ranks, "order": topo, "boxes": boxes,
            "edge_paths": edge_paths, "edge_label_at": edge_label_at,
            "edge_heads": edge_heads, "pairs": pairs,
            "origins": list(origins) if origins is not None else list(pairs),
            "content": (xs0, ys0, xs1, ys1),
            "width": xs1 - xs0, "height": ys1 - ys0}
