"""Pure-stdlib draw.io (mxfile) export — no third-party deps.

Same inputs as render_svg. Sibling vertices under parent 1 with ABSOLUTE
laid-out coords (no nested parenting — max compat with draw.io desktop and
diagrams.net web). Edge values reuse the SVG's original-source shape lookup.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

from researchify import style as S
from researchify.render_svg import block_display_label, edge_shape_label
from researchify.schema import RNode


def render_drawio(visible: List[str], by_id: Dict[str, RNode],
                  group_of: Dict[str, Optional[str]], tops: List[str],
                  lay: Dict, shapes: Dict[str, Dict]) -> str:
    """Render laid-out visible nodes (+ group boxes, orthogonal edges) to mxfile XML."""
    pos = lay["pos"]
    boxes = lay["boxes"]
    mxfile = ET.Element("mxfile", {"host": "visualml"})
    diagram = ET.SubElement(mxfile, "diagram", {"name": "VisualML", "id": "researchify-v1"})
    model = ET.SubElement(diagram, "mxGraphModel", {
        "dx": "0", "dy": "0", "grid": "1", "gridSize": "10",
        "page": "1", "pageWidth": str(S.PAGE_WIDTH), "pageHeight": str(S.PAGE_HEIGHT),
    })
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", {"id": "0"})
    ET.SubElement(root, "mxCell", {"id": "1", "parent": "0"})
    for t in tops:
        if t not in boxes:
            continue
        x, y, w, h = boxes[t]
        fill, stroke = S.group_colors(by_id[t].data.color)
        style = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
                 f"fontColor={S.GROUP_TITLE_COLOR};fontSize={S.FONT_GROUP_TITLE};fontStyle=1;")
        cell = ET.SubElement(root, "mxCell", {"id": t, "value": by_id[t].data.name or t,
                                              "parent": "1", "vertex": "1", "style": style})
        ET.SubElement(cell, "mxGeometry", {"x": f"{x:.1f}", "y": f"{y:.1f}",
                                           "width": f"{w:.1f}", "height": f"{h:.1f}",
                                           "as": "geometry"})
    for v in visible:
        x, y = pos[v]
        fill = S.safe_color(by_id[v].data.color, S.NEUTRAL_FILL)
        style = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};"
                 f"strokeColor={S.darken(fill)};fontColor={S.TEXT_COLOR};"
                 f"fontSize={S.FONT_BLOCK_LABEL};")
        cell = ET.SubElement(root, "mxCell", {"id": v, "value": block_display_label(by_id[v]),
                                              "parent": "1", "vertex": "1", "style": style})
        ET.SubElement(cell, "mxGeometry", {"x": f"{x:.1f}", "y": f"{y:.1f}",
                                           "width": str(S.BLOCK_W), "height": str(S.BLOCK_H),
                                           "as": "geometry"})
    pairs = lay.get("pairs", [])
    origins = lay.get("origins") or pairs
    heads = lay.get("edge_heads") or [(0.0, 0.0, 1)] * len(pairs)
    for i, ((src, tgt), (osrc, otgt), head) in enumerate(zip(pairs, origins, heads)):
        # entry side must match the direction the wire actually arrives from
        entry_y = 0 if head[2] > 0 else 1
        style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
                 f"exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY={entry_y};entryDx=0;entryDy=0;"
                 f"labelBackgroundColor={S.PAGE_BG};fontSize={S.FONT_DIM};fontColor={S.DIM_COLOR};")
        cell = ET.SubElement(root, "mxCell", {"id": f"edge-{i}",
                                              "value": edge_shape_label(osrc, otgt, shapes),
                                              "parent": "1", "edge": "1",
                                              "source": src, "target": tgt, "style": style})
        ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})
    return ET.tostring(mxfile, encoding="unicode", xml_declaration=True)
