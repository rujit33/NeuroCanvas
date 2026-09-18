"""draw.io export: valid mxfile, matching vertex/edge counts, resolved refs."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from researchify import hierarchy as H
from researchify import layout as LO
from researchify import style as S
from researchify.render_drawio import render_drawio
from researchify.render_svg import edge_shape_label
from researchify.schema import RNode
from test_pagefit import layout_of
from test_render_smoke import pipeline, sample

NS_CELLS = ".//mxCell"


def drawio_of(nodes, edges, shapes):
    by_id, visible, group_of, tops, lay = layout_of(nodes, edges)
    return render_drawio(visible, by_id, group_of, tops, lay, shapes), lay, visible


def test_drawio_sample():
    nodes, edges = sample()
    _, shapes = pipeline(nodes, edges)
    xml, lay, visible = drawio_of(nodes, edges, shapes)
    root = ET.fromstring(xml)  # parses as XML
    cells = root.findall(NS_CELLS)
    by_id = {c.get("id"): c for c in cells}
    assert "0" in by_id and "1" in by_id  # mxGraphModel root cells
    assert by_id["1"].get("parent") == "0"
    verts = [c for c in cells if c.get("vertex") == "1"]
    assert len(verts) == len(visible)  # one vertex per block, no groups here
    rendered_boxes = [t for t in lay["boxes"]]
    assert len([c for c in verts if c.get("id") in rendered_boxes]) == len(rendered_boxes)
    edge_cells = [c for c in cells if c.get("edge") == "1"]
    assert len(edge_cells) == len(lay["pairs"])
    emitted = {c.get("id") for c in cells}
    for c in edge_cells:
        assert c.get("source") in emitted and c.get("target") in emitted
        assert c.get("parent") == "1"
    for c, (src, tgt) in zip(edge_cells, lay["pairs"]):
        assert c.get("value") == edge_shape_label(src, tgt, shapes)
    assert S.fmt_dims(shapes["c1"]["out"]) in {c.get("value") for c in edge_cells}
    style = edge_cells[0].get("style") or ""
    for key in ("edgeStyle=orthogonalEdgeStyle", "exitX=0.5", "exitY=1",
                "entryX=0.5", "entryY=0", "labelBackgroundColor"):
        assert key in style


def test_drawio_grouped_pastel_vertices():
    by_id = {v: RNode(id=v, type="ml", data={"kind": "linear"}) for v in ("k1", "k2", "r")}
    by_id["g"] = RNode(id="g", type="group", data={"kind": "", "name": "G", "params": {}})
    for v in ("k1", "k2"):
        by_id[v].parentId = "g"
    nodes = [by_id[v] for v in ("k1", "k2", "r", "g")]
    visible, group_of, tops = H.compute_visible(nodes)
    parents = H.parent_map(nodes)
    pairs = H.remapped_edges([], parents, set(visible))
    lay = LO.layout_visible(visible, pairs, by_id, group_of, tops)
    xml = render_drawio(visible, by_id, group_of, tops, lay, {})
    root = ET.fromstring(xml)
    cells = {c.get("id"): c for c in root.findall(NS_CELLS)}
    assert len([c for c in cells.values() if c.get("vertex") == "1"]) == 4
    g = cells["g"]
    assert g.get("value") == "G" and "pastel" not in (g.get("style") or "")
    assert f"fillColor={S.GROUP_FILL}" in (g.get("style") or "")
    assert "stroke-dasharray" not in (g.get("style") or "") and "dashed" not in (g.get("style") or "")
