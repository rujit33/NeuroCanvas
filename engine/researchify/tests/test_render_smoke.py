"""Sample graph -> well-formed fixed-A4 SVG: label-only boxes, edge shape labels."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graph import Edge as EngineEdge
from graph import Node as EngineNode
from model_builder import validate_pipeline
from researchify import hierarchy as H
from researchify import layout as LO
from researchify import style as S
from researchify.render_svg import render_svg
from researchify.schema import REdge, RNode

NS = "{http://www.w3.org/2000/svg}"


def sample():
    nodes = [
        RNode(id="in", data={"kind": "input", "params": {"image_size": 14, "in_channels": 1}}),
        RNode(id="c1", data={"kind": "conv", "params": {"out_channels": 8}}),
        RNode(id="r1", data={"kind": "activation", "params": {"type": "relu"}}),
        RNode(id="p1", data={"kind": "pool", "params": {"pool": "max", "kernel_size": 2}}),
        RNode(id="f1", data={"kind": "flatten"}),
        RNode(id="fc", data={"kind": "linear", "params": {"out_features": 10}}),
        RNode(id="out", data={"kind": "output"}),
    ]
    edges = [REdge(id=f"e{i}", source=a, target=b)
             for i, (a, b) in enumerate(zip(
                 ["in", "c1", "r1", "p1", "f1", "fc"],
                 ["c1", "r1", "p1", "f1", "fc", "out"]))]
    return nodes, edges


def pipeline(nodes, edges):
    res = validate_pipeline(
        [EngineNode(id=n.id, type=n.data.kind, params=dict(n.data.params)) for n in nodes],
        [EngineEdge(id=e.id, source=e.source, target=e.target) for e in edges],
    )
    by_id = {n.id: n for n in nodes}
    visible, group_of, tops = H.compute_visible(nodes)
    parents = H.parent_map(nodes)
    pairs = H.remapped_edges(edges, parents, set(visible))
    lay = LO.layout_visible(visible, pairs, by_id, group_of, tops)
    shapes = {s["id"]: s for s in res["specs"]}
    return render_svg(visible, by_id, group_of, tops, lay, shapes), shapes


def texts_by_size(svg, size):
    root = ET.fromstring(svg)  # well-formed XML
    return [el.text or "" for el in root.iter(f"{NS}text")
            if el.get("font-size") == str(size)]


def test_render_smoke():
    nodes, edges = sample()
    svg, shapes = pipeline(nodes, edges)
    root = ET.fromstring(svg)
    assert svg.count("<rect") == 7 + 6  # 7 blocks + 6 edge-label backdrops
    assert svg.count("<polygon") == 6  # filled triangle heads
    labels = texts_by_size(svg, S.FONT_BLOCK_LABEL)
    assert len(labels) == 7 and "conv (c1)" in labels
    assert not any("x14" in t for t in labels)  # boxes show display label only
    edge_labels = texts_by_size(svg, S.FONT_DIM)
    assert len(edge_labels) == 6
    assert S.fmt_dims(shapes["c1"]["out"]) in edge_labels  # 8x14x14 -> 1568
    assert f'width="{S.PAGE_WIDTH}"' in svg and f'height="{S.PAGE_HEIGHT}"' in svg
    assert "<g transform=" in svg


def test_edge_labels_beside_the_line():
    from test_pagefit import layout_of
    nodes, edges = sample()
    svg, _ = pipeline(nodes, edges)
    _, _, _, _, lay = layout_of(nodes, edges)
    root = ET.fromstring(svg)
    texts = [el for el in root.iter(f"{NS}text")
             if el.get("font-size") == str(S.FONT_DIM)]
    assert len(texts) == len(lay["pairs"]) == len(lay["edge_label_at"])
    for el, (ax, _ay) in zip(texts, lay["edge_label_at"]):
        assert el.get("text-anchor") == "start"
        assert abs(float(el.get("x")) - (ax + S.EDGE_LABEL_DX)) < 0.06


def test_group_boxes_solid_pastel():
    from researchify import layout as LO
    nodes = [RNode(id="k1", parentId="g", data={"kind": "linear"}),
             RNode(id="k2", parentId="g", data={"kind": "linear"}),
             RNode(id="g", type="group", data={"kind": "", "params": {}})]
    by_id = {n.id: n for n in nodes}
    lay = LO.layout_visible(["k1", "k2"], [("k1", "k2")], by_id,
                            {"k1": "g", "k2": "g"}, ["g"])
    svg = render_svg(["k1", "k2"], by_id, {"k1": "g", "k2": "g"}, ["g"], lay, {})
    assert "dasharray" not in svg  # solid stroke, no dashes
    root = ET.fromstring(svg)
    group_rects = [el for el in root.iter(f"{NS}rect")
                   if el.get("rx") == str(S.GROUP_RADIUS)]
    assert len(group_rects) == 1
    assert group_rects[0].get("fill") == S.GROUP_FILL
