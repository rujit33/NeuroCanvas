"""Fit-to-A4: fixed page root, content inside printable area, stub edge labels."""
import re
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
from test_render_smoke import pipeline as smoke_pipeline

NS = "{http://www.w3.org/2000/svg}"
TRANSFORM = re.compile(r"translate\(([-\d.]+),([-\d.]+)\) scale\(([\d.]+)\)")


def chain_graph(n_conv):
    nodes = [RNode(id="in", data={"kind": "input",
                                  "params": {"image_size": 14, "in_channels": 1}})]
    nodes += [RNode(id=f"c{i}", data={"kind": "conv", "params": {"out_channels": 8}})
              for i in range(n_conv)]
    nodes += [RNode(id="f1", data={"kind": "flatten"}),
              RNode(id="fc", data={"kind": "linear", "params": {"out_features": 10}}),
              RNode(id="out", data={"kind": "output"})]
    ids = [n.id for n in nodes]
    edges = [REdge(id=f"e{i}", source=a, target=b)
             for i, (a, b) in enumerate(zip(ids, ids[1:]))]
    return nodes, edges


def fit_params(svg):
    m = TRANSFORM.search(svg)
    assert m, "content <g> must carry translate+scale"
    return float(m.group(3)), float(m.group(1)), float(m.group(2))


def assert_inside_printable(svg, lay):
    s, tx, ty = fit_params(svg)
    assert S.MIN_SCALE <= s <= S.MAX_SCALE
    x0, y0, x1, y1 = lay["content"]
    eps = 1.0
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        assert S.MARGIN - eps <= tx + cx * s <= S.PAGE_WIDTH - S.MARGIN + eps
        assert S.MARGIN - eps <= ty + cy * s <= S.PAGE_HEIGHT - S.MARGIN + eps


def layout_of(nodes, edges):
    by_id = {n.id: n for n in nodes}
    visible, group_of, tops = H.compute_visible(nodes)
    parents = H.parent_map(nodes)
    pairs = H.remapped_edges(edges, parents, set(visible))
    return by_id, visible, group_of, tops, LO.layout_visible(visible, pairs, by_id, group_of, tops)


def test_a4_root_tiny_and_large():
    for n_conv in (1, 30):
        nodes, edges = chain_graph(n_conv)
        res = validate_pipeline(
            [EngineNode(id=n.id, type=n.data.kind, params=dict(n.data.params)) for n in nodes],
            [EngineEdge(id=e.id, source=e.source, target=e.target) for e in edges],
        )
        by_id, visible, group_of, tops, lay = layout_of(nodes, edges)
        shapes = {s["id"]: s for s in res["specs"]}
        svg = render_svg(visible, by_id, group_of, tops, lay, shapes)
        ET.fromstring(svg)
        assert f'width="{S.PAGE_WIDTH}"' in svg and f'height="{S.PAGE_HEIGHT}"' in svg
        assert f'viewBox="0 0 {S.PAGE_WIDTH} {S.PAGE_HEIGHT}"' in svg
        assert_inside_printable(svg, lay)
    s_tiny, _, _ = fit_params(render_svg(*_render(chain_graph(1))))
    s_large, _, _ = fit_params(render_svg(*_render(chain_graph(30))))
    assert s_large < s_tiny  # large diagram scales down to fit the single page


def _render(args):
    nodes, edges = args
    res = validate_pipeline(
        [EngineNode(id=n.id, type=n.data.kind, params=dict(n.data.params)) for n in nodes],
        [EngineEdge(id=e.id, source=e.source, target=e.target) for e in edges],
    )
    by_id, visible, group_of, tops, lay = layout_of(nodes, edges)
    return visible, by_id, group_of, tops, lay, {s["id"]: s for s in res["specs"]}


def test_remap_boundary_label_uses_original_source_shape():
    nodes = [
        RNode(id="in", data={"kind": "input", "params": {"image_size": 14, "in_channels": 1}}),
        RNode(id="top", type="group", data={"kind": "", "params": {}}),
        RNode(id="g", type="group", parentId="top", data={"kind": "", "params": {}}),
        RNode(id="inner", parentId="g",
              data={"kind": "conv", "params": {"out_channels": 8}}),
        RNode(id="b", data={"kind": "activation", "params": {"type": "relu"}}),
        RNode(id="f1", data={"kind": "flatten"}),
        RNode(id="fc", data={"kind": "linear", "params": {"out_features": 10}}),
        RNode(id="out", data={"kind": "output"}),
    ]
    ids = ["in", "inner", "b", "f1", "fc", "out"]
    edges = [REdge(id=f"e{i}", source=a, target=b_)
             for i, (a, b_) in enumerate(zip(ids, ids[1:]))]
    kept = [n for n in nodes if (n.type or "") != "group"]  # router serialize strip
    res = validate_pipeline(
        [EngineNode(id=n.id, type=n.data.kind, params=dict(n.data.params)) for n in kept],
        [EngineEdge(id=e.id, source=e.source, target=e.target) for e in edges],
    )
    by_id, visible, group_of, tops, lay = layout_of(nodes, edges)
    shapes = {s["id"]: s for s in res["specs"]}
    svg = render_svg(visible, by_id, group_of, tops, lay, shapes)
    assert "inner" not in svg  # hidden inside opaque stub g
    assert_inside_printable(svg, lay)
    root = ET.fromstring(svg)
    edge_labels = [el.text or "" for el in root.iter(f"{NS}text")
                   if el.get("font-size") == str(S.FONT_DIM)]
    assert S.fmt_dims(shapes["inner"]["out"]) in edge_labels
