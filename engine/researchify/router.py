"""Researchify figure-export router: validate -> hierarchy -> layout -> SVG/PNG."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response

from api_errors import validation_error_response as _validation_error_response
from graph import Edge as EngineEdge
from graph import Node as EngineNode
from model_builder import validate_pipeline
from researchify import convert, hierarchy
from researchify import layout as LO
from researchify.render_drawio import render_drawio
from researchify.render_svg import render_svg
from researchify.schema import ExportBody

researchify_router = APIRouter()


@researchify_router.post("/export")
def export_figure(body: ExportBody):
    # Port serialize() strip: drop group nodes, map {id, type: data.kind, params}.
    nodes = [EngineNode(id=n.id, type=(n.data.kind or ""), params=dict(n.data.params or {}))
             for n in body.graph.nodes if (n.type or "") != "group"]
    edges = [EngineEdge(id=e.id, source=e.source, target=e.target) for e in body.graph.edges]
    try:
        res = validate_pipeline(nodes, edges)
        by_id = {n.id: n for n in body.graph.nodes}
        visible, group_of, tops = hierarchy.compute_visible(body.graph.nodes)
        parents = hierarchy.parent_map(body.graph.nodes)
        remapped = hierarchy.remap_edges_with_origins(
            body.graph.edges, parents, set(visible))
        pairs = [(rs, rt) for rs, rt, _, _ in remapped]
        origins = [(os_, ot) for _, _, os_, ot in remapped]
        lay = LO.layout_visible(visible, pairs, by_id, group_of, tops, origins)
    except ValueError as e:
        return _validation_error_response(e)
    shapes = {s["id"]: s for s in res["specs"]}
    if body.format == "drawio":
        xml = render_drawio(visible, by_id, group_of, tops, lay, shapes)
        return Response(content=xml, media_type="application/xml")
    svg = render_svg(visible, by_id, group_of, tops, lay, shapes)
    if body.format == "png":
        try:
            png = convert.svg_to_png(svg)
        except RuntimeError as e:
            return JSONResponse(status_code=501, content={"detail": str(e)})
        return Response(content=png, media_type="image/png")
    return Response(content=svg, media_type="image/svg+xml")
