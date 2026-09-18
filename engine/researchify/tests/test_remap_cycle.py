"""Remap-created cycle (valid flat DAG, cyclic after group collapse) -> 400, never 500."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient

from main import app


def M(nid, kind, parent=None, **params):
    node = {"id": nid, "type": "ml", "data": {"kind": kind, "params": params}}
    if parent is not None:
        node["parentId"] = parent
    return node


def G(nid):
    return {"id": nid, "type": "group", "data": {"kind": "", "params": {}}}


def repro_graph():
    # Flat edges in->i1->ext->i2->f->fc->out form a valid DAG; i1/i2 sit
    # inside opaque nested g, ext outside it, so remap gives
    # in->g->ext->g->f, which cycles g<->ext.
    nodes = [
        M("in", "input", params={"image_size": 14, "in_channels": 1}),
        G("top"),
        G("g"),
        M("i1", "conv", parent="g", out_channels=8),
        M("ext", "activation", type="relu"),
        M("i2", "conv", parent="g", out_channels=8),
        M("f", "flatten"),
        M("fc", "linear", out_features=2),
        M("out", "output"),
    ]
    nodes[2]["parentId"] = "top"  # g nests inside expanded top
    chain = ["in", "i1", "ext", "i2", "f", "fc", "out"]
    edges = [{"id": f"e{i}", "source": a, "target": b} for i, (a, b) in enumerate(zip(chain, chain[1:]))]
    return {"nodes": nodes, "edges": edges}


def test_remap_cycle_returns_400_not_500():
    c = TestClient(app, raise_server_exceptions=False)
    # Sanity: the flat graph is a valid DAG for the engine itself.
    repro = repro_graph()
    flat = {"nodes": [{"id": n["id"], "type": n["data"]["kind"], "params": n["data"]["params"]}
                       for n in repro["nodes"] if n["type"] != "group"],
            "edges": repro["edges"]}
    ok = c.post("/api/validate", json=flat)
    assert ok.status_code == 200, ok.text
    r = c.post("/api/researchify/export", json={"graph": repro_graph(), "format": "svg"})
    assert r.status_code == 400, r.text[:300]  # never 500
    body = r.json()
    assert "detail" in body and "cycle" in body["detail"].lower()


def test_invalid_graph_keeps_full_envelope_keys():
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/api/researchify/export", json={"graph": {"nodes": [], "edges": []}})
    assert r.status_code == 400
    assert {"detail", "error", "stage", "node_id", "op", "expected", "got", "reason", "hint"} <= set(r.json())
