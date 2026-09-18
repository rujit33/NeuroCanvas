"""Regression locks for the hardening pass (2026-09-18).

Each test fails if the corresponding fix is reverted. Grouped by the defect it
covers, most severe first; see the code-review notes in implementation.md.
"""
import ast
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from fastapi.testclient import TestClient  # noqa: E402

from exporter import generate_python  # noqa: E402
from graph import Edge, Node  # noqa: E402
from main import _safe_upload_name, app  # noqa: E402
from researchify import hierarchy as H  # noqa: E402
from researchify import layout as LO  # noqa: E402
from researchify import style as S  # noqa: E402
from researchify.render_drawio import render_drawio  # noqa: E402
from researchify.render_svg import render_svg  # noqa: E402
from researchify.schema import REdge, RNode  # noqa: E402

PIL = pytest.importorskip("PIL.Image")


# --------------------------------------------------------------------------
# CRITICAL — /api/upload must not write outside data/uploads
# --------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("../../../../pwned", "pwned"),
    ("..\\..\\pwned", "pwned"),
    ("/etc/passwd", "passwd"),
    ("....//....//x", "x"),
    ("", "data"),
    ("..", "data"),
    ("nice_name-2", "nice_name-2"),
])
def test_upload_name_is_one_safe_segment(raw, expected):
    name = _safe_upload_name(raw)
    assert name == expected
    assert "/" not in name and "\\" not in name and ".." not in name


def _zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("classA/1.png", b"x")
        z.writestr("classB/1.png", b"y")
    return buf.getvalue()


def test_upload_target_cannot_escape_the_uploads_root(tmp_path, monkeypatch):
    import main as main_mod

    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/api/upload?target=../../../../pwned_dir",
               files={"file": ("d.zip", _zip_bytes(), "application/zip")})
    assert r.status_code == 200, r.text
    written = Path(r.json()["path"]).resolve()
    assert written.is_relative_to((tmp_path / "uploads").resolve())
    assert not (tmp_path.parent / "pwned_dir").exists()


def test_upload_rejects_a_non_zip_without_leaving_a_directory(tmp_path, monkeypatch):
    import main as main_mod

    monkeypatch.setattr(main_mod, "DATA_DIR", tmp_path)
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/api/upload?target=junk",
               files={"file": ("bad.zip", b"not a zip", "application/zip")})
    assert r.status_code == 400
    assert not (tmp_path / "uploads" / "junk").exists()


# --------------------------------------------------------------------------
# CRITICAL — a cyclic parentId must not spin the worker forever
# --------------------------------------------------------------------------

def _within(seconds, fn, *args):
    with ThreadPoolExecutor(max_workers=1) as ex:
        try:
            return ex.submit(fn, *args).result(timeout=seconds)
        except FuturesTimeout:  # pragma: no cover - only on a regression
            pytest.fail("ancestor walk did not terminate: parentId cycle guard lost")


def test_parent_cycle_terminates_and_breaks_the_loop():
    a = RNode(id="a", type="ml", parentId="b", data={"kind": "conv"})
    b = RNode(id="b", type="ml", parentId="a", data={"kind": "conv"})
    parents = _within(5, H.parent_map, [a, b])
    assert parents == {"a": None, "b": None}  # both cycle members become roots
    visible, group_of, tops = _within(5, H.compute_visible, [a, b])
    assert visible == ["a", "b"] and tops == []


def test_self_parent_group_terminates():
    g = RNode(id="g", type="group", parentId="g", data={"kind": "group"})
    m = RNode(id="m", type="ml", parentId="g", data={"kind": "conv"})
    visible, group_of, tops = _within(5, H.compute_visible, [g, m])
    assert visible == ["m"] and tops == ["g"]


def test_export_endpoint_answers_on_a_cyclic_parent_id():
    """The endpoint is public; a crafted payload must not pin a worker."""
    payload = {
        "format": "svg",
        "graph": {
            "nodes": [
                {"id": "a", "type": "ml", "parentId": "b",
                 "data": {"kind": "conv", "params": {}}},
                {"id": "b", "type": "ml", "parentId": "a",
                 "data": {"kind": "conv", "params": {}}},
            ],
            "edges": [],
        },
    }
    c = TestClient(app, raise_server_exceptions=False)
    r = _within(30, lambda: c.post("/api/researchify/export", json=payload))
    assert r.status_code == 400  # invalid graph, answered rather than hung


# --------------------------------------------------------------------------
# HIGH — imagefolder label alignment and split-folder detection
# --------------------------------------------------------------------------

def _png(path: Path, shade: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    PIL.fromarray(np.full((8, 8), shade, dtype=np.uint8), mode="L").save(path)


def _build(root: Path, held_out, classes=("cat", "dog", "fox")):
    splits = ["train"] + ([held_out] if held_out else [])
    for split in splits:
        for i, c in enumerate(classes):
            for k in range(3):
                _png(root / split / c / f"{k}.png", 20 * i + k)


def test_train_and_val_share_one_label_index(tmp_path):
    from datasets import get_dataloaders

    _build(tmp_path, "val")
    _, val_loader, info = get_dataloaders("imagefolder", str(tmp_path), 8, 2, 1, 3)
    assert "train/val" in info["source"]
    labels = sorted({int(y) for _, ys in val_loader for y in ys})
    assert labels == [0, 1, 2]


def test_val_class_missing_from_train_is_an_explicit_error(tmp_path):
    from datasets import get_dataloaders

    _build(tmp_path, "val")
    _png(tmp_path / "val" / "zebra" / "0.png", 5)
    with pytest.raises(ValueError, match="missing from train/"):
        get_dataloaders("imagefolder", str(tmp_path), 8, 2, 1, 3)


@pytest.mark.parametrize("held_out", ["val", "valid", "validation", "test"])
def test_split_folder_names_are_recognised(tmp_path, held_out):
    from datasets import get_dataloaders, resolve_num_classes

    root = tmp_path / held_out
    _build(root, held_out)
    # used to read `train` and `test` themselves as the two classes
    assert resolve_num_classes("imagefolder", str(root), []) == 3
    _, _, info = get_dataloaders("imagefolder", str(root), 8, 2, 1, 3)
    assert f"train/{held_out}" in info["source"]


def test_train_only_layout_splits_inside_train(tmp_path):
    from datasets import get_dataloaders, resolve_num_classes

    _build(tmp_path, None, classes=("cat", "dog"))
    assert resolve_num_classes("imagefolder", str(tmp_path), []) == 2
    _, _, info = get_dataloaders("imagefolder", str(tmp_path), 8, 2, 1, 2)
    assert "80/20" in info["source"]


def test_imagefolder_is_lazy(tmp_path):
    from datasets import ImageFolderDataset

    _build(tmp_path, None)
    ds = ImageFolderDataset(tmp_path / "train", 8, True)
    assert all(isinstance(p, Path) for p, _ in ds.samples)  # paths, not pixels
    x, y = ds[0]
    assert tuple(x.shape) == (1, 8, 8) and isinstance(y, int)


# --------------------------------------------------------------------------
# HIGH/MEDIUM — figure export tells the truth
# --------------------------------------------------------------------------

def _figure(nodes, edges):
    by_id = {n.id: n for n in nodes}
    visible, group_of, tops = H.compute_visible(nodes)
    parents = H.parent_map(nodes)
    remapped = H.remap_edges_with_origins(edges, parents, set(visible))
    pairs = [(a, b) for a, b, _, _ in remapped]
    origins = [(c, d) for _, _, c, d in remapped]
    lay = LO.layout_visible(visible, pairs, by_id, group_of, tops, origins)
    return by_id, visible, group_of, tops, lay


def _RN(nid, type="ml", parent=None, kind="linear", **data):
    return RNode(id=nid, type=type, parentId=parent,
                 data={"kind": kind, "params": {}, **data})


def test_mixed_rank_group_children_keep_rank_order():
    """The reading-order grid ignored ranks, which let a child sit above a
    lower-ranked block outside the box and produced upward edges."""
    nodes = [_RN("in", kind="input"), _RN("g", "group", name="G"),
             _RN("a", parent="g", kind="conv"), _RN("x", kind="activation"),
             _RN("b", parent="g", kind="conv"), _RN("out", kind="output")]
    edges = [REdge(id=f"e{i}", source=s, target=t) for i, (s, t) in
             enumerate([("in", "a"), ("in", "x"), ("x", "b"), ("b", "out")])]
    _, _, _, _, lay = _figure(nodes, edges)
    assert lay["ranks"]["a"] < lay["ranks"]["b"]
    assert lay["pos"]["b"][1] > lay["pos"]["a"][1]


def test_uniform_rank_group_still_uses_the_reading_order_grid():
    nodes = [_RN("src", kind="input"), _RN("g", "group", name="G")] + [
        _RN(f"k{i}", parent="g") for i in range(4)]
    edges = [REdge(id=f"e{i}", source="src", target=f"k{i}") for i in range(4)]
    _, _, _, _, lay = _figure(nodes, edges)
    xs = {lay["pos"][f"k{i}"][0] for i in range(4)}
    ys = {lay["pos"][f"k{i}"][1] for i in range(4)}
    assert len(xs) == 2 and len(ys) == 2  # ceil(sqrt(4))


def test_every_edge_ends_on_the_block_edge_it_points_at():
    import re

    nodes = [_RN("in", kind="input"), _RN("g", "group", name="G"),
             _RN("a", parent="g", kind="conv"), _RN("x", kind="activation"),
             _RN("b", parent="g", kind="conv"), _RN("out", kind="output")]
    edges = [REdge(id=f"e{i}", source=s, target=t) for i, (s, t) in
             enumerate([("in", "a"), ("in", "x"), ("x", "b"), ("b", "out")])]
    _, _, _, _, lay = _figure(nodes, edges)
    for (_s, t), path, (_hx, hy, hdir) in zip(
            lay["pairs"], lay["edge_paths"], lay["edge_heads"]):
        top = lay["pos"][t][1]
        want = top if hdir > 0 else top + S.BLOCK_H
        assert float(re.findall(r"V ([-\d.]+)", path)[-1]) == pytest.approx(want, abs=0.05)
        assert hy == pytest.approx(want, abs=0.05)


def test_back_edge_routes_below_and_enters_the_bottom():
    import re

    path = LO._back_edge_path(100.0, 400.0, 300.0, 200.0 + S.BLOCK_H)
    ys = [float(v) for v in re.findall(r"V ([-\d.]+)", path)]
    assert max(ys) > 400.0                      # detours below the source
    assert ys[-1] == 200.0 + S.BLOCK_H          # lands on the target's bottom


@pytest.mark.parametrize("renderer", [render_svg, render_drawio])
def test_hostile_colour_cannot_escape_the_output(renderer):
    import xml.etree.ElementTree as ET

    nodes = [_RN("blk", kind="conv", parent="gg"),
             _RN("gg", "group", name="G")]
    nodes[0].data.color = '#fff" onload="alert(1)'
    nodes[1].data.color = '#fff";fillColor=#000;'
    by_id, visible, group_of, tops, lay = _figure(nodes, [])
    out = renderer(visible, by_id, group_of, tops, lay, {})
    ET.fromstring(out)
    assert "onload" not in out
    assert "alert(1)" not in out


def test_safe_color_passes_palette_values_and_rejects_the_rest():
    assert S.safe_color("#a78bfa", "#000000") == "#a78bfa"
    for junk in ("", None, "red", "#fff", "#a78bfa; x", '#fff" onload="x'):
        assert S.safe_color(junk, "#000000") == "#000000"


def test_remapped_wire_keeps_the_original_source_shape_label():
    import xml.etree.ElementTree as ET

    nodes = [_RN("in", kind="input"), _RN("top", "group", name="T"),
             _RN("g", "group", parent="top", name="G"),
             _RN("inner", parent="g", kind="conv"),
             _RN("after", kind="activation")]
    edges = [REdge(id="e0", source="in", target="inner"),
             REdge(id="e1", source="inner", target="after")]
    by_id, visible, group_of, tops, lay = _figure(nodes, edges)
    assert "inner" not in visible                       # hidden behind the stub
    assert ("inner", "after") in lay["origins"]         # original kept
    shapes = {"inner": {"id": "inner", "in": [2, 1, 14, 14], "out": [2, 8, 14, 14]},
              "after": {"id": "after", "in": [2, 8, 14, 14]}}
    svg = render_svg(visible, by_id, group_of, tops, lay, shapes)
    ns = "{http://www.w3.org/2000/svg}"
    labels = [e.text or "" for e in ET.fromstring(svg).iter(f"{ns}text")
              if e.get("font-size") == str(S.FONT_DIM)]
    assert S.fmt_dims(shapes["inner"]["out"]) in labels
    assert "?" not in labels


# --------------------------------------------------------------------------
# MEDIUM — generated code compiles for any dataset path
# --------------------------------------------------------------------------

@pytest.mark.parametrize("path", [
    "C:\\data\\imgs\\",     # trailing backslash used to end the raw string
    "C:\\data\\imgs",
    "/home/me/imgs",
    "/tmp/a'b",
])
def test_exported_python_compiles_for_awkward_dataset_paths(path):
    nodes = [
        Node(id="in", type="input", params={"dataset": "imagefolder", "dataset_path": path,
                                            "num_classes": 2, "image_size": 28, "in_channels": 1}),
        Node(id="f", type="flatten", params={}),
        Node(id="fc", type="linear", params={"out_features": 2}),
        Node(id="out", type="output", params={}),
    ]
    edges = [Edge(id="e1", source="in", target="f"),
             Edge(id="e2", source="f", target="fc"),
             Edge(id="e3", source="fc", target="out")]
    code = generate_python(nodes, edges, 1)
    compile(code, "model.py", "exec")  # a raw literal used to end at a trailing \
    line = next(l for l in code.splitlines() if l.startswith("DATA_DIR"))
    literal = line.split("=", 1)[1].split("#", 1)[0].strip()
    assert ast.literal_eval(literal) == path  # the path survives verbatim


# --------------------------------------------------------------------------
# MEDIUM — training tasks are retained and the registries stay bounded
# --------------------------------------------------------------------------

def test_training_tasks_are_retained_and_jobs_are_capped():
    import trainer

    assert hasattr(trainer, "start_training")
    assert trainer.MAX_ACTIVE_JOBS >= 1 and trainer.MAX_RETAINED_JOBS >= 1

    saved = dict(trainer.jobs)
    try:
        trainer.jobs.clear()
        for i in range(trainer.MAX_RETAINED_JOBS + 5):
            jid = trainer.create_job({"nodes": [], "edges": []}, 1, "pt", "weights_only")
            trainer.jobs[jid]["status"] = "done"  # finished, so evictable
        assert len(trainer.jobs) <= trainer.MAX_RETAINED_JOBS
        assert set(trainer.subscribers) <= set(trainer.jobs)
    finally:
        trainer.jobs.clear()
        trainer.jobs.update(saved)


def test_active_job_count_tracks_queued_and_running():
    import trainer

    saved = dict(trainer.jobs)
    try:
        trainer.jobs.clear()
        jid = trainer.create_job({"nodes": [], "edges": []}, 1, "pt", "weights_only")
        assert trainer.active_job_count() == 1
        trainer.jobs[jid]["status"] = "done"
        assert trainer.active_job_count() == 0
    finally:
        trainer.jobs.clear()
        trainer.jobs.update(saved)
