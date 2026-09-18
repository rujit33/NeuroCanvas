"""Rank assignment follows engine topo order; rank maps to vertical position."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from researchify import layout as LO
from researchify.schema import RNode


def N(nid, x=0, y=0):
    return RNode(id=nid, type="ml", position={"x": x, "y": y}, data={"kind": "linear"})


def test_chain_ranks_map_to_y():
    by_id = {v: N(v) for v in ("in", "c1", "out")}
    lay = LO.layout_visible(["in", "c1", "out"], [("in", "c1"), ("c1", "out")],
                            by_id, {v: None for v in by_id}, [])
    assert lay["order"] == ["in", "c1", "out"]
    assert [lay["ranks"][v] for v in ("in", "c1", "out")] == [0, 1, 2]
    ys = [lay["pos"][v][1] for v in lay["order"]]
    assert ys == sorted(ys)  # rank increases downward


def test_diamond_same_rank_shares_y():
    ids = ("a", "b", "c", "d")
    by_id = {v: N(v) for v in ids}
    pairs = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    lay = LO.layout_visible(list(ids), pairs, by_id, {v: None for v in ids}, [])
    assert lay["ranks"] == {"a": 0, "b": 1, "c": 1, "d": 2}
    assert lay["pos"]["b"][1] == lay["pos"]["c"][1]  # same rank shares y
    assert lay["pos"]["b"][0] != lay["pos"]["c"][0]  # peers differ in x


def test_group_children_share_rank_sub_layout():
    by_id = {v: N(v) for v in ("g1", "g2")}
    group_of = {"g1": "g", "g2": "g"}
    lay = LO.layout_visible(["g1", "g2"], [("g1", "g2")], by_id, group_of, ["g"])
    assert "g" in lay["boxes"]
    assert lay["ranks"] == {"g1": 0, "g2": 1}
    assert lay["pos"]["g2"][1] > lay["pos"]["g1"][1]  # top-down within the box
    x0, y0, w, h = lay["boxes"]["g"]
    assert x0 < min(lay["pos"][v][0] for v in ("g1", "g2"))
    assert x0 + w > max(lay["pos"][v][0] for v in ("g1", "g2"))


def test_grid_fallback_reading_order():
    kids = [f"k{i}" for i in range(4)]
    by_id = {"k0": N("k0", x=30), "k1": N("k1", x=0),
             "k2": N("k2", x=10), "k3": N("k3", x=20)}
    group_of = {v: "g" for v in kids}
    lay = LO.layout_visible(kids, [], by_id, group_of, ["g"])
    assert "g" in lay["boxes"]
    xs = sorted({lay["pos"][v][0] for v in kids})
    ys = sorted({lay["pos"][v][1] for v in kids})
    assert len(xs) == 2 and len(ys) == 2  # ceil(sqrt(4)) grid
    row0 = sorted(v for v in kids if lay["pos"][v][1] == ys[0])
    assert row0 == ["k1", "k2"]  # canvas x-order fills left-to-right


def test_narrow_row_centered_in_diagram():
    from researchify import style as S
    by_id = {v: N(v) for v in ("a", "b", "c")}
    lay = LO.layout_visible(["a", "b", "c"], [("a", "b"), ("a", "c")],
                            by_id, {v: None for v in by_id}, [])
    wide = 2 * S.BLOCK_W + S.PEER_GAP  # peer row sets the diagram width
    assert lay["pos"]["a"][0] == S.MARGIN + (wide - S.BLOCK_W) / 2
    assert lay["pos"]["b"][0] == S.MARGIN  # widest row starts at the margin


def _rects(lay):
    from researchify import style as S
    rs = {v: (x, y, x + S.BLOCK_W, y + S.BLOCK_H) for v, (x, y) in lay["pos"].items()}
    rs.update({t: (x, y, x + w, y + h) for t, (x, y, w, h) in lay["boxes"].items()})
    return rs


def _overlaps(r1, r2):
    return not (r1[2] <= r2[0] or r2[2] <= r1[0] or r1[3] <= r2[1] or r2[3] <= r1[1])


def test_no_overlap_wide_group_row():
    by_id = {v: N(v) for v in ("in", "ext", "a", "b")}
    group_of = {"in": None, "ext": None, "a": "g", "b": "g"}
    lay = LO.layout_visible(["in", "ext", "a", "b"],
                            [("in", "a"), ("in", "ext"), ("a", "b")],
                            by_id, group_of, ["g"])
    rs = _rects(lay)
    assert "g" in lay["boxes"]
    assert _overlaps(rs["g"], rs["g"])  # sanity: helper detects real overlap
    # input box is disjoint from every other box (reported symptom)
    for v, r in rs.items():
        if v != "in":
            assert not _overlaps(rs["in"], r), f"input overlaps {v}"
    # group box disjoint from root blocks and sibling boxes
    for v in ("ext",):
        assert not _overlaps(rs["g"], rs[v]), f"group overlaps {v}"
    # kids sit inside their own box and are pairwise disjoint
    gx0, gy0, gx1, gy1 = rs["g"]
    for v in ("a", "b"):
        x0, y0, x1, y1 = rs[v]
        assert gx0 <= x0 and gy0 <= y0 and x1 <= gx1 and y1 <= gy1
    assert not _overlaps(rs["a"], rs["b"])
