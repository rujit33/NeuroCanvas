"""One-level expansion: worked example, deep nesting, portal remap, self-edge drop."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from researchify import hierarchy as H
from researchify.schema import REdge, RNode


def N(nid, type="ml", parent=None, **data):
    return RNode(id=nid, type=type, parentId=parent, data={"kind": "linear", **data})


def E(a, b, eid=""):
    return REdge(id=eid, source=a, target=b)


def worked_example():
    return [
        N("larger_block", "group"),
        N("block_a", parent="larger_block"),
        N("block_b", parent="larger_block"),
        N("block_c", "group", parent="larger_block"),
        N("block_c.1", parent="block_c"),
    ]


def test_worked_example_one_outer_box():
    nodes = worked_example()
    visible, group_of, tops = H.compute_visible(nodes)
    assert tops == ["larger_block"]
    assert visible == ["block_a", "block_b", "block_c"]  # block_c.1 hidden in opaque block_c
    assert all(group_of[v] == "larger_block" for v in visible)


def test_deep_nesting_stays_opaque():
    nodes = [N("g1", "group"), N("g2", "group", parent="g1"),
             N("g3", "group", parent="g2"), N("m", parent="g3")]
    visible, group_of, tops = H.compute_visible(nodes)
    assert tops == ["g1"]
    assert visible == ["g2"]
    assert group_of == {"g2": "g1"}


def test_portal_edge_remap():
    nodes = [N("top", "group"), N("g", "group", parent="top"),
             N("inner", parent="g"), N("out")]
    parents = H.parent_map(nodes)
    visible, _, _ = H.compute_visible(nodes)
    assert visible == ["g", "out"]
    pairs = H.remapped_edges([E("inner", "out")], parents, set(visible))
    assert pairs == [("g", "out")]


def test_self_edge_drop():
    nodes = [N("a"), N("b")]
    parents = H.parent_map(nodes)
    vis = {"a", "b"}
    assert H.remapped_edges([E("a", "a"), E("a", "b"), E("a", "b")], parents, vis) == [("a", "b")]
    # remap self-edge: both ends hidden in the same stub
    nodes2 = [N("top", "group"), N("g", "group", parent="top"),
              N("i1", parent="g"), N("i2", parent="g")]
    parents2 = H.parent_map(nodes2)
    visible2, _, _ = H.compute_visible(nodes2)
    assert H.remapped_edges([E("i1", "i2")], parents2, set(visible2)) == []
