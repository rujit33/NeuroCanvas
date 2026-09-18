"""One-level group expansion — pure functions, no FastAPI.

Only depth-1 (top-level) groups are expanded into boxes. Deeper groups
stay opaque: they render as a single block (portal stub) and any wire
touching a hidden node is remapped to that stub.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from researchify.schema import REdge, RNode


def is_group(n: RNode) -> bool:
    return (n.type or "") == "group"


def parent_map(nodes: List[RNode]) -> Dict[str, Optional[str]]:
    """id -> parentId, normalized so the result is always a forest.

    Dangling parentIds become None. So do cyclic ones: `parentId` is
    client-supplied (the view's v1 JSON never validates it), and every consumer
    here walks ancestors, so a cycle would otherwise spin forever. A node that
    lies *on* a cycle is treated as a root; nodes merely pointing into one keep
    their parent, because the cycle is broken at its own members.
    """
    ids = {n.id for n in nodes}
    raw = {n.id: (n.parentId if n.parentId in ids else None) for n in nodes}
    out: Dict[str, Optional[str]] = {}
    for nid in raw:
        cur, seen, on_cycle = raw[nid], {nid}, False
        while cur is not None:
            if cur == nid:
                on_cycle = True
                break
            if cur in seen:
                break  # cycle further up; broken when that node is processed
            seen.add(cur)
            cur = raw[cur]
        out[nid] = None if on_cycle else raw[nid]
    return out


def top_level_groups(nodes: List[RNode], parents: Dict[str, Optional[str]]) -> List[str]:
    """Groups whose parent is not itself a group — these are the expanded boxes."""
    by_id = {n.id: n for n in nodes}
    out = []
    for n in nodes:
        if not is_group(n):
            continue
        p = parents.get(n.id)
        if p is None or not is_group(by_id[p]):
            out.append(n.id)
    return out


def _nearest_collapsed(nid: str, by_id: Dict[str, RNode],
                       parents: Dict[str, Optional[str]], tops: set) -> Optional[str]:
    """Nearest proper ancestor that is a non-top-level group (hides nid), if any."""
    cur, seen = parents.get(nid), {nid}
    while cur is not None and cur not in seen:
        if is_group(by_id[cur]) and cur not in tops:
            return cur
        seen.add(cur)
        cur = parents.get(cur)
    return None


def _enclosing_top(nid: str, by_id: Dict[str, RNode],
                   parents: Dict[str, Optional[str]], tops: set) -> Optional[str]:
    """Nearest ancestor that is an expanded top-level group, if any."""
    cur, seen = parents.get(nid), {nid}
    while cur is not None and cur not in seen:
        if cur in tops:
            return cur
        seen.add(cur)
        cur = parents.get(cur)
    return None


def compute_visible(nodes: List[RNode]) -> Tuple[List[str], Dict[str, Optional[str]], List[str]]:
    """Return (visible ids in input order, group_of, expanded top-level group ids).

    Visible = root/top-level ml blocks + nested groups with no collapsed
    ancestor (rendered opaque). Expanded top-level groups are boxes, not blocks.
    group_of maps each visible id to its enclosing top-level group (or None).
    """
    by_id = {n.id: n for n in nodes}
    parents = parent_map(nodes)
    tops = set(top_level_groups(nodes, parents))
    visible: List[str] = []
    group_of: Dict[str, Optional[str]] = {}
    for n in nodes:
        if is_group(n):
            if n.id in tops:
                continue
            if _nearest_collapsed(n.id, by_id, parents, tops) is not None:
                continue
            visible.append(n.id)
            group_of[n.id] = _enclosing_top(n.id, by_id, parents, tops)
        else:
            if _nearest_collapsed(n.id, by_id, parents, tops) is not None:
                continue
            visible.append(n.id)
            group_of[n.id] = _enclosing_top(n.id, by_id, parents, tops)
    return visible, group_of, [t for t in (n.id for n in nodes) if t in tops]


def visible_ancestor_at_depth1(nid: str, parents: Dict[str, Optional[str]],
                               visible: set) -> Optional[str]:
    """Walk up from nid to its visible representative (itself, or the opaque
    nested group hiding it). None when nid is unknown or hidden with no stub."""
    cur: Optional[str] = nid
    seen = set()
    while cur is not None and cur not in seen:
        if cur in visible:
            return cur
        seen.add(cur)
        cur = parents.get(cur)
    return None


def remap_edges_with_origins(
    edges: List[REdge], parents: Dict[str, Optional[str]], visible: set
) -> List[Tuple[str, str, str, str]]:
    """Remap wires onto visible representatives, keeping the original endpoints.

    Returns (visible_source, visible_target, original_source, original_target).
    The originals matter for shape labels: remapping only changes which box the
    arrow touches, never the tensor on the wire, so the label must still be
    looked up against the block that actually produced it.
    Drops dangling wires, remap self-edges (both ends hidden in the same stub),
    and duplicates.
    """
    out: List[Tuple[str, str, str, str]] = []
    seen = set()
    for e in edges:
        rs = visible_ancestor_at_depth1(e.source, parents, visible)
        rt = visible_ancestor_at_depth1(e.target, parents, visible)
        if rs is None or rt is None or rs == rt or (rs, rt) in seen:
            continue
        seen.add((rs, rt))
        out.append((rs, rt, e.source, e.target))
    return out


def remapped_edges(edges: List[REdge], parents: Dict[str, Optional[str]],
                   visible: set) -> List[Tuple[str, str]]:
    """Remap wires onto visible representatives; drop dangling wires,
    remap self-edges (both ends hidden in the same stub), and duplicates."""
    return [(rs, rt) for rs, rt, _, _ in remap_edges_with_origins(edges, parents, visible)]
