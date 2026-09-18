"""Researchify export request schema (v1)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Position(BaseModel):
    model_config = ConfigDict(extra="ignore")

    x: float = 0.0
    y: float = 0.0


class RNodeData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    name: Optional[str] = None
    color: Optional[str] = None
    label: Optional[str] = None


class RNode(BaseModel):
    """Frontend node: type is ml | group; everything outside the contract is ignored."""

    model_config = ConfigDict(extra="ignore")

    id: str
    type: str = "ml"
    position: Position = Field(default_factory=Position)
    parentId: Optional[str] = None
    data: RNodeData = Field(default_factory=RNodeData)


class REdge(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = ""
    source: str
    target: str


class RGraph(BaseModel):
    model_config = ConfigDict(extra="ignore")

    nodes: List[RNode] = Field(default_factory=list)
    edges: List[REdge] = Field(default_factory=list)


class ExportBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    graph: RGraph
    format: Literal["svg", "png", "drawio"] = "svg"
