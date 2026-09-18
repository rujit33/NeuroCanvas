import type { Edge, Node } from "reactflow";
import { KIND_META, canonKind } from "../graph";

export type DiagramFormat = "svg" | "png" | "drawio";

export interface DiagramPayloadNode {
  id: string;
  type: "ml" | "group";
  position: { x: number; y: number };
  parentId?: string;
  data: {
    kind: string;
    params: Record<string, unknown>;
    name?: string;
    color?: string;
    label?: string;
  };
}

export interface DiagramPayloadEdge {
  id: string;
  source: string;
  target: string;
}

export interface DiagramPayload {
  graph: { nodes: DiagramPayloadNode[]; edges: DiagramPayloadEdge[] };
  format: DiagramFormat;
}

/**
 * Build the researchify export body from master state. Unlike serialize()
 * (which strips group proxies for the engine), groups are preserved so the
 * figure keeps its hierarchy. Color/label are inlined from KIND_META.
 */
export function buildPayload(
  nodes: Node[],
  edges: Edge[],
  format: DiagramFormat,
): DiagramPayload {
  return {
    graph: {
      nodes: nodes.map((n) => {
        const parentId = (n as Node & { parentId?: string }).parentId ?? undefined;
        const pos = n.position ?? { x: 0, y: 0 };
        if (n.type === "group") {
          const name = ((n.data as { name?: unknown }).name as string) || "Group";
          return {
            id: n.id,
            type: "group" as const,
            position: { x: pos.x ?? 0, y: pos.y ?? 0 },
            parentId,
            data: {
              kind: "group",
              params: {},
              name,
              color: KIND_META.group.color,
              label: name,
            },
          };
        }
        const kind = ((n.data as { kind?: unknown }).kind as string) ?? "";
        const meta = KIND_META[canonKind(kind)];
        return {
          id: n.id,
          type: "ml" as const,
          position: { x: pos.x ?? 0, y: pos.y ?? 0 },
          parentId,
          data: {
            kind,
            params: ((n.data as { params?: Record<string, unknown> }).params) ?? {},
            color: meta?.color,
            // ponytail: canvas-style label, canonicalized via canonKind (App nameOf uses raw kind, so legacy cnn/classifier labels differ; render-only, backend canonicalizes data.kind).
            label: `${meta?.label ?? kind} (${n.id})`,
          },
        };
      }),
      edges: edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
    },
    format,
  };
}
