import type { Edge, Node } from "reactflow";
import { API, httpError } from "../api";
import { buildPayload, type DiagramFormat } from "./buildPayload";

/**
 * POST the figure payload; Blob bytes on 200, structured throw
 * with err.payload on 400 — the same envelope helper postJSON uses.
 */
export async function fetchDiagram(
  nodes: Node[],
  edges: Edge[],
  format: DiagramFormat,
): Promise<Blob> {
  const res = await fetch(`${API}/api/researchify/export`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(buildPayload(nodes, edges, format)),
  });
  // ponytail: httpError keeps the structured detail on err.payload so callers
  // can revealNode(), and never surfaces a JSON.parse error to the user.
  if (!res.ok) throw await httpError(res);
  return res.blob();
}

/**
 * Rasterize an SVG blob to PNG client-side (the backend PNG branch needs
 * cairosvg, so PNG never hits the network). White fill first, A4-ish
 * 794x1123 canvas times scale. No new packages.
 */
export function svgBlobToPng(svgBlob: Blob, scale = 2.5): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(svgBlob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      try {
        const w = Math.round(794 * scale);
        const h = Math.round(1123 * scale);
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          reject(new Error("Canvas 2D not available"));
          return;
        }
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        canvas.toBlob((b) => {
          if (b) resolve(b);
          else reject(new Error("PNG rasterize failed"));
        }, "image/png");
      } catch (e) {
        reject(e);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not load diagram SVG for PNG export"));
    };
    img.src = url;
  });
}
