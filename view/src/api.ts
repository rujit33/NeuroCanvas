import type { Edge, Node } from "reactflow";

export const API = (import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
export const WS = import.meta.env.VITE_WS_URL ?? API.replace(/^http/, "ws");

export function serialize(nodes: Node[], edges: Edge[]) {
  // Group proxies are view-only; the engine sees the flat block graph.
  const blocks = nodes.filter((n) => n.type !== "group");
  return {
    nodes: blocks.map((n) => ({
      id: n.id,
      type: (n.data as { kind: string }).kind,
      params: (n.data as { params: Record<string, unknown> }).params ?? {},
    })),
    edges: edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
  };
}

/**
 * Turn a non-2xx response body into an Error.
 *
 * A JSON body keeps its structured payload on `err.payload` so callers can
 * read stage/node_id/hint; anything else (a proxy's HTML 502, an empty body)
 * becomes a plain message. Never leaks a JSON.parse SyntaxError to the user.
 */
export async function httpError(res: Response): Promise<Error> {
  const txt = await res.text();
  let parsed: unknown;
  try {
    parsed = JSON.parse(txt);
  } catch {
    parsed = undefined;
  }
  if (parsed && typeof parsed === "object") {
    const d = (parsed as { detail?: unknown }).detail ?? txt;
    const err = new Error(typeof d === "string" ? d : JSON.stringify(d));
    (err as Error & { payload?: unknown }).payload = parsed;
    return err;
  }
  return new Error(txt.trim() || `HTTP ${res.status} ${res.statusText}`.trim());
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw await httpError(res);
  return res.json() as Promise<T>;
}

export function downloadText(filename: string, text: string, mime = "application/json") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export async function downloadBlob(path: string, body: unknown, filename: string) {
  const res = await fetch(`${API}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw await httpError(res);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
