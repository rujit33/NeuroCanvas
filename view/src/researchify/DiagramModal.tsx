import { useCallback, useEffect, useRef, useState } from "react";
import type { Edge, Node } from "reactflow";
import { nodeIdFromMessage, type ValidateErrorInfo } from "../graph";
import { fetchDiagram, svgBlobToPng } from "./api";

interface Props {
  nodes: Node[];
  edges: Edge[];
  onClose: () => void;
  onRevealNode: (nodeId: string) => void;
}

export default function DiagramModal({ nodes, edges, onClose, onRevealNode }: Props) {
  const [status, setStatus] = useState<"loading" | "error" | "done">("loading");
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState("");
  const [errNodeId, setErrNodeId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dlErr, setDlErr] = useState("");
  const blobRef = useRef<Blob | null>(null);
  const urlRef = useRef<string | null>(null);

  const load = useCallback(async () => {
    setStatus("loading");
    setErrMsg("");
    setErrNodeId(null);
    try {
      const blob = await fetchDiagram(nodes, edges, "svg");
      blobRef.current = blob;
      const url = URL.createObjectURL(blob);
      urlRef.current = url;
      setBlobUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return url;
      });
      setStatus("done");
    } catch (e) {
      const msg = (e as Error).message;
      const payload = (e as Error & { payload?: unknown }).payload as
        | Record<string, unknown>
        | undefined;
      const errObj = payload?.error as
        | (ValidateErrorInfo & { error?: unknown })
        | undefined;
      const inner =
        errObj && typeof errObj === "object" && typeof errObj.error === "object"
          ? (errObj.error as ValidateErrorInfo)
          : errObj;
      // ValidationError.to_dict() fills every field, so absent context arrives
      // as "" — `??` would keep it. Fall through on empty strings too.
      const reason = inner?.reason || inner?.message || msg;
      const hint = inner?.hint ? ` — ${inner.hint}` : "";
      const nid = inner?.node_id ?? inner?.nodeId ?? nodeIdFromMessage(msg);
      setErrMsg(typeof reason === "string" ? `${reason}${hint}` : msg);
      setErrNodeId(typeof nid === "string" ? nid : null);
      setStatus("error");
    }
  }, [nodes, edges]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    return () => {
      if (blobRef.current) blobRef.current = null;
      if (urlRef.current) {
        URL.revokeObjectURL(urlRef.current);
        urlRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const download = async (kind: "svg" | "png" | "drawio") => {
    setBusy(true);
    setDlErr("");
    try {
      let blob: Blob;
      let filename: string;
      if (kind === "svg") {
        if (!blobRef.current) return;
        blob = blobRef.current;
        filename = "visualml-diagram.svg";
      } else if (kind === "png") {
        // ponytail: rasterize the cached SVG locally, backend PNG needs cairosvg.
        if (!blobRef.current) return;
        blob = await svgBlobToPng(blobRef.current);
        filename = "visualml-diagram.png";
      } else {
        blob = await fetchDiagram(nodes, edges, "drawio");
        filename = "visualml-diagram.drawio";
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      // without this the promise rejected silently and the button did nothing
      setDlErr(`${kind.toUpperCase()} download failed: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.6)",
        zIndex: 50,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 16,
      }}
      onClick={onClose}
    >
      <div
        className="panel"
        style={{
          maxWidth: 560,
          width: "100%",
          maxHeight: "85dvh",
          overflowY: "auto",
          border: "1px solid var(--border)",
          borderRadius: 10,
        }}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Researchify diagram"
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <h3 style={{ margin: 0 }}>🖼 Researchify diagram</h3>
          <span className="spacer" style={{ flex: 1 }} />
          <button onClick={onClose} title="Close" style={{ width: "auto" }}>
            ×
          </button>
        </div>
        {status === "loading" && <p className="muted">Rendering diagram…</p>}
        {status === "error" && (
          <>
            <div className="notice">
              <span title={errMsg}>{errMsg}</span>
              {errNodeId && (
                <button
                  onClick={() => {
                    onRevealNode(errNodeId);
                    onClose();
                  }}
                  title="Jump to the failing block"
                >
                  Reveal {errNodeId}
                </button>
              )}
            </div>
            <button onClick={() => void load()}>Retry</button>
          </>
        )}
        {status === "done" && blobUrl && (
          <>
            <img
              src={blobUrl}
              alt="Model diagram preview"
              style={{ width: "100%", height: "auto", borderRadius: 6 }}
            />
            <p className="muted" style={{ margin: "8px 0 0" }}>
              The .drawio download opens in draw.io / diagrams.net — same diagram as above.
            </p>
          </>
        )}
        {dlErr && (
          <div className="notice" style={{ marginTop: 10 }}>
            <span title={dlErr}>{dlErr}</span>
            <button onClick={() => setDlErr("")} title="Dismiss">
              ×
            </button>
          </div>
        )}
        <div style={{ display: "flex", gap: 6, marginTop: 10 }}>
          <button onClick={() => void download("svg")} disabled={busy || status !== "done"}>
            Download SVG
          </button>
          <button onClick={() => void download("png")} disabled={busy || status !== "done"}>
            Download PNG
          </button>
          <button onClick={() => void download("drawio")} disabled={busy || status === "loading"}>
            Download draw.io
          </button>
          <button onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
