import { useCallback, useEffect, useRef, useState } from "react";
import type { Edge, Node } from "reactflow";
import { Icon } from "../components/Icon";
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
    <div className="overlay" onClick={onClose}>
      <div
        className="dialog"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Researchify diagram"
      >
        <div className="dialog-head">
          <Icon name="figure" size={15} />
          <h3>Researchify diagram</h3>
          <span className="spacer" />
          <button className="icon-only ghost" onClick={onClose} title="Close" aria-label="Close">
            <Icon name="close" size={14} />
          </button>
        </div>

        <div className="dialog-body">
          {status === "loading" && (
            <div className="skeleton" aria-busy="true" aria-live="polite">
              <div className="skeleton-stack">
                <div className="skeleton-block" />
                <div className="skeleton-link" />
                <div className="skeleton-block" />
                <div className="skeleton-link" />
                <div className="skeleton-block" />
              </div>
              <span className="skeleton-label">Rendering diagram…</span>
            </div>
          )}

          {status === "error" && (
            <>
              <div className="notice is-bad">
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
              <div className="empty">
                <Icon name="figure" size={20} />
                <span className="empty-title">Nothing to draw yet</span>
                <p>
                  The figure mirrors a graph the engine can trace. Fix the block above, then render
                  again.
                </p>
                <button onClick={() => void load()}>
                  <Icon name="retry" size={13} />
                  Retry
                </button>
              </div>
            </>
          )}

          {status === "done" && blobUrl && (
            <>
              <div className="diagram-frame">
                <img src={blobUrl} alt="Model diagram preview" />
              </div>
              <p className="muted small">
                A4, vector, with the traced tensor on every wire. The .drawio file opens in
                draw.io / diagrams.net as editable shapes.
              </p>
            </>
          )}

          {dlErr && (
            <div className="notice is-bad">
              <span title={dlErr}>{dlErr}</span>
              <button onClick={() => setDlErr("")} title="Dismiss" aria-label="Dismiss">
                <Icon name="close" size={12} />
              </button>
            </div>
          )}
        </div>

        <div className="dialog-foot">
          <button onClick={() => void download("svg")} disabled={busy || status !== "done"}>
            <Icon name="download" size={13} />
            Download SVG
          </button>
          <button onClick={() => void download("png")} disabled={busy || status !== "done"}>
            <Icon name="download" size={13} />
            Download PNG
          </button>
          <button onClick={() => void download("drawio")} disabled={busy || status === "loading"}>
            <Icon name="download" size={13} />
            Download draw.io
          </button>
          <span className="spacer" />
          <button onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
