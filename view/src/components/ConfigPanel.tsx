import { useEffect, useState } from "react";
import type { Node } from "reactflow";
import { API, httpError } from "../api";
import { FIELDS, KIND_META, canonKind, type WireInfo } from "../graph";

interface Props {
  node: Node | null;
  wires: WireInfo[];
  onDeleteWire: (id: string) => void;
  onChange: (id: string, params: Record<string, string | number>) => void;
  onDelete: (id: string) => void;
  onRename: (id: string, name: string) => void;
  onOpen: (id: string) => void;
  onUngroup: (id: string) => void;
  selectedCount?: number;
  onDeleteSelected?: () => void;
  /** Same status banner the toolbar uses — the panel must not pop alert()s. */
  onNotice?: (msg: string) => void;
}

function WiresSection({ wires, onDeleteWire }: { wires: WireInfo[]; onDeleteWire: (id: string) => void }) {
  if (wires.length === 0) return null;
  return (
    <div className="wires">
      <h3>⌁ Selected wire{wires.length === 1 ? "" : "s"}</h3>
      {wires.map((w) => (
        <div key={w.id} className="wire-row" title={`${w.source} → ${w.target}`}>
          <span className="wire-label">{w.sourceName} → {w.targetName}</span>
          <button className="danger wire-del" onClick={() => onDeleteWire(w.id)} title="Delete this wire">
            ×
          </button>
        </div>
      ))}
      <p className="muted">Tip: the Delete key removes selected wires too.</p>
    </div>
  );
}

function DatasetPathField({ value, hint, onChange }: { value: string; hint?: string; onChange: (v: string) => void }) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open ]);
  return (
    <div className="field">
      <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
        File path
        <button
          type="button"
          aria-label="File path help"
          title="About the image folder path"
          onClick={() => setOpen(true)}
          style={{ width: 18, height: 18, minWidth: 18, marginBottom: 0, padding: 0, fontSize: 12, lineHeight: 1, borderRadius: "50%" }}
        >
          ?
        </button>
      </span>
      <input
        type="text"
        value={value}
        placeholder="e.g. /test"
        onChange={(e) => onChange(e.target.value)}
      />
      {hint && <small>{hint}</small>}
      {open && (
        <div
          onClick={() => setOpen(false)}
          style={{ position: "fixed", inset: 0, zIndex: 50, background: "rgba(0,0,0,0.5)", display: "flex", alignItems: "center", justifyContent: "center", padding: 16 }}
        >
          <div
            className="hint"
            role="dialog"
            aria-label="Image folder path"
            onClick={(e) => e.stopPropagation()}
            style={{ position: "relative", maxWidth: 400, width: "100%", marginTop: 0, padding: 16 }}
          >
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close"
              style={{ position: "absolute", top: 8, right: 8, width: "auto", marginBottom: 0, padding: "0 8px" }}
            >
              ×
            </button>
            <b>Image folder path</b>
            <p style={{ margin: "8px 0" }}>
              Enter your local or server folder path here. A placeholder like <code>/test</code> is
              fine — it gets embedded as DATA_DIR in the exported code, so change it to point at
              your real folder.
            </p>
            <p style={{ margin: "8px 0" }}>
              Accepted image files: .png, .jpg, .jpeg, .bmp, .webp (loaded with PIL / ImageFolder).
            </p>
            <p style={{ margin: "8px 0 4px" }}>Expected folder structure:</p>
            <pre style={{ margin: "4px 0", fontSize: 11.5, whiteSpace: "pre-wrap" }}>
{`main-folder/
  train/ classA/ classB/ ... classN/
  val/ classA/ classB/ ... classN/`}
            </pre>
            <p style={{ margin: "8px 0" }}>
              OR flat fallback: <code>main-folder/classA/classB</code> (auto 80/20 split).
            </p>
            <p style={{ margin: "8px 0 0" }}>
              How it works: ImageFolder auto-labels images from subfolder names. If train/ and
              val/ folders exist they are used directly. A zip upload must have the same layout
              and fills this path automatically.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ConfigPanel({ node, wires, onDeleteWire, onChange, onDelete, onRename, onOpen, onUngroup, selectedCount, onDeleteSelected, onNotice }: Props) {
  if (!node) {
    return (
      <aside className="panel">
        {selectedCount != null && selectedCount > 1 && onDeleteSelected && (
          <button className="danger" onClick={onDeleteSelected}>Delete {selectedCount} blocks</button>
        )}
        <WiresSection wires={wires} onDeleteWire={onDeleteWire} />
        <h3>Inspector</h3>
        <p className="muted">Select a block to edit it — or click a wire to remove it. Drag new blocks from the palette and wire them freely.</p>
        <div className="hint">
          <b>Grouping:</b> Shift+click or box-select blocks, then ⧉ Group. The group shows as one tidy card —
          double-click to open it, rename it here, nest groups inside groups.
        </div>
      </aside>
    );
  }

  if (node.type === "group") {
    const name = (node.data.name as string) || "Group";
    const count = (node.data.count as number) ?? 0;
    return (
      <aside className="panel">
        {selectedCount != null && selectedCount > 1 && onDeleteSelected && (
          <button className="danger" onClick={onDeleteSelected}>Delete {selectedCount} blocks</button>
        )}
        <WiresSection wires={wires} onDeleteWire={onDeleteWire} />
        <h3 style={{ color: "#e879f9" }}>🗂 Group</h3>
        <label className="field">
          <span>Name this group however you like</span>
          <input type="text" value={name} onChange={(e) => onRename(node.id, e.target.value)} />
        </label>
        <p className="muted">{count} block{count === 1 ? "" : "s"} inside.</p>
        <button className="primary-btn" onClick={() => onOpen(node.id)}>Open group →</button>
        <button onClick={() => onUngroup(node.id)}>Ungroup (keep blocks)</button>
        <button className="danger" onClick={() => onDelete(node.id)}>Delete group + contents</button>
      </aside>
    );
  }

  const kind = canonKind((node.data as { kind: string }).kind);
  const params = (node.data as { params: Record<string, string | number> }).params ?? {};
  const meta = KIND_META[kind] ?? { label: kind, color: "#fff", desc: "" };

  const set = (key: string, raw: string, fkind: string) => {
    let v: string | number = raw;
    if (fkind === "number") {
      // keep "" and garbage as-is: the engine reports "must be an integer
      // (got ...)" rather than silently substituting a default or NaN
      const n = Number(raw);
      v = raw.trim() === "" || !Number.isFinite(n) ? raw : n;
    }
    onChange(node.id, { ...params, [key]: v });
  };

  const uploadZip = async (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch(`${API}/api/upload`, { method: "POST", body: fd });
      if (!res.ok) throw await httpError(res);
      const j = await res.json();
      onChange(node.id, { ...params, dataset: "imagefolder", dataset_path: j.path });
      onNotice?.(`Uploaded ${file.name} → ${j.path}`);
    } catch (e) {
      onNotice?.(`Upload failed: ${(e as Error).message}`);
    }
  };

  const fields = FIELDS[kind] ?? [];

  return (
    <aside className="panel">
      {selectedCount != null && selectedCount > 1 && onDeleteSelected && (
        <button className="danger" onClick={onDeleteSelected}>Delete {selectedCount} blocks</button>
      )}
      <WiresSection wires={wires} onDeleteWire={onDeleteWire} />
      <h3 style={{ color: meta.color }}>{meta.label} block</h3>
      {fields.length === 0 && <p className="muted">No parameters — just wire it in.</p>}
      {fields
        .filter((f) => {
          if (kind !== "input") return true;
          if (f.key === "dataset_path") return false;
          if (f.key === "num_classes" && String(params.dataset ?? "") !== "imagefolder") return false;
          return true;
        })
        .map((f) => (
        <label key={f.key} className="field">
          <span>{f.label}</span>
          {f.kind === "select" ? (
            <select value={String(params[f.key] ?? "")} onChange={(e) => set(f.key, e.target.value, "text")}>
              {f.options!.map((o) => (
                <option key={o} value={o}>{o}</option>
              ))}
            </select>
          ) : (
            <input
              type={f.kind === "number" ? "number" : "text"}
              step={f.step}
              value={String(params[f.key] ?? "")}
              placeholder={f.hint}
              onChange={(e) => set(f.key, e.target.value, f.kind)}
            />
          )}
          {f.hint && <small>{f.hint}</small>}
        </label>
      ))}
      {kind === "input" && String(params.dataset ?? "") === "imagefolder" && (
        <>
          <DatasetPathField
            value={String(params.dataset_path ?? "")}
            hint={fields.find((f) => f.key === "dataset_path")?.hint}
            onChange={(v) => set("dataset_path", v, "text")}
          />
          <label className="field">
            <span>Upload dataset zip</span>
            <input
              type="file"
              accept=".zip"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) uploadZip(f);
              }}
            />
            <small>zip with train/val/class folders (same layout as above) → fills path</small>
          </label>
        </>
      )}
      <button className="danger" onClick={() => onDelete(node.id)}>Delete block</button>
    </aside>
  );
}
