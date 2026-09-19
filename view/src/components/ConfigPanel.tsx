import { useEffect, useState } from "react";
import type { Node } from "reactflow";
import { API, httpError } from "../api";
import { FIELDS, KIND_META, canonKind, type WireInfo } from "../graph";
import { Icon, KindGlyph } from "./Icon";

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

function PanelHead({
  eyebrow,
  title,
  kind,
  color,
}: {
  eyebrow: string;
  title: string;
  kind: string;
  color?: string;
}) {
  return (
    <div className="panel-head" style={{ "--kind": color } as React.CSSProperties}>
      <span className="panel-glyph">
        <KindGlyph kind={kind} size={14} />
      </span>
      <div style={{ minWidth: 0 }}>
        <span className="eyebrow">{eyebrow}</span>
        <h3>{title}</h3>
      </div>
    </div>
  );
}

function BulkDelete({
  selectedCount,
  onDeleteSelected,
}: {
  selectedCount?: number;
  onDeleteSelected?: () => void;
}) {
  if (selectedCount == null || selectedCount <= 1 || !onDeleteSelected) return null;
  return (
    <button className="danger" onClick={onDeleteSelected}>
      <Icon name="trash" size={13} />
      Delete {selectedCount} blocks
    </button>
  );
}

function WiresSection({
  wires,
  onDeleteWire,
}: {
  wires: WireInfo[];
  onDeleteWire: (id: string) => void;
}) {
  if (wires.length === 0) return null;
  return (
    <div className="wires">
      <h3>
        <Icon name="wire" size={12} />
        Selected wire{wires.length === 1 ? "" : "s"}
      </h3>
      {wires.map((w) => (
        <div key={w.id} className="wire-row" title={`${w.source} → ${w.target}`}>
          <span className="wire-label">
            {w.sourceName} → {w.targetName}
          </span>
          <button className="wire-del" onClick={() => onDeleteWire(w.id)} title="Delete this wire">
            <Icon name="close" size={12} />
          </button>
        </div>
      ))}
      <p className="muted">Tip: the Delete key removes selected wires too.</p>
    </div>
  );
}

function DatasetPathField({
  value,
  hint,
  onChange,
}: {
  value: string;
  hint?: string;
  onChange: (v: string) => void;
}) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
  return (
    <div className="field">
      <span className="field-row">
        File path
        <button
          type="button"
          className="wire-del"
          aria-label="File path help"
          title="About the image folder path"
          onClick={() => setOpen(true)}
        >
          <Icon name="help" size={12} />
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
        <div className="overlay" onClick={() => setOpen(false)}>
          <div
            className="dialog"
            role="dialog"
            aria-label="Image folder path"
            onClick={(e) => e.stopPropagation()}
            style={{ maxWidth: 420 }}
          >
            <div className="dialog-head">
              <Icon name="help" size={15} />
              <h3>Image folder path</h3>
              <span className="spacer" />
              <button
                type="button"
                className="icon-only ghost"
                onClick={() => setOpen(false)}
                aria-label="Close"
                title="Close"
              >
                <Icon name="close" size={14} />
              </button>
            </div>
            <div className="dialog-body">
              <p>
                Enter your local or server folder path here. A placeholder like <code>/test</code>{" "}
                is fine, it gets embedded as DATA_DIR in the exported code, so change it to point at
                your real folder.
              </p>
              <p>
                Accepted image files: .png, .jpg, .jpeg, .bmp, .webp (loaded with PIL / ImageFolder).
              </p>
              <div>
                <span className="eyebrow" style={{ display: "block", marginBottom: 6 }}>
                  Expected structure
                </span>
                <pre className="code-block">
{`main-folder/
  train/ classA/ classB/ ... classN/
  val/   classA/ classB/ ... classN/`}
                </pre>
              </div>
              <p>
                Or a flat fallback: <code>main-folder/classA/classB</code> with an automatic 80/20
                split.
              </p>
              <p>
                ImageFolder auto-labels images from subfolder names. If train/ and val/ exist they
                are used directly. A zip upload must have the same layout and fills this path
                automatically.
              </p>
            </div>
            <div className="dialog-foot">
              <span className="spacer" />
              <button type="button" onClick={() => setOpen(false)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ConfigPanel({
  node,
  wires,
  onDeleteWire,
  onChange,
  onDelete,
  onRename,
  onOpen,
  onUngroup,
  selectedCount,
  onDeleteSelected,
  onNotice,
}: Props) {
  /* ---------------- empty state ---------------- */
  if (!node) {
    return (
      <aside className="panel">
        <PanelHead eyebrow="Inspector" title="Nothing selected" kind="__none" />
        <div className="panel-body">
          <BulkDelete selectedCount={selectedCount} onDeleteSelected={onDeleteSelected} />
          <WiresSection wires={wires} onDeleteWire={onDeleteWire} />
          <div className="empty">
            <Icon name="spark" size={20} />
            <span className="empty-title">Pick a block or a wire</span>
            <p>
              Select a block to edit it, or click a wire to remove it. Drag new blocks from the
              palette and connect them freely.
            </p>
          </div>
          <div className="hint">
            <b>Grouping</b>
            Shift-click or box-select blocks, then Group. The group collapses to one card: open it
            with a double-click, rename it here, nest groups inside groups.
          </div>
        </div>
      </aside>
    );
  }

  /* ---------------- group ---------------- */
  if (node.type === "group") {
    const name = (node.data.name as string) || "Group";
    const count = (node.data.count as number) ?? 0;
    return (
      <aside className="panel">
        <PanelHead eyebrow="Sub-assembly" title="Group" kind="group" color={KIND_META.group.color} />
        <div className="panel-body">
          <BulkDelete selectedCount={selectedCount} onDeleteSelected={onDeleteSelected} />
          <WiresSection wires={wires} onDeleteWire={onDeleteWire} />
          <label className="field">
            <span>Name</span>
            <input type="text" value={name} onChange={(e) => onRename(node.id, e.target.value)} />
            <small>
              {count} block{count === 1 ? "" : "s"} inside
            </small>
          </label>
          <div className="panel-actions">
            <button className="primary-btn" onClick={() => onOpen(node.id)}>
              <Icon name="enter" size={13} />
              Open group
            </button>
            <button onClick={() => onUngroup(node.id)}>
              <Icon name="ungroup" size={13} />
              Ungroup (keep blocks)
            </button>
            <button className="danger" onClick={() => onDelete(node.id)}>
              <Icon name="trash" size={13} />
              Delete group + contents
            </button>
          </div>
        </div>
      </aside>
    );
  }

  /* ---------------- block ---------------- */
  const kind = canonKind((node.data as { kind: string }).kind);
  const params = (node.data as { params: Record<string, string | number> }).params ?? {};
  const meta = KIND_META[kind] ?? { label: kind, color: "#6b6f77", desc: "" };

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
      <PanelHead eyebrow={`${meta.label} block`} title={node.id} kind={kind} color={meta.color} />
      <div className="panel-body">
        <BulkDelete selectedCount={selectedCount} onDeleteSelected={onDeleteSelected} />
        <WiresSection wires={wires} onDeleteWire={onDeleteWire} />

        {fields.length === 0 && (
          <div className="empty">
            <KindGlyph kind={kind} size={20} />
            <span className="empty-title">No parameters</span>
            <p>{meta.desc}. Just wire it in and the shapes follow.</p>
          </div>
        )}

        {fields
          .filter((f) => {
            if (kind !== "input") return true;
            if (f.key === "dataset_path") return false;
            if (f.key === "num_classes" && String(params.dataset ?? "") !== "imagefolder")
              return false;
            return true;
          })
          .map((f) => (
            <label key={f.key} className="field">
              <span>{f.label}</span>
              {f.kind === "select" ? (
                <select
                  value={String(params[f.key] ?? "")}
                  onChange={(e) => set(f.key, e.target.value, "text")}
                >
                  {f.options!.map((o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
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
              <small>zip with train/val/class folders (same layout as above) fills the path</small>
            </label>
          </>
        )}

        <div className="panel-actions">
          <button className="danger" onClick={() => onDelete(node.id)}>
            <Icon name="trash" size={13} />
            Delete block
          </button>
        </div>
      </div>
    </aside>
  );
}
