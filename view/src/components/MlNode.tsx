import { Handle, Position, type NodeProps } from "reactflow";
import { KIND_META, canonKind } from "../graph";
import { KindGlyph } from "./Icon";

export default function MlNode({ data, selected }: NodeProps) {
  const kind = canonKind(data.kind as string);
  const meta = KIND_META[kind] ?? KIND_META.linear;
  const params = data.params as Record<string, string | number>;
  const keys = Object.keys(params ?? {}).slice(0, 3);
  const summary = keys.map((k) => `${k}=${params[k]}`).join("  ") || "no params";
  const shape = typeof data.shape === "string" ? data.shape : null;
  return (
    <div
      className={`ml-node${selected ? " sel" : ""}`}
      style={{ "--kind": meta.color } as React.CSSProperties}
    >
      <Handle type="target" position={Position.Left} />
      <div className="ml-node-head">
        <span className="ml-node-glyph">
          <KindGlyph kind={kind} size={15} />
        </span>
        <div className="ml-node-title">{meta.label}</div>
        {shape && (
          <div className="ml-node-shape" title={`in -> out: ${shape}`}>
            {shape}
          </div>
        )}
      </div>
      <div className="ml-node-desc">{meta.desc}</div>
      <div className="ml-node-params">{summary}</div>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}
