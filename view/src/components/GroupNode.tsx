import { Handle, Position, type NodeProps } from "reactflow";
import { KIND_META } from "../graph";
import { KindGlyph } from "./Icon";

export default function GroupNode({ data, selected }: NodeProps) {
  const name = (data.name as string) || "Group";
  const count = (data.count as number) ?? 0;
  return (
    <div
      className={`group-node${selected ? " sel" : ""}`}
      style={{ "--group-ink": KIND_META.group.color } as React.CSSProperties}
    >
      <Handle type="target" position={Position.Left} />
      <div className="group-node-head">
        <span className="group-node-folder">
          <KindGlyph kind="group" size={15} />
        </span>
        <div className="group-node-name">{name}</div>
      </div>
      <div className="group-node-sub">
        {count} block{count === 1 ? "" : "s"} · double-click to open
      </div>
      <Handle type="source" position={Position.Right} />
    </div>
  );
}
