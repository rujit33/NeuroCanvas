import type { JobState, ValidateShape } from "../graph";
import { fmtDims } from "../graph";
import { Icon } from "./Icon";

/**
 * Loss curve drawn by hand: gridlines, an area under the training trace, and
 * tabular axis labels. Two strokes only — amber for train, neutral dashed for
 * validation — so the chart matches the rest of the chassis.
 */
function Curve({ history }: { history: JobState["history"] }) {
  if (history.length === 0) {
    return (
      <div className="curve-empty">
        <Icon name="spark" size={16} />
        <span>
          Loss and accuracy plot here once a run starts. Validate first to confirm the graph
          compiles.
        </span>
      </div>
    );
  }
  const W = 560;
  const H = 168;
  const L = 38;
  const R = 12;
  const T = 16;
  const B = 26;

  const vals = history.flatMap((h) => [h.train_loss, h.val_loss]);
  const rawMax = Math.max(...vals);
  const rawMin = Math.min(...vals, 0);
  const max = rawMax > rawMin ? rawMax : rawMin + 1;
  const min = rawMin;

  const X = (i: number) => L + (i / Math.max(history.length - 1, 1)) * (W - L - R);
  const Y = (v: number) => H - B - ((v - min) / (max - min || 1)) * (H - T - B);

  const line = (pick: (h: JobState["history"][number]) => number) =>
    history.map((h, i) => `${i === 0 ? "M" : "L"}${X(i).toFixed(1)},${Y(pick(h)).toFixed(1)}`).join(" ");

  const area =
    `M${X(0).toFixed(1)},${(H - B).toFixed(1)} ` +
    history.map((h, i) => `L${X(i).toFixed(1)},${Y(h.train_loss).toFixed(1)}`).join(" ") +
    ` L${X(history.length - 1).toFixed(1)},${(H - B).toFixed(1)} Z`;

  const ticks = [0, 0.5, 1].map((t) => min + (max - min) * t);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="curve" role="img" aria-label="Training loss curve">
      <defs>
        <linearGradient id="vml-area" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#ffb02e" stopOpacity="0.20" />
          <stop offset="100%" stopColor="#ffb02e" stopOpacity="0" />
        </linearGradient>
      </defs>

      {ticks.map((v, i) => (
        <g key={i}>
          <line x1={L} y1={Y(v)} x2={W - R} y2={Y(v)} stroke="#212227" strokeWidth="1" />
          <text
            x={L - 7}
            y={Y(v) + 3.5}
            textAnchor="end"
            fill="#4a4d55"
            fontSize="9.5"
            fontFamily="IBM Plex Mono, monospace"
          >
            {v.toFixed(2)}
          </text>
        </g>
      ))}

      <path d={area} fill="url(#vml-area)" />
      <path d={line((h) => h.val_loss)} fill="none" stroke="#6b6f77" strokeWidth="1.5" strokeDasharray="4 3" />
      <path d={line((h) => h.train_loss)} fill="none" stroke="#ffb02e" strokeWidth="1.75" />
      {history.map((h, i) => (
        <circle key={i} cx={X(i)} cy={Y(h.train_loss)} r="2" fill="#0b0b0c" stroke="#ffb02e" strokeWidth="1.5" />
      ))}

      <line x1={L} y1={H - B} x2={W - R} y2={H - B} stroke="#2c2e34" strokeWidth="1" />
      {history.map((h, i) =>
        i === 0 || i === history.length - 1 || history.length <= 6 ? (
          <text
            key={`x${i}`}
            x={X(i)}
            y={H - B + 14}
            textAnchor="middle"
            fill="#4a4d55"
            fontSize="9.5"
            fontFamily="IBM Plex Mono, monospace"
          >
            {h.epoch}
          </text>
        ) : null,
      )}

      <g transform={`translate(${L}, ${T - 6})`}>
        <line x1="0" y1="-4" x2="14" y2="-4" stroke="#ffb02e" strokeWidth="1.75" />
        <text x="19" y="-1" fill="#6b6f77" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          TRAIN
        </text>
        <line x1="68" y1="-4" x2="82" y2="-4" stroke="#6b6f77" strokeWidth="1.5" strokeDasharray="4 3" />
        <text x="87" y="-1" fill="#6b6f77" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
          VALIDATION
        </text>
      </g>
    </svg>
  );
}

export interface ModelSummary {
  order: string[];
  params: number | null;
  shapes: ValidateShape[];
  config?: Record<string, unknown> | null;
  warnings: string[];
}

export default function LogsPanel({
  job,
  logs,
  open,
  onToggle,
  summary,
}: {
  job: JobState | null;
  logs: string[];
  open: boolean;
  onToggle: () => void;
  summary?: ModelSummary | null;
}) {
  return (
    <section className={`logs${open ? "" : " closed"}`}>
      <div
        className="logs-head"
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onToggle();
          }
        }}
        role="button"
        tabIndex={0}
        aria-expanded={open}
        title={open ? "Collapse" : "Expand"}
      >
        <span className="chev">{open ? "▾" : "▸"}</span>
        <h3>Training</h3>
        {job && (
          <span className={`badge ${job.status}`}>
            {job.status} {job.current_epoch}/{job.epochs}
          </span>
        )}
        {job?.params != null && <span className="muted small">{job.params} params</span>}
        {job?.dataset_info && (
          <span className="muted small">{String((job.dataset_info as { source?: string }).source)}</span>
        )}
        <span className="spacer" />
      </div>

      <div className="logs-body">
        <div className="logs-left">
          <Curve history={job?.history ?? []} />

          {job && job.history.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th>epoch</th>
                  <th>train</th>
                  <th>val</th>
                  <th>acc</th>
                </tr>
              </thead>
              <tbody>
                {job.history.slice(-8).map((h) => (
                  <tr key={h.epoch}>
                    <td>{h.epoch}</td>
                    <td>{h.train_loss}</td>
                    <td>{h.val_loss}</td>
                    <td>{h.val_acc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {summary ? (
            <div className="summary">
              <div className="summary-head">
                <b>Model Summary</b>
                <span className="muted small">{summary.order.join(" → ") || "—"}</span>
                {summary.params != null && <span className="chip">{summary.params} params</span>}
                {summary.config != null && (
                  <span className="muted small">
                    {String((summary.config as { dataset?: string }).dataset ?? "")}
                  </span>
                )}
              </div>
              <table>
                <thead>
                  <tr>
                    <th>block</th>
                    <th>in → out</th>
                    <th>params</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.shapes.map((s) => (
                    <tr key={s.id}>
                      <td>
                        {s.kind}({s.id})
                      </td>
                      <td>
                        {fmtDims(s.in) ?? "?"} → {fmtDims(s.out) ?? "?"}
                      </td>
                      <td>{typeof s.num_params === "number" ? s.num_params : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {summary.warnings.length > 0 && (
                <ul className="warns">
                  {summary.warnings.map((w, i) => (
                    <li key={i}>
                      <Icon name="info" size={12} />
                      <span>{w}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <div className="summary">
              <div className="summary-head">
                <b>Model Summary</b>
              </div>
              <div className="empty" style={{ marginTop: 10 }}>
                <Icon name="check" size={20} />
                <span className="empty-title">Not validated yet</span>
                <p>
                  Run Validate to trace the graph. Every block reports its input and output shape
                  and its parameter count here.
                </p>
              </div>
            </div>
          )}
        </div>

        {logs.length ? (
          <pre className="logs-pre">{logs.join("\n")}</pre>
        ) : (
          <pre className="logs-pre">
            <span className="skeleton-label">Run log</span>
            {"\n\n"}
            Training is disabled on the hosted demo: the free instance has 512 MB of RAM and no
            GPU.{"\n\n"}
            Clone the repository and run the engine locally to train, download checkpoints and
            stream this log live.
          </pre>
        )}
      </div>
    </section>
  );
}
