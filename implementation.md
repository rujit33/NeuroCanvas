# VisualML — Implementation Report

**Audience:** engineers joining, reviewing or extending this codebase.
**Revision:** 1.1 · 2026-09-18
**Covers:** repository structure, runtime topology, data contracts, every module's
implementation, end-to-end data flows, the verification suite, and known limits.

---

## 1. System overview

VisualML is a two-process web application that turns a wired block diagram into a real
PyTorch model.

| Process | Path | Stack | Responsibility |
|---|---|---|---|
| **view** | [view/](view/) | React 19, ReactFlow 11, Vite 8, TypeScript 6 | Canvas authoring, inspector, export/import UI. Holds no ML logic. |
| **engine** | [engine/](engine/) | FastAPI, Pydantic v2, PyTorch 2, NumPy, Pillow | Validation, shape tracing, training, code generation, figure rendering. |

The split is strict and deliberate:

- **The view never computes a tensor shape.** Every dimension it displays — the `16x28x28`
  badge on a card, the `in → out` column in the Model Summary, the `1568` on a figure's
  arrow — comes from the engine's dry-run trace.
- **The engine never sees a group.** Groups are a view-only organisational device; the view
  flattens them out of the payload before it posts (§4.2).

The one exception is the Researchify figure export, which deliberately sends groups so the
figure can keep the author's hierarchy — and which the engine strips again, in Python, before
validating (§7.5).

---

## 2. Repository layout

```
visualML/
├── engine/                       FastAPI + PyTorch backend
│   ├── main.py                   REST + WebSocket surface, CORS, router mount
│   ├── api_errors.py             the shared 400 envelope for ValidationError
│   ├── graph.py                  Node/Edge/Graph schema, ValidationError, stages 1–4
│   ├── model_builder.py          GraphExecutor, build_model, validate_pipeline
│   ├── datasets.py               synthetic / mnist / imagefolder loaders, class-count resolution
│   ├── trainer.py                background jobs, WebSocket fan-out, checkpoint writing
│   ├── exporter.py               standalone .py / .ipynb code generation
│   ├── researchify/              figure-export plugin (self-contained)
│   │   ├── schema.py             request models (extra="ignore")
│   │   ├── hierarchy.py          depth-1 group expansion + edge remapping
│   │   ├── layout.py             rank layout over the visible graph
│   │   ├── style.py              every magic number for the renderer
│   │   ├── render_svg.py         SVG string builder (fit-to-A4)
│   │   ├── render_drawio.py      mxfile (draw.io) builder, pure stdlib
│   │   ├── convert.py            SVG → PNG via optional cairosvg
│   │   ├── router.py             POST /api/researchify/export
│   │   └── tests/                19 pytest cases for the plugin
│   └── requirements.txt
├── view/
│   ├── src/
│   │   ├── App.tsx               studio shell: state, scopes, groups, all toolbar actions
│   │   ├── graph.ts              KIND_META, PALETTE, defaultParams, FIELDS, shared types
│   │   ├── api.ts                API/WS base URLs, serialize(), postJSON, download helpers
│   │   ├── App.css               the whole visual language (dark studio theme)
│   │   ├── components/           MlNode, GroupNode, ConfigPanel, LogsPanel
│   │   └── researchify/          buildPayload, api (fetch + client rasteriser), DiagramModal
│   ├── .env.development          VITE_API_URL=http://127.0.0.1:8001
│   └── .env.production           VITE_API_URL=https://neurocanvas.onrender.com
├── tests/
│   ├── test_validate_stages.py   30 engine pipeline / round-trip / export tests
│   ├── test_hardening.py         34 regression locks for the fixes in §10.2
│   └── e2e/                      Playwright browser suite (see §9)
└── previews/                     screenshots used by the README
```

---

## 3. Runtime topology and configuration

### 3.1 Ports

| Concern | Value | Source |
|---|---|---|
| Engine, local dev | `8001` | [.vscode/tasks.json](.vscode/tasks.json), `engine/main.py::__main__` |
| Engine, library default | `8000` | `api.ts` fallback when `VITE_API_URL` is unset |
| View, local dev | `5173` | Vite default |
| Engine, production | Render | `.env.production` |

The e2e suite runs its own pair on `8099` / `5199` (§9.2) so a developer's servers are never
disturbed.

### 3.2 Environment variables

| Variable | Side | Effect |
|---|---|---|
| `VITE_API_URL` | view | Base URL for every REST call; trailing slash stripped in [api.ts](view/src/api.ts). |
| `VITE_WS_URL` | view | WebSocket base; defaults to `VITE_API_URL` with `http` → `ws`. |
| `ALLOWED_ORIGINS` | engine | Comma-separated CORS allowlist. Defaults to the Vercel frontend plus `localhost:5173` / `127.0.0.1:5173`. |

CORS is configured once in [engine/main.py](engine/main.py) with `allow_credentials=True` and
wildcard methods/headers. Because the allowlist is explicit, running the view on a
non-default port requires adding that origin — the e2e config does exactly this.

### 3.3 Startup

```bash
# engine (from engine/)
python -m uvicorn main:app --reload --port 8001

# view (from view/)
npm install && npm run dev

# engine tests (from repo root)
python -m pytest tests/ engine/researchify/tests/ -q
```

---

## 4. Data contracts

Four shapes move between the layers. Keeping them distinct is what lets groups exist in the
UI without leaking into the model.

### 4.1 ReactFlow node (view-internal, never sent as-is)

```ts
{
  id: string,
  type: "ml" | "group",
  position: { x: number, y: number },
  parentId?: string,              // group membership — the entire hierarchy model
  data: { kind: string, params: Record<string, string|number>, name?: string }
}
```

`parentId` is the only representation of nesting. There is no separate tree structure, no
`children` array, and group cards are not ReactFlow parent nodes — which is why the view can
re-derive any scope's contents with a single filter (§5.2).

### 4.2 Engine graph (`POST /api/validate`, `/api/train`, `/api/export/*`)

Produced by `serialize()` in [view/src/api.ts](view/src/api.ts):

```ts
{
  nodes: [{ id, type: data.kind, params }],   // type === group are dropped entirely
  edges: [{ id, source, target }]
}
```

Flattening is what makes groups free: an edge that crossed a group boundary in the UI is an
ordinary edge here, because membership was never encoded in the edges.

### 4.3 visualML v1 JSON (file format)

```json
{
  "version": 1, "app": "visualML", "exportedAt": "<ISO>",
  "nodes": [ /* raw ReactFlow nodes, positions and parentId included */ ],
  "edges": [ { "id": "e1", "source": "input", "target": "fc1" } ]
}
```

`parseGraphFile` in [view/src/App.tsx](view/src/App.tsx) validates **structure only**: ids are
strings and unique, `position` is `{x: number, y: number}`, `data` is an object, `type` is `ml`
or `group`, an `ml` node has a non-empty string `kind`, and `parentId` — when present — names a
node in the same file and does not form a cycle. Unknown kinds load as-is on purpose, so a graph
saved by a future build still opens. Semantic correctness is the engine's job, and import
immediately calls `validate()` to get it.

The `parentId` checks are not cosmetic: every consumer on both sides walks the ancestor chain,
so a cycle used to hang the figure exporter (§10.2, C-2).

### 4.4 Researchify payload (`POST /api/researchify/export`)

Built by [view/src/researchify/buildPayload.ts](view/src/researchify/buildPayload.ts). Unlike
`serialize()`, it **keeps** group nodes and `parentId`, and inlines presentation from
`KIND_META` so the backend hardcodes no palette:

```ts
{
  format: "svg" | "png" | "drawio",
  graph: {
    nodes: [{ id, type, position, parentId?, data: { kind, params, name?, color?, label? } }],
    edges: [{ id, source, target }]
  }
}
```

### 4.5 Error envelope

`ValidationError` ([engine/graph.py](engine/graph.py)) is a `ValueError` subclass carrying
`stage`, `node_id`, `op`, `expected`, `got`, `reason` and `hint`. `_validation_error_response`
serialises it into a dual envelope, mirrored so both old and new clients work:

```json
{
  "detail": "Linear block 'fc1' expects 2D [B,F] but got 4D [B,C,H,W] …",
  "error":  { "stage": "semantic", "node_id": "fc1", "op": "linear",
              "expected": "2D [B,F]", "got": "4D [B,C,H,W]",
              "reason": "incoming pool output is 4D",
              "hint": "Add Flatten between pool1 and 'fc1'",
              "message": "…" },
  "stage": "semantic", "node_id": "fc1", "op": "linear",
  "expected": "…", "got": "…", "reason": "…", "hint": "…"
}
```

`detail` stays a plain string for backward compatibility. The Researchify router reproduces
this envelope byte-for-byte, which is why `DiagramModal` reuses the main error renderer and
`revealNode` without modification.

> **Contract note (see §10, DEFECT-001).** `to_dict()` fills every key, so an error raised
> without an explicit `reason` arrives as `""`, not `null`. Consumers must treat the empty
> string as absent — `??` is not sufficient.

---

## 5. Frontend implementation

### 5.1 State

All state lives in the `Studio` component in [view/src/App.tsx](view/src/App.tsx):

| State | Meaning |
|---|---|
| `masterNodes` / `masterEdges` | The single source of truth — every node at every depth, flat, with `parentId` for nesting. |
| `scope` | `null` at root, otherwise the group id currently opened. |
| `path` | Breadcrumb trail of `{id, name}` for nested scopes. |
| `selectedId` | Inspector target (set by node click, cleared by pane click). |
| `selectedIds` / `selectedEdgeIds` | ReactFlow's multi-selection, mirrored for Group / bulk delete / wire list. |
| `summary` | Last successful validation: order, param total, per-block shapes, config, warnings. |
| `job`, `logs` | Training job state and the log tail (training UI present, trigger disabled). |
| `notice` | The single status banner — successes, warnings and errors all land here. |
| `busy` | Disables Validate while a request is in flight. |

Module-level `seq` and `groupCount` counters generate ids (`conv-101`, `g-102`, `Group 3`).

### 5.2 Deriving the visible graph

Two `useMemo`s convert master state into what ReactFlow renders. Nothing derived is ever
stored back.

**`viewNodes`** — `kidsOf(masterNodes, scope)` filters to direct children of the current
scope, strips `parentId` (ReactFlow must not treat the group card as a layout parent), and
decorates each node:

- ml nodes get `data.shape` from the last validation, formatted `"<in>→<out>"` with the batch
  dimension dropped (`fmtDims`);
- group nodes get `data.count` from `countMembers`, a recursive walk that counts leaf blocks
  at any depth.

**`viewEdges`** — for each master edge, `directChild(nodes, id, scope)` walks up the
`parentId` chain until it finds the ancestor that is a direct child of the current scope:

| `directChild(source)` | `directChild(target)` | Rendered as |
|---|---|---|
| the real source | the real target | the real edge |
| differs from either endpoint, and `a !== b` | | a **portal stub**: `id = "portal:<realId>"`, dashed, `data.portal = true`, `data.realId` |
| `a === b`, neither is the raw endpoint | | nothing — both ends are hidden inside one collapsed group |
| `null` | any | nothing — the endpoint is outside this scope entirely |

Because stub ids are synthetic, `onEdgesChange` maps `select` and `remove` changes back to the
real id before applying them, so selecting a stub selects the real wire in master state and
survives the next `viewEdges` rebuild.

### 5.3 Group operations

| Operation | Implementation |
|---|---|
| **Group** | Creates a `group` proxy node at the members' centroid (y raised 110 px) and sets `parentId = gid` on every selected node in the current scope. No edges are touched. |
| **Open** | `setScope(gid)` and push onto `path`. The derivation in §5.2 does the rest. |
| **Ungroup** | Deletes the proxy and re-parents its children to the proxy's own parent. If the user is inside the group being dissolved, the scope pops up one level. |
| **Delete group** | Recursively collects descendants, removes them and every edge touching them. |
| **Rename** | Patches `data.name`; the card, breadcrumb and `Ungroup "…"` label all read from the same place. |

**Wiring to a collapsed group** is resolved in `onConnect`. A group is not a real endpoint, so:

1. `boundary(gid, "in"|"out")` looks for a *unique* block on the crossing set — the single
   member that external edges enter, or the single member they leave from. If exactly one
   exists, that is the endpoint.
2. Otherwise `groupFallback` picks the group's internal source (a member with no inbound
   internal edge) for `in`, or its internal sink for `out`.
3. If neither resolves, the connection is refused with a notice telling the user to open the
   group and wire a specific block.

### 5.4 Canvas interactions

| Gesture | Handler |
|---|---|
| Drag a palette item onto the canvas | HTML5 DnD; `onDrop` reads `application/visualml`, converts the pointer with `screenToFlowPosition()` (`node.position` is flow space, not screen pixels), creates `{kind, params: defaultParams(kind)}` and assigns `parentId = scope`. Ids are minted against the ids already on the canvas, so an imported graph cannot collide. |
| Drag handle → handle | ReactFlow `onConnect` (§5.3); duplicate `source→target` pairs are rejected. |
| Click a wire | `onSelectionChange` → the inspector lists `"<Source label> (id) → <Target label> (id)"` with a per-wire delete button. |
| Shift + click / Shift + drag | Multi-select and marquee (`multiSelectionKeyCode` and `selectionKeyCode` are both `Shift`). |
| `Delete` | ReactFlow's `deleteKeyCode`; `onNodesChange` cascades the removal to descendants and incident edges. |
| `Ctrl+C` / `Ctrl+V` / `Ctrl+D` | Snapshot → clone. The snapshot collects the selected roots plus every descendant and the edges whose *both* ends are inside the set. Paste remaps ids, `structuredClone`s `data`, offsets by (60, 60) and re-parents roots to the current scope. The handler bails out when the event target is an `input`, `textarea`, `select` or contenteditable. |
| Double-click a group card | Opens that scope. |

### 5.5 Inspector — [ConfigPanel.tsx](view/src/components/ConfigPanel.tsx)

Fields are data-driven from `FIELDS` in [graph.ts](view/src/graph.ts) (`select` / `number` /
`text` plus an optional hint), so adding a block parameter is a one-line change. Three
conditional behaviours are hand-written because they are genuinely conditional:

- `num_classes` is shown only for the `imagefolder` dataset;
- `dataset_path` is rendered by a dedicated `DatasetPathField` with a help dialog documenting
  the expected `train/`–`val/` layout, the accepted extensions and the flat 80/20 fallback;
- a zip upload posts to `/api/upload` and writes the returned server path straight back into
  `dataset_path`, switching `dataset` to `imagefolder`.

The panel also hosts the selected-wire list and the bulk `Delete N blocks` action, so
destructive operations all live in one place.

### 5.6 Training surface — [LogsPanel.tsx](view/src/components/LogsPanel.tsx)

A collapsible dock with a hand-rolled SVG loss curve (no chart dependency), an epoch table,
the Model Summary (topological order, parameter total, per-block `in → out` and `num_params`,
warnings) and the raw log tail. It is driven purely by props; the WebSocket lives in `App.tsx`.

### 5.7 API layer — [api.ts](view/src/api.ts)

One helper, `httpError(res)`, turns any non-2xx response into an `Error`: a JSON body keeps its
structured payload on `err.payload` so callers can read stage/node_id/hint, while anything else
(a proxy's HTML 502, an empty body) becomes a plain message. `postJSON`, `downloadBlob`, the
Researchify client and the inspector's upload all go through it, so no caller can leak a
`JSON.parse` failure to the user. `downloadText` and `downloadBlob` both go through an object
URL and a synthetic anchor click, revoked immediately.

### 5.8 Researchify client — [view/src/researchify/](view/src/researchify/)

- **`buildPayload.ts`** — the §4.4 payload. Groups survive; `color` and `label` are inlined
  from `KIND_META` so the figure matches the canvas and the backend owns no palette.
- **`api.ts`** — `fetchDiagram` mirrors `postJSON`'s error contract but returns a `Blob`.
  `svgBlobToPng` rasterises client-side: load the SVG blob into an `Image`, paint a white
  794 × 1123 page at 2.5×, `canvas.toBlob("image/png")`. The backend PNG branch needs the
  optional `cairosvg`, so the browser never depends on it.
- **`DiagramModal.tsx`** — three states. `loading` shows "Rendering diagram…"; `done` shows the
  preview `<img>` plus SVG / PNG / draw.io downloads; `error` shows the same `.notice` surface
  the toolbar uses, with `Reveal <id>` (which calls `revealNode` and closes) and `Retry`.
  Escape, the backdrop and the header `×` all close; clicks inside the panel are stopped.
  Object URLs are tracked in a ref and revoked on unmount.

`revealNode(id)` is the shared "jump to the problem" primitive: it selects the node and walks
its `parentId` chain to rebuild `scope` and `path`, so a block buried inside nested collapsed
groups is actually brought on screen.

---

## 6. Backend implementation

### 6.1 HTTP surface — [engine/main.py](engine/main.py)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | `{ok, service}` liveness. |
| POST | `/api/validate` | Full pipeline; returns order, param total, config, per-block shapes, warnings. |
| POST | `/api/train` | Validates, creates a job, schedules `run_training` (task reference retained), returns the job id. 429 past `MAX_ACTIVE_JOBS`. |
| GET | `/api/jobs`, `/api/jobs/{id}` | Job list / single summary (graph omitted). |
| WS | `/ws/jobs/{id}` | `init` → `log` / `progress` → `ping` (20 s) → `final`. |
| GET | `/api/download/{id}` | Streams the checkpoint, then deletes it in a background task. |
| POST | `/api/export/python`, `/api/export/notebook` | Standalone `model.py` / `model.ipynb`, temp file deleted after the response. |
| POST | `/api/upload` | Extracts a zip of class folders into `data/uploads/<name>`. The name is reduced to one `[A-Za-z0-9_-]` segment and the destination is asserted to stay inside `uploads/`; 200 MB on the wire, 1 GB expanded. |
| GET | `/api/uploads` | Lists extracted dataset paths. |
| POST | `/api/researchify/export` | SVG / draw.io / PNG figure. |

### 6.2 Validation pipeline

`validate_pipeline` ([model_builder.py](engine/model_builder.py)) is the single entry point
used by `/api/validate`, `/api/train`, the training worker **and** the Researchify router. One
implementation means the figure exporter can never disagree with the validator.

**Stage 1 — schema** (`validate_dynamic`, [graph.py](engine/graph.py)): non-empty graph, unique
ids, exactly one `input`, exactly one `output`, every kind known after alias canonicalisation
(`cnn → conv`, `classifier → linear`).

**Stage 2 — structural** (same function): no duplicate `source→target` pairs; `order_graph`
performs Kahn's algorithm and rejects self-loops, unknown endpoints and cycles; forward
reachability from the input and backward reachability from the output must cover every node
(anything else is an orphan); the input must have an outgoing wire and the output an incoming
one.

**Stage 3 — semantic ranks** (`check_semantic_ranks`, no torch): a single pass over the
topological order assigning a rank to every node — `input` 4-D, `conv`/`pool` 4-D → 4-D,
`flatten` 4-D → 2-D, `linear` 2-D → 2-D, `activation`/`dropout` pass through, `output` 2-D.
This enforces the flatten boundary in both directions: `conv`/`pool` after a flatten fails,
`linear` before one fails, and an `output` still holding a 4-D tensor fails. Every failure
names the block, the incoming kinds, and where to insert the missing `Flatten`.

**Stage 4 — params** (same loop): `_int_param` / `_float_param` reject non-numeric and
out-of-range values with no silent clamping — `kernel_size > 0`, `padding >= 0`,
`0 <= p < 1`, `lr > 0`, known activation, `pool ∈ {max, avg, adaptive}`,
`loss = cross_entropy`, `optimizer ∈ {adam, sgd}`.

**Stage 5 — trace** (`build_model`): the graph is executed for real on a `(2, C, H, W)` dummy
tensor. Anything PyTorch itself rejects (kernel larger than the feature map, mismatched merge
shapes) surfaces here wrapped in a `ValidationError` carrying the input shape. Two
post-conditions follow: the output must be 2-D, and its width must equal the dataset's class
count — with a hint naming the last `Linear` to fix.

**Stage 6 — dataset** (`resolve_num_classes`, [datasets.py](engine/datasets.py)): `mnist` → 10;
`imagefolder` → the number of class folders (counted under `train/` when the `train`–`val`
layout exists), falling back to an explicit `num_classes` or the last `Linear`'s
`out_features` when the folder is absent, so export stays usable without the data mounted;
`synthetic` → the last `Linear`'s `out_features`.

**Warnings** never block and ride along on `ok: true`: `flatten_flatten`, `act_act`,
`dropout_zero`, `resolution_1x1` (a conv/pool output collapsed to 1×1) and `softmax_logits`
(a `Softmax` in front of `CrossEntropyLoss`).

### 6.3 GraphExecutor — the lazy model

`GraphExecutor` ([model_builder.py](engine/model_builder.py)) is an `nn.Module` that walks the
topological order and evaluates each block into a `vals` dict.

- **Lazy layer creation.** `nn.Conv2d` is instantiated on first contact with a tensor using
  `x.shape[1]` as `in_channels`; `nn.Linear` uses `x.shape[1]` as `in_features`. Modules are
  registered in an `nn.ModuleDict` keyed `m0, m1, …` so they are real parameters. This is what
  removes shape bookkeeping from the user's job.
- **Stateless blocks** (`flatten`, `dropout`) are functional; `activation` and `pool` are
  constructed eagerly since they need no shape.
- **Branch merge.** A block with several predecessors sums them element-wise; unequal shapes
  raise a trace-stage `ValidationError` listing the branch shapes.
- **Tracing.** `forward(x, trace=True)` records `{in, out}` per block into `last_shapes`.
  Those lists are the source of every shape shown anywhere in the product.

### 6.4 Legacy expansion

`normalize_nodes` rewrites the historical `classifier` block into
`pool(adaptive 4) → flatten → [linear(hidden) → relu] → linear(num_classes)`, and
`expand_classifier_edges` rewires the graph so external edges attach to the head and tail of
that chain. Old saved graphs keep working; nothing else in the system knows the block existed.

### 6.5 Datasets — [datasets.py](engine/datasets.py)

No torchvision dependency. `synthetic` generates `N` random images and derives labels from
binned mean pixel value, so loss visibly drops (2000 train / 500 val). `mnist` downloads the
four raw IDX files once, parses them with `struct` + `gzip`, and bilinearly resizes when
`image_size != 28`; any failure falls back to synthetic and records the reason in
`dataset_info.source`. `imagefolder` uses Pillow directly through `ImageFolderDataset`, which decodes in
`__getitem__` rather than stacking the whole folder into memory. A `train/` directory with any
of `val/`, `valid/`, `validation/` or `test/` beside it is used as the split, with **one label
index taken from `train/`** pinned across both — two independent indices silently mislabelled
the held-out set. A class present only in the held-out split is an explicit error. Otherwise the
folder (or `train/` alone) is split 80/20 at random.

### 6.6 Trainer — [trainer.py](engine/trainer.py)

Jobs live in the module-level `jobs` dict; `subscribers[job_id]` is a set of `asyncio.Queue`s.
Both are bounded: `/api/train` returns 429 beyond `MAX_ACTIVE_JOBS` queued-or-running jobs, and
`create_job` evicts the oldest finished jobs (and their run directories) past
`MAX_RETAINED_JOBS`. `start_training()` holds the `asyncio.Task` in a module-level set, because
a bare `create_task()` result can be garbage-collected mid-run.
`run_training` validates on a worker thread, builds loaders off-thread, then loops epochs,
evaluating under `torch.no_grad()` and pushing `log` / `progress` messages to every subscriber
queue (`put_nowait`, dropped when full — the log is a convenience, not a ledger). The WebSocket
handler replays the job summary on connect so a late joiner sees everything, pings every 20 s,
and emits a `final` frame once the job is `done` or `error`. Checkpoints write to
`engine/runs/<job_id>/model.<fmt>` — `state_dict` for `weights_only`, or a payload with
architecture, config, graph, history and optimizer state for `full` — and `/api/download`
deletes the artefact after streaming it.

### 6.7 Exporter — [exporter.py](engine/exporter.py)

Because the graph has already been traced, the generated code contains **concrete numbers**:
`nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)`, `nn.Linear(3136, 10)`. A graph whose
every block has at most one predecessor emits an `nn.Sequential`; a branched DAG emits numbered
layer attributes and a `forward` that threads a `vals` dict and sums merge inputs. Two file
templates exist — an `ImageFolder` variant with a clearly flagged `DATA_DIR` to edit, and a
synthetic-demo variant — and `generate_notebook` wraps the same source in a two-cell `nbformat 4`
document.

---

## 7. Researchify — figure export

A self-contained plugin: deleting [engine/researchify/](engine/researchify/) and
[view/src/researchify/](view/src/researchify/) plus three integration lines restores the
previous application exactly.

### 7.1 Request handling — [router.py](engine/researchify/router.py)

`export_figure` ports `serialize()` to Python: drop `type == "group"`, map
`{id, type: data.kind, params: data.params}`, then call the **real** `validate_pipeline`. The
whole pipeline — validation, hierarchy, layout — is inside one `try`, so a post-validation
failure (for example a cycle introduced by remapping edges onto collapsed groups) still returns
the §4.5 envelope with status 400 rather than a 500. That envelope now comes from
[engine/api_errors.py](engine/api_errors.py), shared with `main`, so the two endpoints cannot
drift apart — AP-04 asserts they are key-for-key identical.

### 7.2 Hierarchy — [hierarchy.py](engine/researchify/hierarchy.py)

Only **depth-1** groups are expanded into boxes; deeper groups render as a single opaque block.
`parent_map` first normalises `parentId` into a genuine forest — dangling parents become roots,
and so does any node lying on a cycle — because every function here walks ancestors and the
payload is client-supplied. `compute_visible` then returns the visible ids, each one's enclosing
top-level group, and the list of expanded groups. `remap_edges_with_origins` re-points every
wire at its nearest visible ancestor, **keeping the pre-remap endpoints** so shape labels can
still be looked up against the block that produced the tensor, and drops the ones that collapse
to a self-edge or a duplicate. Same portal-stub idea as the canvas (§5.2), implemented
independently in Python.

### 7.3 Layout — [layout.py](engine/researchify/layout.py)

Reuses the engine's own `order_graph` on the *visible* graph — no second topological sort.
`rank = 1 + max(rank of predecessors)`; rank maps to **y** (top-down), and same-rank peers
spread along **x** in topological order. Rows are packed by *measured* widths and each rank
starts below the tallest box above it, so nothing overlaps even when a wide group box shares a
rank with a plain block. Each expanded group gets the same rank layout in its own local frame, and falls back to a
`ceil(sqrt(n))` reading-order grid only when **every** child shares one rank — with mixed ranks
the grid ignores them, which used to place a child above a lower-ranked block outside the box.
Edges are elbow connectors (`M … V … H … V …`) leaving the source's bottom edge and entering the
target's top edge. A group box spans several ranks, so a wire can still arrive from below; that
case is routed as an explicit detour underneath both blocks into the target's *bottom* edge.
`edge_heads` records where and in which direction each wire lands, so the arrowhead and
draw.io's `entryY` always agree with the line. The function also returns the raw content
bounding box for page fitting.

### 7.4 Rendering

- **[render_svg.py](engine/researchify/render_svg.py)** — emits a fixed A4 page (794 × 1123 at
  96 dpi) and wraps the diagram in a `<g>` with a uniform fit-to-page scale (clamped to
  0.1–2.5) and a centring translate. Group boxes first, then edges, then arrowheads and
  dimension labels (drawn on a page-coloured backdrop so they stay legible over a line), then
  blocks. Labels come from `data.label`; dimension text comes from the original (pre-remap)
  source's `out` shape, falling back to the target's `in`, formatted `8x14x14 -> 1568`.
  Colours arrive in the request body, so they pass through `style.safe_color` (literal
  `#rrggbb` only) and an `attr()` escaper that also escapes quotes — `saxutils.escape` does
  not, and a crafted colour could otherwise inject an attribute into the exported file.
- **[render_drawio.py](engine/researchify/render_drawio.py)** — the same inputs as an `mxfile`
  XML document, pure `xml.etree`. Vertices are siblings under parent `1` with absolute
  laid-out coordinates (no nested parenting, for maximum compatibility with draw.io desktop and
  diagrams.net) and edges use `edgeStyle=orthogonalEdgeStyle` with fixed bottom→top ports. The
  label helpers are shared with the SVG renderer, so both formats say the same thing.
- **[convert.py](engine/researchify/convert.py)** — `cairosvg` if installed, otherwise the
  router returns HTTP 501 with an actionable message. In practice this path is unused: the
  browser rasterises the SVG it already has.
- **[style.py](engine/researchify/style.py)** — every constant: page size, margins, block and
  group geometry, fonts, arrow dimensions, the neutral palette, `mix_hex`/`darken`/`safe_color`
  colour helpers, and `fmt_dims` (the Python port of the frontend's `fmtDims`).

### 7.5 Why groups are sent and then stripped

`serialize()` strips groups because the model has no notion of them. `buildPayload` keeps them
because the *figure* does. The router strips them again for validation and hands the original,
group-bearing node list to the hierarchy stage. One payload, two readings — and the validator
still sees exactly the graph it would see from the Validate button.

---

## 8. End-to-end data flows

### 8.1 Validate

```
Validate ──► serialize(masterNodes, masterEdges)   (groups dropped)
         ──► POST /api/validate
              └─ validate_pipeline: schema → structural → semantic → params → trace → dataset
         ◄── 200 {order, params, config, shapes[], warnings[]}
              ├─ notice: "Valid ✓ input(input) → conv(conv1) → … · 31530 params"
              ├─ Model Summary table (in → out, num_params per block)
              └─ shapeById → data.shape badge on every card
         ◄── 400 {detail, error{stage,node_id,op,expected,got,reason,hint}}
              ├─ notice: "Invalid [fc1]: … (semantic linear expected … got …) — Add Flatten …"
              └─ revealNode(fc1): select it and reopen the scopes that hide it
```

### 8.2 Researchify figure

```
🖼 Researchify ──► buildPayload (groups kept, colour + label inlined)
               ──► POST /api/researchify/export {format:"svg"}
                    └─ strip groups → validate_pipeline → specs[] (traced shapes)
                    └─ compute_visible → remapped_edges → layout_visible → render_svg
               ◄── image/svg+xml  →  Blob → object URL → <img> preview
Download SVG   : the cached blob, unchanged
Download PNG   : svgBlobToPng — canvas raster of that blob at 2.5×, never a round trip
Download draw.io: a fresh POST with format:"drawio" → application/xml
```

### 8.3 Code export

```
⇩ .py ──► POST /api/export/python {graph, epochs}
           └─ validate_dynamic → resolve_num_classes → build_model (trace)
           └─ generate_python: chain ⇒ nn.Sequential, branched ⇒ vals-dict forward
      ◄── model.py (temp file, deleted by a background task after streaming)
```

### 8.4 Graph persistence

```
⇩ JSON  : {version:1, app, exportedAt, masterNodes, masterEdges} → visualml-graph.json
⇧ Import: parseGraphFile (structure only) → replace master state → reset scope → validate()
```

### 8.5 Training (implemented; trigger disabled in the UI)

```
▶ Train ──► POST /api/train ──► create_job + asyncio.create_task(run_training)
        ──► WS /ws/jobs/{id}: init → log… → progress(epoch, train_loss, val_loss, val_acc) → final
        ──► GET /api/download/{id} → model.pt|pth|pkl, deleted after streaming
```

The button is commented out in `App.tsx` ("Train hidden to protect backend load") because the
hosted engine runs on a 512 MB free tier. Everything behind it is intact; uncommenting the
single line restores it for local use.

---

## 9. Verification

### 9.1 Engine unit tests — 83 cases

[tests/test_validate_stages.py](tests/test_validate_stages.py) (30) covers valid chains,
branch merges, conv→conv, every stage's failure mode (linear before flatten, flatten then conv,
spatial collapse, wrong final width, two inputs, two outputs, cycle, orphan, mismatched merge,
bad dropout/lr/conv params), v1 JSON round-trip equivalence, and that generated `.py` actually
compiles and runs.
[engine/researchify/tests/](engine/researchify/tests/) (19) covers hierarchy expansion and edge
remapping, rank layout and overlap, the A4 page fit, draw.io structure, and that a remap-induced
cycle returns 400 with the full envelope rather than 500.

[tests/test_hardening.py](tests/test_hardening.py) (34) locks the hardening pass of §10.2:
upload containment, `parentId` cycle termination, imagefolder label alignment and split-folder
detection, figure-export honesty and colour sanitising, generated-code compilation, and the
bounded job registry.

```bash
python -m pytest tests/ engine/researchify/tests/ -q     # 83 passed
```

### 9.2 Browser suite — [tests/e2e/](tests/e2e/)

A Playwright package with its own `package.json`, driving **headed Google Chrome** with real
`page.mouse` movement, press and release — never `element.click()`.

| File | Contents |
|---|---|
| [TEST_PLAN.md](tests/e2e/TEST_PLAN.md) | The formal plan: scope, environment, entry/exit criteria, 60+ numbered cases with steps and expected results, traceability, execution record, defect log. |
| [helpers.ts](tests/e2e/helpers.ts) | The `diagnostics` auto-fixture (fails any test on a console error, page error or failed request), pointer primitives, canvas panning, download readers. |
| `specs/01-studio-core.spec.ts` | ST-01…ST-28 — existing studio behaviour. |
| `specs/02-researchify.spec.ts` | RS-01…RS-16 — the figure export. |
| `specs/03-responsive.spec.ts` | MB-01…MB-08 — desktop and phone layout. |
| `specs/04-sweep.spec.ts` | SW-01…SW-09 cross-view sweep, AP-01…AP-06 API contract via the browser's own `fetch` (so CORS is exercised as the app experiences it). |
| `specs/05-production-build.spec.ts` | PB-01/PB-02 — the same journey against `vite build` + `vite preview`. |

Two projects run every applicable spec: `desktop-chrome` at 1440 × 1000 and `iphone-13` at
Playwright's iPhone 13 descriptor (390 × 664 CSS viewport, DPR 3, touch). The config starts the
engine on `8099` and the view on `5199` with `reuseExistingServer`, so a developer's own
`5173` / `8001` pair is never touched.

```bash
cd tests/e2e && npm install
npx playwright test                      # both viewports
npx playwright test --project=iphone-13
```

Two harness details are worth knowing before adding cases:

- **`parkPointer`** re-measures the target and verifies `document.elementFromPoint` before
  pressing. On the phone layout `.main` is the scroller, so a naive scroll-then-measure lands
  the press on whatever slid into place.
- **`ensureVisible`** pans the ReactFlow pane with a real drag until the target blocks are
  inside the canvas. At 390 px the seeded chain is wider than the canvas at ReactFlow's
  `minZoom` of 0.5, so `fitView` centres rather than contains it and panning is the only way a
  real user reaches the outer blocks.

### 9.3 Result

76 browser assertions pass on both viewports plus the production bundle, with zero uncaught
page errors, zero unexpected `console.error` and zero failed network requests. `tsc -b` and
`vite build` are clean (186 modules).

---

## 10. Defects found and fixed

### 10.1 Found during browser verification

### DEFECT-001 — validation errors rendered with an empty message

`ValidationError.to_dict()` fills every context key, so an error raised without an explicit
`reason` reaches the browser as `reason: ""`. The renderer used
`inner?.reason ?? inner?.message ?? msg`, and `??` does not fall through an empty string — so
the banner read `Invalid:  (schema expected "" got "")` with no message at all. Every
reason-less error was affected, which is most of the beginner-facing ones: empty graph, wrong
number of input/output blocks, unknown block kind, unwired input or output, and every parameter
error.

Fixed in [view/src/App.tsx](view/src/App.tsx) and
[view/src/researchify/DiagramModal.tsx](view/src/researchify/DiagramModal.tsx) by falling
through on empty strings and by skipping empty `expected` / `got` instead of printing
`expected ""`. Locked by ST-27.

### DEFECT-002 — the canvas covered the inspector on phone viewports

The `@media (max-width: 880px)` rule kept `.main` as a grid with
`grid-template-rows: auto minmax(0, 1fr) auto` while also making `.main` the scroll container
and giving `.canvas` a `min-height: 52dvh`. At 390 × 664 the middle track resolved to 12 px
while the canvas element stayed 345 px tall, so it overflowed its track and — `position:
relative` against a static `.panel` — painted over the inspector, swallowing every pointer
event aimed at it. Delete block, delete wire, rename group, ungroup, the dataset fields and the
upload input were all unreachable on a phone.

Fixed in [view/src/App.css](view/src/App.css): below 880 px the three panes stack with
`display: flex; flex-direction: column` and `flex: 0 0 auto`, and `.main` scrolls. Locked by
MB-01.

### DEFECT-003 — Model Summary always showed `—` for per-block parameters

`/api/validate` returns each block's count as `num_params`; `LogsPanel` read `s.nodeParams`.
Fixed in [view/src/graph.ts](view/src/graph.ts) and
[view/src/components/LogsPanel.tsx](view/src/components/LogsPanel.tsx) by aligning the type and
the component with the wire name. Locked by ST-02 (`conv1` → 160, `fc1` → 31370).

### 10.2 Found during the whole-project code review

Every item below is fixed and locked by a test in
[tests/test_hardening.py](tests/test_hardening.py) unless noted.

#### Critical

| # | Defect | Fix |
|---|---|---|
| C-1 | **Arbitrary directory write.** `POST /api/upload`'s `target` query param went into the path unsanitised, so `?target=../../../../pwned_dir` extracted the archive outside the repo. Unauthenticated. | `_safe_upload_name` reduces it to one `[A-Za-z0-9_-]` segment, the resolved destination is asserted to sit inside `data/uploads/`, and the upload now has a 200 MB wire cap plus a 1 GB expanded cap (zip bombs). The temp file is unique, so concurrent uploads cannot collide. |
| C-2 | **Unbounded loop, pinned worker.** `_nearest_collapsed` / `_enclosing_top` walked `parentId` with no visited set; two nodes naming each other as parent spun `POST /api/researchify/export` forever. `parentId` is never validated, and the endpoint is public — one request could take the service down. | `parent_map` now returns a forest: a node lying *on* a cycle is treated as a root, so every ancestor walk terminates. Both walkers also carry the `seen` guard their sibling already had, and `parseGraphFile` rejects duplicate ids, dangling `parentId` and cyclic nesting at import time with a readable message. |

#### High

| # | Defect | Fix |
|---|---|---|
| H-1 | **Blocks landed nowhere near the cursor.** `onDrop` wrote screen pixels into `node.position`, which is flow space. Measured at zoom 0.97 / pan (−300, +118): 311 px left and 102 px down; after a larger pan the block landed off-canvas entirely. | `screenToFlowPosition()`, with the half-card nudge now applied in flow units. Locked by ST-05b, which is revert-proven. |
| H-2 | **Validation labels silently misaligned.** The `train/`+`val/` branch built two independent `ImageFolder` class indices, so any difference in class sets shifted every val label and the reported accuracy was meaningless. | One index, taken from `train/`, is pinned for both splits; a class present only in the held-out split is now an explicit error. |
| H-3 | **`train/` + `test/` read as a 2-class dataset.** The probe required the folder to be named exactly `val`, so other layouts fell to the flat branch and counted the split directories as the classes. | `_split_layout` accepts `val`, `valid`, `validation` and `test`, and a `train/`-only folder now splits 80/20 inside `train/` instead of treating it as one class. |
| H-4 | **The figure drew edges backwards.** A group whose children had mixed ranks used the reading-order grid, which ignores ranks, so a wire could run upward through its target block while still carrying a downward arrowhead. | The grid is now used only when every child shares one rank; mixed ranks use the rank sub-layout. Any residual back edge is routed below both blocks into the target's bottom edge, with the arrowhead pointing the way the wire actually arrives (`edge_heads`), and draw.io's `entryY` follows suit. |

#### Medium

| # | Defect | Fix |
|---|---|---|
| M-1 | A non-JSON error body (a proxy's HTML 502) surfaced as `Unexpected token '<' … is not valid JSON`; the intended fallback was unreachable. | One `httpError(res)` helper in [api.ts](view/src/api.ts), used by `postJSON`, `downloadBlob`, the Researchify client and the inspector's upload. |
| M-2 | `data.color` was interpolated into SVG attributes unescaped, and `saxutils.escape` does not escape `"` — a crafted colour injected an `onload` attribute that fires when the downloaded `.svg` is opened. | `style.safe_color` passes only a literal `#rrggbb`, plus an `attr()` escaper that also handles quotes. draw.io style strings go through the same filter. |
| M-3 | `edge_shape_label` received remapped ids, so wires crossing a collapsed group degraded to `?`. | `remap_edges_with_origins` keeps the pre-remap endpoints; `lay["origins"]` carries them to both renderers. |
| M-4 | `DATA_DIR = r"{path}"` — a Windows path with a trailing backslash produced a `model.py` that would not compile. | `repr()` of the path. |
| M-5 | `DiagramModal.download()` had `try/finally` with no `catch` and was called as `void`, so the draw.io button failed silently. | A `catch` that surfaces the failure in the modal's own notice; the button is also disabled while the first render is in flight. |
| M-6 | `asyncio.create_task(run_training(...))` kept no reference, so the task could be garbage-collected mid-training. | `trainer.start_training()` holds the task in a module-level set until it completes. |
| M-7 | `jobs` / `subscribers` grew without limit and `/api/train` had no concurrency cap. | `MAX_ACTIVE_JOBS` (429 beyond it) and `MAX_RETAINED_JOBS`, with finished jobs and their run directories evicted oldest-first. |
| M-8 | `imagefolder` stacked the whole dataset into one in-memory array. | `ImageFolderDataset` decodes in `__getitem__`, so a folder larger than RAM trains. |

#### Low

Dead empty modules `engine/CNNs/cnn.py` and `engine/input/input.py` deleted; `engine/model.pt`
and the committed `__pycache__/*.pyc` untracked (they were already in `.gitignore`, which does
not untrack what is already indexed); the duplicated 400-envelope helper moved to
[engine/api_errors.py](engine/api_errors.py) and imported by both routers;
`GraphExecutor.fixed` promoted to an `nn.ModuleDict` so `.train()` / `.eval()` / `.to()` reach
it (parameterless today, so `state_dict()` is unchanged, but a future BatchNorm would have been
missed); the inspector's numeric fields no longer coerce a cleared or malformed value to `0`,
and its upload errors go to the status banner instead of `alert()`; ids are minted against the
canvas so a paste cannot collide with an imported id; `order_graph` uses a `deque` instead of
`list.pop(0)`; `exit` no longer shadows the builtin.

---

## 11. Known limits

- Training is CPU-only, single input / single output, `cross_entropy` with `adam`/`sgd`
  (momentum 0.9). Branch merges are element-add with identical shapes — no concat, no
  broadcasting adapter.
- Jobs and subscribers are in-memory dicts in a single process: lost on restart, no auth, no
  queue, no persistence, no multi-worker support. They are now bounded (`MAX_ACTIVE_JOBS`,
  `MAX_RETAINED_JOBS`) rather than unbounded, but concurrent trainings still contend for CPU.
- `synthetic` is fixed at 2000/500 samples with mean-pixel labels; the trace batch is fixed at
  2; an MNIST download failure silently falls back to synthetic, with the cause visible only in
  `dataset_info.source`.
- Uploads are size-capped and confined to `data/uploads/`, but they are still unauthenticated
  and never auto-cleaned, unlike exports and downloads.
- `torch.save` / pickle artefacts are trusted-load only; `full` checkpoints embed the graph and
  optimizer state.
- Researchify fits everything onto one A4 page; a very large graph is scaled down rather than
  paginated, and connectors are not routed around obstacles (the SVG stays editable in
  Inkscape / Illustrator / draw.io, which is the intended escape hatch). A group box spans
  several ranks, so a wire into it can still run upward — it is now drawn as an explicit
  detour into the target's bottom edge rather than through the block.
- `make_loss` accepts `nll`, but stage-4 validation rejects anything except `cross_entropy`, so
  it is unreachable through the API.
- React StrictMode double-invokes effects on the dev server, so opening the Researchify modal
  issues two identical export requests under `vite dev`. The production bundle issues one
  (asserted by PB-01).
