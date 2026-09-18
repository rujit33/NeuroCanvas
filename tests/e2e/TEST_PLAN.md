# VisualML — System & Acceptance Test Plan

**Document ID:** VML-TP-001
**Revision:** 1.0 · 2026-09-18
**System under test:** VisualML Studio — `view/` (React 19 + ReactFlow 11 + Vite) and `engine/` (FastAPI + PyTorch)
**Feature under acceptance:** Researchify publication-diagram export (`engine/researchify/`, `view/src/researchify/`)
**Test levels covered:** API contract (component), UI functional (system), responsive/compatibility, regression sweep

---

## 1. Scope

### 1.1 In scope

| Area | Modules |
|---|---|
| Graph authoring canvas | `view/src/App.tsx`, `components/MlNode.tsx`, `components/GroupNode.tsx` |
| Inspector / parameter editing | `view/src/components/ConfigPanel.tsx` |
| Staged validation | `engine/graph.py`, `engine/model_builder.py` |
| Code export | `engine/exporter.py` |
| Graph persistence (v1 JSON) | `App.tsx: parseGraphFile / exportJson` |
| Group hierarchy & scope navigation | `App.tsx: kidsOf / directChild / boundary / groupFallback` |
| **Researchify figure export (new)** | `engine/researchify/*`, `view/src/researchify/*` |
| Model summary / logs surface | `view/src/components/LogsPanel.tsx` |

### 1.2 Out of scope

- Training execution and WebSocket streaming. The `▶ Train` control is commented out in `App.tsx` ("Train hidden to protect backend load"); `/api/train`, `/ws/jobs/{id}` and `/api/download/{id}` are therefore unreachable from the UI and are not exercised by the browser suite.
- MNIST download path (network-dependent, 11 MB) and `/api/upload` zip ingestion (requires a fixture dataset).
- Backend PNG rendering via `cairosvg` — the frontend rasterises client-side by design; the server branch only returns HTTP 501 when the optional dependency is absent.

### 1.3 Environment

| Item | Value |
|---|---|
| View (dev server) | `http://localhost:5199` — deliberately off the default 5173 so a developer's own server is untouched |
| Engine | `http://127.0.0.1:8099` with `ALLOWED_ORIGINS=http://localhost:5199` |
| Browser | Google Chrome (stable channel), **headed** |
| Desktop viewport | 1440 × 1000 |
| Mobile viewport | iPhone 13 — Playwright's device descriptor: **390 × 664 CSS viewport** (390 × 844 hardware, minus Safari's browser UI), DPR 3, touch enabled |
| Driver | Playwright 1.63, real `page.mouse` moves / press / release — no synthetic `element.click()` |

### 1.4 Entry / exit criteria

- **Entry:** both services return HTTP 200 on `/` and `/api/health`; `pytest` unit suite green.
- **Exit:** every P1 case PASS on both viewports; zero uncaught page errors, zero `console.error`, zero failed network requests across every view.

### 1.5 Global assertions (applied to every case)

| ID | Assertion |
|---|---|
| GA-1 | No uncaught exception reaches `window.onerror` (`pageerror`). |
| GA-2 | No `console.error` is emitted. |
| GA-3 | No network request fails (`requestfailed`), excluding the `ERR_ABORTED` that Chrome raises when a download stream is handed to the browser. |
| GA-4 | No horizontal document overflow (`scrollWidth ≤ clientWidth + 1`). |

---

## 2. Test case catalogue

Priority: **P1** = release blocker · **P2** = important · **P3** = cosmetic/edge.
Type: **F** functional · **N** negative · **R** regression · **C** compatibility.

### 2.1 Researchify diagram export — the feature under acceptance

| ID | Title | Pri | Type | Preconditions | Steps | Expected result |
|---|---|---|---|---|---|---|
| **RS-01** | Toolbar entry point exists and is reachable by pointer | P1 | F | Studio loaded, default 7-block graph | Move the pointer onto `🖼 Researchify` in the top bar and press | Button is visible, enabled, has `title="Export a publication-ready diagram"`; a modal with `role="dialog"`, `aria-label="Researchify diagram"` mounts |
| **RS-02** | Loading state precedes the render | P1 | F | RS-01 | Observe the modal immediately after opening | Copy `Rendering diagram…` is shown while the POST is in flight; no layout jump on resolve |
| **RS-03** | Preview renders a decodable A4 SVG | P1 | F | RS-01 | Wait for `img[alt="Model diagram preview"]` | `<img>` is visible and **decoded** — `naturalWidth === 794`, `naturalHeight === 1123` (A4 @96 dpi from `style.py`). Proves the blob is real SVG, not an error body |
| **RS-04** | Request contract: groups preserved, colours inlined | P1 | F | Network capture on | Inspect the outgoing `POST /api/researchify/export` body | Body is `{graph:{nodes:[…],edges:[…]},format:"svg"}`; every ml node carries `data.color` from `KIND_META` and `data.label` `"<Label> (<id>)"`; `parentId` is preserved (unlike `serialize()`, which strips groups) |
| **RS-05** | SVG download | P1 | F | RS-03 | Press `Download SVG` | Download named `visualml-diagram.svg`; body starts with `<svg`, declares `width="794" height="1123"`, contains one `<rect>` + centred `<text>` per visible block and the block labels from the canvas |
| **RS-06** | Edge dimension labels come from the real trace | P1 | F | RS-05 body | Search the SVG text nodes | Labels such as `16x28x28 -> 12544` appear on wires — values are produced by `validate_pipeline` → `specs[].out`, i.e. the same tensor shapes the model tracer computed, not static text |
| **RS-07** | PNG download is rasterised client-side | P1 | F | RS-03 | Press `Download PNG` | Download named `visualml-diagram.png`; bytes begin with the PNG signature `89 50 4E 47`; size > 5 KB; **no** `POST …/export` with `format:"png"` is issued (backend PNG needs the optional `cairosvg`) |
| **RS-08** | draw.io download | P1 | F | RS-03 | Press `Download draw.io` | Fresh `POST` with `format:"drawio"`; download named `visualml-diagram.drawio`; body parses as XML containing `<mxfile`, `<mxGraphModel`, one `<mxCell vertex="1">` per visible block and `edgeStyle=orthogonalEdgeStyle` edges |
| **RS-09** | Group hierarchy becomes a titled box | P1 | F | Two blocks grouped as `Group 1` | Open Researchify, download SVG | SVG contains a group `<rect rx="14">` with the pastel fill from `style.group_colors` and a `<text>` equal to the group name |
| **RS-10** | Invalid graph → structured error, not a crash | P1 | N | Delete `flat1` so `Linear` receives a 4-D tensor | Open Researchify | Modal shows the `.notice` error surface with the engine's `reason` + `hint`; **no** image element; a `Reveal fc1` button is offered; HTTP status is 400, the app does not throw |
| **RS-11** | Reveal jumps to the failing block | P1 | F | RS-10 | Press `Reveal <id>` | Modal closes, the offending block becomes the inspector selection, and the canvas scope switches to that block's parent |
| **RS-12** | Retry re-issues the request | P2 | F | RS-10 | Press `Retry` | A second `POST …/export` is sent; state returns to `loading` |
| **RS-13** | Escape closes the modal | P2 | F | RS-03 | Press `Escape` | Dialog unmounts; canvas remains interactive |
| **RS-14** | Backdrop closes, panel click does not | P2 | F | RS-03 | Press inside the panel, then on the backdrop | Click inside is swallowed (`stopPropagation`); backdrop press closes |
| **RS-15** | Download buttons gated on render state | P2 | F | Modal in `loading`/`error` | Inspect SVG/PNG buttons | `Download SVG` and `Download PNG` are `disabled` until `status === "done"`; `Download draw.io` stays enabled (it fetches independently) |
| **RS-16** | Object URLs are released | P3 | F | Open then close the modal 3× | Count live blob URLs | No unbounded growth; `URL.revokeObjectURL` runs on unmount and on re-render |

### 2.2 Existing studio behaviour on the same component (regression)

| ID | Title | Pri | Type | Steps | Expected result |
|---|---|---|---|---|---|
| **ST-01** | Seeded architecture loads | P1 | R | Open `/` | 7 ReactFlow nodes (`input → conv1 → act1 → pool1 → flat1 → fc1 → output`), 6 animated edges, `fitView` applied |
| **ST-02** | Validate succeeds and publishes the summary | P1 | R | Press `Validate` | Notice begins `Valid ✓`, lists the canonical order and the parameter total; the Training panel's *Model Summary* table lists every compute block with `in → out` and per-block parameter counts |
| **ST-03** | Traced shapes decorate the canvas | P1 | R | After ST-02 | Each block card shows a `.ml-node-shape` badge such as `16x28x28`, sourced from `summary.shapes` |
| **ST-04** | Invalid graph surfaces stage + node + hint | P1 | N | Select `flat1` → `Delete block` → `Validate` | Notice begins `Invalid [fc1]`, quotes the semantic stage, and the failing block is auto-revealed/selected |
| **ST-05** | Palette drag-and-drop creates a block | P1 | R | Drag `Dropout` from the palette onto empty canvas | Node count +1; the new card renders `Dropout` with `p=0.5`; inspector switches to *Dropout block* |
| **ST-05b** | Dropped block lands under the cursor at any zoom/pan | P1 | R | Zoom in, pan the pane, then drag `Dropout` onto the canvas | The drop point lies inside the new block's bounding box — `node.position` is flow space, so the conversion must go through `screenToFlowPosition()` |
| **ST-06** | Blocks can be wired by handle drag | P1 | R | Drag the new block's target handle onto a source handle | Edge count +1; the new wire appears in the ReactFlow edge layer |
| **ST-07** | Parameter edits propagate to validation | P1 | R | Select `conv1`, set `out_channels` 16 → 32, press `Validate` | Card summary shows `out_channels=32`; the reported parameter total changes and the traced shape becomes `32x…` |
| **ST-08** | Wire selection and deletion | P1 | R | Click a wire, then the `×` in *Selected wires* | Inspector lists `<source> → <target>` with friendly names; pressing `×` removes exactly that edge |
| **ST-09** | Group creation | P1 | R | Shift-click `conv1` and `act1`, press `⧉ Group (2)` | A `🗂 Group 1` card replaces them showing `2 blocks`; node count drops by 2 and gains 1 |
| **ST-10** | Group scope navigation | P1 | R | Double-click the group card | Breadcrumb becomes `Root / Group 1`; only the two members are visible. At **root** scope the wires crossing the boundary render as dashed portal stubs re-pointed at the group card; **inside** the group they are hidden, because their far end is out of scope |
| **ST-11** | Group rename | P2 | R | With the group selected, type a new name in the inspector | The card title, breadcrumb and `Ungroup "…"` label all update live |
| **ST-12** | Ungroup restores membership | P1 | R | Press `Ungroup (keep blocks)` | Members return to the root scope; the proxy card disappears; wires are intact |
| **ST-13** | Grouped graph still validates | P1 | R | With a group present, press `Validate` | `Valid ✓` — groups are a view-only concept, `serialize()` flattens them before the POST |
| **ST-14** | Copy / paste | P2 | R | Select a block, `Ctrl+C`, `Ctrl+V` | Notice `Pasted 1 block`; a clone appears offset by (60, 60) with a fresh id |
| **ST-15** | Duplicate shortcut | P2 | R | Select a block, `Ctrl+D` | Same as ST-14 in a single gesture |
| **ST-16** | Keyboard shortcuts are inert inside form fields | P2 | N | Focus the epochs input, press `Ctrl+V` | No paste occurs — the handler bails on `INPUT`/`TEXTAREA`/`SELECT` targets |
| **ST-17** | Multi-select delete | P1 | R | Box-select the canvas, press `Delete N blocks` | All selected blocks and their wires are removed; inspector returns to the empty state |
| **ST-18** | v1 JSON export | P1 | R | Press `⇩ JSON` | `visualml-graph.json` downloads; parses to `{version:1, app:"visualML", exportedAt, nodes, edges}` with positions and `parentId` retained |
| **ST-19** | v1 JSON import round-trip | P1 | R | Import the file from ST-18 | Notice `Imported … (7 nodes, 6 edges)`; the canvas is restored and validation re-runs automatically |
| **ST-20** | Malformed import is rejected cleanly | P1 | N | Import a file that is not a v1 graph | Notice `Import failed: …` naming the structural problem; the existing canvas is left untouched; no exception |
| **ST-21** | Python export | P1 | R | Press `⇩ .py` | `model.py` downloads; contains `class VisualNet`, concrete `nn.Conv2d(1, 16, …)` / `nn.Linear(…)` with resolved dimensions, and a runnable training loop |
| **ST-22** | Notebook export | P1 | R | Press `⇩ .ipynb` | `model.ipynb` downloads and parses as JSON with `nbformat: 4` and a non-empty `cells` array |
| **ST-23** | Export of an invalid graph fails loudly | P2 | N | Break the graph, press `⇩ .py` | Notice `Export failed: …`; no partial file is written |
| **ST-24** | JSON format guide | P2 | R | Press `i` | Modal with `Format` / `Available Nodes` tabs; `Available Nodes` lists all 8 palette kinds with their default params; `Copy guide` writes to the clipboard and notices `Format guide copied` |
| **ST-25** | Palette search | P2 | R | Type `conv`, then `zzz` | Filters to the Conv entry; `zzz` shows the `No blocks match "zzz".` empty state |
| **ST-26** | Training panel collapse | P3 | R | Click the `Training` header twice | Body hides then reappears; the chevron flips `▾`/`▸` |
| **ST-27** | Empty-graph guard | P2 | N | Delete every block, press `Validate` | Notice `Invalid: Graph is empty — drag blocks onto the canvas`; UI stays responsive |
| **ST-28** | Notice dismissal | P3 | R | Press the notice `×` | The banner unmounts |

### 2.3 Responsive / compatibility (iPhone 13, 390 × 664 CSS viewport)

| ID | Title | Pri | Type | Expected result |
|---|---|---|---|---|
| **MB-01** | Single-column layout below 880 px | P1 | C | `.main` collapses to one column; palette sits above the canvas as a horizontally scrolling strip; the inspector docks below |
| **MB-02** | No horizontal page overflow | P1 | C | `document.documentElement.scrollWidth ≤ clientWidth + 1` on every view |
| **MB-03** | Toolbar stays reachable | P1 | C | `Validate` and `🖼 Researchify` remain hit-testable; the top bar wraps rather than clipping |
| **MB-04** | Researchify modal fits the small viewport | P1 | C | Dialog width ≤ viewport − 32 px padding, `max-height: 85dvh`, preview image scales to 100 % width, all four action buttons reachable |
| **MB-05** | Researchify export works on mobile | P1 | C | RS-03 + RS-05 pass unchanged at 390 px |
| **MB-06** | Validation works on mobile | P1 | C | ST-02 passes; the summary table is scrollable within `max-height: 46dvh` |
| **MB-07** | Canvas retains a usable height | P2 | C | `.canvas` height ≥ 52 dvh; blocks are reachable. Note: at 390 px the seeded 7-block chain is wider than the canvas at ReactFlow's `minZoom` (0.5), so `fitView` centres rather than contains it and the user pans — the suite drives that pan with a real drag |
| **MB-08** | Inspector is reachable | P2 | C | Selecting a block scrolls/keeps the inspector in the document flow with `max-height: 40dvh` |

### 2.4 Cross-view regression sweep

| ID | View | Pri | Expected result |
|---|---|---|---|
| **SW-01** | Root canvas | P1 | GA-1…GA-4 hold |
| **SW-02** | Group interior scope | P1 | GA-1…GA-4 hold; portal stubs render |
| **SW-03** | JSON guide modal — Format tab | P1 | GA-1…GA-4 hold |
| **SW-04** | JSON guide modal — Available Nodes tab | P1 | GA-1…GA-4 hold |
| **SW-05** | Researchify modal — success | P1 | GA-1…GA-4 hold |
| **SW-06** | Researchify modal — error | P1 | GA-1…GA-4 hold (400 responses are handled, never thrown) |
| **SW-07** | Inspector — empty / block / group states | P1 | GA-1…GA-4 hold |
| **SW-08** | Training panel — collapsed and expanded | P1 | GA-1…GA-4 hold |
| **SW-09** | ImageFolder inspector branch + path help dialog | P2 | GA-1…GA-4 hold; help dialog opens and closes on `Escape` |

### 2.5 API contract (component level, exercised through the browser's own fetch)

| ID | Endpoint | Pri | Expected result |
|---|---|---|---|
| **AP-01** | `GET /api/health` | P1 | `200 {"ok":true,"service":"visualml-engine"}` |
| **AP-02** | `POST /api/validate` (valid) | P1 | `200` with `ok`, `order`, `params`, `config`, `shapes[]`, `warnings[]` |
| **AP-03** | `POST /api/validate` (invalid) | P1 | `400` with the dual envelope: a plain-string `detail` **and** a structured `error{stage,node_id,op,expected,got,reason,hint}` mirrored at the top level |
| **AP-04** | `POST /api/researchify/export` (invalid graph) | P1 | `400` with **byte-identical envelope shape** to AP-03 — this is what lets `DiagramModal` reuse `revealNode` unmodified |
| **AP-05** | `POST /api/researchify/export` format matrix | P1 | `svg → image/svg+xml`, `drawio → application/xml`, `png → 501` when `cairosvg` is absent |
| **AP-06** | CORS preflight | P1 | The configured origin is echoed; the browser performs no opaque failures |

### 2.6 Production bundle

The dev server runs React in `StrictMode`, which double-invokes effects. Two cases re-run the
critical path against `vite build` + `vite preview` so dev-only behaviour is never mistaken for
product behaviour.

| ID | Title | Pri | Type | Expected result |
|---|---|---|---|---|
| **PB-01** | Researchify fires exactly one export request in production | P1 | F | One `POST /api/researchify/export` on open (the dev server legitimately shows two) and a decoded 794 × 1123 preview |
| **PB-02** | Validation works on the built bundle | P1 | F | `Valid ✓`, a five-row Model Summary and traced shape badges, identical to the dev run |

---

## 3. Traceability

| Requirement | Cases |
|---|---|
| Researchify renders the wired graph as a publication figure | RS-01…RS-09 |
| Researchify fails like every other engine endpoint | RS-10…RS-12, AP-04 |
| Researchify does not regress the studio | ST-01…ST-28, SW-01…SW-09 |
| Feature is usable on a phone | MB-01…MB-08 |
| No runtime errors anywhere | GA-1…GA-3, SW-01…SW-09 |

## 4. Execution

```bash
cd tests/e2e
npm install
npx playwright test                       # both viewports, headed Chrome
npx playwright test --project=desktop-chrome
npx playwright test --project=iphone-13
npx playwright show-report
```

The config starts the engine on `:8099` and the view on `:5199`, reusing them if they are already up, so a developer's own `:5173` / `:8001` pair is never touched.

---

## 5. Execution record — 2026-09-18

| Run | Cases | Result |
|---|---|---|
| `desktop-chrome` (1440 × 1000, headed Chrome) | 38 | **38 PASS**, 0 fail (3 phone-only cases skipped) |
| `iphone-13` (390 × 664, DPR 3, touch, headed Chrome) | 38 | **38 PASS**, 0 fail (1 desktop-only case skipped) |
| Production bundle (`vite build` + `vite preview`) | 2 × 2 | **4 PASS** |
| Engine unit suite (`pytest tests/ engine/researchify/tests/`) | 83 | **83 PASS** |
| `tsc -b` + `vite build` | — | clean, 186 modules |

Totals: **76 browser assertions PASS / 0 FAIL**, zero uncaught page errors, zero unexpected
`console.error`, zero failed network requests. The only console errors observed were the
HTTP 400 bodies that the negative cases deliberately provoke; those are opted in per test via
`diagnostics.allow(...)` rather than globally suppressed.

## 6. Defect log

Three defects were found by this suite. All three were root-caused, fixed, and locked by an
assertion that fails if the fix is reverted.

### DEFECT-001 — validation errors render with an empty message (P1, fixed)

*Found by ST-27. Affected `view/src/App.tsx::validate` and `view/src/researchify/DiagramModal.tsx`.*

`ValidationError.to_dict()` populates **every** context field, so an error raised without an
explicit `reason` reaches the browser as `reason: ""`, not `null`. The renderer used
`inner?.reason ?? inner?.message ?? msg`, and `??` does not fall through an empty string — so
the notice collapsed to `Invalid:  (schema expected "" got "")` with no message at all.

The whole reason-less error family was affected, including the most common beginner mistakes:
empty graph, "Need exactly one input block", "Need exactly one output block", unknown block
kind, "Output block has no incoming wire", "Input block has no outgoing wire", and every
parameter error from `_int_param` / `_float_param`.

Fix: fall through on empty strings (`||`) for `reason`, and skip empty `expected` / `got`
instead of printing `expected ""`. The empty graph now reads
`Invalid: Graph is empty — drag blocks onto the canvas (schema)`.

### DEFECT-002 — the canvas covered the inspector on phone viewports (P1, fixed)

*Found by ST-08 on `iphone-13`. Affected `view/src/App.css`, `@media (max-width: 880px)`.*

The narrow-screen rule kept `.main` as a grid with `grid-template-rows: auto minmax(0, 1fr) auto`
while also making `.main` the scroll container and giving `.canvas` a `min-height: 52dvh`.
On a 390 × 664 viewport the middle track resolved to **12 px** while the canvas element stayed
**345 px** tall, so it overflowed its track and — being `position: relative` against a static
`.panel` — painted over the inspector and swallowed every pointer event aimed at it. Measured:

```
before   main rows 110.3px / 12.1px / 265.6px
         canvas  y 197.5 → 542.8      panel y 209.6 → 475.2   (fully overlapped)
         elementFromPoint(centre of .panel) → div.react-flow__pane
after    canvas  y 197.5 → 542.8      panel y 542.8 → 808.4   (main scrollHeight 721)
         elementFromPoint(centre of .panel) → the inspector
```

Every inspector control was unusable on a phone: delete block, delete wire, rename group,
ungroup, dataset fields, the upload input. Fix: below 880 px, stack the three panes with
`display: flex; flex-direction: column` and `flex: 0 0 auto`, letting `.main` scroll.

### DEFECT-003 — Model Summary always showed `—` for per-block parameters (P2, fixed)

*Found by ST-02. Affected `view/src/graph.ts` and `view/src/components/LogsPanel.tsx`.*

`/api/validate` returns each block's count as `num_params`; `LogsPanel` read `s.nodeParams`,
so the third column rendered `—` for every row. Verified against the live API: the engine sent
`{"id":"fc","num_params":7850}` while the table showed a dash. Fix: align the frontend type and
the component with the wire name. The seeded graph now shows `160` for `conv1` and `31370` for
`fc1`.

## 7. Observations (no change made)

- **React StrictMode double-fetch (development only).** Opening the Researchify modal issues
  two identical `POST /api/researchify/export` requests under `vite dev`, because StrictMode
  double-invokes effects. PB-01 proves the production bundle issues exactly one. No action
  needed; the suite asserts "1 or 2 identical payloads" in dev and "exactly 1" in production.
- **`fitView` cannot contain the seeded graph on a phone.** ReactFlow's `minZoom` is 0.5 and
  the 7-block chain is ~1540 flow units wide against a 390 px canvas, so `fitView` centres the
  graph and leaves the ends off-screen; the zoom-out control is correctly disabled. This is
  ordinary canvas behaviour, and the suite pans with a real drag to reach off-screen blocks.
- **Marquee selection covers only the visible canvas.** On a phone, `⧉ Group` / `Delete N blocks`
  therefore act on a subset. Correct behaviour, but worth knowing when writing phone tests.
