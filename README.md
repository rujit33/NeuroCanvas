<div align="center">

# ◈ VisualML

### Build neural networks the way you think about them — as blocks and arrows.

Drag blocks onto a canvas. Wire them together. VisualML infers every tensor shape,
catches your mistakes in plain English, and hands you back a trained model, runnable
PyTorch code, or a publication-ready figure.

**[▶ Try it live](https://neuro-canvas-front.vercel.app/)** · [Engineering report](implementation.md) · [Test plan](tests/e2e/TEST_PLAN.md)

![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-6-3178C6?logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-83%20unit%20%2B%2076%20browser-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

![VisualML studio](previews/home.png)

</div>

---

## The problem

Building even a small CNN in PyTorch means knowing datasets, dataloaders, training loops,
checkpointing, device handling — and doing tensor arithmetic in your head. Get one
`in_features` wrong and you get a stack trace fifteen frames deep that says nothing about
which layer you meant to change.

**VisualML removes all of it.** Conv and Linear layers infer their input size from whatever
flows into them, so you think in blocks and data flow. When something *is* wrong, you get a
sentence, not a traceback:

> **Invalid [fc1]:** incoming pool output is 4D *(semantic linear expected "2D [B,F]" got "4D [B,C,H,W]")* — **Add Flatten between pool1 and 'fc1'**

…and the canvas jumps straight to the offending block, opening any collapsed groups hiding it.

---

## What you get

<table>
<tr>
<td width="33%" valign="top">

### 🧱 A real canvas

Eight blocks — Input, Conv, Activation, Pool, Flatten, Linear, Dropout, Output — wired into
**any DAG**. Chains, branches, skip connections. Unlimited instances. Drag, wire, box-select,
copy, paste, duplicate.

</td>
<td width="33%" valign="top">

### 🗂 Groups that scale

Fold a dozen blocks into a named card — *"Encoder"*, *"Classifier head"* — double-click to
open it, nest groups inside groups. Wires crossing the boundary render as dashed portals, so
a 40-block model still reads at a glance.

</td>
<td width="33%" valign="top">

### 🔍 Shapes everywhere

Every card shows `1x28x28→16x28x28`, computed by actually running your graph server-side.
The Model Summary lists topological order, per-block shapes and parameter counts, and the
total.

</td>
</tr>
<tr>
<td valign="top">

### 🛡 Validation that teaches

A six-stage pipeline — schema → structural → semantic → params → trace → dataset — names the
block, what it expected, what it got, why, and how to fix it. Plus non-blocking warnings:
redundant flattens, `p=0` dropout, 1×1 spatial collapse, softmax before cross-entropy.

</td>
<td valign="top">

### 📦 Take it with you

Export standalone **`model.py`** or **`model.ipynb`** with every dimension resolved to a
concrete number — a clean `nn.Sequential` for chains, a small executor for branched graphs.
Train in the app and download `.pt` / `.pth` / `.pkl`.

</td>
<td valign="top">

### 🖼 Researchify

One click turns your canvas into a **publication-ready A4 figure** — vector **SVG**, **PNG**,
or an editable **draw.io** file — with your colours, your group boxes and the *real* traced
tensor dimensions on every arrow.

</td>
</tr>
</table>

---

## 🖼 Researchify — from canvas to paper

Your architecture diagram is already drawn. Why redraw it in PowerPoint?

Researchify renders the graph you actually built onto a fixed A4 page: rounded blocks in the
palette colours, top-level groups as titled pastel boxes, orthogonal connectors, and each wire
labelled with the tensor that flows through it — `16x14x14 -> 3136` — taken straight from the
shape tracer, not typed by hand.

| Format | Use it for |
|---|---|
| **SVG** | Papers and slides. Vector, editable in Inkscape / Illustrator. |
| **PNG** | Anywhere that wants a bitmap. Rasterised in your browser at 2.5×, no round trip. |
| **draw.io** | Keep editing. Opens in diagrams.net with real vertices and orthogonal edges. |

If the graph doesn't validate, the modal says exactly why and offers a **Reveal** button that
takes you to the block.

<div align="center">

![Grouped model view](previews/grouped.png)

</div>

---

## 🤖 Built for the AI workflow

Press **`i`** for the format guide, copy it, and ask any LLM:

> *"Create a visualML v1 JSON graph with nodes/edges matching this schema. Only output JSON."*

Import the reply. The canvas fills in, validation runs automatically, and you iterate from
there. The **Available Nodes** tab ships a copy-paste snippet with default params for every
block, so the model gets the schema right the first time.

Graphs round-trip losslessly — positions, groups, wires, parameters — as
`visualml-graph.json`. Unknown block kinds load as-is, so a graph saved today still opens
tomorrow.

---

## 60-second start

```bash
git clone https://github.com/rujit33/NeuroCanvas.git && cd NeuroCanvas

# engine — FastAPI + PyTorch
cd engine && pip install -r requirements.txt
python -m uvicorn main:app --reload --port 8001

# view — React + Vite (new terminal)
cd view && npm install && npm run dev
```

Open <http://localhost:5173>. A working CNN is already on the canvas — press **Validate**.

> **Note on the hosted demo:** the **▶ Train** button is commented out in
> [`view/src/App.tsx`](view/src/App.tsx) so the free 512 MB backend survives. Validate, Export,
> Researchify and JSON import/export all work in the demo. Uncomment one line to train locally,
> where you have RAM and a GPU.

---

## How it works

```
   ┌──────────────────────────── view (React + ReactFlow) ────────────────────────────┐
   │  canvas + inspector  →  serialize()  →  flat {nodes, edges}   (groups dropped)   │
   └──────────────────────────────────────┬──────────────────────────────────────────┘
                                          │  HTTP / WebSocket
   ┌──────────────────────────────────────┴──────── engine (FastAPI + PyTorch) ───────┐
   │  validate_pipeline:  schema → structural → semantic → params → trace → dataset   │
   │  GraphExecutor:      lazy nn.Conv2d / nn.Linear sized by a real dry-run trace    │
   │  ↳ shapes  ↳ param counts  ↳ training  ↳ model.py / .ipynb  ↳ SVG / PNG / draw.io│
   └─────────────────────────────────────────────────────────────────────────────────┘
```

Groups are a view-only idea — the engine only ever sees a flat graph, which is why they cost
nothing. Every shape you see anywhere in the product comes from one place: the engine running
your graph on a dummy batch and recording what came out.

Full details — module by module, flow by flow — are in **[implementation.md](implementation.md)**.

---

## Verified, not assumed

| Layer | Coverage |
|---|---|
| **Engine** | 83 pytest cases — every validation stage's failure mode, branch merges, JSON round-trip equivalence, generated `.py` that actually compiles and runs, and a hardening suite covering upload containment, dataset label alignment and figure-export correctness. |
| **Browser** | 76 Playwright assertions in **headed Chrome** with real pointer input, at **1440×1000** and on an **iPhone 13** viewport. |
| **Every view** | Canvas, group scope, both guide tabs, the Researchify modal in success *and* error states, the inspector's three states, the training dock — all swept for console errors, page errors and failed requests. |

```bash
python -m pytest tests/ engine/researchify/tests/ -q   # 83 passed
cd tests/e2e && npm install && npx playwright test     # 76 passed
```

The suite runs on its own ports (`5199` / `8099`) so it never disturbs your dev servers.
See the [test plan](tests/e2e/TEST_PLAN.md) for the full case catalogue and defect log.

---

## Stack

| | |
|---|---|
| **Frontend** | React 19 · ReactFlow 11 · TypeScript 6 · Vite 8 — zero chart or UI-kit dependencies |
| **Backend** | FastAPI · Pydantic v2 · PyTorch 2 · NumPy · Pillow — no torchvision |
| **Datasets** | `synthetic` (zero setup) · `mnist` (auto-download) · `imagefolder` (your own images, zip upload supported) |
| **Testing** | pytest · Playwright |

---

## Honest limits

CPU-only training, one input and one output, `cross_entropy` with `adam`/`sgd`. Branch merges
are element-add and need matching shapes. Training jobs live in memory in a single process —
bounded, but with no queue, no auth and no persistence across restarts. Researchify fits one A4
page rather than paginating. The full list is in [implementation.md §11](implementation.md).


![Image description](rujit33-neurocanvas-diagram.png)


---

## License

[MIT](LICENSE) © Rujit
