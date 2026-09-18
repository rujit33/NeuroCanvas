/**
 * ST-01 … ST-28 — existing studio behaviour (regression baseline).
 * Every interaction below uses real pointer movement / key events.
 */
import {
  btn,
  clickEdge,
  clickNode,
  connectBlocks,
  dismissNotice,
  doubleClickNode,
  downloadBytes,
  downloadText,
  dragPaletteBlock,
  expect,
  notice,
  openStudio,
  realClick,
  realDrag,
  sel,
  test,
} from "../helpers";
import type { Page } from "@playwright/test";

/** Shift+drag on the pane = ReactFlow box selection (selectionKeyCode="Shift"). */
async function boxSelectAll(page: Page) {
  const box = (await page.locator(sel.canvas).boundingBox())!;
  await page.keyboard.down("Shift");
  await realDrag(
    page,
    { x: box.x + 6, y: box.y + 6 },
    { x: box.x + box.width - 6, y: box.y + box.height - 6 },
    24,
  );
  await page.keyboard.up("Shift");
}

/** Clear the canvas: marquee-delete what is in view, fall back to single deletes. */
async function deleteAllBlocks(page: Page) {
  for (let guard = 0; guard < 15; guard += 1) {
    const ids = await page
      .locator(sel.nodes)
      .evaluateAll((els) => els.map((e) => e.getAttribute("data-id")!));
    if (ids.length === 0) return;
    await boxSelectAll(page);
    const bulk = page.locator(`${sel.panel} button`).filter({ hasText: /^Delete \d+ blocks?$/ });
    if (await bulk.count()) {
      await realClick(page, bulk);
      continue;
    }
    await clickNode(page, ids[0]);
    await realClick(page, page.locator(`${sel.panel} button:has-text("Delete block")`).first());
  }
  throw new Error("blocks remained after repeated deletes");
}

/** Bring the whole graph into view with the ReactFlow control (a real button). */
async function fitView(page: Page) {
  await realClick(page, page.locator(".react-flow__controls-fitview"));
  await page.waitForTimeout(250); // fitView transition
}

test.beforeEach(async ({ page }) => {
  await openStudio(page);
});

test("ST-01 seeded architecture loads with the expected topology", async ({ page }) => {
  for (const id of ["input", "conv1", "act1", "pool1", "flat1", "fc1", "output"]) {
    await expect(page.locator(sel.node(id))).toBeVisible();
  }
  await expect(page.locator(sel.edges)).toHaveCount(6);
  await expect(page.locator(sel.node("input")).locator(".ml-node-title")).toHaveText("Input");
  await expect(page.locator(sel.node("fc1")).locator(".ml-node-params")).toContainText("out_features=10");
});

test("ST-02/ST-03 Validate publishes the summary and shape badges", async ({ page }) => {
  await realClick(page, page.locator(btn.validate));

  await expect(page.locator(sel.notice)).toContainText("Valid ✓", { timeout: 45_000 });
  const msg = await notice(page);
  expect(msg).toMatch(/conv\(conv1\)/);
  expect(msg).toMatch(/\d+ params/);

  // ST-02 model summary table: one row per compute block
  const summary = page.locator(sel.summary);
  await expect(summary).toBeVisible();
  await expect(summary).toContainText("Model Summary");
  await expect(summary.locator("tbody tr")).toHaveCount(5); // conv, activation, pool, flatten, linear
  await expect(summary).toContainText("conv(conv1)");
  await expect(summary).toContainText("1x28x28 → 16x28x28");

  // DEFECT-003 regression lock: per-block parameter counts come back from
  // /api/validate as `num_params`; the column must show them, not a dash.
  const rows = await summary
    .locator("tbody tr")
    .evaluateAll((trs) => trs.map((tr) => [...tr.querySelectorAll("td")].map((td) => td.textContent!.trim())));
  expect(rows[0]).toEqual(["conv(conv1)", "1x28x28 → 16x28x28", "160"]); // 1*16*3*3 + 16
  expect(rows[4]).toEqual(["linear(fc1)", "3136 → 10", "31370"]); // 3136*10 + 10
  expect(rows.map((r) => r[2])).not.toContain("—");

  // ST-03 traced shapes decorate the canvas cards
  await expect(page.locator(sel.node("conv1")).locator(".ml-node-shape")).toHaveText("1x28x28→16x28x28");
  await expect(page.locator(sel.node("pool1")).locator(".ml-node-shape")).toHaveText("16x28x28→16x14x14");
  await expect(page.locator(sel.node("fc1")).locator(".ml-node-shape")).toHaveText("3136→10");
});

test("ST-04 invalid graph reports stage, node and hint, then reveals the block", async ({ page, diagnostics }) => {
  diagnostics.allow(/400 \(Bad Request\)/);
  // Remove Flatten and wire Pool straight into Linear -> 4D into a 2D-only block.
  await clickNode(page, "flat1");
  await expect(page.locator(sel.panel)).toContainText("Flatten block");
  await realClick(page, page.locator(`${sel.panel} button:has-text("Delete block")`));
  await expect(page.locator(sel.node("flat1"))).toHaveCount(0);
  await expect(page.locator(sel.edges)).toHaveCount(4);

  await connectBlocks(page, "pool1", "fc1");
  await expect(page.locator(sel.edges)).toHaveCount(5);

  await realClick(page, page.locator(btn.validate));
  await expect(page.locator(sel.notice)).toContainText("Invalid", { timeout: 45_000 });

  const msg = await notice(page);
  expect(msg, "structured error must name the failing block").toContain("[fc1]");
  expect(msg, "stage must be reported").toContain("semantic");
  expect(msg, "hint must be reported").toContain("Flatten");

  // revealNode() selected the offending block
  await expect(page.locator(sel.panel)).toContainText("Linear block");
});

test("ST-05 palette drag-and-drop creates a configured block", async ({ page }) => {
  const canvas = (await page.locator(sel.canvas).boundingBox())!;
  const drop = { x: canvas.x + canvas.width * 0.45, y: canvas.y + canvas.height * 0.7 };

  await dragPaletteBlock(page, "Dropout", drop);

  await expect(page.locator(sel.nodes)).toHaveCount(8);
  const dropout = page.locator(sel.nodes).filter({ hasText: "Regularize" });
  await expect(dropout).toHaveCount(1);
  await expect(dropout.locator(".ml-node-params")).toContainText("p=0.5");
  await expect(page.locator(sel.panel)).toContainText("Dropout block");
});

test("ST-05b dropped block lands under the cursor at any zoom or pan", async ({ page }) => {
  // node.position is flow space; using raw screen pixels put the block
  // hundreds of px away once fitView had zoomed, or clean off the canvas
  // after a pan. Exercise both transforms.
  for (let i = 0; i < 3; i += 1) {
    await realClick(page, page.locator(".react-flow__controls-zoomin"));
  }
  const canvas0 = (await page.locator(sel.canvas).boundingBox())!;
  await realDrag(
    page,
    { x: canvas0.x + 40, y: canvas0.y + 24 },
    { x: canvas0.x + canvas0.width - 60, y: canvas0.y + 24 },
    18,
  );
  await page.waitForTimeout(300);

  const transform = await page.locator(".react-flow__viewport").evaluate((el) => {
    const m = new DOMMatrixReadOnly(getComputedStyle(el).transform);
    return { zoom: m.a, tx: m.e, ty: m.f };
  });
  expect(
    Math.abs(transform.tx) + Math.abs(transform.ty) + Math.abs(transform.zoom - 1),
    "the viewport must actually be transformed for this to prove anything",
  ).toBeGreaterThan(20);

  const canvas = (await page.locator(sel.canvas).boundingBox())!;
  const drop = { x: canvas.x + canvas.width * 0.5, y: canvas.y + canvas.height * 0.5 };
  await dragPaletteBlock(page, "Dropout", drop);

  const dropout = page.locator(sel.nodes).filter({ hasText: "Regularize" });
  await expect(dropout).toHaveCount(1);
  const box = (await dropout.boundingBox())!;

  expect(drop.x, "cursor must be inside the new block horizontally").toBeGreaterThanOrEqual(box.x - 1);
  expect(drop.x).toBeLessThanOrEqual(box.x + box.width + 1);
  expect(drop.y, "cursor must be inside the new block vertically").toBeGreaterThanOrEqual(box.y - 1);
  expect(drop.y).toBeLessThanOrEqual(box.y + box.height + 1);
});

test("ST-06 wires can be removed and redrawn by handle drag", async ({ page }) => {
  // remove act1 -> pool1
  await clickEdge(page, "e3", ["act1", "pool1"]);
  await realClick(page, page.locator(".wires button.wire-del").first());
  await expect(page.locator(sel.edges)).toHaveCount(5);

  // redraw it with a real handle drag
  await connectBlocks(page, "act1", "pool1");
  await expect(page.locator(sel.edges)).toHaveCount(6);

  await realClick(page, page.locator(btn.validate));
  await expect(page.locator(sel.notice)).toContainText("Valid ✓", { timeout: 45_000 });
});

test("ST-07 parameter edits flow through to validation", async ({ page }) => {
  await realClick(page, page.locator(btn.validate));
  await expect(page.locator(sel.notice)).toContainText("Valid ✓", { timeout: 45_000 });
  const before = Number((await notice(page)).match(/·\s*(\d+)\s*params/)![1]);
  expect(before).toBeGreaterThan(0);

  await clickNode(page, "conv1");
  const outCh = page.locator(sel.panel).locator("label.field", { hasText: "Out channels" }).locator("input");
  await outCh.fill("32");
  await expect(page.locator(sel.node("conv1")).locator(".ml-node-params")).toContainText("out_channels=32");

  await realClick(page, page.locator(btn.validate));
  await expect(page.locator(sel.node("conv1")).locator(".ml-node-shape")).toHaveText("1x28x28→32x28x28", {
    timeout: 45_000,
  });
  const after = Number((await notice(page)).match(/·\s*(\d+)\s*params/)![1]);
  expect(after).toBeGreaterThan(before);
});

test("ST-08 wire selection and deletion from the inspector", async ({ page }) => {
  await clickEdge(page, "e3", ["act1", "pool1"]);

  const wires = page.locator(".wires");
  await expect(wires).toBeVisible();
  await expect(wires).toContainText("Activation (act1) → Pool (pool1)");

  await realClick(page, wires.locator("button.wire-del").first());
  await expect(page.locator(sel.edge("e3"))).toHaveCount(0);
  await expect(page.locator(sel.edges)).toHaveCount(5);
});

test("ST-09…ST-13 group, rename, validate, open scope, ungroup", async ({ page }) => {
  await clickNode(page, "conv1");
  await clickNode(page, "act1", { modifiers: ["Shift"] });

  const groupBtn = page.locator(btn.group);
  await expect(groupBtn).toContainText("Group (2)");
  await realClick(page, groupBtn);

  // ST-09
  const groupCard = page.locator(sel.groupNodes);
  await expect(groupCard).toHaveCount(1);
  await expect(groupCard).toContainText("Group 1");
  await expect(groupCard).toContainText("2 blocks");
  await expect(page.locator(sel.nodes)).toHaveCount(6); // 7 - 2 members + 1 proxy
  // wires crossing the boundary become dashed portal stubs at root scope
  await expect(page.locator(sel.edges)).toHaveCount(5);

  // ST-11 rename
  const nameInput = page.locator(sel.panel).locator("label.field input").first();
  await nameInput.fill("Feature Extractor");
  await expect(groupCard).toContainText("Feature Extractor");
  await expect(page.locator(sel.crumbs)).toBeVisible();

  // ST-13 grouped graph still validates (groups are view-only, serialize() flattens)
  await realClick(page, page.locator(btn.validate));
  await expect(page.locator(sel.notice)).toContainText("Valid ✓", { timeout: 45_000 });
  await dismissNotice(page);

  // ST-10 open the group scope
  await doubleClickNode(page, groupCard);
  await expect(page.locator(sel.crumbs)).toContainText("Root");
  await expect(page.locator(sel.crumbs)).toContainText("Feature Extractor");
  await expect(page.locator(sel.nodes)).toHaveCount(2);
  await expect(page.locator(sel.node("conv1"))).toBeVisible();
  await expect(page.locator(sel.node("act1"))).toBeVisible();
  await expect(page.locator(sel.node("pool1"))).toHaveCount(0);

  // back to root
  await realClick(page, page.locator(`${sel.crumbs} button:has-text("Root")`));
  await expect(page.locator(sel.nodes)).toHaveCount(6);

  // ST-12 ungroup restores membership and wiring
  await clickNode(page, groupCard);
  await realClick(page, page.locator(`${sel.panel} button:has-text("Ungroup (keep blocks)")`));
  await expect(page.locator(sel.nodes)).toHaveCount(7);
  await expect(page.locator(sel.groupNodes)).toHaveCount(0);
  await expect(page.locator(sel.edges)).toHaveCount(6);
});

test("ST-14/ST-15/ST-16 copy, paste, duplicate and form-field immunity", async ({ page }) => {
  await clickNode(page, "conv1");
  await page.keyboard.press("Control+c");
  await expect(page.locator(sel.notice)).toContainText("Copied 1 block");

  await page.keyboard.press("Control+v");
  await expect(page.locator(sel.notice)).toContainText("Pasted 1 block");
  await expect(page.locator(sel.nodes)).toHaveCount(8);

  // ST-15 duplicate in one gesture
  await clickNode(page, "pool1");
  await page.keyboard.press("Control+d");
  await expect(page.locator(sel.notice)).toContainText("Pasted 1 block");
  await expect(page.locator(sel.nodes)).toHaveCount(9);

  // ST-16 shortcut must not fire while typing in a form control
  const epochs = page.locator('header.topbar label:has-text("epochs") input');
  await epochs.focus();
  await page.keyboard.press("Control+v");
  await page.waitForTimeout(300);
  await expect(page.locator(sel.nodes)).toHaveCount(9);
});

test("ST-17/ST-27 multi-select delete then empty-graph guard", async ({ page, diagnostics }) => {
  diagnostics.allow(/400 \(Bad Request\)/);
  const before = await page.locator(sel.nodes).count();
  await boxSelectAll(page);

  const delAll = page.locator(`${sel.panel} button`).filter({ hasText: /^Delete \d+ blocks$/ });
  await expect(delAll).toBeVisible();
  const picked = Number((await delAll.textContent())!.match(/Delete (\d+) blocks/)![1]);
  expect(picked).toBeGreaterThan(1);
  await realClick(page, delAll);
  // the marquee selects exactly what it covers — on a phone canvas that is a
  // subset of the graph, so assert the delta rather than a clean sweep
  await expect(page.locator(sel.nodes)).toHaveCount(before - picked);

  await deleteAllBlocks(page);
  await expect(page.locator(sel.nodes)).toHaveCount(0);
  await expect(page.locator(sel.edges)).toHaveCount(0);

  // ST-27
  await realClick(page, page.locator(btn.validate));
  await expect(page.locator(sel.notice)).toContainText("Graph is empty", { timeout: 45_000 });

  // DEFECT-001 regression lock: ValidationError.to_dict() fills every field, so a
  // reason-less error arrives as reason:"" and `??` used to render an empty notice.
  const empty = await notice(page);
  expect(empty).toContain("drag blocks onto the canvas");
  expect(empty, "empty-string error context must not leak into the notice").not.toMatch(/expected ""|got ""/);
  await expect(page.locator(btn.validate)).toBeEnabled();
});

test("ST-18/ST-19 v1 JSON export then import round-trip", async ({ page }) => {
  const { name, body } = await downloadText(page, () => realClick(page, page.locator(btn.exportJson)));
  expect(name).toBe("visualml-graph.json");

  const doc = JSON.parse(body);
  expect(doc.version).toBe(1);
  expect(doc.app).toBe("visualML");
  expect(typeof doc.exportedAt).toBe("string");
  expect(doc.nodes).toHaveLength(7);
  expect(doc.edges).toHaveLength(6);
  expect(doc.nodes[0]).toMatchObject({ id: "input", type: "ml", position: { x: 40, y: 180 } });
  expect(doc.nodes[0].data).toMatchObject({ kind: "input" });

  // mutate the canvas, then import the saved file back
  await clickNode(page, "conv1");
  await realClick(page, page.locator(`${sel.panel} button:has-text("Delete block")`));
  await expect(page.locator(sel.nodes)).toHaveCount(6);

  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    realClick(page, page.locator(btn.importJson)),
  ]);
  await chooser.setFiles({
    name: "visualml-graph.json",
    mimeType: "application/json",
    buffer: Buffer.from(body),
  });

  await expect(page.locator(sel.nodes)).toHaveCount(7);
  await expect(page.locator(sel.edges)).toHaveCount(6);
  // import auto-validates
  await expect(page.locator(sel.summary)).toBeVisible({ timeout: 45_000 });
  expect(await notice(page)).toMatch(/Imported visualml-graph\.json \(7 nodes, 6 edges\)|Valid ✓/);
});

test("ST-20 malformed import is rejected without touching the canvas", async ({ page }) => {
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    realClick(page, page.locator(btn.importJson)),
  ]);
  await chooser.setFiles({
    name: "broken.json",
    mimeType: "application/json",
    buffer: Buffer.from('{"nodes":[{"id":"a","data":{"kind":"conv"}}],"edges":[]}'),
  });

  await expect(page.locator(sel.notice)).toContainText("Import failed");
  expect(await notice(page)).toContain("position must be {x: number, y: number}");
  await expect(page.locator(sel.nodes)).toHaveCount(7);
  await expect(page.locator(sel.edges)).toHaveCount(6);
});

test("ST-21/ST-22 Python and notebook export carry resolved dimensions", async ({ page }) => {
  const py = await downloadText(page, () => realClick(page, page.locator(btn.exportPy)));
  expect(py.name).toBe("model.py");
  expect(py.body).toContain("class VisualNet");
  expect(py.body).toMatch(/nn\.Conv2d\(1, 16, kernel_size=3, stride=1, padding=1\)/);
  expect(py.body).toMatch(/nn\.Linear\(3136, 10\)/);
  expect(py.body).toContain("nn.Flatten()");
  await expect(page.locator(sel.notice)).toContainText("Exported model.py");

  const nb = await downloadText(page, () => realClick(page, page.locator(btn.exportNb)));
  expect(nb.name).toBe("model.ipynb");
  const doc = JSON.parse(nb.body);
  expect(doc.nbformat).toBe(4);
  expect(Array.isArray(doc.cells)).toBe(true);
  expect(doc.cells.length).toBeGreaterThan(0);
  await expect(page.locator(sel.notice)).toContainText("Exported model.ipynb");
});

test("ST-23 exporting an invalid graph fails loudly", async ({ page, diagnostics }) => {
  diagnostics.allow(/400 \(Bad Request\)/);
  await clickNode(page, "flat1");
  await realClick(page, page.locator(`${sel.panel} button:has-text("Delete block")`));

  await realClick(page, page.locator(btn.exportPy));
  await expect(page.locator(sel.notice)).toContainText("Export failed", { timeout: 45_000 });
});

test("ST-24 JSON format guide, both tabs, and clipboard copy", async ({ page }) => {
  await realClick(page, page.locator(btn.guide));

  const guide = page.locator("div.panel", { hasText: "visualML v1 JSON format" });
  await expect(guide).toBeVisible();
  await expect(guide.locator("pre").first()).toContainText('"app": "visualML"');

  await realClick(page, guide.locator('button:has-text("Available Nodes")'));
  for (const kind of ["input", "conv", "activation", "pool", "flatten", "linear", "dropout", "output"]) {
    await expect(guide.locator("code").filter({ hasText: new RegExp(`^${kind}$`) })).toHaveCount(1);
  }

  await realClick(page, guide.locator('button:has-text("Format")'));
  await realClick(page, guide.locator('button:has-text("Copy guide")'));
  await expect(page.locator(sel.notice)).toContainText("Format guide copied");
  const clip = await page.evaluate(() => navigator.clipboard.readText());
  expect(clip).toContain("visualML v1 JSON graph format");

  await realClick(page, guide.locator('button:has-text("Close")'));
  await expect(guide).toHaveCount(0);
});

test("ST-25 palette search filters and shows an empty state", async ({ page }) => {
  const search = page.locator(".palette-search input");
  await expect(page.locator(sel.paletteItem)).toHaveCount(8);

  await search.fill("conv");
  await expect(page.locator(sel.paletteItem)).toHaveCount(1);
  await expect(page.locator(sel.paletteItem)).toContainText("Conv");

  await search.fill("zzz");
  await expect(page.locator(sel.paletteItem)).toHaveCount(0);
  await expect(page.locator(".palette-empty")).toContainText("No blocks match");

  await search.fill("");
  await expect(page.locator(sel.paletteItem)).toHaveCount(8);
});

test("ST-26/ST-28 training panel collapse and notice dismissal", async ({ page }) => {
  const logs = page.locator(sel.logs);
  await expect(logs.locator(".logs-body")).toBeVisible();

  await realClick(page, logs.locator(".logs-head"));
  await expect(logs).toHaveClass(/closed/);
  await expect(logs.locator(".chev")).toHaveText("▸");

  await realClick(page, logs.locator(".logs-head"));
  await expect(logs).not.toHaveClass(/closed/);
  await expect(logs.locator(".logs-body")).toBeVisible();

  // ST-28
  await realClick(page, page.locator(btn.exportJson));
  await expect(page.locator(".notice")).toBeVisible();
  await realClick(page, page.locator('.notice button[title="Dismiss"]'));
  await expect(page.locator(".notice")).toHaveCount(0);
});

test("ST-extra fitView centres the graph in the canvas", async ({ page }) => {
  await fitView(page);
  const canvas = (await page.locator(sel.canvas).boundingBox())!;
  const first = (await page.locator(sel.node("input")).boundingBox())!;
  const last = (await page.locator(sel.node("output")).boundingBox())!;
  const graphLeft = Math.min(first.x, last.x);
  const graphRight = Math.max(first.x + first.width, last.x + last.width);
  const graphW = graphRight - graphLeft;

  // fitView always centres; it can only contain the graph when the canvas is
  // wide enough — ReactFlow will not zoom below minZoom (0.5), which a 390px
  // phone canvas hits with this 7-block chain.
  expect(Math.abs((graphLeft + graphRight) / 2 - (canvas.x + canvas.width / 2))).toBeLessThanOrEqual(4);
  if (graphW <= canvas.width) {
    expect(graphLeft).toBeGreaterThanOrEqual(canvas.x - 2);
    expect(graphRight).toBeLessThanOrEqual(canvas.x + canvas.width + 2);
  } else {
    const zoom = await page.locator(".react-flow__viewport").evaluate((el) => {
      const m = getComputedStyle(el).transform.match(/matrix\(([-\d.]+)/);
      return m ? Number(m[1]) : 1;
    });
    expect(zoom, "clamped at ReactFlow minZoom").toBeCloseTo(0.5, 2);
  }

  const { bytes } = await downloadBytes(page, () => realClick(page, page.locator(btn.exportJson)));
  expect(bytes.byteLength).toBeGreaterThan(500);
});
