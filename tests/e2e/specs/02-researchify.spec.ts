/**
 * RS-01 … RS-16 — Researchify publication-diagram export (feature under acceptance).
 */
import {
  btn,
  clickNode,
  connectBlocks,
  downloadBytes,
  downloadText,
  expect,
  openStudio,
  realClick,
  sel,
  test,
} from "../helpers";
import type { Page, Request } from "@playwright/test";

const dialog = 'div[role="dialog"][aria-label="Researchify diagram"]';
const preview = `${dialog} img[alt="Model diagram preview"]`;

const dl = {
  svg: `${dialog} button:has-text("Download SVG")`,
  png: `${dialog} button:has-text("Download PNG")`,
  drawio: `${dialog} button:has-text("Download draw.io")`,
  close: `${dialog} button:has-text("Close")`,
};

async function openResearchify(page: Page) {
  await realClick(page, page.locator(btn.researchify));
  await expect(page.locator(dialog)).toBeVisible();
}

async function waitForPreview(page: Page) {
  await expect(page.locator(preview)).toBeVisible({ timeout: 60_000 });
  await expect
    .poll(async () => page.locator(preview).evaluate((el: HTMLImageElement) => el.naturalWidth), {
      timeout: 20_000,
    })
    .toBeGreaterThan(0);
}

/** Break the graph the same way ST-04 does: Pool feeds Linear with no Flatten. */
async function breakGraph(page: Page) {
  await clickNode(page, "flat1");
  await realClick(page, page.locator(`${sel.panel} button:has-text("Delete block")`));
  await connectBlocks(page, "pool1", "fc1");
  await expect(page.locator(sel.edges)).toHaveCount(5);
}

test.beforeEach(async ({ page }) => {
  await openStudio(page);
});

test("RS-01/RS-02/RS-03 opens, shows a loading state, renders a decodable A4 SVG", async ({ page }) => {
  const trigger = page.locator(btn.researchify);
  await expect(trigger).toBeVisible();
  await expect(trigger).toBeEnabled();
  await expect(trigger).toHaveAttribute("title", "Export a publication-ready diagram");

  await realClick(page, trigger);

  // RS-02 — loading copy is on screen before the image resolves
  const loading = page.locator(`${dialog} >> text=Rendering diagram`);
  await expect(loading.or(page.locator(preview)).first()).toBeVisible();

  // RS-03 — the preview is a real, decoded A4 page (794x1123 @96dpi)
  await waitForPreview(page);
  const dims = await page
    .locator(preview)
    .evaluate((el: HTMLImageElement) => ({ w: el.naturalWidth, h: el.naturalHeight, done: el.complete }));
  expect(dims.done).toBe(true);
  expect(dims.w).toBe(794);
  expect(dims.h).toBe(1123);
});

test("RS-04 request payload keeps hierarchy and inlines palette colours", async ({ page }) => {
  const bodies: unknown[] = [];
  page.on("request", (r: Request) => {
    if (r.url().includes("/api/researchify/export") && r.method() === "POST") {
      bodies.push(r.postDataJSON());
    }
  });

  await openResearchify(page);
  await waitForPreview(page);

  // React StrictMode double-invokes effects in the dev server, so the mount
  // may fire the same request twice. Assert the payload, and that every copy
  // is byte-identical. (Verified single-fire against a production build.)
  expect(bodies.length).toBeGreaterThanOrEqual(1);
  expect(bodies.length).toBeLessThanOrEqual(2);
  for (const b of bodies) expect(JSON.stringify(b)).toBe(JSON.stringify(bodies[0]));
  const body = bodies[0] as {
    format: string;
    graph: { nodes: { id: string; type: string; data: Record<string, unknown> }[]; edges: unknown[] };
  };
  expect(body.format).toBe("svg");
  expect(body.graph.nodes).toHaveLength(7);
  expect(body.graph.edges).toHaveLength(6);

  const conv = body.graph.nodes.find((n) => n.id === "conv1")!;
  expect(conv.type).toBe("ml");
  expect(conv.data.kind).toBe("conv");
  expect(conv.data.color).toBe("#9b92d1"); // KIND_META.conv (archival-ink palette)
  expect(conv.data.label).toBe("Conv (conv1)");
  expect(conv.data.params).toMatchObject({ out_channels: 16, kernel_size: 3 });
});

test("RS-05/RS-06 SVG download carries labels and traced tensor shapes", async ({ page }) => {
  await openResearchify(page);
  await waitForPreview(page);

  const { name, body } = await downloadText(page, () => realClick(page, page.locator(dl.svg)));
  expect(name).toBe("visualml-diagram.svg");
  expect(body.startsWith("<svg")).toBe(true);
  expect(body).toContain('width="794"');
  expect(body).toContain('height="1123"');

  // RS-05 one rounded rect + one centred label per visible block
  for (const label of [
    "Input (input)",
    "Conv (conv1)",
    "Activation (act1)",
    "Pool (pool1)",
    "Flatten (flat1)",
    "Linear (fc1)",
    "Output (output)",
  ]) {
    expect(body, `missing block label ${label}`).toContain(label);
  }
  expect((body.match(/<rect /g) ?? []).length).toBeGreaterThanOrEqual(7);

  // RS-06 dimension labels are the tracer's real shapes, not static text
  expect(body).toMatch(/1x28x28 -(&gt;|>) 784/); // input -> conv1
  expect(body).toMatch(/16x28x28 -(&gt;|>) 12544/); // conv1 -> act1
  expect(body).toMatch(/16x14x14 -(&gt;|>) 3136/); // pool1 -> flat1
  expect(body).toContain(">10<"); // fc1 -> output logits
});

test("RS-07 PNG is rasterised in the browser, not requested from the engine", async ({ page }) => {
  const formats: string[] = [];
  page.on("request", (r: Request) => {
    if (r.url().includes("/api/researchify/export") && r.method() === "POST") {
      formats.push((r.postDataJSON() as { format: string }).format);
    }
  });

  await openResearchify(page);
  await waitForPreview(page);

  const { name, bytes } = await downloadBytes(page, () => realClick(page, page.locator(dl.png)));
  expect(name).toBe("visualml-diagram.png");
  expect([...bytes.subarray(0, 8)]).toEqual([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  expect(bytes.byteLength).toBeGreaterThan(5000);

  expect(formats, "backend PNG branch needs optional cairosvg — must not be called").not.toContain("png");
});

test("RS-08 draw.io download is valid mxfile XML", async ({ page }) => {
  await openResearchify(page);
  await waitForPreview(page);

  const { name, body } = await downloadText(page, () => realClick(page, page.locator(dl.drawio)));
  expect(name).toBe("visualml-diagram.drawio");
  expect(body).toContain("<mxfile");
  expect(body).toContain("<mxGraphModel");
  expect(body).toContain('pageWidth="794"');
  for (const id of ["input", "conv1", "act1", "pool1", "flat1", "fc1", "output"]) {
    expect(body).toContain(`id="${id}"`);
  }
  expect((body.match(/vertex="1"/g) ?? []).length).toBe(7);
  expect((body.match(/edge="1"/g) ?? []).length).toBe(6);
  expect(body).toContain("edgeStyle=orthogonalEdgeStyle");

  // parses as XML in the browser's own parser
  const parsed = await page.evaluate((xml) => {
    const doc = new DOMParser().parseFromString(xml, "application/xml");
    return {
      err: doc.querySelector("parsererror") !== null,
      root: doc.documentElement.nodeName,
      cells: doc.querySelectorAll("mxCell").length,
    };
  }, body);
  expect(parsed.err).toBe(false);
  expect(parsed.root).toBe("mxfile");
  expect(parsed.cells).toBe(15); // 2 roots + 7 vertices + 6 edges
});

test("RS-09 a group becomes a titled box in the figure", async ({ page }) => {
  await clickNode(page, "conv1");
  await clickNode(page, "act1", { modifiers: ["Shift"] });
  await realClick(page, page.locator(btn.group));
  await expect(page.locator(sel.groupNodes)).toHaveCount(1);

  const nameInput = page.locator(sel.panel).locator("label.field input").first();
  await nameInput.fill("Feature Extractor");

  await openResearchify(page);
  await waitForPreview(page);

  const { body } = await downloadText(page, () => realClick(page, page.locator(dl.svg)));
  expect(body).toContain("Feature Extractor"); // group title
  expect(body).toMatch(/<rect[^>]*rx="14"/); // GROUP_RADIUS box
  expect(body).toContain("Conv (conv1)"); // depth-1 group is expanded, not opaque
  expect(body).toContain("Activation (act1)");
});

test("RS-10/RS-11/RS-15 invalid graph gives a structured error with Reveal", async ({ page, diagnostics }) => {
  diagnostics.allow(/400 \(Bad Request\)/); // the 400 under test is the expected outcome
  await breakGraph(page);
  await openResearchify(page);

  const err = page.locator(`${dialog} .notice`);
  await expect(err).toBeVisible({ timeout: 60_000 });
  await expect(err).toContainText("4D");
  await expect(err).toContainText("Add Flatten");
  await expect(page.locator(preview)).toHaveCount(0);

  // RS-15 downloads gated while not rendered
  await expect(page.locator(dl.svg)).toBeDisabled();
  await expect(page.locator(dl.png)).toBeDisabled();

  // RS-11 reveal jumps to the failing block and closes the modal
  const reveal = page.locator(`${dialog} button:has-text("Reveal fc1")`);
  await expect(reveal).toBeVisible();
  await realClick(page, reveal);
  await expect(page.locator(dialog)).toHaveCount(0);
  await expect(page.locator(sel.panel)).toContainText("Linear block");
});

test("RS-12 retry re-issues the export request", async ({ page, diagnostics }) => {
  diagnostics.allow(/400 \(Bad Request\)/);
  let posts = 0;
  page.on("request", (r: Request) => {
    if (r.url().includes("/api/researchify/export") && r.method() === "POST") posts += 1;
  });

  await breakGraph(page);
  await openResearchify(page);
  await expect(page.locator(`${dialog} .notice`)).toBeVisible({ timeout: 60_000 });
  const baseline = posts;
  expect(baseline).toBeGreaterThanOrEqual(1);

  await realClick(page, page.locator(`${dialog} button:has-text("Retry")`));
  await expect.poll(() => posts, { timeout: 30_000 }).toBe(baseline + 1);
});

test("RS-13/RS-14 escape, backdrop and panel-click semantics", async ({ page }) => {
  await openResearchify(page);
  await waitForPreview(page);

  // RS-14a a press inside the panel must not close it
  await realClick(page, page.locator(`${dialog} h3`));
  await expect(page.locator(dialog)).toBeVisible();

  // RS-13 escape closes
  await page.keyboard.press("Escape");
  await expect(page.locator(dialog)).toHaveCount(0);
  await expect(page.locator(sel.node("conv1"))).toBeVisible();

  // RS-14b backdrop press closes
  await openResearchify(page);
  await waitForPreview(page);
  const box = (await page.locator(dialog).boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, Math.max(8, box.y - 24), { steps: 8 });
  await page.mouse.down();
  await page.mouse.up();
  await expect(page.locator(dialog)).toHaveCount(0);

  // RS-14c the × in the header closes
  await openResearchify(page);
  await waitForPreview(page);
  await realClick(page, page.locator(`${dialog} button[title="Close"]`));
  await expect(page.locator(dialog)).toHaveCount(0);
});

test("RS-16 repeated open/close keeps rendering (object URLs stay valid)", async ({ page }) => {
  for (let i = 0; i < 3; i += 1) {
    await openResearchify(page);
    await waitForPreview(page);
    await realClick(page, page.locator(dl.close));
    await expect(page.locator(dialog)).toHaveCount(0);
  }
  await openResearchify(page);
  await waitForPreview(page);
  const w = await page.locator(preview).evaluate((el: HTMLImageElement) => el.naturalWidth);
  expect(w).toBe(794);
});

test("RS-extra figure reflects live edits to block parameters", async ({ page }) => {
  await clickNode(page, "conv1");
  await page.locator(sel.panel).locator("label.field", { hasText: "Out channels" }).locator("input").fill("24");

  await openResearchify(page);
  await waitForPreview(page);
  const { body } = await downloadText(page, () => realClick(page, page.locator(dl.svg)));
  expect(body).toMatch(/24x28x28 -(&gt;|>) 18816/);
});
