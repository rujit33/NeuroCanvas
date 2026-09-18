/**
 * SW-01 … SW-09 — cross-view regression sweep (fails on any console/page error,
 * enforced by the auto `diagnostics` fixture in helpers.ts).
 * AP-01 … AP-06 — API contract, exercised through the browser's own fetch so
 * CORS is enforced exactly as the app experiences it.
 */
import {
  btn,
  clickNode,
  doubleClickNode,
  expect,
  openStudio,
  realClick,
  sel,
  test,
} from "../helpers";
import type { Page } from "@playwright/test";

const API = process.env.E2E_API_URL ?? "http://127.0.0.1:8099";
const dialog = 'div[role="dialog"][aria-label="Researchify diagram"]';

async function noHorizontalOverflow(page: Page, where: string) {
  const d = await page.evaluate(() => ({
    scroll: document.documentElement.scrollWidth,
    client: document.documentElement.clientWidth,
  }));
  expect(d.scroll, `horizontal overflow on ${where}`).toBeLessThanOrEqual(d.client + 1);
}

test.beforeEach(async ({ page }) => {
  await openStudio(page);
});

test("SW-01…SW-08 every view renders clean", async ({ page }) => {
  // SW-01 root canvas
  await noHorizontalOverflow(page, "root canvas");

  // SW-07a inspector — block state
  await clickNode(page, "input");
  await expect(page.locator(sel.panel)).toContainText("Input block");

  // SW-07b inspector — empty state
  const canvas = (await page.locator(sel.canvas).boundingBox())!;
  await page.mouse.move(canvas.x + canvas.width - 40, canvas.y + 24, { steps: 8 });
  await page.mouse.down();
  await page.mouse.up();
  await expect(page.locator(sel.panel)).toContainText("Inspector");

  // SW-03/SW-04 guide modal, both tabs
  await realClick(page, page.locator(btn.guide));
  const guide = page.locator("div.panel", { hasText: "visualML v1 JSON format" });
  await expect(guide).toBeVisible();
  await noHorizontalOverflow(page, "guide modal / format tab");
  await realClick(page, guide.locator('button:has-text("Available Nodes")'));
  await expect(guide.locator("pre")).not.toHaveCount(0);
  await noHorizontalOverflow(page, "guide modal / nodes tab");
  await realClick(page, guide.locator('button:has-text("Close")'));
  await expect(guide).toHaveCount(0);

  // SW-02 group interior scope + SW-07c inspector group state
  await clickNode(page, "conv1");
  await clickNode(page, "act1", { modifiers: ["Shift"] });
  await realClick(page, page.locator(btn.group));
  const groupCard = page.locator(sel.groupNodes);
  await expect(groupCard).toHaveCount(1);
  await expect(page.locator(sel.panel)).toContainText("🗂 Group");

  // dashed portal stubs at root
  const dashed = await page
    .locator(`${sel.edges} path.react-flow__edge-path`)
    .evaluateAll((els) => els.filter((e) => (e as SVGPathElement).style.strokeDasharray !== "").length);
  expect(dashed, "boundary-crossing wires render as portal stubs").toBeGreaterThan(0);

  await doubleClickNode(page, groupCard);
  await expect(page.locator(sel.crumbs)).toContainText("Group 1");
  await expect(page.locator(sel.nodes)).toHaveCount(2);
  await noHorizontalOverflow(page, "group scope");
  await realClick(page, page.locator(`${sel.crumbs} button:has-text("Root")`));

  // SW-05 researchify modal — success
  await realClick(page, page.locator(btn.researchify));
  await expect(page.locator(`${dialog} img[alt="Model diagram preview"]`)).toBeVisible({ timeout: 60_000 });
  await noHorizontalOverflow(page, "researchify modal");
  await page.keyboard.press("Escape");

  // SW-08 training panel, collapsed and expanded
  await realClick(page, page.locator(`${sel.logs} .logs-head`));
  await expect(page.locator(sel.logs)).toHaveClass(/closed/);
  await noHorizontalOverflow(page, "logs collapsed");
  await realClick(page, page.locator(`${sel.logs} .logs-head`));
  await expect(page.locator(sel.logs)).not.toHaveClass(/closed/);
});

test("SW-06 researchify error view renders clean (400 handled, never thrown)", async ({ page, diagnostics }) => {
  diagnostics.allow(/400 \(Bad Request\)/);
  await clickNode(page, "flat1");
  await realClick(page, page.locator(`${sel.panel} button:has-text("Delete block")`));

  await realClick(page, page.locator(btn.researchify));
  await expect(page.locator(`${dialog} .notice`)).toBeVisible({ timeout: 60_000 });
  await noHorizontalOverflow(page, "researchify error");
  await page.keyboard.press("Escape");
  await expect(page.locator(dialog)).toHaveCount(0);
});

test("SW-09 ImageFolder inspector branch and path-help dialog", async ({ page }) => {
  await clickNode(page, "input");
  const panel = page.locator(sel.panel);

  await panel.locator("label.field", { hasText: "Dataset" }).locator("select").selectOption("imagefolder");
  await expect(panel).toContainText("Number of classes");
  await expect(panel).toContainText("File path");
  await expect(panel).toContainText("Upload dataset zip");

  const help = panel.locator('button[aria-label="File path help"]');
  await expect(help).toBeVisible();
  await realClick(page, help);

  const info = page.locator('div[role="dialog"][aria-label="Image folder path"]');
  await expect(info).toBeVisible();
  await expect(info).toContainText("Accepted image files");
  await noHorizontalOverflow(page, "image folder help");

  await page.keyboard.press("Escape");
  await expect(info).toHaveCount(0);

  // back to synthetic: the imagefolder-only fields disappear again
  await panel.locator("label.field", { hasText: "Dataset" }).locator("select").selectOption("synthetic");
  await expect(panel).not.toContainText("Upload dataset zip");
});

test("AP-01…AP-06 engine contract as seen by the browser", async ({ page, diagnostics }) => {
  diagnostics.allow(/40[04] \(|501 \(/); // negative cases are the assertion
  const call = async (path: string, body?: unknown) =>
    page.evaluate(
      async ([url, payload]) => {
        const res = await fetch(url as string, {
          method: payload === null ? "GET" : "POST",
          headers: payload === null ? undefined : { "Content-Type": "application/json" },
          body: payload === null ? undefined : JSON.stringify(payload),
        });
        const text = await res.text();
        let json: unknown = null;
        try {
          json = JSON.parse(text);
        } catch {
          /* non-JSON body (svg/xml) */
        }
        return { status: res.status, type: res.headers.get("content-type"), text: text.slice(0, 400), json };
      },
      [`${API}${path}`, body ?? null] as const,
    );

  // AP-01 / AP-06 — a same-origin-blocked request would throw here, so a
  // successful read is itself the CORS assertion.
  const health = await call("/api/health");
  expect(health.status).toBe(200);
  expect(health.json).toEqual({ ok: true, service: "visualml-engine" });

  const validGraph = {
    nodes: [
      { id: "in", type: "input", params: { dataset: "synthetic", image_size: 28, in_channels: 1, batch_size: 8 } },
      { id: "flat", type: "flatten", params: {} },
      { id: "fc", type: "linear", params: { out_features: 10 } },
      { id: "out", type: "output", params: { loss: "cross_entropy", optimizer: "adam", lr: 0.001 } },
    ],
    edges: [
      { id: "e1", source: "in", target: "flat" },
      { id: "e2", source: "flat", target: "fc" },
      { id: "e3", source: "fc", target: "out" },
    ],
  };

  // AP-02
  const ok = await call("/api/validate", validGraph);
  expect(ok.status).toBe(200);
  const okBody = ok.json as Record<string, unknown>;
  expect(okBody.ok).toBe(true);
  expect(okBody.order).toEqual(["input(in)", "flatten(flat)", "linear(fc)", "output(out)"]);
  expect(okBody.params).toBe(7850); // 784*10 + 10
  expect(Array.isArray(okBody.shapes)).toBe(true);
  expect(Array.isArray(okBody.warnings)).toBe(true);

  // AP-03 — dual envelope: plain-string detail AND structured error, mirrored top-level
  const badGraph = {
    nodes: [
      { id: "in", type: "input", params: { dataset: "synthetic", image_size: 28, in_channels: 1 } },
      { id: "fc", type: "linear", params: { out_features: 10 } },
      { id: "out", type: "output", params: {} },
    ],
    edges: [
      { id: "e1", source: "in", target: "fc" },
      { id: "e2", source: "fc", target: "out" },
    ],
  };
  const bad = await call("/api/validate", badGraph);
  expect(bad.status).toBe(400);
  const badBody = bad.json as Record<string, unknown>;
  expect(typeof badBody.detail).toBe("string");
  expect(badBody.stage).toBe("semantic");
  expect(badBody.node_id).toBe("fc");
  expect(badBody.op).toBe("linear");
  expect(badBody.hint).toContain("Flatten");
  expect(badBody.error).toMatchObject({ stage: "semantic", node_id: "fc" });

  // AP-04 — researchify must reuse the exact same envelope
  const rBad = await call("/api/researchify/export", {
    format: "svg",
    graph: {
      nodes: badGraph.nodes.map((n) => ({
        id: n.id,
        type: "ml",
        position: { x: 0, y: 0 },
        data: { kind: n.type, params: n.params },
      })),
      edges: badGraph.edges,
    },
  });
  expect(rBad.status).toBe(400);
  const rBody = rBad.json as Record<string, unknown>;
  expect(Object.keys(rBody).sort()).toEqual(Object.keys(badBody).sort());
  expect(rBody.stage).toBe("semantic");
  expect(rBody.node_id).toBe("fc");

  // AP-05 — format matrix
  const rGraph = {
    nodes: validGraph.nodes.map((n) => ({
      id: n.id,
      type: "ml",
      position: { x: 0, y: 0 },
      data: { kind: n.type, params: n.params },
    })),
    edges: validGraph.edges,
  };
  const svg = await call("/api/researchify/export", { format: "svg", graph: rGraph });
  expect(svg.status).toBe(200);
  expect(svg.type).toContain("image/svg+xml");
  expect(svg.text.startsWith("<svg")).toBe(true);

  const drawio = await call("/api/researchify/export", { format: "drawio", graph: rGraph });
  expect(drawio.status).toBe(200);
  expect(drawio.type).toContain("application/xml");
  expect(drawio.text).toContain("mxfile");

  const png = await call("/api/researchify/export", { format: "png", graph: rGraph });
  expect([200, 501], "png is 200 with cairosvg installed, 501 without").toContain(png.status);
  if (png.status === 501) expect(png.text).toContain("cairosvg");
});
