import { expect, test as base, type Locator, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";

/* ------------------------------------------------------------------ *
 * Fixture: every test fails on any console error or uncaught page error
 * ------------------------------------------------------------------ */

export interface PageDiagnostics {
  consoleErrors: string[];
  pageErrors: string[];
  failedRequests: string[];
  /** Opt out for a single test (e.g. an intentionally-rejected request). */
  allow(pattern: RegExp): void;
}

export const test = base.extend<{ diagnostics: PageDiagnostics }>({
  diagnostics: [
    async ({ page }, use) => {
      const allowed: RegExp[] = [];
      const diag: PageDiagnostics = {
        consoleErrors: [],
        pageErrors: [],
        failedRequests: [],
        allow: (p) => allowed.push(p),
      };

      page.on("console", (msg) => {
        if (msg.type() !== "error") return;
        diag.consoleErrors.push(`${msg.text()}  @ ${msg.location().url}`);
      });
      page.on("pageerror", (err) => diag.pageErrors.push(`${err.name}: ${err.message}`));
      page.on("requestfailed", (req) => {
        const f = req.failure()?.errorText ?? "unknown";
        // Downloads abort their request by design once the file stream is taken.
        if (/net::ERR_ABORTED/.test(f)) return;
        diag.failedRequests.push(`${req.method()} ${req.url()} → ${f}`);
      });

      await use(diag);

      const keep = (s: string) => !allowed.some((p) => p.test(s));
      expect.soft(diag.pageErrors.filter(keep), "uncaught page errors").toEqual([]);
      expect.soft(diag.consoleErrors.filter(keep), "console errors").toEqual([]);
      expect.soft(diag.failedRequests.filter(keep), "failed network requests").toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };

/* ------------------------------------------------------------------ *
 * Page objects
 * ------------------------------------------------------------------ */

export const sel = {
  node: (id: string) => `.react-flow__node[data-id="${id}"]`,
  nodes: ".react-flow__node",
  mlNodes: ".react-flow__node .ml-node",
  groupNodes: ".react-flow__node .group-node",
  edges: "g.react-flow__edge",
  edge: (id: string) => `g.react-flow__edge[data-testid="rf__edge-${id}"]`,
  notice: ".notice span",
  panel: "aside.panel",
  palette: "aside.palette",
  paletteItem: ".palette-item",
  logs: "section.logs",
  summary: ".summary",
  crumbs: ".crumbs",
  canvas: ".canvas",
};

export const btn = {
  validate: 'header.topbar button:has-text("Validate")',
  exportPy: 'header.topbar button:has-text("Python")',
  exportNb: 'header.topbar button:has-text("Notebook")',
  exportJson: 'header.topbar button:has-text("JSON")',
  importJson: 'header.topbar button[title="Load a visualML v1 JSON graph"]',
  guide: 'header.topbar button[title="JSON format guide"]',
  researchify: 'header.topbar button:has-text("Researchify")',
  group: '.crumbs button:has-text("Group")',
};

/* ------------------------------------------------------------------ *
 * Real pointer input — never element.click() shortcuts
 * ------------------------------------------------------------------ */

async function centre(target: Locator): Promise<{ x: number; y: number }> {
  await target.scrollIntoViewIfNeeded();
  const box = await target.boundingBox();
  if (!box) throw new Error("target has no bounding box");
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

/** Is the pointer position actually over the intended element? */
async function ownsPoint(target: Locator, x: number, y: number): Promise<boolean> {
  return target.evaluate((el, [px, py]) => {
    const hit = document.elementFromPoint(px as number, py as number);
    return !!hit && (hit === el || el.contains(hit) || hit.contains(el));
  }, [x, y]);
}

/**
 * Park the pointer over `target`, re-settling if a scroll container moved it.
 * The scroll-then-measure race is real on the phone layout, where `.main` is
 * the scroller; without this the press can land on whatever slid into place.
 */
async function parkPointer(page: Page, target: Locator): Promise<{ x: number; y: number }> {
  let last = { x: 0, y: 0 };
  for (let attempt = 0; attempt < 4; attempt += 1) {
    // Only scroll when the target is not already hittable where it sits:
    // scrollIntoViewIfNeeded on a canvas block would move `.main` and push the
    // block back under the dock that ensureVisible just panned it out of.
    const here = await target.boundingBox();
    const hittable =
      !!here && (await ownsPoint(target, here.x + here.width / 2, here.y + here.height / 2));
    const { x, y } = hittable
      ? { x: here!.x + here!.width / 2, y: here!.y + here!.height / 2 }
      : await centre(target);
    last = { x, y };
    if (attempt === 0) await page.mouse.move(Math.max(2, x - 120), Math.max(2, y - 80), { steps: 6 });
    await page.mouse.move(x, y, { steps: 12 });
    if (await ownsPoint(target, x, y)) return last;
    await page.waitForTimeout(120);
  }
  const blocker = await page.evaluate(
    ([x, y]) => {
      const el = document.elementFromPoint(x as number, y as number);
      const chain: string[] = [];
      for (let e = el; e && chain.length < 5; e = e.parentElement) {
        chain.push(`${e.tagName.toLowerCase()}.${String(e.className).split(" ")[0] || "-"}`);
      }
      return chain.join(" < ") || "nothing";
    },
    [last.x, last.y],
  );
  throw new Error(
    `pointer could not settle over target at ${Math.round(last.x)},${Math.round(last.y)} — hit ${blocker}`,
  );
}

/** Move the OS-level pointer across the page, then press and release on the target. */
export async function realClick(page: Page, target: Locator, opts: { modifiers?: ("Shift" | "Control")[] } = {}) {
  await parkPointer(page, target);
  for (const m of opts.modifiers ?? []) await page.keyboard.down(m);
  await page.mouse.down();
  await page.mouse.up();
  for (const m of (opts.modifiers ?? []).slice().reverse()) await page.keyboard.up(m);
}

export async function realDoubleClick(page: Page, target: Locator) {
  const { x, y } = await parkPointer(page, target);
  await page.mouse.dblclick(x, y);
}

/** Press-move-release with enough intermediate moves for HTML5 DnD and ReactFlow. */
export async function realDrag(
  page: Page,
  from: { x: number; y: number },
  to: { x: number; y: number },
  steps = 20,
) {
  await page.mouse.move(from.x, from.y, { steps: 8 });
  await page.mouse.down();
  await page.mouse.move(from.x + (to.x - from.x) * 0.25, from.y + (to.y - from.y) * 0.25, { steps });
  await page.mouse.move(to.x, to.y, { steps });
  await page.mouse.move(to.x, to.y, { steps: 3 });
  await page.mouse.up();
}

/* ------------------------------------------------------------------ *
 * Canvas navigation
 * ------------------------------------------------------------------ */

/**
 * Pan the ReactFlow pane until every target sits inside the canvas.
 * On a 390 px phone canvas the seeded graph is wider than the viewport at
 * ReactFlow's minZoom (0.5) — fitView cannot shrink further — so panning is
 * how a real user reaches the off-screen blocks.
 */
export async function ensureVisible(page: Page, targets: (string | Locator)[]) {
  const locs = targets.map((t) => (typeof t === "string" ? page.locator(sel.node(t)) : t));
  for (let attempt = 0; attempt < 10; attempt += 1) {
    await page.locator(sel.canvas).scrollIntoViewIfNeeded();
    const v = await canvasViewport(page);
    const vis = { x: v.left, y: v.top, right: v.right, bottom: v.bottom };

    const boxes = [];
    for (const l of locs) {
      const b = await l.boundingBox();
      if (!b) throw new Error("target block is not rendered");
      boxes.push(b);
    }
    const minX = Math.min(...boxes.map((b) => b.x));
    const maxX = Math.max(...boxes.map((b) => b.x + b.width));
    const minY = Math.min(...boxes.map((b) => b.y));
    const maxY = Math.max(...boxes.map((b) => b.y + b.height));
    const pad = 10;
    if (
      minX >= vis.x + pad &&
      maxX <= vis.right - pad &&
      minY >= vis.y + pad &&
      maxY <= vis.bottom - pad
    ) {
      return;
    }

    const dx = (vis.x + vis.right) / 2 - (minX + maxX) / 2;
    const dy = (vis.y + vis.bottom) / 2 - (minY + maxY) / 2;

    // every empty-pane point inside the visible canvas, so we can pick the one
    // that can actually absorb the required drag
    const points: { x: number; y: number }[] = await page.evaluate(
      ([x0, y0, x1, y1]) => {
        const out: { x: number; y: number }[] = [];
        const fs = [0.08, 0.25, 0.5, 0.75, 0.92];
        for (const fx of fs) {
          for (const fy of fs) {
            const px = (x0 as number) + ((x1 as number) - (x0 as number)) * fx;
            const py = (y0 as number) + ((y1 as number) - (y0 as number)) * fy;
            const el = document.elementFromPoint(px, py);
            if (el && (el.classList.contains("react-flow__pane") || el.classList.contains("react-flow__renderer"))) {
              out.push({ x: px, y: py });
            }
          }
        }
        return out;
      },
      [vis.x + 4, vis.y + 4, vis.right - 4, vis.bottom - 4] as const,
    );
    if (points.length === 0) throw new Error("no empty pane point available to grab for panning");

    const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
    const score = (p: { x: number; y: number }) =>
      Math.abs(clamp(p.x + dx, vis.x + 4, vis.right - 4) - p.x) +
      Math.abs(clamp(p.y + dy, vis.y + 4, vis.bottom - 4) - p.y);
    const grab = points.reduce((best, p) => (score(p) > score(best) ? p : best), points[0]);
    if (score(grab) < 2) throw new Error("canvas is too small to pan the target into view");

    await realDrag(
      page,
      grab,
      {
        x: clamp(grab.x + dx, vis.x + 4, vis.right - 4),
        y: clamp(grab.y + dy, vis.y + 4, vis.bottom - 4),
      },
      18,
    );
    await page.waitForTimeout(120);
  }
  throw new Error("could not pan the requested blocks into view");
}

/** Select a block on the canvas, panning it into view first when needed. */
export async function clickNode(
  page: Page,
  id: string | Locator,
  opts: { modifiers?: ("Shift" | "Control")[] } = {},
) {
  const loc = typeof id === "string" ? page.locator(sel.node(id)) : id;
  let err: unknown;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      await ensureVisible(page, [loc]);
      await realClick(page, loc, opts);
      return;
    } catch (e) {
      err = e; // a scroll or a re-render moved it; pan again and retry
      await page.waitForTimeout(150);
    }
  }
  throw err;
}

export async function doubleClickNode(page: Page, id: string | Locator) {
  const loc = typeof id === "string" ? page.locator(sel.node(id)) : id;
  await ensureVisible(page, [loc]);
  await realDoubleClick(page, loc);
}

/**
 * Drag a palette entry onto the canvas (native HTML5 drag-and-drop).
 * `at` is a fraction of the canvas, resolved *after* the palette item is in
 * view: on the phone layout `.main` scrolls, so a point measured beforehand is
 * stale by the time the drag starts.
 */
export async function dragPaletteBlock(
  page: Page,
  label: string,
  at: { fx: number; fy: number },
) {
  const item = page.locator(".palette-item", { hasText: label }).first();
  const from = await parkPointer(page, item);
  const drop = await visibleCanvasPoint(page, at.fx, at.fy);
  await realDrag(page, from, drop);
  return drop;
}

/**
 * The part of the canvas that can actually receive a pointer: its own rect
 * intersected with the viewport *and* with every clipping ancestor. On the
 * phone layout `.main` is the scroller, so most of the canvas box lies outside
 * its clip and a naive rect would aim the mouse at the dock below.
 */
export async function canvasViewport(page: Page) {
  return page.evaluate(() => {
    const el = document.querySelector(".canvas")!;
    let r = el.getBoundingClientRect();
    let left = r.left;
    let top = r.top;
    let right = r.right;
    let bottom = r.bottom;
    for (let p = el.parentElement; p; p = p.parentElement) {
      const cs = getComputedStyle(p);
      if (cs.overflow === "visible" && cs.overflowX === "visible" && cs.overflowY === "visible") {
        continue;
      }
      const pr = p.getBoundingClientRect();
      left = Math.max(left, pr.left);
      top = Math.max(top, pr.top);
      right = Math.min(right, pr.right);
      bottom = Math.min(bottom, pr.bottom);
    }
    left = Math.max(left, 0);
    top = Math.max(top, 0);
    right = Math.min(right, window.innerWidth);
    bottom = Math.min(bottom, window.innerHeight);
    return { left, top, right, bottom, width: right - left, height: bottom - top };
  });
}

/** A point inside the hittable part of the canvas, given canvas fractions. */
export async function visibleCanvasPoint(page: Page, fx: number, fy: number) {
  const v = await canvasViewport(page);
  const left = v.left + 8;
  const top = v.top + 8;
  const right = v.right - 8;
  const bottom = v.bottom - 8;
  return { x: left + (right - left) * fx, y: top + (bottom - top) * fy };
}

/**
 * Wire two blocks by dragging source handle → target handle.
 * ReactFlow drops the occasional connection gesture right after a re-render,
 * so the drag is verified against the edge count and retried.
 */
export async function connectBlocks(page: Page, sourceId: string, targetId: string) {
  const before = await page.locator(sel.edges).count();
  for (let attempt = 0; attempt < 3; attempt += 1) {
    await ensureVisible(page, [sourceId, targetId]);
    const src = page.locator(`${sel.node(sourceId)} .react-flow__handle.source`);
    const dst = page.locator(`${sel.node(targetId)} .react-flow__handle.target`);
    const to = await centre(dst);
    const from = await parkPointer(page, src);
    await realDrag(page, from, to, 24);
    await page.waitForTimeout(200);
    if ((await page.locator(sel.edges).count()) > before) return;
  }
  throw new Error(`could not wire ${sourceId} -> ${targetId}`);
}

/** Click a wire by its edge id, panning its endpoints into view first. */
export async function clickEdge(page: Page, edgeId: string, endpoints: string[]) {
  await ensureVisible(page, endpoints);
  await realClick(page, page.locator(`${sel.edge(edgeId)} .react-flow__edge-interaction`));
}

/* ------------------------------------------------------------------ *
 * Flow helpers
 * ------------------------------------------------------------------ */

/** Load the studio and wait for the seeded 7-block graph to settle. */
export async function openStudio(page: Page) {
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await expect(page.locator(sel.nodes)).toHaveCount(7);
  await expect(page.locator(sel.edges)).toHaveCount(6);
  await expect(page.locator(sel.node("input"))).toBeAttached();
}

export async function notice(page: Page): Promise<string> {
  return (await page.locator(sel.notice).first().textContent())?.trim() ?? "";
}

export async function dismissNotice(page: Page) {
  const x = page.locator('.notice button[title="Dismiss"]');
  if (await x.count()) await realClick(page, x);
}

/** Read a downloaded artefact as a UTF-8 string. */
export async function downloadText(page: Page, trigger: () => Promise<void>) {
  const [dl] = await Promise.all([page.waitForEvent("download"), trigger()]);
  const path = await dl.path();
  return { name: dl.suggestedFilename(), body: await readFile(path!, "utf8") };
}

export async function downloadBytes(page: Page, trigger: () => Promise<void>) {
  const [dl] = await Promise.all([page.waitForEvent("download"), trigger()]);
  const path = await dl.path();
  return { name: dl.suggestedFilename(), bytes: await readFile(path!) };
}
