/**
 * MB-01 … MB-08 — responsive / compatibility.
 * Desktop assertions run on desktop-chrome; phone assertions on iphone-13.
 */
import {
  btn,
  canvasViewport,
  clickNode,
  expect,
  openStudio,
  realClick,
  sel,
  test,
} from "../helpers";
import type { Page } from "@playwright/test";

const dialog = 'div[role="dialog"][aria-label="Researchify diagram"]';

async function noHorizontalOverflow(page: Page) {
  const over = await page.evaluate(() => {
    const d = document.documentElement;
    return { scroll: d.scrollWidth, client: d.clientWidth };
  });
  expect(over.scroll, "document must not scroll horizontally").toBeLessThanOrEqual(over.client + 1);
}

/** Geometry of the three studio panes — the layout assertion, not the CSS mechanism. */
async function panes(page: Page) {
  return page.evaluate(() => {
    const r = (s: string) => {
      const b = document.querySelector(s)!.getBoundingClientRect();
      return { left: b.left, right: b.right, top: b.top, bottom: b.bottom, w: b.width, h: b.height };
    };
    return { palette: r(".palette"), canvas: r(".canvas"), panel: r(".panel"), main: r(".main") };
  });
}

test.beforeEach(async ({ page }) => {
  await openStudio(page);
});

test.describe("desktop 1440x1000", () => {
  test.skip(({ isMobile }) => !!isMobile, "desktop-only layout assertions");

  test("MB-desktop three-column studio layout with no overflow", async ({ page }) => {
    expect(page.viewportSize()).toEqual({ width: 1440, height: 1000 });

    // three panes side by side, in order, none overlapping
    const p = await panes(page);
    expect(p.palette.right).toBeLessThanOrEqual(p.canvas.left + 1);
    expect(p.canvas.right).toBeLessThanOrEqual(p.panel.left + 1);
    expect(p.panel.right).toBeLessThanOrEqual(1440 + 1);

    await expect(page.locator(sel.palette)).toBeVisible();
    await expect(page.locator(sel.canvas)).toBeVisible();
    await expect(page.locator(sel.panel)).toBeVisible();
    await expect(page.locator(".palette-hint")).toBeVisible();
    await noHorizontalOverflow(page);

    const canvas = (await page.locator(sel.canvas).boundingBox())!;
    expect(canvas.width).toBeGreaterThan(600);
    expect(canvas.height).toBeGreaterThan(300);
  });
});

test.describe("iPhone 13 (390x664 CSS viewport, DPR 3, touch)", () => {
  test.skip(({ isMobile }) => !isMobile, "phone-only layout assertions");

  test("MB-01/MB-02/MB-07/MB-08 single-column layout stays usable", async ({ page }) => {
    // iPhone 13: 390x844 hardware, 390x664 CSS viewport once Safari's browser
    // UI is accounted for — Playwright's own device descriptor for this phone.
    expect(page.viewportSize()).toEqual({ width: 390, height: 664 });
    const env = await page.evaluate(() => ({
      vh: window.innerHeight,
      vw: window.innerWidth,
      dpr: Math.round(window.devicePixelRatio),
      touch: "ontouchstart" in window || navigator.maxTouchPoints > 0,
      iphone: /iPhone/.test(navigator.userAgent),
    }));
    expect(env).toMatchObject({ vw: 390, vh: 664, dpr: 3, touch: true, iphone: true });
    const vh = env.vh;

    // MB-01 one column: the three panes stack, each full width, none overlapping
    const p = await panes(page);
    expect(p.palette.bottom).toBeLessThanOrEqual(p.canvas.top + 1);
    expect(p.canvas.bottom).toBeLessThanOrEqual(p.panel.top + 1);
    for (const pane of [p.palette, p.canvas, p.panel]) {
      expect(pane.w).toBeGreaterThan(390 * 0.9);
      expect(pane.w).toBeLessThanOrEqual(390 + 1);
    }
    const dir = await page.locator(".palette-list").evaluate((el) => getComputedStyle(el).flexDirection);
    expect(dir).toBe("row");
    await expect(page.locator(".palette-hint")).toBeHidden();

    // MB-02 no horizontal page scroll
    await noHorizontalOverflow(page);

    // MB-07 the canvas is the dominant pane AND it actually fits inside the
    // scroller's clip — a canvas taller than `.main` hides part of itself
    // behind the dock, and ReactFlow's initial fitView then centres the graph
    // into the hidden strip.
    const canvas = (await page.locator(sel.canvas).boundingBox())!;
    expect(canvas.height).toBeGreaterThan(p.palette.h);
    expect(canvas.height).toBeGreaterThan(p.panel.h);
    expect(canvas.height).toBeGreaterThanOrEqual(vh * 0.4);
    const clip = await canvasViewport(page);
    expect(clip.height / canvas.height, "canvas must be visible, not clipped away").toBeGreaterThan(
      0.9,
    );
    await expect(page.locator(sel.node("input"))).toBeVisible();

    // DEFECT-002 regression lock: the inspector must own its own pointer events.
    await page.locator(sel.panel).scrollIntoViewIfNeeded();
    const owner = await page.evaluate(() => {
      const r = document.querySelector(".panel")!.getBoundingClientRect();
      const el = document.elementFromPoint(r.x + r.width / 2, r.y + Math.min(20, r.height / 2));
      return el?.closest(".panel") !== null;
    });
    expect(owner, "the inspector must not be covered by the canvas").toBe(true);

    // MB-08 inspector is reachable and capped
    await clickNode(page, "conv1");
    await expect(page.locator(sel.panel)).toContainText("Conv block");
    const panel2 = (await page.locator(sel.panel).boundingBox())!;
    expect(panel2.height).toBeLessThanOrEqual(vh * 0.42);
    expect(panel2.width).toBeLessThanOrEqual(391); // DPR-3 sub-pixel
  });

  test("MB-03/MB-06 toolbar and validation work at phone width", async ({ page }) => {
    const validate = page.locator(btn.validate);
    await expect(validate).toBeVisible();
    await realClick(page, validate);
    await expect(page.locator(sel.notice)).toContainText("Valid ✓", { timeout: 60_000 });

    await expect(page.locator(sel.summary)).toBeVisible();
    await expect(page.locator(sel.summary).locator("tbody tr")).toHaveCount(5);
    await expect(page.locator(sel.node("conv1")).locator(".ml-node-shape")).toHaveText("1x28x28→16x28x28");

    // the logs body is scrollable rather than overflowing the page
    const vh = await page.evaluate(() => window.innerHeight);
    const body = await page.locator(".logs-body").evaluate((el) => ({
      h: el.getBoundingClientRect().height,
      overflow: getComputedStyle(el).overflowY,
    }));
    expect(body.h).toBeLessThanOrEqual(vh * 0.5);
    expect(body.overflow).toBe("auto");
    await noHorizontalOverflow(page);
  });

  test("MB-04/MB-05 Researchify modal fits and exports on a phone", async ({ page }) => {
    await realClick(page, page.locator(btn.researchify));
    const modal = page.locator(dialog);
    await expect(modal).toBeVisible();

    const preview = page.locator(`${dialog} img[alt="Model diagram preview"]`);
    await expect(preview).toBeVisible({ timeout: 60_000 });
    await expect
      .poll(() => preview.evaluate((el: HTMLImageElement) => el.naturalWidth), { timeout: 20_000 })
      .toBe(794);

    // MB-04 the dialog respects the 16px overlay padding and the 85dvh cap
    const vh = await page.evaluate(() => window.innerHeight);
    const box = (await modal.boundingBox())!;
    expect(box.width).toBeLessThanOrEqual(390 - 32 + 1);
    expect(box.height).toBeLessThanOrEqual(vh * 0.85 + 1);
    expect(box.x).toBeGreaterThanOrEqual(-1);

    // preview scales to the panel width
    const img = (await preview.boundingBox())!;
    expect(img.width).toBeLessThanOrEqual(box.width);
    await noHorizontalOverflow(page);

    // MB-05 all four actions are reachable and the SVG really downloads
    for (const label of ["Download SVG", "Download PNG", "Download draw.io", "Close"]) {
      await expect(page.locator(`${dialog} button:has-text("${label}")`)).toBeVisible();
    }
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      realClick(page, page.locator(`${dialog} button:has-text("Download SVG")`)),
    ]);
    expect(download.suggestedFilename()).toBe("visualml-diagram.svg");

    await page.keyboard.press("Escape");
    await expect(modal).toHaveCount(0);
  });
});
