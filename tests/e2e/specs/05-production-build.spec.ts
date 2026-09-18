/**
 * PB-01 — the same journey against a production bundle (`vite build` +
 * `vite preview`), which proves the dev-only behaviours we tolerated in the
 * dev-server runs: React StrictMode's double effect invocation.
 *
 * Opt-in: needs a preview server. Run with
 *   E2E_PREVIEW_URL=http://localhost:5198 npx playwright test specs/05-production-build.spec.ts
 */
import { expect, realClick, sel, test } from "../helpers";
import type { Request } from "@playwright/test";

const PREVIEW = process.env.E2E_PREVIEW_URL;
const dialog = 'div[role="dialog"][aria-label="Researchify diagram"]';

test.describe("production bundle", () => {
  test.skip(() => !PREVIEW, "set E2E_PREVIEW_URL to run against a built bundle");

  test("PB-01 Researchify fires exactly one export request in production", async ({ page }) => {
    const posts: unknown[] = [];
    page.on("request", (r: Request) => {
      if (r.url().includes("/api/researchify/export") && r.method() === "POST") posts.push(r.postDataJSON());
    });

    await page.goto(PREVIEW!, { waitUntil: "domcontentloaded" });
    await expect(page.locator(sel.nodes)).toHaveCount(7);

    await realClick(page, page.locator('header.topbar button:has-text("Researchify")'));
    const preview = page.locator(`${dialog} img[alt="Model diagram preview"]`);
    await expect(preview).toBeVisible({ timeout: 60_000 });
    await expect
      .poll(() => preview.evaluate((el: HTMLImageElement) => el.naturalWidth), { timeout: 20_000 })
      .toBe(794);

    // StrictMode's double effect invocation is development-only; the shipped
    // bundle must request the figure once.
    await page.waitForTimeout(500);
    expect(posts).toHaveLength(1);
  });

  test("PB-02 validation and the summary work on the built bundle", async ({ page }) => {
    await page.goto(PREVIEW!, { waitUntil: "domcontentloaded" });
    await expect(page.locator(sel.nodes)).toHaveCount(7);

    await realClick(page, page.locator('header.topbar button:has-text("Validate")'));
    await expect(page.locator(sel.notice)).toContainText("Valid ✓", { timeout: 60_000 });
    await expect(page.locator(sel.summary).locator("tbody tr")).toHaveCount(5);
    await expect(page.locator(sel.node("conv1")).locator(".ml-node-shape")).toHaveText("1x28x28→16x28x28");
  });
});
