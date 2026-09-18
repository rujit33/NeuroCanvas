import { defineConfig, devices } from "@playwright/test";
import path from "node:path";

/**
 * VisualML browser suite.
 *
 * Ports are deliberately non-default (5199 / 8099) so a developer's own
 * `npm run dev` (5173) + `uvicorn --port 8001` keep running untouched.
 * `reuseExistingServer` means an already-running pair on those ports is
 * adopted instead of being started twice.
 */
const HERE = __dirname;
const REPO = path.resolve(HERE, "..", "..");

const VIEW_PORT = Number(process.env.E2E_VIEW_PORT ?? 5199);
const API_PORT = Number(process.env.E2E_API_PORT ?? 8099);
const BASE_URL = `http://localhost:${VIEW_PORT}`;
const API_URL = `http://127.0.0.1:${API_PORT}`;

export default defineConfig({
  testDir: "./specs",
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  retries: 0,
  timeout: 90_000,
  expect: { timeout: 15_000 },
  reporter: [["list"], ["html", { open: "never" }], ["json", { outputFile: "results.json" }]],

  use: {
    baseURL: BASE_URL,
    // Real browser, real window — not headless shell.
    headless: false,
    channel: "chrome",
    actionTimeout: 20_000,
    navigationTimeout: 30_000,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    video: "off",
    permissions: ["clipboard-read", "clipboard-write"],
    launchOptions: { args: ["--disable-features=Translate,MediaRouter"] },
  },

  projects: [
    {
      name: "desktop-chrome",
      use: { ...devices["Desktop Chrome"], channel: "chrome", viewport: { width: 1440, height: 1000 } },
    },
    {
      name: "iphone-13",
      // iPhone 13: 390x844 CSS px, DPR 3, touch. Chromium honours isMobile.
      use: { ...devices["iPhone 13"], channel: "chrome", browserName: "chromium" },
    },
  ],

  webServer: [
    {
      name: "engine",
      command: `python -m uvicorn main:app --host 127.0.0.1 --port ${API_PORT}`,
      cwd: path.join(REPO, "engine"),
      url: `${API_URL}/api/health`,
      reuseExistingServer: true,
      timeout: 180_000,
      stdout: "pipe",
      stderr: "pipe",
      env: { ALLOWED_ORIGINS: `${BASE_URL},http://127.0.0.1:${VIEW_PORT}` },
    },
    {
      name: "view",
      command: `npx vite --port ${VIEW_PORT} --strictPort`,
      cwd: path.join(REPO, "view"),
      url: BASE_URL,
      reuseExistingServer: true,
      timeout: 180_000,
      stdout: "pipe",
      stderr: "pipe",
      env: { VITE_API_URL: API_URL },
    },
  ],
});
