/** Display robustness: context loss and restore keep the pose; software GL shows a notice (only then). */
import { chromium, expect, test } from "@playwright/test";
import { canvasFingerprint, makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

test("context loss and restore: picture and pose come back", async ({ page }) => {
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 71 }), "ctx.jpg");
  await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: { controller: { setOrbit(o: unknown): void } } })
      .__nvs;
    nvs.controller.setOrbit({ yawDeg: 6, pitchDeg: 2, dolly: 0, pan: [0, 0], pivotZ: 3 });
  });
  // the controller hands the camera to the renderer on the next frame: let that happen before the first picture
  await page.evaluate(
    () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(null)))),
  );
  const before = await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: { controller: { orbit: unknown } } }).__nvs;
    return JSON.stringify(nvs.controller.orbit);
  });
  const fpBefore = await canvasFingerprint(page);
  await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: { canvas: HTMLCanvasElement } }).__nvs;
    const gl = nvs.canvas.getContext("webgl2") as WebGL2RenderingContext;
    const ext = gl.getExtension("WEBGL_lose_context");
    if (!ext) throw new Error("WEBGL_lose_context unavailable");
    (window as unknown as { __lose: unknown }).__lose = ext;
    ext.loseContext();
  });
  await page.waitForFunction(() =>
    Boolean(
      (window as unknown as { __nvs: { renderer: { contextLost: boolean } } }).__nvs.renderer
        .contextLost,
    ),
  );
  await page.evaluate(() =>
    (window as unknown as { __lose: { restoreContext(): void } }).__lose.restoreContext(),
  );
  await expect(page.getByTestId("gl-notice-reset")).toBeVisible();
  const after = await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: { controller: { orbit: unknown } } }).__nvs;
    return JSON.stringify(nvs.controller.orbit);
  });
  expect(after).toBe(before);
  expect(await canvasFingerprint(page)).toBe(fpBefore);
});

test("no software notice on a hardware renderer", async ({ page }, info) => {
  test.skip(info.project.name !== "chromium", "renderer string depends on the machine");
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 72 }), "hw.jpg");
  const software = await page.evaluate(
    () =>
      (window as unknown as { __nvs: { renderer: { capabilities: { software: boolean } } } }).__nvs
        .renderer.capabilities.software,
  );
  if (!software) await expect(page.getByTestId("gl-notice-software")).toHaveCount(0);
});

test("software renderer shows the notice (SwiftShader)", async ({ baseURL }, info) => {
  test.skip(info.project.name !== "chromium", "launches its own Chromium");
  const browser = await chromium.launch({
    channel: process.env.PW_CHANNEL ?? "chrome",
    args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({ baseURL });
    await openApp(page);
    await uploadAndWaitReady(page, await makeJpeg(page, { seed: 73 }), "sw.jpg");
    await expect(page.getByTestId("gl-notice-software")).toBeVisible();
    await page.screenshot({ path: "e2e-results/software-gl-notice.png" });
    await page.getByRole("button", { name: "Dismiss" }).click();
    await expect(page.getByTestId("gl-notice-software")).toHaveCount(0);
  } finally {
    await browser.close();
  }
});
