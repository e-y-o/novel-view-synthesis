/** Polish items (M3 T11): L1 grain, adaptive scale stays at 1.0 here, pivot marker, help, hidden tab. */
import { expect, test } from "@playwright/test";
import { makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

type Nvs = {
  renderer: {
    setFixedSize(s: [number, number] | null): void;
    setCamera(c: unknown): void;
    setOptions(o: object): void;
    render(): void;
    stats(): { renderScale: number; frames: number };
  };
  controller: {
    setOrbit(o: unknown): void;
    camera: unknown;
    orbit: { pivotZ: number };
    pickPivotAt(x: number, y: number): boolean;
  };
  canvas: HTMLCanvasElement;
};

test("grain touches L1 pixels only: identity and colour mode are bit-identical, a moved view differs", async ({
  page,
}) => {
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 101 }), "grain.jpg");
  const r = await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
    const gl = nvs.canvas.getContext("webgl2") as WebGL2RenderingContext;
    nvs.renderer.setFixedSize([640, 480]);
    const read = (yaw: number, mode: string, grain: number): Uint8Array => {
      nvs.controller.setOrbit({
        yawDeg: yaw,
        pitchDeg: 0,
        dolly: 0,
        pan: [0, 0],
        pivotZ: nvs.controller.orbit.pivotZ,
      });
      nvs.renderer.setCamera(nvs.controller.camera);
      nvs.renderer.setOptions({ backgroundMode: mode, layerGrain: grain });
      nvs.renderer.render();
      const px = new Uint8Array(640 * 480 * 4);
      gl.readPixels(0, 0, 640, 480, gl.RGBA, gl.UNSIGNED_BYTE, px);
      return px;
    };
    const diff = (a: Uint8Array, b: Uint8Array): number => {
      let n = 0;
      for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) n += 1;
      return n;
    };
    read(0, "layer", 0); // settle the camera
    const out = {
      identity: diff(read(0, "layer", 0), read(0, "layer", 3)),
      colourMode: diff(read(8, "color", 0), read(8, "color", 3)),
      moved: diff(read(8, "layer", 0), read(8, "layer", 3)),
    };
    nvs.renderer.setOptions({ layerGrain: 0.8 });
    nvs.renderer.setFixedSize(null);
    return out;
  });
  expect(r.identity).toBe(0); // L1 never shows at the identity pose
  expect(r.colourMode).toBe(0); // no L1, no grain
  expect(r.moved).toBeGreaterThan(0); // grain visible where L1 shows
});

test("the render scale stays 1.0 after a drag on this machine", async ({ page }) => {
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 102 }), "scale.jpg");
  const box = (await page.locator(".viewport-canvas").boundingBox()) as {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  for (let i = 0; i < 40; i += 1) {
    await page.mouse.move(box.x + box.width / 2 + i * 4, box.y + box.height / 2 + i);
    await page.waitForTimeout(16);
  }
  await page.mouse.up();
  const s = await page.evaluate(
    () => (window as unknown as { __nvs: Nvs }).__nvs.renderer.stats().renderScale,
  );
  expect(s).toBe(1);
});

test("pivot marker appears after a pick and disappears; ? opens the help", async ({ page }) => {
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 103 }), "pivot.jpg");
  await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
    nvs.controller.pickPivotAt(nvs.canvas.width / 2, nvs.canvas.height / 2);
  });
  await expect(page.getByTestId("pivot-marker")).toBeVisible();
  await expect(page.getByTestId("pivot-marker")).toHaveCount(0, { timeout: 3000 });
  await page.locator(".viewport-canvas").focus();
  await page.keyboard.press("?");
  await expect(page.getByTestId("help")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByTestId("help")).toHaveCount(0);
});

test("reduced motion: the pivot marker has no animation", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 104 }), "rm.jpg");
  await page.evaluate(() => {
    const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
    nvs.controller.pickPivotAt(nvs.canvas.width / 2, nvs.canvas.height / 2);
  });
  const name = await page
    .getByTestId("pivot-marker")
    .evaluate((el) => getComputedStyle(el).animationName);
  expect(name).toBe("none");
});
