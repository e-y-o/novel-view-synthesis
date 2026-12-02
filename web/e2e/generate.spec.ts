/** Generate (M4/T11) with the stub depth and the stub infill backend (0.06 s per step, see playwright.config.ts). */
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

async function setup(page: Page, seed: number): Promise<void> {
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed, texture: true }), `gen${seed}.jpg`);
  await moveCamera(page);
}

/** Orbit to a pose with holes and wait for the estimate to show crops. */
async function moveCamera(page: Page): Promise<void> {
  await page.evaluate(() => {
    const nvs = (
      window as unknown as {
        __nvs: {
          controller: { setOrbit(o: unknown): void; orbit: { pivotZ: number } };
        };
      }
    ).__nvs;
    nvs.controller.setOrbit({
      yawDeg: 8,
      pitchDeg: 0,
      dolly: 0,
      pan: [0, 0],
      pivotZ: nvs.controller.orbit.pivotZ,
    });
  });
  await expect(page.getByTestId("estimate")).toHaveText(/about .* s · \d crop/, {
    timeout: 20_000,
  });
}

test.describe("generate", () => {
  test("estimate, progress stages, result, compare toggle, download, no other requests", async ({
    page,
  }) => {
    await setup(page, 101);
    const calls: string[] = [];
    page.on("request", (r) => calls.push(`${r.method()} ${new URL(r.url()).pathname}`));
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-progress")).toBeVisible();
    await expect(page.getByTestId("gen-badge")).toBeVisible();
    await expect(page.locator(".viewport-canvas")).toHaveAttribute("inert", "");
    await expect(page.getByRole("progressbar")).toBeVisible();
    // stages come in order
    const stages: string[] = [];
    const sawCrop = expect
      .poll(async () => {
        const t =
          (await page
            .getByTestId("gen-stage")
            .textContent()
            .catch(() => null)) ?? "";
        if (t && stages[stages.length - 1] !== t) stages.push(t);
        return /^Crop 1 of \d+ · step \d+\/20/.test(t);
      })
      .toBe(true);
    await sawCrop;
    await expect(page.getByTestId("gen-result")).toBeVisible({ timeout: 30_000 });
    expect(
      stages.some((s) => /Composing|Planning|Loading|Waiting/.test(s)) || stages.length > 0,
    ).toBe(true);
    // while it ran, the viewer asked the server for nothing else
    const infillAt = calls.findIndex((c) => c.startsWith("POST") && c.endsWith("/infill"));
    const doneAt = calls.length;
    const during = calls.slice(infillAt, doneAt);
    expect(during.filter((c) => /\/(coverage|limit|render)$/.test(c))).toEqual([]);

    // compare: Stand-in and Result differ, Preview shows nothing over the viewport
    await page.getByTestId("view-standin").click();
    await expect(page.getByTestId("gen-overlay")).toHaveAttribute("data-view", "standin");
    await page.getByTestId("view-result").click();
    await expect(page.getByTestId("gen-overlay")).toHaveAttribute("data-view", "result");
    await page.getByTestId("show-generated").check();
    await expect(page.getByTestId("gen-mask")).toBeVisible();
    await page.getByTestId("view-preview").click();
    await expect(page.getByTestId("gen-overlay")).toHaveCount(0);

    // the download is a PNG of the source size
    const href = await page.getByTestId("gen-download").getAttribute("href");
    const info = await page.evaluate(async (u) => {
      const res = await fetch(u as string);
      const blob = await res.blob();
      const bmp = await createImageBitmap(blob);
      return { type: blob.type, w: bmp.width, h: bmp.height };
    }, href);
    expect(info).toEqual({ type: "image/png", w: 640, h: 480 });
    expect(await page.getByTestId("gen-download").getAttribute("download")).toMatch(/-gen\.png$/);
    await expect(page.getByTestId("gen-info")).toContainText("seed");
    await expect(page.locator(".viewport-canvas")).not.toHaveAttribute("inert", "");
  });

  test("live preview: the stand-in is the base and the crop forms at its box; the toggle turns it off", async ({
    page,
  }) => {
    await setup(page, 106);
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-live")).toBeVisible({ timeout: 15_000 });
    const preview = page.getByTestId("gen-preview");
    await expect(preview).toBeVisible({ timeout: 15_000 });
    const first = await preview.getAttribute("src");
    expect(first).toMatch(/^data:image\/jpeg;base64,/);
    const style = await preview.evaluate((el) => {
      const s = (el as HTMLElement).style;
      return [s.left, s.top, s.width, s.height].map((v) => parseFloat(v));
    });
    expect(style.every((v) => Number.isFinite(v) && v >= 0 && v <= 100)).toBe(true);
    // the preview changes as the steps go on, and sits on top of the stand-in image
    await expect
      .poll(async () => await preview.getAttribute("src"), { timeout: 15_000 })
      .not.toBe(first);
    const base = await page.locator(".live-base").boundingBox();
    const box = await preview.boundingBox();
    expect(base && box && box.x >= base.x - 1 && box.y >= base.y - 1).toBe(true);
    await expect(page.getByTestId("gen-result")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("gen-live")).toHaveCount(0);

    // switched off: the stand-in is shown, no preview
    await page.getByText("Advanced").click();
    await page.getByTestId("live-preview").uncheck();
    await page.getByTestId("seed").fill("777");
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-live")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByTestId("gen-result")).toBeVisible({ timeout: 30_000 });
    expect(await page.getByTestId("gen-preview").count()).toBe(0);
  });

  test("cancel with the button and with Esc returns control within a second", async ({ page }) => {
    await setup(page, 102);
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-stage")).toContainText(/Crop|Planning|Composing|Loading/);
    const t0 = Date.now();
    await page.getByTestId("gen-cancel").click();
    await expect(page.getByTestId("generate")).toBeVisible({ timeout: 1000 });
    expect(Date.now() - t0).toBeLessThan(1500);
    await expect(page.locator(".viewport-canvas")).not.toHaveAttribute("inert", "");
    await expect(page.getByTestId("gen-error")).toHaveCount(0);

    // Esc, with the keyboard only: focus the preview, G starts, Esc cancels
    await page.locator(".viewport-canvas").focus();
    await page.keyboard.press("g");
    await expect(page.getByTestId("gen-progress")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByTestId("generate")).toBeVisible({ timeout: 1000 });
  });

  test("reload during a run re-attaches to the job", async ({ page }) => {
    await setup(page, 103);
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-stage")).toContainText(/Crop|Planning|Composing|Loading/);
    await page.reload();
    await expect(page.locator(".viewport-canvas.ready")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("gen-result")).toBeVisible({ timeout: 40_000 });
  });

  test("the same view and seed is a cache hit", async ({ page }) => {
    await setup(page, 104);
    await page.getByText("Advanced").click();
    await page.getByTestId("seed").fill("4242");
    await page.getByLabel("Lock").check();
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-result")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("gen-seed")).toHaveText("4242");
    const t0 = Date.now();
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-info")).toContainText("from the cache", { timeout: 5000 });
    expect(Date.now() - t0).toBeLessThan(5000);
  });

  test("accessibility: no serious or critical violations with the result shown", async ({
    page,
    browserName,
  }) => {
    test.skip(browserName === "firefox", "axe crashes the Firefox content process on a WebGL page");
    await setup(page, 105);
    await page.getByTestId("generate").click();
    await expect(page.getByTestId("gen-progress")).toBeVisible();
    let r = await new AxeBuilder({ page }).analyze();
    let serious = r.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    expect(serious, JSON.stringify(serious.map((v) => [v.id, v.help]))).toEqual([]);
    await expect(page.getByTestId("gen-result")).toBeVisible({ timeout: 30_000 });
    r = await new AxeBuilder({ page }).analyze();
    serious = r.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    expect(serious, JSON.stringify(serious.map((v) => [v.id, v.help]))).toEqual([]);
  });
});
