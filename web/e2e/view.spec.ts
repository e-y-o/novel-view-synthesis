/** View sliders (M3 T10): zoom and depth strength change the picture, reach the requests, and reset on reload. */
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { canvasFingerprint, makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

test.describe("view sliders", () => {
  test("zoom changes the canvas, the coverage meter updates, the render request carries the values", async ({
    page,
  }) => {
    await openApp(page);
    await uploadAndWaitReady(page, await makeJpeg(page, { seed: 91, texture: true }), "view.jpg");
    await expect(page.getByTestId("view-controls")).toBeVisible();
    const coverageBodies: string[] = [];
    page.on("request", (r) => {
      if (r.url().endsWith("/coverage")) coverageBodies.push(r.postData() ?? "");
    });
    const before = await canvasFingerprint(page);
    const zoom = page.getByTestId("zoom-slider");
    await zoom.focus();
    await zoom.fill("75"); // about 1.41x
    await expect(page.getByTestId("zoom-value")).toHaveText("1.41×");
    await expect(page.getByTestId("zoom-hint")).toContainText("resolution drops");
    await page.waitForTimeout(200);
    expect(await canvasFingerprint(page)).not.toBe(before);
    await expect.poll(() => coverageBodies.some((b) => b.includes('"f_scale":1.41'))).toBe(true);

    await page.getByTestId("relief-slider").fill("0.5");
    await expect(page.getByTestId("relief-value")).toHaveText("0.5");

    // the render request carries both values
    const renderRequest = page.waitForRequest(
      (r) => r.url().endsWith("/render") && r.method() === "POST",
    );
    await page.getByRole("button", { name: /Render full resolution/ }).click();
    const body = JSON.parse((await renderRequest).postData() ?? "{}");
    expect(body.view).toEqual({ f_scale: 1.41, relief: 0.5 });
    await expect(page.getByTestId("render-result")).toBeVisible({ timeout: 30_000 });
    const href = await page.getByTestId("download").getAttribute("download");
    expect(href).toMatch(/-z1\.41-d0\.5\.png$/);

    // moving a slider afterwards makes the result outdated
    await page.getByTestId("relief-slider").fill("1");
    await expect(page.getByTestId("stale-badge")).toBeVisible();
  });

  test("Home resets the focused slider, the Reset view button resets all, reload starts at defaults", async ({
    page,
  }) => {
    await openApp(page);
    await uploadAndWaitReady(page, await makeJpeg(page, { seed: 92 }), "reset.jpg");
    const zoom = page.getByTestId("zoom-slider");
    await zoom.fill("20");
    await page.getByTestId("relief-slider").fill("1.5");
    await zoom.focus();
    await page.keyboard.press("Home");
    await expect(page.getByTestId("zoom-value")).toHaveText("1.0×");
    await expect(page.getByTestId("relief-value")).toHaveText("1.5");
    await page.getByRole("button", { name: "Reset view" }).click();
    await expect(page.getByTestId("relief-value")).toHaveText("1.0");
    await zoom.fill("10");
    await page.reload(); // the viewer comes back from the URL; the sliders start at their defaults
    await expect(page.locator(".viewport-canvas.ready")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId("zoom-value")).toHaveText("1.0×");
  });

  test("accessibility: no serious or critical violations with the controls visible", async ({
    page,
    browserName,
  }) => {
    test.skip(
      browserName === "firefox",
      "axe crashes the Firefox content process on a WebGL page (also on the M2 viewer); covered on Chromium and WebKit",
    );
    await openApp(page);
    await uploadAndWaitReady(page, await makeJpeg(page, { seed: 93 }), "axe.jpg");
    await page.getByTestId("zoom-slider").fill("30");
    await page.waitForTimeout(700);
    const r = await new AxeBuilder({ page }).analyze();
    const serious = r.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
    expect(serious, JSON.stringify(serious.map((v) => [v.id, v.help]))).toEqual([]);
  });
});
