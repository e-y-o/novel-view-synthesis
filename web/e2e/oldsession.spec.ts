/** An M2-era session (no background layer) opens, shows the flat backdrop, backfills and swaps without a reload. */
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

test("old session: flat backdrop first, backfill, then the layer appears by itself", async ({
  page,
}) => {
  await openApp(page);
  const id = await uploadAndWaitReady(page, await makeJpeg(page, { seed: 121 }), "old.jpg");
  const stripped = await page.request.post(`/api/debug/strip-background/${id}`, {
    headers: { Origin: "http://127.0.0.1:8799" },
  });
  expect(stripped.ok()).toBe(true);
  await page.reload();
  await expect(page.locator(".viewport-canvas.ready")).toBeVisible({ timeout: 30_000 });
  await page.waitForFunction(() => Boolean((window as unknown as { __nvs?: unknown }).__nvs));
  // the viewer opened without the layer and without any error banner
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.waitForFunction(
    () =>
      (window as unknown as { __nvs: { renderer: { hasLayer: boolean } } }).__nvs.renderer.hasLayer,
    undefined,
    { timeout: 30_000 },
  );
  const state = await page.evaluate(
    async (sid) => (await (await fetch(`/api/sessions/${sid}`)).json()).background_state,
    id,
  );
  expect(state).toBe("ready");
});

test("accessibility with the hole overlay on, sliders visible and the focal popover open", async ({
  page,
  browserName,
}) => {
  test.skip(
    browserName === "firefox",
    "axe crashes the Firefox content process on a WebGL page (also on the M2 viewer); covered on Chromium and WebKit",
  );
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 122 }), "a11y.jpg");
  await page.getByTestId("holes-toggle").click();
  await page.getByTestId("focal-button").click();
  await page.waitForTimeout(600);
  const r = await new AxeBuilder({ page }).analyze();
  const serious = r.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(serious, JSON.stringify(serious.map((v) => [v.id, v.help]))).toEqual([]);
  await page.getByTestId("holes-toggle").click();
});
