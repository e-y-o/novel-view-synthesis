/** Focal-length popover (M3 T12): apply, chip updates, reset, keyboard operation. */
import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";
import { makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

test("change the focal length, see the chip update, reset, keyboard only", async ({
  page,
  browserName,
}) => {
  test.skip(
    browserName === "firefox",
    "axe crashes the Firefox content process on a WebGL page (also on the M2 viewer); covered on Chromium and WebKit",
  );
  await openApp(page);
  await uploadAndWaitReady(page, await makeJpeg(page, { seed: 111 }), "focal.jpg");
  const chip = page.getByTestId("exif-chip");
  await page.getByTestId("focal-button").focus();
  await page.keyboard.press("Enter");
  const input = page.getByTestId("focal-input");
  await expect(input).toBeVisible();
  const serious = (await new AxeBuilder({ page }).analyze()).violations.filter(
    (v) => v.impact === "serious" || v.impact === "critical",
  );
  expect(serious, JSON.stringify(serious.map((v) => [v.id, v.help]))).toEqual([]);
  await input.fill("7");
  await expect(page.getByTestId("focal-apply")).toBeDisabled();
  await expect(page.getByTestId("focal-help")).toContainText("8 to 1200");
  await input.fill("85");
  await expect(page.getByTestId("focal-help")).toContainText("Horizontal field of view");
  await input.press("Enter");
  await expect(page.locator(".viewport-canvas.ready")).toBeVisible({ timeout: 30_000 });
  await expect(chip).toContainText("85 mm eq. · set by you");
  await page.getByTestId("focal-button").click();
  await page.getByTestId("focal-reset").click();
  await expect(chip).not.toContainText("set by you", { timeout: 30_000 });
});
