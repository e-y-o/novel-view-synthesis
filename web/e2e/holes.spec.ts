/**
 * Hole overlay (M3 T06): parity with the server's holes, toggle behaviour, keyboard and persistence.
 *
 * Parity compares the overlay's union of both classes (drawn flat in `holesFlat` debug mode) with the magenta pixels
 * of the server's `size: "preview"` render at the same pose (post-processed holes, all classes). The server's
 * class split needs its mask image (T07) and is compared there.
 */
import { expect, test } from "@playwright/test";
import { makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

const POSES = [
  { yaw: 4, pitch: 0 },
  { yaw: -4, pitch: 0 },
  { yaw: 8, pitch: 0 },
  { yaw: -8, pitch: 0 },
  { yaw: 0, pitch: 4 },
];
// Measured on Chromium (RTX 5070 Ti, ANGLE/D3D11), union of both classes vs the server's magenta mask:
// 0.934 (pitch 4) to 0.976 (yaw 8) on both scenes. Threshold = minimum x 0.9 (the ticket's provisional target was 0.85).
const MIN_IOU = 0.84;

test.describe("hole overlay", () => {
  test.skip(!!process.env.PLAYWRIGHT_REAL, "needs the deterministic stub depth");

  for (const scene of [
    { name: "gradient", opts: { seed: 81 } },
    { name: "textured", opts: { seed: 82, texture: true } },
  ]) {
    test(`overlay vs server holes: ${scene.name}`, async ({ page }, info) => {
      await openApp(page);
      await uploadAndWaitReady(page, await makeJpeg(page, scene.opts), `${scene.name}.jpg`);
      const results: Array<{
        yaw: number;
        pitch: number;
        iou: number;
        iouUnion: number;
        outside: number;
        overlay: number;
        server: number;
      }> = [];
      for (const pose of POSES) {
        const r = await page.evaluate(async (p) => {
          type Nvs = {
            renderer: {
              setFixedSize(s: [number, number] | null): void;
              setOptions(o: object): void;
              setCamera(c: unknown): void;
              render(): void;
            };
            controller: {
              setOrbit(o: unknown): void;
              orbit: { pivotZ: number };
              camera: { R: number[][]; t: number[] };
            };
            canvas: HTMLCanvasElement;
          };
          const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
          const id = location.hash.replace("#/s/", "");
          const meta = await (await fetch(`/api/sessions/${id}/assets/meta.json`)).json();
          const W: number = meta.preview_width;
          const H: number = meta.preview_height;
          nvs.renderer.setFixedSize([W, H]);
          nvs.controller.setOrbit({
            yawDeg: p.yaw,
            pitchDeg: p.pitch,
            dolly: 0,
            pan: [0, 0],
            pivotZ: nvs.controller.orbit.pivotZ,
          });
          const cam = nvs.controller.camera;
          nvs.renderer.setCamera(cam);
          const gl = nvs.canvas.getContext("webgl2") as WebGL2RenderingContext;
          nvs.renderer.setOptions({ showHoles: true, holesFlat: true });
          nvs.renderer.render();
          const raw = new Uint8Array(W * H * 4);
          gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, raw);
          nvs.renderer.setOptions({ showHoles: false, holesFlat: false });
          const overlay = new Uint8Array(W * H); // red: invented
          const outsideMask = new Uint8Array(W * H); // blue: outside the photo
          for (let y = 0; y < H; y += 1) {
            for (let x = 0; x < W; x += 1) {
              const i = ((H - 1 - y) * W + x) * 4; // GL rows run bottom-up
              const red =
                (raw[i] as number) > 200 &&
                (raw[i + 1] as number) < 60 &&
                (raw[i + 2] as number) < 60;
              const blue =
                (raw[i + 2] as number) > 200 &&
                (raw[i] as number) < 60 &&
                (raw[i + 1] as number) < 60;
              overlay[y * W + x] = red ? 1 : 0;
              outsideMask[y * W + x] = blue ? 1 : 0;
            }
          }
          const body = {
            R: cam.R,
            t: cam.t,
            size: "preview",
            hole: "magenta",
            fill_specks: true,
            format: "png",
          };
          const res = await (
            await fetch(`/api/sessions/${id}/render`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body),
            })
          ).json();
          const bitmap = await createImageBitmap(await (await fetch(res.url)).blob());
          const oc = document.createElement("canvas"); // OffscreenCanvas is missing in WebKit
          oc.width = W;
          oc.height = H;
          const ctx = oc.getContext("2d") as CanvasRenderingContext2D;
          ctx.drawImage(bitmap, 0, 0);
          const server = ctx.getImageData(0, 0, W, H).data;
          let inter = 0;
          let uni = 0;
          let nOverlay = 0;
          let nServer = 0;
          let nOutside = 0;
          let interAll = 0;
          let uniAll = 0;
          for (let i = 0; i < W * H; i += 1) {
            const m =
              (server[i * 4] as number) > 250 &&
              (server[i * 4 + 1] as number) < 5 &&
              (server[i * 4 + 2] as number) > 250;
            const o = overlay[i] === 1;
            if (m) nServer += 1;
            if (o) nOverlay += 1;
            if (m && o) inter += 1;
            if (m || o) uni += 1;
            const b = outsideMask[i] === 1;
            if (b) nOutside += 1;
            if (m && (o || b)) interAll += 1;
            if (m || o || b) uniAll += 1;
          }
          nvs.renderer.setFixedSize(null);
          return {
            iou: uni ? inter / uni : 1,
            iouUnion: uniAll ? interAll / uniAll : 1,
            overlay: nOverlay,
            outside: nOutside,
            server: nServer,
          };
        }, pose);
        results.push({ ...pose, ...r });
      }
      info.annotations.push({ type: "hole-iou", description: JSON.stringify(results) });
      console.log(`HOLE-IOU ${scene.name}: ${JSON.stringify(results)}`);
      for (const r of results) {
        expect(r.server, `server holes at yaw ${r.yaw}`).toBeGreaterThan(100);
        expect(r.iouUnion, `IoU at yaw ${r.yaw} pitch ${r.pitch}`).toBeGreaterThanOrEqual(MIN_IOU);
      }
    });
  }

  test("toggle, key H, aria-pressed, persistence; off restores the image exactly", async ({
    page,
  }) => {
    await openApp(page);
    await uploadAndWaitReady(page, await makeJpeg(page, { seed: 83 }), "toggle.jpg");
    const read = (): Promise<string> =>
      page.evaluate(async () => {
        const nvs = (
          window as unknown as {
            __nvs: {
              renderer: { render(): void; setFixedSize(s: [number, number] | null): void };
              controller: {
                setOrbit(o: unknown): void;
                camera: unknown;
                orbit: { pivotZ: number };
              };
              canvas: HTMLCanvasElement;
            };
          }
        ).__nvs;
        nvs.renderer.setFixedSize([640, 480]);
        nvs.controller.setOrbit({
          yawDeg: 8,
          pitchDeg: 0,
          dolly: 0,
          pan: [0, 0],
          pivotZ: nvs.controller.orbit.pivotZ,
        });
        // the camera reaches the renderer on the next frame: wait for it before drawing
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => r(null))));
        nvs.renderer.render();
        const gl = nvs.canvas.getContext("webgl2") as WebGL2RenderingContext;
        const px = new Uint8Array(640 * 480 * 4);
        gl.readPixels(0, 0, 640, 480, gl.RGBA, gl.UNSIGNED_BYTE, px);
        let a = 2166136261;
        for (let i = 0; i < px.length; i += 1) a = Math.imul(a ^ (px[i] as number), 16777619);
        nvs.renderer.setFixedSize(null);
        return String(a >>> 0);
      });
    const toggle = page.getByTestId("holes-toggle");
    await expect(toggle).toHaveAttribute("aria-pressed", "false");
    await page.waitForTimeout(100);
    await read(); // the first read also settles the camera the app set
    const before = await read();
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("holes-legend")).toBeVisible();
    await page.waitForTimeout(100);
    const during = await read();
    expect(during).not.toBe(before);
    await page.locator(".viewport-canvas").focus();
    await page.keyboard.press("h");
    await expect(toggle).toHaveAttribute("aria-pressed", "false");
    await page.waitForTimeout(100);
    expect(await read()).toBe(before);
    await page.keyboard.press("h");
    await expect(toggle).toHaveAttribute("aria-pressed", "true");
    await page.reload();
    await expect(page.getByTestId("holes-toggle")).toHaveAttribute("aria-pressed", "true");
    await page.getByTestId("holes-toggle").click(); // leave the default for later tests
  });
});
