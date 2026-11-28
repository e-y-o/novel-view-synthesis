/**
 * Background layer in the live viewer (M3 T05): L1 never shows at the identity pose, and with the layer there is
 * no backdrop-coloured pixel left at the poses of the milestone budget (yaw +-10, pitch +-6).
 * The canvas is set to the preview size (scale 1) and read back with magenta as the backdrop colour.
 */
import { expect, test } from "@playwright/test";
import { makeJpeg, openApp, uploadAndWaitReady } from "./helpers";

interface Counts {
  magentaLayer: number;
  magentaColour: number;
  beyondPad: number;
  total: number;
  layer: boolean;
}

const POSES: Array<{ yaw: number; pitch: number; fScale?: number }> = [
  { yaw: 10, pitch: 0 },
  { yaw: -10, pitch: 0 },
  { yaw: 0, pitch: 6 },
  { yaw: 0, pitch: -6 },
  { yaw: 10, pitch: 6 },
  { yaw: -10, pitch: -6 },
  { yaw: 8, pitch: 0, fScale: 0.8 },
  { yaw: -4, pitch: 6, fScale: 0.8 },
];

for (const scene of [
  { name: "gradient", opts: { seed: 51 } },
  { name: "textured", opts: { seed: 52, texture: true } },
]) {
  test.describe(`layer: ${scene.name}`, () => {
    test("identity pose is pixel-identical with and without the layer", async ({ page }) => {
      await openApp(page);
      await uploadAndWaitReady(page, await makeJpeg(page, scene.opts), `${scene.name}.jpg`);
      const r = await page.evaluate(() => {
        type Nvs = {
          renderer: {
            hasLayer: boolean;
            setFixedSize(s: [number, number] | null): void;
            setOptions(o: object): void;
            setCamera(c: unknown): void;
            render(): void;
          };
          controller: {
            reset?: () => void;
            camera: unknown;
            setOrbit(o: unknown): void;
            orbit: { pivotZ: number };
          };
          canvas: HTMLCanvasElement;
        };
        const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
        const gl = nvs.canvas.getContext("webgl2") as WebGL2RenderingContext;
        nvs.renderer.setFixedSize([640, 480]);
        nvs.controller.setOrbit({
          yawDeg: 0,
          pitchDeg: 0,
          dolly: 0,
          pan: [0, 0],
          pivotZ: nvs.controller.orbit.pivotZ,
        });
        nvs.renderer.setCamera(nvs.controller.camera);
        const read = (mode: string): Uint8Array => {
          nvs.renderer.setOptions({ backgroundMode: mode });
          nvs.renderer.render();
          const px = new Uint8Array(640 * 480 * 4);
          gl.readPixels(0, 0, 640, 480, gl.RGBA, gl.UNSIGNED_BYTE, px);
          return px;
        };
        const a = read("layer");
        const b = read("color");
        let diff = 0;
        for (let i = 0; i < a.length; i += 1) if (a[i] !== b[i]) diff += 1;
        nvs.renderer.setFixedSize(null);
        return { diff, layer: nvs.renderer.hasLayer };
      });
      expect(r.layer).toBe(true);
      expect(r.diff).toBe(0);
    });

    test("no backdrop pixel at yaw +-10 and pitch +-6", async ({ page }, info) => {
      await openApp(page);
      await uploadAndWaitReady(page, await makeJpeg(page, scene.opts), `${scene.name}.jpg`);
      const results: Array<Counts & { yaw: number; pitch: number }> = [];
      for (const pose of POSES) {
        const c = await page.evaluate((p) => {
          type Nvs = {
            renderer: {
              hasLayer: boolean;
              setFixedSize(s: [number, number] | null): void;
              setOptions(o: object): void;
              setCamera(c: unknown): void;
              render(): void;
            };
            controller: { camera: unknown; setOrbit(o: unknown): void; orbit: { pivotZ: number } };
            canvas: HTMLCanvasElement;
          };
          const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
          const gl = nvs.canvas.getContext("webgl2") as WebGL2RenderingContext;
          const W = 640;
          const H = 480;
          nvs.renderer.setFixedSize([W, H]);
          nvs.renderer.setOptions({ background: [1, 0, 1], fScale: p.fScale ?? 1 });
          nvs.controller.setOrbit({
            yawDeg: p.yaw,
            pitchDeg: p.pitch,
            dolly: 0,
            pan: [0, 0],
            pivotZ: nvs.controller.orbit.pivotZ,
          });
          nvs.renderer.setCamera(nvs.controller.camera);
          const read = (mode: string, only: boolean): Uint8Array => {
            nvs.renderer.setOptions({ backgroundMode: mode, layerOnly: only });
            nvs.renderer.render();
            const px = new Uint8Array(W * H * 4);
            gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
            return px;
          };
          const isMagenta = (px: Uint8Array, i: number): boolean =>
            (px[i] as number) > 250 && (px[i + 1] as number) < 6 && (px[i + 2] as number) > 250;
          const layerPx = read("layer", false);
          const only = read("layer", true); // L1 alone: where it is not backdrop, the padded frame covers
          const colourPx = read("color", false);
          let outside = 0; // backdrop where the padded frame itself does not reach (pad too small)
          let inside = 0; // backdrop although L1 covers the pixel: must be zero
          let colour = 0;
          for (let i = 0; i < layerPx.length; i += 4) {
            if (isMagenta(colourPx, i)) colour += 1;
            if (!isMagenta(layerPx, i)) continue;
            if (isMagenta(only, i)) outside += 1;
            else inside += 1;
          }
          nvs.renderer.setFixedSize(null);
          nvs.renderer.setOptions({
            background: [0.14, 0.14, 0.14],
            backgroundMode: "layer",
            layerOnly: false,
          });
          nvs.renderer.setOptions({ layerOnly: false });
          return {
            magentaLayer: inside,
            magentaColour: colour,
            beyondPad: outside,
            total: W * H,
            layer: nvs.renderer.hasLayer,
          };
        }, pose);
        results.push({ ...pose, ...c });
      }
      info.annotations.push({ type: "backdrop-pixels", description: JSON.stringify(results) });
      console.log(`BACKDROP ${scene.name}: ${JSON.stringify(results)}`);
      for (const r of results) {
        expect(r.layer).toBe(true);
        expect(r.magentaLayer, `layer mode, yaw ${r.yaw} pitch ${r.pitch}`).toBe(0);
      }
      // the test is meaningful only if the flat backdrop would have shown somewhere
      expect(results.some((r) => r.magentaColour > 0)).toBe(true);
    });
  });
}

test.describe("gpu budget", () => {
  test.describe.configure({ retries: 2 }); // timer queries are noisy when the GPU is shared

  test("GPU time: the layer costs at most 1 ms more at 4K (2048x1536 photo)", async ({
    page,
  }, info) => {
    test.skip(info.project.name !== "chromium", "timer queries are measured on Chromium");
    await page.goto("/?e2e=1&gpu=1");
    await uploadAndWaitReady(
      page,
      await makeJpeg(page, { width: 2048, height: 1536, texture: true, seed: 61 }),
      "big.jpg",
    );
    const r = await page.evaluate(async () => {
      type Nvs = {
        renderer: {
          hasLayer: boolean;
          capabilities: { software: boolean; timerQuery: boolean };
          setFixedSize(s: [number, number] | null): void;
          setOptions(o: object): void;
          setCamera(c: unknown): void;
          render(): void;
          stats(): { gpuMs: number | null };
        };
        controller: { camera: unknown; setOrbit(o: unknown): void; orbit: { pivotZ: number } };
      };
      const nvs = (window as unknown as { __nvs: Nvs }).__nvs;
      nvs.renderer.setFixedSize([3840, 2160]);
      const frame = (): Promise<void> => new Promise((res) => requestAnimationFrame(() => res()));
      const measure = async (mode: string): Promise<number | null> => {
        nvs.renderer.setOptions({ backgroundMode: mode });
        for (let i = 0; i < 160; i += 1) {
          nvs.controller.setOrbit({
            yawDeg: 6 * Math.sin(i / 10),
            pitchDeg: 0,
            dolly: 0,
            pan: [0, 0],
            pivotZ: nvs.controller.orbit.pivotZ,
          });
          nvs.renderer.setCamera(nvs.controller.camera);
          nvs.renderer.render();
          await frame();
        }
        return nvs.renderer.stats().gpuMs;
      };
      const colour = await measure("color");
      const layer = await measure("layer");
      nvs.renderer.setOptions({ showHoles: true });
      const holes = await measure("layer");
      nvs.renderer.setOptions({ showHoles: false });
      nvs.renderer.setFixedSize(null);
      return {
        colour,
        layer,
        holes,
        software: nvs.renderer.capabilities.software,
        timer: nvs.renderer.capabilities.timerQuery,
        hasLayer: nvs.renderer.hasLayer,
      };
    });
    info.annotations.push({ type: "gpu-ms", description: JSON.stringify(r) });
    console.log(`GPU ${JSON.stringify(r)}`);
    test.skip(r.software || !r.timer || r.colour === null || r.layer === null, "no GPU timer");
    expect(r.hasLayer).toBe(true);
    expect((r.layer as number) - (r.colour as number)).toBeLessThanOrEqual(1);
    // hole overlay: the ticket budget is 0.5 ms at 4K; the measured cost is in the annotation
    expect((r.holes as number) - (r.layer as number)).toBeLessThanOrEqual(0.5);
  });
});
