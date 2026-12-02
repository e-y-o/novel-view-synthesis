import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchAssets, fetchBackground, type PreviewMeta } from "../src/gl/assets";

const W = 8;
const H = 6;
const PAD_X = 2;
const PAD_Y = 1;

function meta(background?: Partial<NonNullable<PreviewMeta["background"]>> | null): PreviewMeta {
  const m = {
    schema: 1,
    width: W,
    height: H,
    preview_width: W,
    preview_height: H,
    f_px_preview: 10,
    pivot_z: 2,
    scale: 1,
    f_px_source: 10,
    depth: { max: 5 },
    intrinsics: { source: "x", assumed: false, warnings: [] },
  } as unknown as PreviewMeta;
  if (background !== null) {
    m.background = {
      version: 1,
      pad_x: PAD_X,
      pad_y: PAD_Y,
      width: W + 2 * PAD_X,
      height: H + 2 * PAD_Y,
      ...background,
    };
  }
  return m;
}

function bitmap(w: number, h: number): ImageBitmap {
  return { width: w, height: h, close() {} } as unknown as ImageBitmap;
}

function mockFetch(m: PreviewMeta, files: Record<string, number>, missing: string[] = []): void {
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string) => {
      const name = url.split("/").pop() as string;
      if (missing.includes(name)) return Promise.resolve({ ok: false, status: 404 });
      if (name === "meta.json")
        return Promise.resolve({ ok: true, json: () => Promise.resolve(m) });
      const size = files[name] ?? 0;
      return Promise.resolve({
        ok: true,
        arrayBuffer: () => Promise.resolve(new ArrayBuffer(size)),
        blob: () => Promise.resolve(new Blob([new Uint8Array(1)])),
      });
    }),
  );
}

const base = { "depth.f16": W * H * 2, "sky.u8": W * H, "color.jpg": 1 };
const bgFiles = { "bg_depth.f16": (W + 2 * PAD_X) * (H + 2 * PAD_Y) * 2, "bg_color.jpg": 1 };
const decode = (w: number, h: number) => () => Promise.resolve(bitmap(w, h));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("fetchAssets with the background layer", () => {
  it("loads L1 when meta.background exists", async () => {
    mockFetch(meta(), { ...base, ...bgFiles });
    const calls: [number, number][] = [];
    const a = await fetchAssets("/x", (blob) => {
      void blob;
      const size: [number, number] = calls.length === 0 ? [W, H] : [W + 2 * PAD_X, H + 2 * PAD_Y];
      calls.push(size);
      return Promise.resolve(bitmap(...size));
    });
    expect(a.background).toBeDefined();
    expect(a.background?.padX).toBe(PAD_X);
    expect(a.background?.depth.length).toBe((W + 2 * PAD_X) * (H + 2 * PAD_Y));
  });

  it("has no layer and requests no bg files without meta.background", async () => {
    mockFetch(meta(null), base);
    const a = await fetchAssets("/x", decode(W, H));
    expect(a.background).toBeUndefined();
    const urls = (fetch as unknown as { mock: { calls: string[][] } }).mock.calls.map((c) => c[0]);
    expect(urls.some((u) => (u as string).includes("bg_"))).toBe(false);
  });
});

describe("fetchBackground failure paths (never an error, just no layer)", () => {
  it("returns null when a file is missing", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    mockFetch(meta(), { ...base, ...bgFiles }, ["bg_depth.f16"]);
    expect(await fetchBackground("/x", meta(), decode(12, 8))).toBeNull();
    expect(warn).toHaveBeenCalled();
  });

  it("returns null when the depth file has the wrong size", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    mockFetch(meta(), { ...base, ...bgFiles, "bg_depth.f16": 10 });
    expect(await fetchBackground("/x", meta(), decode(12, 8))).toBeNull();
  });

  it("returns null when the colour image has the wrong size", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    mockFetch(meta(), { ...base, ...bgFiles });
    expect(await fetchBackground("/x", meta(), decode(W, H))).toBeNull();
  });

  it("returns null when meta.background does not equal preview + 2 pad", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const bad = meta({ width: W + 3 });
    mockFetch(bad, { ...base, ...bgFiles });
    expect(await fetchBackground("/x", bad, decode(12, 8))).toBeNull();
  });
});
