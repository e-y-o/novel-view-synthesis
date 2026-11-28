/** Fetch and decode the preview assets of a session (or of a generated fixture scene). */
import type { BackgroundLayerAssets, PreviewMetaLite, SessionAssets } from "./PreviewRenderer";

/** The `meta.json` fields this module reads (the file has more; unknown keys are ignored). */
export interface PreviewMeta extends PreviewMetaLite {
  schema: number;
  width: number;
  height: number;
  pivot_z: number;
  scale: number;
  filename?: string;
  f_px_source: number;
  intrinsics: { source: string; assumed: boolean; warnings: string[] };
  exif?: {
    make: string | null;
    model: string | null;
    f35: number | null;
    orientation: number | null;
  };
  warnings?: string[];
  /** Present when the server built the background layer (L1); see `docs/tickets/m3/README.md`. */
  background?: { version: number; pad_x: number; pad_y: number; width: number; height: number };
}

export const SUPPORTED_SCHEMA = 1;

export type BitmapDecoder = (blob: Blob) => Promise<ImageBitmap>;

async function getOk(url: string): Promise<Response> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

/**
 * Load `color.jpg`, `depth.f16`, `sky.u8` and `meta.json` from `baseUrl` (no trailing slash), e.g.
 * `/api/sessions/<id>/assets` or `/fixtures/two_layers`. Checks the schema version and that every file has the
 * size `meta.json` promises. `decode` is injectable for tests.
 */
export async function fetchAssets(
  baseUrl: string,
  decode: BitmapDecoder = (blob) => createImageBitmap(blob),
): Promise<SessionAssets & { meta: PreviewMeta }> {
  const [metaRes, depthRes, skyRes, colorRes] = await Promise.all([
    getOk(`${baseUrl}/meta.json`),
    getOk(`${baseUrl}/depth.f16`),
    getOk(`${baseUrl}/sky.u8`),
    getOk(`${baseUrl}/color.jpg`),
  ]);
  const meta = (await metaRes.json()) as PreviewMeta;
  if (meta.schema !== SUPPORTED_SCHEMA) {
    throw new Error(
      `unsupported preview schema ${String(meta.schema)} (expected ${SUPPORTED_SCHEMA})`,
    );
  }
  const n = meta.preview_width * meta.preview_height;
  const depthBuf = await depthRes.arrayBuffer();
  if (depthBuf.byteLength !== n * 2) throw new Error("depth.f16 has the wrong size");
  const sky = new Uint8Array(await skyRes.arrayBuffer());
  if (sky.length !== n) throw new Error("sky.u8 has the wrong size");
  // Raw little-endian float16 bit patterns; every platform running a browser is little-endian.
  const depth = new Uint16Array(depthBuf);
  const color = await decode(await colorRes.blob());
  const background = await fetchBackground(baseUrl, meta, decode);
  return background ? { color, depth, sky, meta, background } : { color, depth, sky, meta };
}

/**
 * The background layer files, or `null` when the session has none or they cannot be loaded or do not match
 * `meta.background` (logged, never an error: the viewer works with L0 alone).
 */
export async function fetchBackground(
  baseUrl: string,
  meta: PreviewMeta,
  decode: BitmapDecoder = (blob) => createImageBitmap(blob),
): Promise<BackgroundLayerAssets | null> {
  const bg = meta.background;
  if (!bg) return null;
  try {
    const { pad_x: padX, pad_y: padY, width, height } = bg;
    if (
      width !== meta.preview_width + 2 * padX ||
      height !== meta.preview_height + 2 * padY ||
      padX < 0 ||
      padY < 0
    ) {
      throw new Error("meta.background does not match the preview size");
    }
    const [depthRes, colorRes] = await Promise.all([
      getOk(`${baseUrl}/bg_depth.f16`),
      getOk(`${baseUrl}/bg_color.jpg`),
    ]);
    const buf = await depthRes.arrayBuffer();
    if (buf.byteLength !== width * height * 2) throw new Error("bg_depth.f16 has the wrong size");
    const color = await decode(await colorRes.blob());
    if (color.width !== width || color.height !== height) {
      throw new Error("bg_color.jpg does not match meta.background");
    }
    return { color, depth: new Uint16Array(buf), padX, padY, width, height };
  } catch (e) {
    console.warn("background layer unavailable, using the flat backdrop:", e);
    return null;
  }
}
