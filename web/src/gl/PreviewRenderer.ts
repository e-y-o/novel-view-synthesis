/**
 * Raw WebGL2 preview of a photo as a depth-displaced grid mesh (no three.js).
 *
 * Technique (proved by the M0 spike): a grid of non-indexed quads is drawn with no vertex attributes; the
 * vertex shader derives quad and corner from `gl_VertexID`, reads depths with `texelFetch` from an `R16F`
 * texture, unprojects with the source intrinsics and projects with the target pose. Quads whose corners span
 * a large depth ratio are cut (`discard`), which shows the background colour through the hole. Drawing is on
 * demand: `requestRender()` sets a dirty flag and schedules one `requestAnimationFrame`.
 *
 * The renderer owns every GL resource and frees it in `dispose()`. It does not close the `ImageBitmap` it is
 * given (it keeps it to restore the textures after a lost context). See `layout.ts` for the canvas/image
 * coordinate mapping.
 */
import { readCapabilities, type GlCapabilities } from "./capabilities";
import { QualityController, backingSize } from "./quality";
import type { CameraSpec } from "../camera";
import { applyRelief, identityPose } from "../camera";
import { clipScale, containFit, meshRows, type ContainFit } from "./layout";
import { canvasToImage as toImage, imageToCanvas as toCanvas } from "./layout";
import fragSrc from "./shaders/preview.frag.glsl?raw";
import overlayFrag from "./shaders/overlay.frag.glsl?raw";
import overlayErodeFrag from "./shaders/overlay.erode.frag.glsl?raw";
import overlayVert from "./shaders/overlay.vert.glsl?raw";
import vertSrc from "./shaders/preview.vert.glsl?raw";

/** The part of the server's preview `meta.json` the renderer needs. */
export interface PreviewMetaLite {
  preview_width: number;
  preview_height: number;
  /** Focal length in preview pixels. */
  f_px_preview: number;
  depth: { max: number };
}

/** The classical background layer L1 (padded; see the M3 README contract). */
export interface BackgroundLayerAssets {
  /** sRGB colour, `width × height` (the padded size). Not closed by the renderer. */
  color: ImageBitmap;
  /** Raw float16 bit patterns of `bg_depth.f16` (metres), padded size. */
  depth: Uint16Array;
  padX: number;
  padY: number;
  width: number;
  height: number;
}

/** Decoded preview assets (see the README contract). */
export interface SessionAssets {
  /** sRGB colour, `preview_width × preview_height`, oriented. Not closed by the renderer. */
  color: ImageBitmap;
  /** Raw float16 bit patterns of `depth.f16` (metres), row-major. */
  depth: Uint16Array;
  /** `sky.u8`: 255 sky, 0 otherwise, same size. */
  sky: Uint8Array;
  meta: PreviewMetaLite;
  /** Background layer, when the session has one. */
  background?: BackgroundLayerAssets;
}

export interface RendererOptions {
  /** Mesh columns; rows follow from the aspect. 1024 is "2×" density. Default 1024. */
  meshCols?: number;
  /** Enable GPU timer queries and `getError` checks after each render. Default false. */
  debug?: boolean;
  /** Pixels per quad of the background layer mesh (it is low frequency). Default 4. */
  layerCellPx?: number;
  /** Passed to `getContext`. Default false (MSAA is not needed and costs fill rate). */
  antialias?: boolean;
}

/** How quads that span a depth jump or stretch too much are removed. */
export type CutMode = "tau" | "stretch";

export interface DrawOptions {
  /**
   * `"stretch"` (default): remove or fade quads by how much they are stretched in the target view; nothing is
   * cut at the identity pose and steep but smooth surfaces survive. `"tau"`: the T09 rule, a global cut when
   * max(z)/min(z) over a quad's corners exceeds `cutTau` (kept for A/B comparison).
   */
  cutMode: CutMode;
  /** `"tau"` mode threshold on max(z)/min(z). Default 1.08. */
  cutTau: number;
  /** `"stretch"` mode: stretch factor where a quad starts to fade. 1 = unstretched. Default 2. */
  stretchFade: number;
  /** `"stretch"` mode: stretch factor where a quad is fully removed. Default 5. */
  stretchCut: number;
  /**
   * `"stretch"` mode: the two thresholds are multiplied by this on quads with no depth jump (depth ratio under
   * ~1.04), which may legitimately stretch a lot, e.g. the side of a thin pole seen at an angle. Default 4.
   */
  stretchSmoothFactor: number;
  /** Soft alpha between `stretchFade` and `stretchCut` (two passes; the faded quads blend over what is behind). */
  feather: boolean;
  /** Always remove quads that straddle sky and non-sky (the sky depth is an artificial clamp). Default false. */
  skyBoundaryCut: boolean;
  /** Draw pixels the sky mask marks as sky. Default true. */
  showSky: boolean;
  /** Colour shown where the mesh is cut or absent, linear 0..1 RGB. Default neutral dark grey. */
  background: [number, number, number];
  /**
   * `"layer"` (default): draw the background layer L1 under the photo mesh when the session has one, so cut or
   * faded parts of L0 show it. `"color"`: flat `background` only (the M2 look; for A/B and tests).
   */
  backgroundMode: "layer" | "color";
  /** Share of the pad, counted from its outer edge, over which L1 fades into the backdrop colour. Default 0.1. */
  layerFade: number;
  /** Static noise on L1 only, rms in 1/255 levels (hides banding in the blurred fill). 0 disables. Default 0.8. */
  layerGrain: number;
  /** Draw only L1 (debug: peek behind). Ignored without a layer. */
  layerOnly: boolean;
  /**
   * Hatch what the generator will have to invent (red) and what lies outside the photo (blue). Costs two extra
   * half-resolution passes only while on. Needs the background layer for the two classes; without it every
   * hole counts as "invented".
   */
  showHoles: boolean;
  /** `f_target / f_source` (T08): above 1 zooms in, below 1 widens. Default 1. */
  fScale: number;
  /** Depth strength (T09) in [0, 2]: depth becomes `p * (z / p) ** relief`, `p = meta.pivot_z`. Default 1. */
  relief: number;
  /** Debug: draw the hole classes as flat red (invented) and blue (outside) instead of hatch, for mask tests. */
  holesFlat: boolean;
}

export interface RendererStats {
  /** CPU time of the last `render()` call, ms (command submission, not GPU time). */
  drawMs: number | null;
  /** Median GPU time of recent frames in ms; only with `debug` and `EXT_disjoint_timer_query_webgl2`. */
  gpuMs: number | null;
  /** Frames per second over recent frames, ignoring idle gaps longer than 500 ms. */
  fps: number;
  /** Number of draws since creation. */
  frames: number;
  /** Current adaptive render scale (1 unless the frame time forced it down while dragging). */
  renderScale: number;
}

/** WebGL2, `texelFetch` or `R16F` textures are unavailable. `message` is meant for the user. */
export class RendererUnsupportedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RendererUnsupportedError";
  }
}

/** A shader failed to compile or link; the message carries the driver's info log. */
export class ShaderError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ShaderError";
  }
}

const DEFAULTS: DrawOptions = {
  cutMode: "stretch",
  cutTau: 1.08,
  stretchFade: 2,
  stretchCut: 5,
  stretchSmoothFactor: 4,
  feather: true,
  skyBoundaryCut: false,
  showSky: true,
  background: [0.14, 0.14, 0.14],
  backgroundMode: "layer",
  layerFade: 0.1,
  layerGrain: 0.8,
  layerOnly: false,
  showHoles: false,
  fScale: 1,
  relief: 1,
  holesFlat: false,
};
const NEAR = 0.02;
const FRAME_WINDOW = 120;
const IDLE_GAP_MS = 500;

interface OverlayResources {
  erode: WebGLProgram;
  show: WebGLProgram;
  vao: WebGLVertexArrayObject;
  tex: [WebGLTexture, WebGLTexture];
  fbo: [WebGLFramebuffer, WebGLFramebuffer];
  depth: WebGLRenderbuffer;
  w: number;
  h: number;
}

interface Resources {
  program: WebGLProgram;
  vao: WebGLVertexArrayObject;
  depth: WebGLTexture;
  color: WebGLTexture;
  sky: WebGLTexture;
  bgDepth: WebGLTexture;
  bgColor: WebGLTexture;
  uniforms: Record<string, WebGLUniformLocation | null>;
}

const UNIFORMS = [
  "uDepth",
  "uColor",
  "uSky",
  "uCols",
  "uRows",
  "uImgI",
  "uImg",
  "uF",
  "uRt",
  "uT",
  "uClipScale",
  "uMode",
  "uTau",
  "uFade",
  "uCutAt",
  "uSmoothK",
  "uFeather",
  "uSkyCut",
  "uNear",
  "uFar",
  "uShowSky",
  "uPass",
  "uPad",
  "uFrame",
  "uLayerFade",
  "uCover",
  "uRelief",
  "uPivotRef",
  "uGrain",
] as const;

function checkLayer(bg: BackgroundLayerAssets, W: number, H: number): void {
  if (
    bg.width !== W + 2 * bg.padX ||
    bg.height !== H + 2 * bg.padY ||
    bg.depth.length !== bg.width * bg.height ||
    bg.color.width !== bg.width ||
    bg.color.height !== bg.height
  ) {
    throw new RangeError("background layer does not match the preview size");
  }
}

export class PreviewRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly meshCols: number;
  private readonly layerCell: number;
  private readonly debug: boolean;
  private options: DrawOptions = { ...DEFAULTS, background: [...DEFAULTS.background] };
  private camera: CameraSpec = identityPose();
  private assets: SessionAssets | null = null;
  private res: Resources | null = null;
  private fit: ContainFit | null = null;
  private fixedSize: [number, number] | null = null;
  private layerReady = false;
  private readonly quality = new QualityController();
  private adaptive = true;
  private overlay: OverlayResources | null = null;
  private lost = false;
  private onContextEvent: ((state: "lost" | "restored") => void) | null = null;
  private caps: GlCapabilities | null = null;
  private disposed = false;
  private dirty = false;
  private raf = 0;
  private frames = 0;
  private lastDrawMs: number | null = null;
  private frameStamps: number[] = [];
  private timer: {
    ext: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number };
    pending: WebGLQuery | null;
    samples: number[];
  } | null = null;
  private readonly onLost = (e: Event): void => {
    e.preventDefault();
    this.lost = true;
    this.res = null; // the GPU objects are gone with the context
    this.overlay = null;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    if (this.timer) this.timer.pending = null;
    this.onContextEvent?.("lost");
  };
  /** A hidden tab draws nothing (rAF is paused); coming back draws exactly one frame. */
  private readonly onVisibility = (): void => {
    if (document.visibilityState === "visible") this.requestRender();
  };
  private readonly onRestored = (): void => {
    this.lost = false;
    try {
      this.res = this.createResources();
      if (this.assets) this.uploadAssets(this.assets);
      this.resize();
      this.requestRender();
    } catch (e) {
      console.error("PreviewRenderer: could not restore after context loss", e);
    }
    this.onContextEvent?.("restored");
  };

  constructor(canvas: HTMLCanvasElement, options: RendererOptions = {}) {
    this.canvas = canvas;
    this.meshCols = options.meshCols ?? 1024;
    this.layerCell = Math.max(1, options.layerCellPx ?? 4);
    this.debug = options.debug ?? false;
    const gl = canvas.getContext("webgl2", {
      antialias: options.antialias ?? false,
      powerPreference: "high-performance",
    });
    if (!gl) {
      throw new RendererUnsupportedError(
        "This browser cannot run the 3D preview: WebGL 2 is not available. Try a current Chrome, Edge, Firefox or Safari with hardware acceleration enabled.",
      );
    }
    this.gl = gl;
    canvas.addEventListener("webglcontextlost", this.onLost);
    document.addEventListener("visibilitychange", this.onVisibility);
    canvas.addEventListener("webglcontextrestored", this.onRestored);
    this.res = this.createResources();
    if (this.debug) {
      const ext = gl.getExtension("EXT_disjoint_timer_query_webgl2");
      if (ext) this.timer = { ext, pending: null, samples: [] };
    }
    this.resize();
  }

  // ------------------------------------------------------------------------------------ resources
  private createResources(): Resources {
    const gl = this.gl;
    const program = gl.createProgram();
    if (!program) throw new RendererUnsupportedError("Could not create a WebGL program.");
    const vs = this.compile(gl.VERTEX_SHADER, vertSrc);
    const fs = this.compile(gl.FRAGMENT_SHADER, fragSrc);
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) ?? "";
      gl.deleteProgram(program);
      throw new ShaderError(`shader link failed: ${log}`);
    }
    const uniforms: Record<string, WebGLUniformLocation | null> = {};
    for (const name of UNIFORMS) uniforms[name] = gl.getUniformLocation(program, name);
    const vao = gl.createVertexArray();
    const depth = gl.createTexture();
    const color = gl.createTexture();
    const sky = gl.createTexture();
    const bgDepth = gl.createTexture();
    const bgColor = gl.createTexture();
    if (!vao || !depth || !color || !sky || !bgDepth || !bgColor) {
      throw new RendererUnsupportedError("Could not allocate WebGL objects (out of GPU memory?).");
    }
    return { program, vao, depth, color, sky, bgDepth, bgColor, uniforms };
  }

  private compile(type: number, source: string): WebGLShader {
    const gl = this.gl;
    const shader = gl.createShader(type);
    if (!shader) throw new RendererUnsupportedError("Could not create a WebGL shader.");
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) ?? "";
      gl.deleteShader(shader);
      throw new ShaderError(`shader compile failed: ${log}`);
    }
    return shader;
  }

  private uploadAssets(a: SessionAssets): void {
    const gl = this.gl;
    const res = this.res;
    if (!res) return;
    const { preview_width: W, preview_height: H } = a.meta;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); // R16F / R8 rows are not 4-byte aligned in general
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); // the Y flip happens in the shader
    while (gl.getError() !== gl.NO_ERROR) {
      /* drain stale errors so the upload check below is ours */
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, res.depth);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, W, H, 0, gl.RED, gl.HALF_FLOAT, a.depth);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    if (gl.getError() !== gl.NO_ERROR) {
      throw new RendererUnsupportedError(
        "This GPU or browser cannot use 16-bit float textures, which the 3D preview needs.",
      );
    }

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, res.color);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, a.color);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); // no mipmaps
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, res.sky);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, W, H, 0, gl.RED, gl.UNSIGNED_BYTE, a.sky);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.uploadBackground();
  }

  /** Upload L1 (if any) to its own texture units 3 and 4. A failure drops the layer, never the viewer. */
  private uploadBackground(): void {
    const gl = this.gl;
    const res = this.res;
    const layer = this.assets?.background;
    this.layerReady = false;
    if (!res || !layer) return;
    while (gl.getError() !== gl.NO_ERROR) {
      /* drain */
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, res.bgDepth);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.R16F,
      layer.width,
      layer.height,
      0,
      gl.RED,
      gl.HALF_FLOAT,
      layer.depth,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, res.bgColor);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, layer.color);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (gl.getError() !== gl.NO_ERROR) {
      console.warn(
        "PreviewRenderer: could not upload the background layer; using the flat backdrop",
      );
      return;
    }
    this.layerReady = true;
  }

  /**
   * Attach (or, with `null`, remove) the background layer after `loadAssets`, e.g. when a backfill finishes.
   * Sizes are validated like the other assets; a bad layer throws `RangeError` and changes nothing.
   */
  setBackground(layer: BackgroundLayerAssets | null): void {
    this.assertLive();
    const a = this.assets;
    if (!a) throw new RangeError("setBackground needs loaded assets");
    if (layer) checkLayer(layer, a.meta.preview_width, a.meta.preview_height);
    this.assets = { ...a, background: layer ?? undefined };
    this.uploadBackground();
    this.requestRender();
  }

  /** True when a background layer is uploaded (whatever `backgroundMode` says). */
  get hasLayer(): boolean {
    return this.layerReady;
  }

  // ------------------------------------------------------------------------------------------ API
  /**
   * Upload new assets, replacing the textures of any earlier call (no leak). Validates sizes first.
   * @throws RendererUnsupportedError if the GPU cannot use float16 textures; `RangeError` on bad assets.
   */
  loadAssets(assets: SessionAssets): Promise<void> {
    this.assertLive();
    const { preview_width: W, preview_height: H, f_px_preview: f } = assets.meta;
    if (!(W > 0 && H > 0 && f > 0))
      throw new RangeError("meta must have positive size and focal length");
    if (assets.depth.length !== W * H)
      throw new RangeError("depth.f16 does not match the preview size");
    if (assets.sky.length !== W * H) throw new RangeError("sky.u8 does not match the preview size");
    if (assets.color.width !== W || assets.color.height !== H) {
      throw new RangeError("color image does not match the preview size");
    }
    if (assets.background) checkLayer(assets.background, W, H);
    this.assets = assets;
    this.uploadAssets(assets);
    this.fit = null;
    this.resize();
    return Promise.resolve();
  }

  /** Target camera pose in the source frame (`P_target = Rᵀ (P − t)`, T08). Triggers a redraw. */
  setCamera(camera: CameraSpec): void {
    this.camera = camera;
    this.requestRender();
  }

  /** Change drawing options. Unspecified fields keep their value. Triggers a redraw. */
  setOptions(options: Partial<DrawOptions>): void {
    this.options = {
      ...this.options,
      ...options,
      background: options.background ? [...options.background] : this.options.background,
    };
    this.requestRender();
  }

  /**
   * Use an exact backing-store size (device pixels) instead of the CSS size, for benchmarks and pixel-exact
   * comparisons; `null` goes back to following the CSS size. Applies immediately.
   */
  setFixedSize(size: [number, number] | null): void {
    this.fixedSize = size;
    this.resize();
  }

  /** Match the canvas backing store to its CSS size × `devicePixelRatio` and refit the image. */
  resize(): void {
    const dpr = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1;
    const max = this.gl.getParameter(this.gl.MAX_VIEWPORT_DIMS) as Int32Array;
    // DPR capped at 2 and the long side at 4096 px; the adaptive scale applies while dragging
    const [bw, bh] = backingSize(
      this.canvas.clientWidth,
      this.canvas.clientHeight,
      dpr,
      this.quality.scale,
      Math.min(max[0] ?? 4096, max[1] ?? 4096),
    );
    const wanted = this.fixedSize ?? [bw, bh];
    const w = Math.min(Math.max(1, wanted[0]), max[0] ?? 4096);
    const h = Math.min(Math.max(1, wanted[1]), max[1] ?? 4096);
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
    this.fit = this.assets
      ? containFit(w, h, this.assets.meta.preview_width, this.assets.meta.preview_height)
      : null;
    this.requestRender();
  }

  /** Schedule one draw on the next animation frame (coalesces repeated calls; idle = no work). */
  requestRender(): void {
    this.dirty = true;
    if (this.raf || this.disposed || this.lost) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      if (this.dirty) this.render();
    });
  }

  /** Draw now. Does nothing before `loadAssets`, while the context is lost, or after `dispose`. */
  render(): void {
    this.dirty = false;
    const res = this.res;
    const a = this.assets;
    const fit = this.fit;
    if (this.disposed || this.lost || !res || !a || !fit) return;
    const gl = this.gl;
    const t0 = performance.now();
    const { preview_width: W, preview_height: H, f_px_preview: f } = a.meta;
    const rows = meshRows(this.meshCols, W, H);
    const [kx, ky] = clipScale(fit, f * this.options.fScale, this.canvas.width, this.canvas.height);
    const u = res.uniforms;
    const bg = this.options.background;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, res.depth);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, res.color);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, res.sky);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    let query: WebGLQuery | null = null;
    const timer = this.timer;
    if (timer && !timer.pending) {
      query = gl.createQuery();
      if (query) gl.beginQuery(timer.ext.TIME_ELAPSED_EXT, query);
    }
    const layer =
      this.options.backgroundMode === "layer" && this.layerReady ? a.background : undefined;
    const holes = this.options.showHoles && !this.options.layerOnly;
    if (layer) {
      this.drawLayer(res, a, layer, f, kx, ky);
      if (this.options.layerOnly) {
        this.endFrame(query, t0);
        return;
      }
      gl.clear(gl.DEPTH_BUFFER_BIT); // L0 sorts only against itself: equal depths cannot z-fight with L1
    }
    this.setL0Uniforms(res, a, f, kx, ky, rows);
    const count = this.meshCols * rows * 6;
    gl.uniform1i(u.uPass ?? null, 0);
    gl.drawArrays(gl.TRIANGLES, 0, count); // opaque quads write depth
    if (this.options.cutMode === "stretch" && this.options.feather) {
      // Faded quads blend over what is behind them and must not hide it: no depth writes, drawn last.
      gl.uniform1i(u.uPass ?? null, 1);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.drawArrays(gl.TRIANGLES, 0, count);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    if (holes) this.drawHoleOverlay(res, a, f, kx, ky, rows, count);
    this.endFrame(query, t0);
  }

  // ---------------------------------------------------------------------------------- hole overlay
  private overlayResources(w: number, h: number): OverlayResources {
    const gl = this.gl;
    const cur = this.overlay;
    if (cur && cur.w === w && cur.h === h) return cur;
    if (cur) this.freeOverlay(cur);
    const link = (vsSrc: string, fsSrc: string): WebGLProgram => {
      const prog = gl.createProgram();
      if (!prog) throw new RendererUnsupportedError("Could not create a WebGL program.");
      const vs = this.compile(gl.VERTEX_SHADER, vsSrc);
      const fs = this.compile(gl.FRAGMENT_SHADER, fsSrc);
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(prog) ?? "";
        gl.deleteProgram(prog);
        throw new ShaderError(`overlay link failed: ${log}`);
      }
      return prog;
    };
    const make = (): [WebGLTexture, WebGLFramebuffer] => {
      const tex = gl.createTexture();
      const fbo = gl.createFramebuffer();
      if (!tex || !fbo) throw new RendererUnsupportedError("Could not allocate overlay targets.");
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return [tex, fbo];
    };
    const [t0, f0] = make();
    const [t1, f1] = make();
    const depth = gl.createRenderbuffer();
    const vao = gl.createVertexArray();
    if (!depth || !vao) throw new RendererUnsupportedError("Could not allocate overlay targets.");
    gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, f0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t0, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    gl.bindFramebuffer(gl.FRAMEBUFFER, f1);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t1, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const made: OverlayResources = {
      erode: link(overlayVert, overlayErodeFrag),
      show: link(overlayVert, overlayFrag),
      vao,
      tex: [t0, t1],
      fbo: [f0, f1],
      depth,
      w,
      h,
    };
    this.overlay = made;
    return made;
  }

  private freeOverlay(o: OverlayResources): void {
    const gl = this.gl;
    gl.deleteProgram(o.erode);
    gl.deleteProgram(o.show);
    gl.deleteVertexArray(o.vao);
    gl.deleteTexture(o.tex[0]);
    gl.deleteTexture(o.tex[1]);
    gl.deleteFramebuffer(o.fbo[0]);
    gl.deleteFramebuffer(o.fbo[1]);
    gl.deleteRenderbuffer(o.depth);
    if (this.overlay === o) this.overlay = null;
  }

  /**
   * Coverage of L0 and the inside-frame flag of L1 at half resolution, speck removal, then the hatch over the
   * finished picture. Runs after the normal passes and restores the default framebuffer.
   */
  private drawHoleOverlay(
    res: Resources,
    a: SessionAssets,
    f: number,
    kx: number,
    ky: number,
    rows: number,
    count: number,
  ): void {
    const gl = this.gl;
    const u = res.uniforms;
    const w = Math.max(1, this.canvas.width >> 1);
    const h = Math.max(1, this.canvas.height >> 1);
    const ov = this.overlayResources(w, h);
    const layer = a.background && this.layerReady ? a.background : undefined;
    // -- 1. coverage target: G = L1 inside the frame (colour mask G), R = L0 coverage (max blend, colour mask R)
    gl.bindFramebuffer(gl.FRAMEBUFFER, ov.fbo[0]);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.colorMask(true, true, true, true);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(res.program);
    gl.bindVertexArray(res.vao);
    gl.uniform1i(u.uCover ?? null, 1);
    gl.enable(gl.DEPTH_TEST);
    if (layer) {
      this.setLayerUniforms(res, a, layer, f, kx, ky);
      gl.colorMask(false, true, false, false);
      const cols = Math.ceil(layer.width / this.layerCell);
      const lrows = Math.ceil(layer.height / this.layerCell);
      gl.drawArrays(gl.TRIANGLES, 0, cols * lrows * 6);
      gl.clear(gl.DEPTH_BUFFER_BIT);
    }
    this.setL0Uniforms(res, a, f, kx, ky, rows);
    gl.colorMask(true, false, false, false);
    gl.uniform1i(u.uPass ?? null, 0);
    gl.drawArrays(gl.TRIANGLES, 0, count);
    if (this.options.cutMode === "stretch" && this.options.feather) {
      gl.uniform1i(u.uPass ?? null, 1);
      gl.enable(gl.BLEND);
      gl.blendEquation(gl.MAX);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
      gl.drawArrays(gl.TRIANGLES, 0, count);
      gl.depthMask(true);
      gl.blendEquation(gl.FUNC_ADD);
      gl.disable(gl.BLEND);
    }
    gl.colorMask(true, true, true, true);
    gl.uniform1i(u.uCover ?? null, 0);
    // -- 2. speck removal into the second target
    gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, ov.fbo[1]);
    gl.useProgram(ov.erode);
    gl.bindVertexArray(ov.vao);
    gl.activeTexture(gl.TEXTURE5);
    gl.bindTexture(gl.TEXTURE_2D, ov.tex[0]);
    gl.uniform1i(gl.getUniformLocation(ov.erode, "uCoverage"), 5);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    // -- 3. hatch over the canvas
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(ov.show);
    gl.bindTexture(gl.TEXTURE_2D, ov.tex[1]);
    gl.uniform1i(gl.getUniformLocation(ov.show, "uCover"), 5);
    gl.uniform2f(gl.getUniformLocation(ov.show, "uCoverSize"), w, h);
    const dpr = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1;
    gl.uniform1f(gl.getUniformLocation(ov.show, "uDpr"), dpr);
    gl.uniform1i(gl.getUniformLocation(ov.show, "uFlat"), this.options.holesFlat ? 1 : 0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.bindVertexArray(res.vao);
    gl.useProgram(res.program);
    gl.activeTexture(gl.TEXTURE0);
  }

  /** L1: the padded background mesh, opaque-ish (premultiplied, faded at the outer edge of the pad), no cut. */
  private drawLayer(
    res: Resources,
    a: SessionAssets,
    layer: BackgroundLayerAssets,
    f: number,
    kx: number,
    ky: number,
  ): void {
    const gl = this.gl;
    const cols = Math.ceil(layer.width / this.layerCell);
    const rows = Math.ceil(layer.height / this.layerCell);
    this.setLayerUniforms(res, a, layer, f, kx, ky);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLES, 0, cols * rows * 6);
    gl.disable(gl.BLEND);
  }

  /** Uniforms and textures for the photo mesh L0 (units 0 to 2). */
  private setL0Uniforms(
    res: Resources,
    a: SessionAssets,
    f: number,
    kx: number,
    ky: number,
    rows: number,
  ): void {
    const gl = this.gl;
    const u = res.uniforms;
    const { preview_width: W, preview_height: H } = a.meta;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, res.depth);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, res.color);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, res.sky);
    gl.uniform1i(u.uDepth ?? null, 0);
    gl.uniform1i(u.uColor ?? null, 1);
    gl.uniform1i(u.uSky ?? null, 2);
    gl.uniform1i(u.uCols ?? null, this.meshCols);
    gl.uniform1i(u.uRows ?? null, rows);
    gl.uniform2i(u.uImgI ?? null, W, H);
    gl.uniform2f(u.uImg ?? null, W, H);
    gl.uniform1f(u.uF ?? null, f);
    // GLSL mat3 data is column-major: uploading R row-major without transpose yields Rᵀ in the shader.
    const R = this.camera.R;
    gl.uniformMatrix3fv(u.uRt ?? null, false, new Float32Array([...R[0], ...R[1], ...R[2]]));
    gl.uniform3f(u.uT ?? null, this.camera.t[0], this.camera.t[1], this.camera.t[2]);
    gl.uniform2f(u.uClipScale ?? null, kx, ky);
    gl.uniform1i(u.uMode ?? null, this.options.cutMode === "tau" ? 0 : 1);
    gl.uniform1f(u.uTau ?? null, this.options.cutTau);
    gl.uniform1f(u.uFade ?? null, this.options.stretchFade);
    gl.uniform1f(
      u.uCutAt ?? null,
      Math.max(this.options.stretchCut, this.options.stretchFade + 1e-3),
    );
    gl.uniform1f(u.uSmoothK ?? null, Math.max(1, this.options.stretchSmoothFactor));
    gl.uniform1i(u.uFeather ?? null, this.options.feather ? 1 : 0);
    gl.uniform1i(u.uSkyCut ?? null, this.options.skyBoundaryCut ? 1 : 0);
    gl.uniform1f(u.uNear ?? null, NEAR);
    gl.uniform1f(u.uFar ?? null, this.farPlane(a, 4, 50));
    gl.uniform1i(u.uShowSky ?? null, this.options.showSky ? 1 : 0);
    this.setReliefUniforms(res, a);
  }

  /** Relief uniforms (both layers use the same remap) and a far plane that still contains the remapped scene. */
  private setReliefUniforms(res: Resources, a: SessionAssets): void {
    const gl = this.gl;
    const u = res.uniforms;
    const p = (a.meta as { pivot_z?: number }).pivot_z ?? 1;
    gl.uniform1f(u.uRelief ?? null, this.options.relief);
    gl.uniform1f(u.uPivotRef ?? null, p);
  }

  /** Far plane for the current relief: the remapped maximum depth times 4 (at least the M2 value), capped. */
  private farPlane(a: SessionAssets, factor: number, min: number): number {
    const p = (a.meta as { pivot_z?: number }).pivot_z ?? 1;
    const maxZ = applyRelief(a.meta.depth.max, p, this.options.relief);
    return Math.min(Math.max(maxZ * factor, min), 40000);
  }

  /** Uniforms and textures for the background layer L1 (units 3 and 4), mode 2. */
  private setLayerUniforms(
    res: Resources,
    a: SessionAssets,
    layer: BackgroundLayerAssets,
    f: number,
    kx: number,
    ky: number,
  ): void {
    const gl = this.gl;
    const u = res.uniforms;
    const { preview_width: W, preview_height: H } = a.meta;
    const cols = Math.ceil(layer.width / this.layerCell);
    const rows = Math.ceil(layer.height / this.layerCell);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, res.bgDepth);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, res.bgColor);
    gl.uniform1i(u.uDepth ?? null, 3);
    gl.uniform1i(u.uColor ?? null, 4);
    gl.uniform1i(u.uSky ?? null, 2); // unused in layer mode; keep a valid unit
    gl.uniform1i(u.uCols ?? null, cols);
    gl.uniform1i(u.uRows ?? null, rows);
    gl.uniform2i(u.uImgI ?? null, layer.width, layer.height);
    gl.uniform2f(u.uImg ?? null, layer.width, layer.height);
    gl.uniform2f(u.uPad ?? null, Math.max(layer.padX, 1), Math.max(layer.padY, 1));
    gl.uniform2f(u.uFrame ?? null, W, H);
    gl.uniform1f(u.uLayerFade ?? null, Math.min(Math.max(this.options.layerFade, 0.001), 1));
    gl.uniform1f(u.uF ?? null, f);
    const R = this.camera.R;
    gl.uniformMatrix3fv(u.uRt ?? null, false, new Float32Array([...R[0], ...R[1], ...R[2]]));
    gl.uniform3f(u.uT ?? null, this.camera.t[0], this.camera.t[1], this.camera.t[2]);
    gl.uniform2f(u.uClipScale ?? null, kx, ky);
    gl.uniform1i(u.uMode ?? null, 2);
    gl.uniform1f(u.uNear ?? null, NEAR);
    gl.uniform1f(u.uFar ?? null, this.farPlane(a, 8, 100));
    this.setReliefUniforms(res, a);
    gl.uniform1i(u.uPass ?? null, 2);
    gl.uniform1f(u.uGrain ?? null, this.options.layerGrain);
  }

  private endFrame(query: WebGLQuery | null, t0: number): void {
    const gl = this.gl;
    const timer = this.timer;
    if (timer && query) {
      gl.endQuery(timer.ext.TIME_ELAPSED_EXT);
      timer.pending = query;
    }
    if (timer) this.pollTimer();

    const now = performance.now();
    this.lastDrawMs = now - t0;
    this.frames += 1;
    const prev = this.frameStamps[this.frameStamps.length - 1];
    this.frameStamps.push(now);
    if (this.frameStamps.length > FRAME_WINDOW) this.frameStamps.shift();
    if (this.adaptive && prev !== undefined && this.quality.record(now - prev)) this.resize();
  }

  /** The user started (true) or finished (false) dragging: the adaptive scale only acts while dragging. */
  setInteracting(on: boolean): void {
    if (this.quality.setInteracting(on)) this.resize();
  }

  /** Turn the adaptive render scale off (it stays at 1.0). */
  setAdaptive(on: boolean): void {
    this.adaptive = on;
    if (!on && this.quality.setInteracting(false)) this.resize();
  }

  private pollTimer(): void {
    const timer = this.timer;
    const q = timer?.pending;
    if (!timer || !q) return;
    const gl = this.gl;
    if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) {
      const disjoint = gl.getParameter(timer.ext.GPU_DISJOINT_EXT) as boolean;
      if (!disjoint) {
        timer.samples.push(Number(gl.getQueryParameter(q, gl.QUERY_RESULT)) / 1e6);
        if (timer.samples.length > FRAME_WINDOW) timer.samples.shift();
      }
      gl.deleteQuery(q);
      timer.pending = null;
    }
  }

  /** Drain and return pending WebGL error codes (empty when clean). Cheap enough for tests and the dev page. */
  glErrors(): number[] {
    const errors: number[] = [];
    for (let i = 0; i < 16; i += 1) {
      const e = this.gl.getError();
      if (e === this.gl.NO_ERROR) break;
      errors.push(e);
    }
    return errors;
  }

  stats(): RendererStats {
    if (this.timer) this.pollTimer();
    let fps = 0;
    const s = this.frameStamps;
    if (s.length >= 2) {
      let total = 0;
      let n = 0;
      for (let i = 1; i < s.length; i += 1) {
        const dt = (s[i] as number) - (s[i - 1] as number);
        if (dt <= IDLE_GAP_MS) {
          total += dt;
          n += 1;
        }
      }
      fps = n > 0 && total > 0 ? (1000 * n) / total : 0;
    }
    const samples = [...(this.timer?.samples ?? [])].sort((x, y) => x - y);
    const gpuMs = samples.length ? (samples[Math.floor(samples.length / 2)] as number) : null;
    return {
      drawMs: this.lastDrawMs,
      gpuMs,
      fps,
      frames: this.frames,
      renderScale: this.quality.scale,
    };
  }

  /** Canvas pixel (device pixels) to preview-image pixel; `null` before assets are loaded. */
  canvasToImage(x: number, y: number): [number, number] | null {
    return this.fit ? toImage(this.fit, x, y) : null;
  }

  /** Preview-image pixel to canvas pixel (device pixels); `null` before assets are loaded. */
  imageToCanvas(u: number, v: number): [number, number] | null {
    return this.fit ? toCanvas(this.fit, u, v) : null;
  }

  /** The current contain-fit, or `null` before assets are loaded. */
  get layout(): ContainFit | null {
    return this.fit;
  }

  /** Capability summary of the live context (renderer string, software flag, limits). */
  get capabilities(): GlCapabilities {
    this.caps ??= readCapabilities(this.gl);
    return this.caps;
  }

  /** Called when the context is lost and when it is restored (textures are re-uploaded first). */
  setContextListener(fn: ((state: "lost" | "restored") => void) | null): void {
    this.onContextEvent = fn;
  }

  /** True while the WebGL context is lost (drawing is suspended until it is restored). */
  get contextLost(): boolean {
    return this.lost;
  }

  /** Release every GL resource and listener. The renderer is unusable afterwards. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.canvas.removeEventListener("webglcontextlost", this.onLost);
    document.removeEventListener("visibilitychange", this.onVisibility);
    this.canvas.removeEventListener("webglcontextrestored", this.onRestored);
    const gl = this.gl;
    const res = this.res;
    if (res && !this.lost) {
      gl.deleteTexture(res.depth);
      gl.deleteTexture(res.color);
      gl.deleteTexture(res.sky);
      gl.deleteTexture(res.bgDepth);
      gl.deleteTexture(res.bgColor);
      if (this.overlay) this.freeOverlay(this.overlay);
      gl.deleteVertexArray(res.vao);
      gl.deleteProgram(res.program);
      if (this.timer?.pending) gl.deleteQuery(this.timer.pending);
    }
    this.res = null;
    this.assets = null;
  }

  private assertLive(): void {
    if (this.disposed) throw new Error("PreviewRenderer has been disposed");
  }
}
