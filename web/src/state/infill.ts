/**
 * Generate: the estimate (dry run), the single-flight job and its progress, the result and the compare view.
 *
 * One generation at a time. While one is queued or running the camera is locked and nothing else is sent to the
 * server (it would only queue, or answer `busy_infill`). Events arrive over the session WebSocket; a slow poll of
 * `GET /api/jobs/<id>` is the safety net. After a reload the replayed latest event re-attaches the UI to the job.
 */
import { computed, signal } from "@preact/signals";
import {
  buildInfillBody,
  cancelJob,
  defaultInfillOptions,
  getJob,
  requestEstimate,
  startInfill,
  type Estimate,
  type InfillOptions,
  type JobInfo,
  type JobResult,
} from "../api/infill";
import { ApiError } from "../api/client";
import type { ServerEvent } from "../api/events";
import type { CameraSpec, OrbitParams, ViewParams } from "../camera";
import { describeError, type ErrorInfo } from "../ui/helpers";
import { viewParams } from "./viewParams";

export type GenStatus = "idle" | "queued" | "running" | "done" | "cancelled" | "error";

export interface Progress {
  stage: "compose" | "plan" | "load_model" | "crop" | "save" | "queued";
  crop: number;
  crops: number;
  step: number;
  steps: number;
  /** 0 to 100 */
  pct: number;
  /** Smoothed remaining seconds, `null` until known. */
  etaS: number | null;
  /** "retrying with lower memory use" / "freeing GPU memory", until the next step arrives. */
  note?: string;
}

export interface GenState {
  status: GenStatus;
  jobId: string | null;
  /** `performance.now()` at the start (ms), for the elapsed time. */
  startedAt: number;
  progress: Progress;
  warnings: string[];
  error: (ErrorInfo & { code: string }) | null;
  /** The stand-in image and the output size, known once the compose stage is done. */
  standinUrl: string | null;
  size: [number, number] | null;
  /** The latest latent preview and where it goes (output pixels). */
  preview: LivePreview | null;
}

export interface LivePreview {
  box: [number, number, number, number];
  src: string;
  /** Increments with every accepted preview (the key of the cross-fade). */
  n: number;
}

export interface GenOutcome {
  jobId: string;
  url: string;
  fillUrl: string;
  maskUrl: string;
  seed: number | null;
  ms: Record<string, number | number[]>;
  cached: boolean;
  /** The view it was made for; `null` after a reload (unknown): then it is never marked outdated. */
  key: string | null;
  orbit: OrbitParams | null;
  view: ViewParams | null;
  filename: string;
  /** Seconds from click to result. */
  tookS: number | null;
}

export type CompareView = "preview" | "standin" | "result";

const NO_PROGRESS: Progress = {
  stage: "queued",
  crop: 0,
  crops: 0,
  step: 0,
  steps: 0,
  pct: 0,
  etaS: null,
};
const IDLE: GenState = {
  status: "idle",
  jobId: null,
  startedAt: 0,
  progress: NO_PROGRESS,
  warnings: [],
  error: null,
  standinUrl: null,
  size: null,
  preview: null,
};

export const infillOptions = signal<InfillOptions>(defaultInfillOptions());
/** Keep the seed between runs (the lock toggle); off means a new random seed each time. */
export const seedLocked = signal(false);
export const gen = signal<GenState>({ ...IDLE });
export const outcome = signal<GenOutcome | null>(null);
export const compareView = signal<CompareView>("preview");
export const showGenerated = signal(false);
export const elapsedS = signal(0);
export type EstimateState =
  | { state: "idle" }
  | { state: "loading" }
  | { state: "ready"; estimate: Estimate }
  | { state: "error"; code: string; message: string };
export const estimate = signal<EstimateState>({ state: "idle" });

/** True while a job is queued or running: the camera and every other request are locked out. */
export const generating = computed(
  () => gen.value.status === "queued" || gen.value.status === "running",
);

let currentSession: string | null = null;
let pending: { key: string; orbit: OrbitParams; view: ViewParams; filename: string } | null = null;
let abort: AbortController | null = null;
let poller: ReturnType<typeof setInterval> | null = null;
let ticker: ReturnType<typeof setInterval> | null = null;
let wasCached = false;

// ------------------------------------------------------------------------------------------- helpers
const reducedMotion = (): boolean =>
  typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
let lastPreviewAt = 0;
/** Minimum time between two painted previews under reduced motion: it is information, not decoration, so it stays, once a second. */
export const REDUCED_MOTION_PREVIEW_MS = 1000;

/** Turn a preview from an event into the one to paint (or keep the old one: reduced motion throttles to 1 per second). */
export function acceptPreview(
  p: { box: [number, number, number, number]; jpeg_b64: string } | undefined,
  prev: LivePreview | null,
  now: number = performance.now(),
  reduced: boolean = reducedMotion(),
): LivePreview | null {
  if (!p) return prev;
  if (reduced && prev && now - lastPreviewAt < REDUCED_MOTION_PREVIEW_MS) return prev;
  lastPreviewAt = now;
  return { box: p.box, src: `data:image/jpeg;base64,${p.jpeg_b64}`, n: (prev?.n ?? 0) + 1 };
}

/** CSS percentages that place a preview box over an image of the output size (independent of the displayed size). */
export function previewStyle(
  box: [number, number, number, number],
  size: [number, number],
): { left: string; top: string; width: string; height: string } {
  const [x, y, w, h] = box;
  const [W, H] = size;
  const pc = (v: number, of: number): string => `${(100 * v) / of}%`;
  return { left: pc(x, W), top: pc(y, H), width: pc(w, W), height: pc(h, H) };
}

/** Exponential smoothing of the ETA so the label does not jump (alpha 0.3; the first value is taken as is). */
export function smoothEta(prev: number | null, next: number, alpha = 0.3): number {
  return prev === null ? next : prev + alpha * (next - prev);
}

function baseLabel(p: Progress): string {
  switch (p.stage) {
    case "compose":
      return "Composing the view";
    case "plan":
      return "Planning";
    case "load_model":
      return "Loading the generator (first time takes a few seconds)";
    case "crop":
      return `Crop ${p.crop} of ${p.crops} · step ${p.step}/${p.steps}`;
    case "save":
      return "Saving";
    default:
      return "Waiting for the GPU";
  }
}

export function stageLabel(p: Progress): string {
  return p.note ? `${baseLabel(p)} · ${p.note}` : baseLabel(p);
}

/** A random seed, 0 to 2^32 - 1. */
export function randomSeed(rand: () => number = Math.random): number {
  return Math.floor(rand() * 2 ** 32);
}

export const infillKey = (orbitKey: string, o: InfillOptions): string =>
  `${orbitKey}|${o.prompt}|${o.steps}|${o.cropMax}`;

function stopTimers(): void {
  if (poller) clearInterval(poller);
  if (ticker) clearInterval(ticker);
  poller = ticker = null;
}

function startTimers(id: string): void {
  stopTimers();
  const t0 = gen.value.startedAt;
  ticker = setInterval(() => (elapsedS.value = (performance.now() - t0) / 1000), 200);
  poller = setInterval(() => {
    const job = gen.value.jobId;
    if (!job || !generating.value) return;
    void getJob(job)
      .then((info) => applyJob(info, id))
      .catch(() => undefined);
  }, 2000);
}

function fail(code: string, message: string, status = 0): void {
  const info = describeError(code === "gpu_oom" ? "gpu_oom_infill" : code, status, message);
  stopTimers();
  gen.value = { ...gen.value, status: "error", error: { ...info, code } };
}

// -------------------------------------------------------------------------------------------- events
/** Apply one infill event of the open session (also used to re-attach after a reload). */
export function handleInfillEvent(e: ServerEvent, id: string): void {
  currentSession = id;
  if (e.type === "infill.queued") {
    if (gen.value.jobId && gen.value.jobId !== e.job && generating.value) return;
    if (gen.value.jobId !== e.job || gen.value.status === "idle") attach(e.job, id, "queued");
  } else if (e.type === "infill.progress") {
    if (gen.value.jobId !== e.job) attach(e.job, id, "running");
    else if (gen.value.status === "queued") gen.value = { ...gen.value, status: "running" };
    const p = gen.value.progress;
    const eta = typeof e.eta_s === "number" ? smoothEta(p.etaS, e.eta_s) : p.etaS;
    const warnings = e.warnings ?? gen.value.warnings;
    const preview = acceptPreview(e.preview, gen.value.preview);
    gen.value = {
      ...gen.value,
      warnings,
      standinUrl: e.fill_url ?? gen.value.standinUrl,
      size: e.size ?? gen.value.size,
      preview,
      progress: {
        stage: e.stage,
        crop: e.crop ?? p.crop,
        crops: e.crops ?? p.crops,
        step: e.step ?? p.step,
        steps: e.steps ?? p.steps,
        pct: typeof e.pct === "number" ? Math.max(p.pct, e.pct) : p.pct,
        etaS: eta,
        note: e.note,
      },
    };
  } else if (e.type === "infill.done") {
    if (gen.value.jobId !== e.job) attach(e.job, id, "running");
    finish(
      { url: e.url, fill_url: e.fill_url, mask_url: e.mask_url, ms: e.ms, seed: e.seed },
      gen.value.jobId ?? e.job,
    );
  } else if (e.type === "infill.cancelled") {
    if (gen.value.jobId !== e.job) return;
    stopTimers();
    gen.value = { ...IDLE };
  } else if (e.type === "error" && e.job) {
    if (gen.value.jobId !== e.job) attach(e.job, id, "running");
    fail(e.code, e.message);
  }
}

function attach(job: string, id: string, status: GenStatus): void {
  gen.value = {
    ...IDLE,
    status,
    jobId: job,
    startedAt: gen.value.jobId === job ? gen.value.startedAt : performance.now(),
  };
  elapsedS.value = 0;
  startTimers(id);
}

function applyJob(info: JobInfo, id: string): void {
  if (gen.value.jobId !== info.job) return;
  if (info.state === "done" && info.result) finish(info.result, info.job);
  else if (info.state === "error" && info.error) fail(info.error.code, info.error.message);
  else if (info.state === "cancelled") {
    stopTimers();
    gen.value = { ...IDLE };
  } else if (generating.value) startTimers(id);
}

function finish(r: JobResult, job: string): void {
  stopTimers();
  const p = pending;
  const tookS = gen.value.startedAt ? (performance.now() - gen.value.startedAt) / 1000 : null;
  outcome.value = {
    jobId: job,
    url: r.url,
    fillUrl: r.fill_url,
    maskUrl: r.mask_url,
    seed: r.seed ?? null,
    ms: r.ms,
    cached: wasCached,
    key: p?.key ?? null,
    orbit: p?.orbit ?? null,
    view: p?.view ?? null,
    filename: p?.filename ?? "image",
    tookS,
  };
  gen.value = { ...gen.value, status: "done", jobId: job, preview: null, standinUrl: null };
  compareView.value = "result";
  wasCached = false;
}

// ----------------------------------------------------------------------------------------- actions
export interface GenerateDeps {
  start: typeof startInfill;
  seed: () => number;
}
const defaultDeps: GenerateDeps = { start: startInfill, seed: () => randomSeed() };

/**
 * Start a generation. Returns false (and sends nothing) while one is already queued or running. The seed is
 * chosen here (new random unless locked) so the answer's seed is the one the user sees and can reuse.
 */
export async function startGenerate(
  id: string,
  camera: CameraSpec,
  orbit: OrbitParams,
  filename: string,
  orbitKey: string,
  deps: GenerateDeps = defaultDeps,
  sameSeed = false,
): Promise<boolean> {
  if (generating.value) return false;
  currentSession = id;
  const o = infillOptions.value;
  const seed = sameSeed || seedLocked.value ? (o.seed ?? deps.seed()) : deps.seed();
  const options = { ...o, seed };
  infillOptions.value = { ...o, seed: seedLocked.value || sameSeed ? seed : o.seed };
  abort?.abort();
  abort = new AbortController();
  const view = viewParams.value;
  pending = { key: infillKey(orbitKey, options), orbit: { ...orbit }, view: { ...view }, filename };
  gen.value = { ...IDLE, status: "queued", startedAt: performance.now() };
  elapsedS.value = 0;
  try {
    const body = buildInfillBody(camera, orbit, options, view);
    const started = await deps.start(id, body, abort.signal);
    wasCached = started.cached;
    gen.value = { ...gen.value, jobId: started.job_id };
    infillOptions.value = {
      ...infillOptions.value,
      seed: seedLocked.value ? seed : infillOptions.value.seed,
    };
    startTimers(id);
    // a cached job is already done: the poll (or the replayed event) settles it
    void getJob(started.job_id)
      .then((info) => applyJob(info, id))
      .catch(() => undefined);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") return true;
    const code =
      e instanceof ApiError ? e.code : e instanceof RangeError ? "invalid_request" : "unknown";
    fail(code, e instanceof Error ? e.message : "", e instanceof ApiError ? e.status : 0);
  }
  return true;
}

/** Cancel the running job; control returns at once, the server confirms with `infill.cancelled`. */
export function cancelGenerate(): void {
  const job = gen.value.jobId;
  if (!generating.value) return;
  if (!job) {
    abort?.abort();
    gen.value = { ...IDLE };
    stopTimers();
    return;
  }
  void cancelJob(job).catch(() => undefined);
  stopTimers();
  gen.value = { ...IDLE }; // back to the interactive state without waiting for the answer
}

// ------------------------------------------------------------------------------------------ estimate
export interface EstimateDeps {
  send: typeof requestEstimate;
}
let estimateTimer: ReturnType<typeof setTimeout> | null = null;
let estimateAbort: AbortController | null = null;
export const ESTIMATE_DEBOUNCE_MS = 400;
const ORIGINAL_ESTIMATE: Estimate = {
  plan: { crops: [], refused: null },
  warnings: [],
  est_seconds: 0,
  mask_fraction: 0,
};

/** The camera is at the photo's own viewpoint (the view settings do not move the camera, but a zoom may add holes). */
export function isOriginalView(orbit: OrbitParams, view: ViewParams = viewParams.value): boolean {
  const eps = 1e-6;
  return (
    Math.abs(orbit.yawDeg) < eps &&
    Math.abs(orbit.pitchDeg) < eps &&
    Math.abs(orbit.dolly) < eps &&
    Math.abs(orbit.pan[0]) < eps &&
    Math.abs(orbit.pan[1]) < eps &&
    view.fScale >= 1
  );
}
/** Set by the viewer: true while a coverage request is outstanding (the estimate then waits). */
export const estimateBlocked = { fn: (): boolean => false };

/**
 * Ask for the plan of the current view (debounced, latest wins: a newer view cancels the request in flight).
 * Never runs while a generation is in progress.
 */
export function scheduleEstimate(
  id: string,
  camera: CameraSpec,
  orbit: OrbitParams,
  deps: EstimateDeps = { send: requestEstimate },
  debounceMs = ESTIMATE_DEBOUNCE_MS,
): void {
  if (estimateTimer) clearTimeout(estimateTimer);
  estimateAbort?.abort();
  if (generating.value) return;
  if (isOriginalView(orbit)) {
    // nothing to invent at the photo's own viewpoint: no request (also keeps the GPU free for the live meter)
    estimate.value = { state: "ready", estimate: ORIGINAL_ESTIMATE };
    return;
  }
  estimate.value = { state: "loading" };
  const run = (waited: number): void => {
    // the live coverage meter comes first: the estimate waits (at most 3 s) while its request is outstanding
    if (estimateBlocked.fn() && waited < 3000) {
      estimateTimer = setTimeout(() => run(waited + 200), 200);
      return;
    }
    estimateTimer = null;
    const ctl = new AbortController();
    estimateAbort = ctl;
    let body;
    try {
      body = buildInfillBody(camera, orbit, infillOptions.value, viewParams.value);
    } catch (e) {
      estimate.value = { state: "error", code: "invalid_request", message: String(e) };
      return;
    }
    deps
      .send(id, body, ctl.signal)
      .then((est) => {
        if (!ctl.signal.aborted) estimate.value = { state: "ready", estimate: est };
      })
      .catch((e: unknown) => {
        if (ctl.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) return;
        const code = e instanceof ApiError ? e.code : "unknown";
        if (code === "superseded") return;
        estimate.value = {
          state: "error",
          code,
          message: e instanceof Error ? e.message : "estimate failed",
        };
      });
  };
  estimateTimer = setTimeout(() => run(0), debounceMs);
}

/** Forget everything (another session was opened). */
export function resetInfill(): void {
  stopTimers();
  if (estimateTimer) clearTimeout(estimateTimer);
  estimateAbort?.abort();
  abort?.abort();
  gen.value = { ...IDLE };
  outcome.value = null;
  compareView.value = "preview";
  showGenerated.value = false;
  estimate.value = { state: "idle" };
  pending = null;
  currentSession = null;
  wasCached = false;
}

export const currentInfillSession = (): string | null => currentSession;
