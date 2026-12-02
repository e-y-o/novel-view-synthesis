/**
 * Full-resolution render: state and the single-flight job. One render at a time; a second click while one runs
 * does nothing; cancelling aborts the request, which makes the server cancel the job.
 */
import { signal } from "@preact/signals";
import { ApiError } from "../api/client";
import { requestBackground } from "../api/sessions";
import { viewParams } from "./viewParams";
import {
  buildRenderBody,
  poseKey,
  requestRender,
  type RenderBody,
  type RenderOptions,
  type RenderResult,
} from "../api/render";
import { describeError, type ErrorInfo } from "../ui/helpers";
import type { CameraSpec, OrbitParams, ViewParams } from "../camera";

export interface RenderOutcome {
  result: RenderResult;
  /** `poseKey` of the view that was rendered, to tell when it becomes outdated. */
  key: string;
  orbit: OrbitParams;
  options: RenderOptions;
  /** The virtual camera settings the image was rendered with (file name suffix). */
  view: ViewParams;
  filename: string;
}

export type RenderStatus = "idle" | "running" | "done" | "error";

export interface RenderState {
  status: RenderStatus;
  /** `performance.now()` when the running render started. */
  startedAt: number;
  /** The last finished render; kept (and marked outdated) while a new one runs. */
  outcome: RenderOutcome | null;
  error: (ErrorInfo & { code: string }) | null;
}

const EMPTY: RenderState = { status: "idle", startedAt: 0, outcome: null, error: null };

export const renderState = signal<RenderState>({ ...EMPTY });
export const renderOptions = signal<RenderOptions>({ hole: "background", fillSpecks: true });
/** Show the finished render over the preview (the Preview / Result toggle). */
export const showResult = signal(false);
/** Show the hole mask (`mask_url`) over the result. */
export const showMask = signal(false);
/** Space held: compare with the result without changing the toggle. */
export const holdCompare = signal(false);
/** Elapsed seconds while a render runs (for the spinner label). */
export const elapsed = signal(0);

let abort: AbortController | null = null;
let ticker: ReturnType<typeof setInterval> | null = null;

export interface RenderDeps {
  send: (id: string, body: RenderBody, signal: AbortSignal) => Promise<RenderResult>;
  now: () => number;
}
const defaultDeps: RenderDeps = { send: requestRender, now: () => performance.now() };

function stopTicker(): void {
  if (ticker) clearInterval(ticker);
  ticker = null;
}

/**
 * Render the current view at the photo's resolution. Returns false (and does nothing) if a render is already
 * running, so double clicks and key repeats cannot start two.
 */
export async function startRender(
  id: string,
  camera: CameraSpec,
  orbit: OrbitParams,
  filename: string,
  deps: RenderDeps = defaultDeps,
  retried = false,
): Promise<boolean> {
  if (renderState.value.status === "running") return false;
  const options = renderOptions.value;
  const view = viewParams.value;
  const body = buildRenderBody(camera, orbit, options, view);
  const key = poseKey(orbit, options, view);
  abort = new AbortController();
  const mine = abort;
  const startedAt = deps.now();
  renderState.value = { ...renderState.value, status: "running", startedAt, error: null };
  elapsed.value = 0;
  stopTicker();
  ticker = setInterval(() => (elapsed.value = (deps.now() - startedAt) / 1000), 100);
  try {
    const result = await deps.send(id, body, mine.signal);
    if (mine.signal.aborted) return true;
    renderState.value = {
      status: "done",
      startedAt,
      outcome: {
        result,
        key,
        orbit: { ...orbit, pan: [orbit.pan[0], orbit.pan[1]] },
        options: { ...options },
        view: { ...view },
        filename,
      },
      error: null,
    };
    showResult.value = true;
  } catch (e) {
    if (mine.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) {
      renderState.value = {
        ...renderState.value,
        status: renderState.value.outcome ? "done" : "idle",
      };
    } else {
      const code = e instanceof ApiError ? e.code : "unknown";
      if (code === "recomputing" && !retried) {
        stopTicker();
        await new Promise((r) => setTimeout(r, 2500));
        renderState.value = { ...renderState.value, status: "idle" };
        return startRender(id, camera, orbit, filename, deps, true);
      }
      if (code === "background_missing") void requestBackground(id).catch(() => undefined);
      const info = describeError(
        code,
        e instanceof ApiError ? e.status : 0,
        e instanceof Error ? e.message : "",
      );
      renderState.value = { ...renderState.value, status: "error", error: { ...info, code } };
    }
  } finally {
    if (abort === mine) abort = null;
    stopTicker();
  }
  return true;
}

/** Cancel the running render (the server stops the job when the request is aborted). */
export function cancelRender(): void {
  abort?.abort();
  stopTicker();
  const s = renderState.value;
  if (s.status === "running") renderState.value = { ...s, status: s.outcome ? "done" : "idle" };
}

/** Forget everything (another session was opened). */
export function resetRender(): void {
  cancelRender();
  renderState.value = { ...EMPTY };
  showResult.value = false;
  holdCompare.value = false;
}
