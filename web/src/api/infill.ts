/** The infill endpoints: start (and the cheap `dry_run` estimate), poll, cancel. Pure and unit-tested. */
import {
  orbitToJson,
  viewToJson,
  type CameraSpec,
  type OrbitJson,
  type OrbitParams,
  type ViewJson,
  type ViewParams,
} from "../camera";
import { api, postJson } from "./client";

export type CropMax = 1024 | 1280 | 1536;
export const CROP_SIZES: readonly CropMax[] = [1024, 1280, 1536];
export const STEPS_MIN = 10;
export const STEPS_MAX = 50;
export const PROMPT_MAX = 200;
export const SEED_MAX = 2 ** 32 - 1;

export interface InfillOptions {
  /** Empty means "generic" (the server uses its own prompt). */
  prompt: string;
  /** `null` asks the server for a random seed; the used seed comes back in the answer. */
  seed: number | null;
  steps: number;
  cropMax: CropMax;
  /** Show the crop forming while it is generated. */
  preview: boolean;
}

export const defaultInfillOptions = (): InfillOptions => ({
  prompt: "",
  seed: null,
  steps: 20,
  cropMax: 1024,
  preview: true,
});

export interface InfillBody {
  R: number[][];
  t: number[];
  orbit: OrbitJson;
  view?: ViewJson;
  options: {
    tier: "sdxl";
    prompt: string;
    seed?: number;
    steps: number;
    crop_max: CropMax;
    preview: boolean;
  };
}

const r6 = (x: number): number => Math.round(x * 1e6) / 1e6 + 0;

/** Strip control characters and cap the length, as the server does. */
export function cleanPrompt(text: string): string {
  let out = "";
  for (const ch of text) {
    const c = ch.codePointAt(0) ?? 0;
    out += c < 32 || c === 127 ? " " : ch;
  }
  return out.replace(/\s+/g, " ").trim().slice(0, PROMPT_MAX);
}

/** Throws `RangeError` with a readable message for a bad option, before anything is sent. */
export function checkOptions(o: InfillOptions): void {
  if (!Number.isInteger(o.steps) || o.steps < STEPS_MIN || o.steps > STEPS_MAX) {
    throw new RangeError(`Steps must be a whole number from ${STEPS_MIN} to ${STEPS_MAX}.`);
  }
  if (!CROP_SIZES.includes(o.cropMax))
    throw new RangeError("Crop size must be 1024, 1280 or 1536.");
  if (o.seed !== null && (!Number.isInteger(o.seed) || o.seed < 0 || o.seed > SEED_MAX)) {
    throw new RangeError(`The seed must be a whole number from 0 to ${SEED_MAX}.`);
  }
  if (o.prompt.length > PROMPT_MAX)
    throw new RangeError(`The prompt is limited to ${PROMPT_MAX} characters.`);
}

export function buildInfillBody(
  camera: CameraSpec,
  orbit: OrbitParams,
  o: InfillOptions,
  view?: ViewParams,
): InfillBody {
  checkOptions(o);
  const v = viewToJson(view);
  return {
    R: camera.R.map((row) => row.map(r6)),
    t: camera.t.map(r6),
    orbit: orbitToJson(orbit),
    ...(v ? { view: v } : {}),
    options: {
      tier: "sdxl",
      prompt: cleanPrompt(o.prompt),
      ...(o.seed !== null ? { seed: o.seed } : {}),
      steps: o.steps,
      crop_max: o.cropMax,
      preview: o.preview,
    },
  };
}

export interface Estimate {
  plan: { crops: { box: number[]; size: number; scale: number }[]; refused: string | null };
  warnings: string[];
  est_seconds: number;
  mask_fraction: number | null;
}

export interface Started {
  job_id: string;
  cached: boolean;
  seed: number | null;
}

export interface JobResult {
  url: string;
  fill_url: string;
  mask_url: string;
  ms: Record<string, number | number[]>;
  seed?: number;
}

export interface JobInfo {
  job: string;
  state: "queued" | "running" | "done" | "cancelled" | "error";
  stage: string;
  progress: number;
  eta_s: number | null;
  plan: { warnings?: string[]; crops?: unknown[] } | null;
  result: JobResult | null;
  error: { code: string; message: string } | null;
  cached: boolean;
  seed: number | null;
}

export const requestEstimate = (
  id: string,
  body: InfillBody,
  signal?: AbortSignal,
): Promise<Estimate> =>
  postJson<Estimate>(`/api/sessions/${id}/infill?dry_run=1`, body, { signal });

export const startInfill = (id: string, body: InfillBody, signal?: AbortSignal): Promise<Started> =>
  postJson<Started>(`/api/sessions/${id}/infill`, body, { signal });

export const getJob = (job: string, signal?: AbortSignal): Promise<JobInfo> =>
  api<JobInfo>(`/api/jobs/${job}`, { signal });

export const cancelJob = (job: string): Promise<{ job_id: string }> =>
  api<{ job_id: string }>(`/api/jobs/${job}`, { method: "DELETE" });

/** `<stem>-view-yaw+5.0-pitch+0.0-gen.png`, from the render name. */
export const generatedName = (renderName: string): string =>
  renderName.replace(/\.png$/, "-gen.png");

export const WARNING_TEXT: Record<string, string> = {
  large_hole:
    "A large area has to be invented: expect it to look made up. If it does, try another seed.",
  large_total: "More than 40 % of the picture is missing: a smaller move gives a better result.",
  soft_result: "The missing area is large next to the model's resolution: the result will be soft.",
  many_crops: "Several separate areas: this takes longer.",
  merged_crops: "Nearby areas were combined to keep the time down.",
  out_of_frame:
    "Most of what is missing lies outside the photo. The generator often adds objects that were not there, especially in plain sky: try again with another seed, or move less.",
};
