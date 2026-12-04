import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildInfillBody,
  checkOptions,
  cleanPrompt,
  defaultInfillOptions,
  generatedName,
} from "../src/api/infill";
import { ApiError } from "../src/api/client";
import {
  ESTIMATE_DEBOUNCE_MS,
  cancelGenerate,
  compareView,
  estimate,
  gen,
  generating,
  isOriginalView,
  handleInfillEvent,
  infillOptions,
  outcome,
  randomSeed,
  resetInfill,
  scheduleEstimate,
  seedLocked,
  smoothEta,
  stageLabel,
  startGenerate,
} from "../src/state/infill";
import { defaultOrbit } from "../src/camera";
import type { CameraSpec } from "../src/camera";
import { describeError } from "../src/ui/helpers";

const CAM: CameraSpec = {
  R: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  t: [0, 0, 0],
  fx: 1,
  fy: 1,
} as unknown as CameraSpec;
const ORBIT = defaultOrbit(3);
const MOVED = { ...ORBIT, yawDeg: 5 };
const ID = "a".repeat(64);

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
  resetInfill();
  infillOptions.value = defaultInfillOptions();
  seedLocked.value = false;
});
afterEach(() => {
  resetInfill();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("request body and options", () => {
  it("builds the body: pose rounded, options as the API wants them, no seed when random", () => {
    const body = buildInfillBody(CAM, ORBIT, {
      ...defaultInfillOptions(),
      prompt: "  a calm\u0000 sea\n ",
    });
    expect(body.options).toEqual({
      tier: "sdxl",
      prompt: "a calm sea",
      steps: 20,
      crop_max: 1024,
      preview: true,
    });
    expect(body.R).toEqual(CAM.R);
    expect("seed" in body.options).toBe(false);
    const seeded = buildInfillBody(CAM, ORBIT, {
      ...defaultInfillOptions(),
      seed: 7,
      cropMax: 1536,
      steps: 30,
    });
    expect(seeded.options).toMatchObject({ seed: 7, crop_max: 1536, steps: 30 });
  });

  it("validates options before anything is sent", () => {
    const base = defaultInfillOptions();
    for (const bad of [
      { steps: 9 },
      { steps: 51 },
      { steps: 12.5 },
      { cropMax: 999 as never },
      { seed: -1 },
      { seed: 2 ** 32 },
      { seed: 1.5 },
      { prompt: "x".repeat(201) },
    ]) {
      expect(() => checkOptions({ ...base, ...bad }), JSON.stringify(bad)).toThrow(RangeError);
    }
    expect(() => checkOptions({ ...base, seed: 2 ** 32 - 1 })).not.toThrow();
  });

  it("cleans prompts like the server and names the download", () => {
    expect(cleanPrompt("a\tb\u0007c   d")).toBe("a b c d");
    expect(cleanPrompt("x".repeat(500)).length).toBe(200);
    expect(generatedName("pic-view-yaw+5.0-pitch+0.0.png")).toBe(
      "pic-view-yaw+5.0-pitch+0.0-gen.png",
    );
  });
});

describe("helpers", () => {
  it("smooths the ETA and labels the stages", () => {
    expect(smoothEta(null, 10)).toBe(10);
    expect(smoothEta(10, 20)).toBeCloseTo(13);
    const p = { stage: "crop", crop: 2, crops: 3, step: 12, steps: 20, pct: 50, etaS: 4 } as const;
    expect(stageLabel(p)).toBe("Crop 2 of 3 · step 12/20");
    expect(stageLabel({ ...p, stage: "load_model" })).toMatch(/first time takes a few seconds/);
    expect(stageLabel({ ...p, stage: "save" })).toBe("Saving");
  });

  it("random seeds are whole numbers in range", () => {
    expect(randomSeed(() => 0)).toBe(0);
    expect(randomSeed(() => 0.999999999)).toBeLessThan(2 ** 32);
    expect(Number.isInteger(randomSeed())).toBe(true);
  });

  it("maps the infill error codes to text and actions", () => {
    expect(describeError("model_missing").message).toContain("nvs fetch-model infill");
    expect(describeError("holes_too_large").title).toMatch(/Too much/);
    expect(describeError("infill_failed").action).toBe("retry");
    expect(describeError("gpu_oom_infill").message).toMatch(/crop size/);
  });
});

describe("generation state machine", () => {
  it("idle -> queued -> running -> done, locking the camera while it runs", async () => {
    const start = vi.fn().mockResolvedValue({ job_id: "j1", cached: false, seed: 5 });
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 5 });
    expect(start).toHaveBeenCalledTimes(1);
    expect(gen.value.status).toBe("queued");
    expect(generating.value).toBe(true);
    // a second click while one runs sends nothing
    expect(await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 6 })).toBe(false);
    expect(start).toHaveBeenCalledTimes(1);

    handleInfillEvent(
      { type: "infill.progress", session: ID, job: "j1", stage: "compose", pct: 2 },
      ID,
    );
    expect(gen.value.status).toBe("running");
    handleInfillEvent(
      {
        type: "infill.progress",
        session: ID,
        job: "j1",
        stage: "plan",
        pct: 12,
        crops: 2,
        warnings: ["large_hole"],
      },
      ID,
    );
    handleInfillEvent(
      {
        type: "infill.progress",
        session: ID,
        job: "j1",
        stage: "crop",
        pct: 40,
        crop: 1,
        crops: 2,
        step: 8,
        steps: 20,
        eta_s: 10,
      },
      ID,
    );
    handleInfillEvent(
      {
        type: "infill.progress",
        session: ID,
        job: "j1",
        stage: "crop",
        pct: 30,
        crop: 1,
        crops: 2,
        step: 9,
        steps: 20,
        eta_s: 20,
      },
      ID,
    );
    const p = gen.value.progress;
    expect(p.pct).toBe(40); // never goes backwards
    expect(p.etaS).toBeCloseTo(13); // smoothed, not 20
    expect(gen.value.warnings).toEqual(["large_hole"]);
    handleInfillEvent(
      {
        type: "infill.done",
        session: ID,
        job: "j1",
        url: "/u.png",
        fill_url: "/f.png",
        mask_url: "/m.png",
        ms: { total: 1000 },
        seed: 5,
      },
      ID,
    );
    expect(gen.value.status).toBe("done");
    expect(generating.value).toBe(false);
    expect(outcome.value).toMatchObject({
      jobId: "j1",
      url: "/u.png",
      seed: 5,
      key: expect.any(String),
    });
    expect(compareView.value).toBe("result");
  });

  it("keeps the seed after a run only when locked; Same seed reuses it", async () => {
    const start = vi.fn().mockResolvedValue({ job_id: "j2", cached: false, seed: 9 });
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 9 });
    expect(start.mock.calls[0]?.[1].options.seed).toBe(9);
    expect(infillOptions.value.seed).toBeNull(); // random each time
    cancelGenerate();
    seedLocked.value = true;
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 11 });
    expect(infillOptions.value.seed).toBe(11);
    cancelGenerate();
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 99 });
    expect(start.mock.calls[2]?.[1].options.seed).toBe(11); // locked: the same seed again
  });

  it("cancel returns to idle at once, without an error", async () => {
    const start = vi.fn().mockResolvedValue({ job_id: "j3", cached: false, seed: 1 });
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 1 });
    cancelGenerate();
    expect(gen.value.status).toBe("idle");
    expect(gen.value.error).toBeNull();
    expect(vi.mocked(fetch)).toHaveBeenCalledWith(
      "/api/jobs/j3",
      expect.objectContaining({ method: "DELETE" }),
    );
    handleInfillEvent({ type: "infill.cancelled", session: ID, job: "j3" }, ID);
    expect(gen.value.status).toBe("idle");
  });

  it("maps start and job errors", async () => {
    const start = vi.fn().mockRejectedValue(new ApiError(409, "model_missing", "x"));
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 1 });
    expect(gen.value.status).toBe("error");
    expect(gen.value.error?.code).toBe("model_missing");
    expect(generating.value).toBe(false);
    const ok = vi.fn().mockResolvedValue({ job_id: "j4", cached: false, seed: 1 });
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start: ok, seed: () => 1 });
    handleInfillEvent({ type: "error", session: ID, job: "j4", code: "gpu_oom", message: "m" }, ID);
    expect(gen.value.status).toBe("error");
    expect(gen.value.error?.title).toBe("Out of GPU memory");
    // a bad option never reaches the server
    infillOptions.value = { ...defaultInfillOptions(), steps: 3 };
    const never = vi.fn();
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start: never, seed: () => 1 });
    expect(never).not.toHaveBeenCalled();
    expect(gen.value.error?.code).toBe("invalid_request");
  });

  it("re-attaches to a running job from a replayed event (after a reload)", () => {
    handleInfillEvent(
      {
        type: "infill.progress",
        session: ID,
        job: "jr",
        stage: "crop",
        pct: 50,
        crop: 2,
        crops: 2,
        step: 3,
        steps: 20,
        eta_s: 5,
      },
      ID,
    );
    expect(gen.value).toMatchObject({ status: "running", jobId: "jr" });
    expect(generating.value).toBe(true);
    expect(gen.value.progress.crop).toBe(2);
  });
});

describe("estimate", () => {
  const EST = {
    plan: { crops: [{ box: [0, 0, 1, 1], size: 1024, scale: 1 }], refused: null },
    warnings: [],
    est_seconds: 7,
    mask_fraction: 0.1,
  };

  it("is debounced and latest wins: only the last request is sent and applied", async () => {
    const send = vi.fn().mockResolvedValue(EST);
    scheduleEstimate(ID, CAM, MOVED, { send }, ESTIMATE_DEBOUNCE_MS);
    scheduleEstimate(ID, CAM, MOVED, { send }, ESTIMATE_DEBOUNCE_MS);
    scheduleEstimate(ID, CAM, MOVED, { send }, ESTIMATE_DEBOUNCE_MS);
    expect(estimate.value.state).toBe("loading");
    await vi.advanceTimersByTimeAsync(ESTIMATE_DEBOUNCE_MS + 10);
    expect(send).toHaveBeenCalledTimes(1);
    expect(estimate.value).toMatchObject({ state: "ready" });
  });

  it("a newer view aborts the request in flight; superseded answers are ignored", async () => {
    let signal: AbortSignal | undefined;
    const slow = vi.fn((_id: string, _b: unknown, s?: AbortSignal) => {
      signal = s;
      return new Promise<typeof EST>((res) => setTimeout(() => res(EST), 1000));
    });
    scheduleEstimate(ID, CAM, MOVED, { send: slow as never }, 10);
    await vi.advanceTimersByTimeAsync(20);
    scheduleEstimate(ID, CAM, MOVED, { send: slow as never }, 10);
    expect(signal?.aborted).toBe(true);
    await vi.advanceTimersByTimeAsync(20);
    await vi.advanceTimersByTimeAsync(1100);
    expect(estimate.value.state).toBe("ready");
  });

  it("sends no request at the photo's own viewpoint", async () => {
    const send = vi.fn();
    scheduleEstimate(ID, CAM, ORBIT, { send }, 10);
    await vi.advanceTimersByTimeAsync(50);
    expect(send).not.toHaveBeenCalled();
    expect(estimate.value).toMatchObject({ state: "ready" });
    expect(isOriginalView(ORBIT)).toBe(true);
    expect(isOriginalView(MOVED)).toBe(false);
  });

  it("sends nothing while a generation runs", async () => {
    const start = vi.fn().mockResolvedValue({ job_id: "je", cached: false, seed: 1 });
    await startGenerate(ID, CAM, ORBIT, "p.jpg", "k", { start, seed: () => 1 });
    const send = vi.fn();
    scheduleEstimate(ID, CAM, MOVED, { send }, 10);
    await vi.advanceTimersByTimeAsync(50);
    expect(send).not.toHaveBeenCalled();
  });
});

describe("live preview", () => {
  const BOX: [number, number, number, number] = [100, 50, 400, 300];

  it("places a box over an image of the output size, in percent", async () => {
    const { previewStyle } = await import("../src/state/infill");
    expect(previewStyle(BOX, [800, 600])).toEqual({
      left: "12.5%",
      top: "8.333333333333334%",
      width: "50%",
      height: "50%",
    });
    expect(previewStyle([0, 0, 800, 600], [800, 600])).toEqual({
      left: "0%",
      top: "0%",
      width: "100%",
      height: "100%",
    });
  });

  it("accepts every preview normally and one per second under reduced motion", async () => {
    const { acceptPreview, REDUCED_MOTION_PREVIEW_MS } = await import("../src/state/infill");
    const p = { box: BOX, jpeg_b64: "AAAA" };
    const a = acceptPreview(p, null, 10_000, true);
    expect(a?.n).toBe(1);
    expect(a?.src).toBe("data:image/jpeg;base64,AAAA");
    // reduced motion: a second preview 200 ms later is ignored, one a second later is shown
    expect(acceptPreview(p, a, 10_200, true)).toBe(a);
    expect(acceptPreview(p, a, 10_000 + REDUCED_MOTION_PREVIEW_MS, true)?.n).toBe(2);
    // normal motion: every preview counts
    const b = acceptPreview(p, a, 10_050, false);
    expect(b?.n).toBe(2);
    expect(acceptPreview(undefined, b)).toBe(b); // an event without a preview keeps the last one
  });

  it("keeps the stand-in, the size and the latest preview from the events; clears them when done", () => {
    handleInfillEvent(
      {
        type: "infill.progress",
        session: ID,
        job: "jp",
        stage: "plan",
        pct: 12,
        size: [800, 600],
        fill_url: "/s/jp.fill.png",
      },
      ID,
    );
    expect(gen.value.standinUrl).toBe("/s/jp.fill.png");
    expect(gen.value.size).toEqual([800, 600]);
    expect(gen.value.preview).toBeNull();
    handleInfillEvent(
      {
        type: "infill.progress",
        session: ID,
        job: "jp",
        stage: "crop",
        pct: 30,
        crop: 1,
        crops: 1,
        step: 4,
        steps: 20,
        preview: { box: BOX, jpeg_b64: "QUJD" },
      },
      ID,
    );
    expect(gen.value.preview).toMatchObject({ box: BOX, n: 1 });
    expect(gen.value.standinUrl).toBe("/s/jp.fill.png"); // later events do not forget the base
    handleInfillEvent(
      {
        type: "infill.done",
        session: ID,
        job: "jp",
        url: "/u",
        fill_url: "/f",
        mask_url: "/m",
        ms: {},
      },
      ID,
    );
    expect(gen.value.preview).toBeNull();
    expect(gen.value.standinUrl).toBeNull();
  });

  it("sends the preview option", () => {
    expect(buildInfillBody(CAM, ORBIT, defaultInfillOptions()).options.preview).toBe(true);
    expect(
      buildInfillBody(CAM, ORBIT, { ...defaultInfillOptions(), preview: false }).options.preview,
    ).toBe(false);
  });
});
