import { useEffect } from "preact/hooks";
import { CROP_SIZES, WARNING_TEXT, generatedName, PROMPT_MAX, type CropMax } from "../api/infill";
import { downloadName, isStale, poseKey } from "../api/render";
import type { CameraController, OrbitParams } from "../camera";
import {
  cancelGenerate,
  compareView,
  elapsedS,
  estimate,
  gen,
  generating,
  infillKey,
  infillOptions,
  outcome,
  randomSeed,
  scheduleEstimate,
  seedLocked,
  showGenerated,
  stageLabel,
  startGenerate,
  type CompareView,
} from "../state/infill";
import { announcement, infillWorker } from "../state/session";
import { viewParams } from "../state/viewParams";

interface Props {
  sessionId: string | null;
  filename: string;
  controller: CameraController | null;
  pose: OrbitParams | null;
  /** The session has its background layer (needed for the stand-in). */
  backgroundReady: boolean;
}

const HOLE_KEY = { hole: "background", fillSpecks: true } as const;
export const orbitKeyOf = (orbit: OrbitParams): string =>
  poseKey(orbit, HOLE_KEY, viewParams.value);

const CHIP: Record<string, string> = {
  off: "idle (model unloaded)",
  starting: "starting",
  ready: "ready",
  busy: "generating",
  unknown: "unknown",
};

const CROP_NOTE: Record<CropMax, string> = {
  1024: "about 7 s per crop",
  1280: "slower, a little more detail",
  1536: "slowest, needs the most GPU memory",
};

const fmtS = (s: number): string => (s < 10 ? s.toFixed(1) : String(Math.round(s)));

/** The Generate action: estimate, options, progress with cancel, and the result with its compare toggle. */
export function GeneratePanel({ sessionId, filename, controller, pose, backgroundReady }: Props) {
  const g = gen.value;
  const o = infillOptions.value;
  const busy = generating.value;
  const est = estimate.value;
  const out = outcome.value;
  const ready = sessionId !== null && controller !== null && backgroundReady;
  const orbitKey = pose ? orbitKeyOf(pose) : null;
  const stale =
    out && out.key !== null && orbitKey !== null ? isStale(out.key, infillKey(orbitKey, o)) : false;
  const refused = est.state === "ready" && est.estimate.plan.refused !== null;
  const nothing = est.state === "ready" && est.estimate.plan.crops.length === 0 && !refused;

  // the estimate follows the view and the options (debounced, latest wins; never while generating)
  const viewKey = `${orbitKey ?? ""}|${o.prompt}|${o.steps}|${o.cropMax}|${viewParams.value.fScale}|${viewParams.value.relief}`;
  useEffect(() => {
    if (!sessionId || !controller || !ready) return;
    scheduleEstimate(sessionId, controller.camera, controller.orbit);
  }, [sessionId, controller, ready, viewKey, busy]);

  // Esc cancels a running generation (anywhere on the page)
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === "Escape" && generating.value) {
        e.preventDefault();
        cancelGenerate();
        announcement.value = "Generation cancelled.";
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // announce stage changes politely
  const label = busy ? stageLabel(g.progress) : "";
  const stageOnly = busy ? g.progress.stage : "";
  useEffect(() => {
    if (stageOnly) announcement.value = label.replace(/ · step.*$/, "");
  }, [stageOnly]);

  const generate = (sameSeed = false): void => {
    if (!sessionId || !controller) return;
    void startGenerate(
      sessionId,
      controller.camera,
      controller.orbit,
      filename,
      orbitKeyOf(controller.orbit),
      undefined,
      sameSeed,
    );
  };

  const setOpt = (patch: Partial<typeof o>): void => {
    infillOptions.value = { ...o, ...patch };
  };

  const copySeed = async (seed: number): Promise<void> => {
    try {
      await navigator.clipboard.writeText(String(seed));
      announcement.value = "Seed copied.";
    } catch {
      announcement.value = "Could not copy the seed.";
    }
  };

  const downloadFile = out
    ? out.orbit && out.view
      ? generatedName(downloadName(out.filename, out.orbit, out.view))
      : `${out.filename.replace(/\.[^.]*$/, "")}-gen.png`
    : "";
  const pct = Math.round(g.progress.pct);

  return (
    <section class="generate" aria-label="Generate">
      <div class="row between">
        <h2>Generate</h2>
        <span
          class={`chip infill-${infillWorker.value}`}
          data-testid="infill-chip"
          title="Generator"
        >
          {CHIP[infillWorker.value] ?? "unknown"}
        </span>
      </div>

      {!busy && (
        <>
          <p
            class={`estimate small${refused ? " bad" : est.state === "ready" && est.estimate.warnings.length ? " warn" : ""}`}
            data-testid="estimate"
            role="status"
          >
            {!ready
              ? backgroundReady
                ? "Open a photo first."
                : "Preparing the background layer…"
              : est.state === "loading" || est.state === "idle"
                ? "Estimating…"
                : est.state === "error"
                  ? "No estimate for this view."
                  : refused
                    ? "Too much would have to be invented. Make a smaller move."
                    : nothing
                      ? "Nothing to invent in this view."
                      : `about ${fmtS(est.estimate.est_seconds)} s · ${est.estimate.plan.crops.length} crop${est.estimate.plan.crops.length === 1 ? "" : "s"}`}
          </p>
          {est.state === "ready" && est.estimate.warnings.length > 0 && (
            <ul class="small warnings" data-testid="warnings">
              {est.estimate.warnings.map((w) => (
                <li key={w}>{WARNING_TEXT[w] ?? w}</li>
              ))}
            </ul>
          )}
          <button
            type="button"
            class={`btn primary wide${refused ? " danger" : est.state === "ready" && est.estimate.warnings.length ? " amber" : ""}`}
            disabled={!ready || refused}
            onClick={() => generate()}
            data-testid="generate"
            title="Fill the missing areas with the generator (G while the preview is focused)"
          >
            {out ? "Generate again" : "Generate"}
          </button>
          <details class="advanced">
            <summary>Advanced</summary>
            <label class="field">
              <span>Prompt</span>
              <input
                type="text"
                maxLength={PROMPT_MAX}
                value={o.prompt}
                placeholder="Optional: describe the missing area"
                onInput={(e) => setOpt({ prompt: e.currentTarget.value })}
                data-testid="prompt"
              />
            </label>
            <div class="row">
              <label class="field compact">
                <span>Seed</span>
                <input
                  type="number"
                  min={0}
                  max={2 ** 32 - 1}
                  step={1}
                  value={o.seed ?? ""}
                  placeholder="random"
                  onInput={(e) => {
                    const v = e.currentTarget.value;
                    setOpt({ seed: v === "" ? null : Math.floor(Number(v)) });
                  }}
                  data-testid="seed"
                />
              </label>
              <button
                type="button"
                class="btn"
                title="Random seed"
                onClick={() => setOpt({ seed: randomSeed() })}
              >
                Random
              </button>
              <label class="check" title="Keep this seed for the next runs">
                <input
                  type="checkbox"
                  checked={seedLocked.value}
                  onChange={(e) => (seedLocked.value = e.currentTarget.checked)}
                />
                <span>Lock</span>
              </label>
            </div>
            <label class="field slider">
              <span>Steps</span>
              <input
                type="range"
                min={10}
                max={50}
                step={1}
                value={o.steps}
                aria-label="Denoising steps"
                onInput={(e) => setOpt({ steps: Number(e.currentTarget.value) })}
              />
              <output>{o.steps}</output>
            </label>
            <label class="field">
              <span>Crop size</span>
              <select
                value={o.cropMax}
                aria-label="Crop size"
                onChange={(e) => setOpt({ cropMax: Number(e.currentTarget.value) as CropMax })}
              >
                {CROP_SIZES.map((s) => (
                  <option key={s} value={s}>
                    {s} px ({CROP_NOTE[s]})
                  </option>
                ))}
              </select>
            </label>
            <label
              class="check"
              title="Show the crop forming while it is generated (costs about nothing)"
            >
              <input
                type="checkbox"
                checked={o.preview}
                onChange={(e) => setOpt({ preview: e.currentTarget.checked })}
                data-testid="live-preview"
              />
              <span>Live preview</span>
            </label>
            <label class="field">
              <span>Generator</span>
              <select aria-label="Generator" value="sdxl">
                <option value="sdxl">SDXL (balanced)</option>
                <option value="quality" disabled>
                  Quality (soon)
                </option>
              </select>
            </label>
          </details>
        </>
      )}

      {busy && (
        <div class="gen-card" data-testid="gen-progress">
          <span class="badge info" data-testid="gen-badge">
            Generating from this view
          </span>
          <div
            class="bar"
            role="progressbar"
            aria-label="Generation progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={pct}
            aria-valuetext={`${pct} percent, ${label}`}
          >
            <span style={{ width: `${pct}%` }} />
          </div>
          <p class="small" data-testid="gen-stage">
            {label}
          </p>
          <p class="small muted" data-testid="gen-eta">
            {g.progress.etaS !== null ? `about ${fmtS(g.progress.etaS)} s left · ` : ""}
            {elapsedS.value.toFixed(1)} s elapsed
          </p>
          <button
            type="button"
            class="btn"
            onClick={() => cancelGenerate()}
            data-testid="gen-cancel"
          >
            Cancel (Esc)
          </button>
        </div>
      )}

      {g.error && (
        <div class="inline-error" role="alert" data-testid="gen-error">
          <strong>{g.error.title}</strong>
          <span>{g.error.message}</span>
          {g.error.action === "retry" && !busy && (
            <button type="button" class="btn" onClick={() => generate()}>
              Retry
            </button>
          )}
        </div>
      )}

      {out && !busy && (
        <div class="result" data-testid="gen-result">
          <div class="row" role="group" aria-label="What to show">
            {(["preview", "standin", "result"] as CompareView[]).map((v) => (
              <button
                key={v}
                type="button"
                class="btn"
                aria-pressed={compareView.value === v}
                onClick={() => (compareView.value = v)}
                data-testid={`view-${v}`}
              >
                {v === "preview" ? "Preview" : v === "standin" ? "Stand-in" : "Result"}
              </button>
            ))}
            {stale && (
              <span class="badge warn" data-testid="gen-stale">
                outdated: view changed
              </span>
            )}
          </div>
          <label class="check">
            <input
              type="checkbox"
              checked={showGenerated.value}
              onChange={(e) => (showGenerated.value = e.currentTarget.checked)}
              data-testid="show-generated"
            />
            <span>Show generated area</span>
          </label>
          <p class="small muted" data-testid="gen-info">
            {out.cached
              ? "from the cache (same view and settings)"
              : `${out.tookS !== null ? `${fmtS(out.tookS)} s` : ""}`}
            {out.seed !== null && (
              <>
                {" · seed "}
                <code data-testid="gen-seed">{out.seed}</code>{" "}
                <button
                  type="button"
                  class="btn link"
                  onClick={() => void copySeed(out.seed as number)}
                >
                  Copy
                </button>
              </>
            )}
          </p>
          <div class="row">
            <a
              class="btn"
              data-testid="gen-download"
              href={`${out.url}?download=1&filename=${encodeURIComponent(downloadFile)}`}
              download={downloadFile}
            >
              Download PNG
            </a>
            <button
              type="button"
              class="btn"
              onClick={() => {
                if (out.seed !== null) setOpt({ seed: out.seed });
                generate(true);
              }}
              disabled={!ready}
            >
              Same seed
            </button>
          </div>
          <p class="muted small">Hold Space on the preview to compare quickly.</p>
        </div>
      )}
    </section>
  );
}
