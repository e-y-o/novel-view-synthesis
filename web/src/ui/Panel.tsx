import type { CameraController, OrbitParams } from "../camera";
import {
  MAX_LIMIT,
  MIN_LIMIT,
  coverageView,
  limitSettings,
  updateLimitSettings,
} from "../state/viewer";
import { HOLE_LEGEND, showHoles, toggleHoles } from "../state/holes";
import { viewParams } from "../state/viewParams";
import { defaultView } from "../camera";
import { CoverageMeter } from "./CoverageMeter";
import { ViewControls } from "./ViewControls";
import { Storage } from "./Storage";
import { RenderPanel } from "./RenderPanel";
import { GeneratePanel } from "./GeneratePanel";
import { generating } from "../state/infill";

interface Props {
  sessionId: string | null;
  filename: string;
  controller: CameraController | null;
  pose: OrbitParams | null;
  pickMode: boolean;
  quality: 1 | 2;
  onQuality: (q: 1 | 2) => void;
  /** 35 mm equivalent focal length from the EXIF chip, for the zoom slider text. */
  f35?: number | null;
  /** The session has its background layer. */
  backgroundReady?: boolean;
}

const fmt = (v: number, unit: string): string =>
  `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}${unit}`;

/** Right-hand controls. T13 (coverage meter) and T14 (render) mount into the marked slots. */
export function Panel({
  sessionId,
  filename,
  controller,
  pose,
  pickMode,
  quality,
  onQuality,
  f35,
  backgroundReady = true,
}: Props) {
  const disabled = controller === null || generating.value; // generating: the camera is locked
  return (
    <aside class="panel" aria-label="Controls">
      <section>
        <h2>View</h2>
        <div class="row">
          <button
            type="button"
            class="btn"
            disabled={disabled}
            onClick={() => {
              controller?.reset();
              viewParams.value = defaultView(); // the explicit button resets the sliders too
            }}
          >
            Reset view
          </button>
          <button
            type="button"
            class="btn"
            disabled={disabled}
            aria-pressed={pickMode}
            onClick={() => controller?.togglePickMode()}
            title="Click a point to orbit around its depth (alt + double-click does the same)"
          >
            Pick pivot
          </button>
          <button
            type="button"
            class="btn"
            disabled={disabled}
            aria-pressed={showHoles.value}
            onClick={toggleHoles}
            title="Hatch what will have to be invented (H)"
            data-testid="holes-toggle"
          >
            Show holes
          </button>
        </div>
        {showHoles.value && (
          <ul class="hole-legend small" aria-label="Hole overlay legend" data-testid="holes-legend">
            {HOLE_LEGEND.map((l) => (
              <li key={l.id} class={`legend-${l.id}`}>
                <span class="swatch" aria-hidden="true" />
                {l.label} <span class="muted">({l.hatch})</span>
              </li>
            ))}
          </ul>
        )}
        <ViewControls disabled={disabled} f35={f35} />
        <label class="field">
          <span>Mesh quality</span>
          <select
            value={quality}
            onChange={(e) => onQuality(e.currentTarget.value === "1" ? 1 : 2)}
            aria-label="Mesh quality"
          >
            <option value="1">1× (fastest)</option>
            <option value="2">2× (sharper)</option>
          </select>
        </label>
        <p class="pose muted small" data-testid="pose" aria-label="Current view">
          {pose
            ? `yaw ${fmt(-pose.yawDeg, "°")} · pitch ${fmt(pose.pitchDeg, "°")} · dolly ${fmt(pose.dolly, " m")}`
            : "yaw — · pitch — · dolly —"}
        </p>
        <p class="muted small">
          Drag to orbit · right-drag or shift-drag to pan · scroll to zoom · double-click to reset
        </p>
      </section>
      <CoverageMeter
        coverage={coverageView.value.value}
        stale={coverageView.value.stale}
        countOutOfFrame={limitSettings.value.countOutOfFrame}
      />
      <LimitSettingsView />
      <RenderPanel sessionId={sessionId} filename={filename} controller={controller} pose={pose} />
      <GeneratePanel
        sessionId={sessionId}
        filename={filename}
        controller={controller}
        pose={pose}
        backgroundReady={backgroundReady}
      />
      <Storage />
    </aside>
  );
}

/** "Limit moves" toggle, the hole-fraction slider and the out-of-frame option. */
function LimitSettingsView() {
  const s = limitSettings.value;
  return (
    <section aria-label="Move limit" class="limit">
      <label
        class="check"
        title="The view resists moves that would leave more than this share of holes, and eases back when you let go."
      >
        <input
          type="checkbox"
          checked={s.enabled}
          disabled={generating.value}
          onChange={(e) => updateLimitSettings({ enabled: e.currentTarget.checked })}
        />
        <span>Limit moves</span>
      </label>
      <label class="field slider">
        <span>Largest hole share</span>
        <input
          type="range"
          min={MIN_LIMIT * 100}
          max={MAX_LIMIT * 100}
          step={1}
          value={Math.round(s.maxFraction * 100)}
          disabled={!s.enabled || generating.value}
          aria-label="Largest share of holes allowed"
          aria-valuetext={`${Math.round(s.maxFraction * 100)} percent`}
          onInput={(e) => updateLimitSettings({ maxFraction: Number(e.currentTarget.value) / 100 })}
        />
        <output>{Math.round(s.maxFraction * 100)} %</output>
      </label>
      <label
        class="check"
        title="Off by default: infill cannot invent a good border, and a telephoto photo would otherwise hit the limit on that area alone."
      >
        <input
          type="checkbox"
          checked={s.countOutOfFrame}
          disabled={!s.enabled || generating.value}
          onChange={(e) => updateLimitSettings({ countOutOfFrame: e.currentTarget.checked })}
        />
        <span>Count area outside the photo</span>
      </label>
    </section>
  );
}
