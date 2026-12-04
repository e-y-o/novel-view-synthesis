import { holdCompare, renderState, showMask, showResult } from "../state/render";
import {
  compareView,
  gen,
  generating,
  outcome as genOutcome,
  previewStyle,
  showGenerated,
} from "../state/infill";

/**
 * The finished render or generation over the viewport. It ignores the pointer and takes no focus, so the camera
 * controls under it stay reachable by mouse and keyboard; moving the camera marks the result outdated (see the
 * panels). A generation result has three views: Preview (nothing shown), Stand-in and Result.
 */
export function ResultOverlay() {
  const g = gen.value;
  // while generating: the stand-in as the base and the crop forming at its box (latent previews)
  if (generating.value && g.standinUrl && g.size) {
    const [W, H] = g.size;
    return (
      <div class="result-overlay live" data-testid="gen-live" aria-hidden="true">
        <div
          class="live-stage"
          style={{
            aspectRatio: `${W} / ${H}`,
            width: `min(100cqw, calc(100cqh * ${W} / ${H}))`,
          }}
        >
          <img class="live-base" src={g.standinUrl} alt="" />
          {g.preview && (
            <img
              key={g.preview.n}
              class="live-preview"
              src={g.preview.src}
              alt=""
              style={previewStyle(g.preview.box, g.size)}
              data-testid="gen-preview"
            />
          )}
        </div>
      </div>
    );
  }
  const gen_ = genOutcome.value;
  // Space held shows the generation (if any); otherwise the toggle decides
  const genView = gen_ ? (holdCompare.value ? "result" : compareView.value) : "preview";
  if (gen_ && genView !== "preview") {
    const src = genView === "standin" ? gen_.fillUrl : gen_.url;
    return (
      <div class="result-overlay" aria-hidden="false" data-testid="gen-overlay" data-view={genView}>
        <img
          src={src}
          alt={genView === "standin" ? "Stand-in before generation" : "Generated view"}
        />
        {showGenerated.value && (
          <img
            class="hole-mask"
            src={gen_.maskUrl}
            alt="Generated area: bright where new pixels were added"
            data-testid="gen-mask"
          />
        )}
      </div>
    );
  }
  const out = renderState.value.outcome;
  if (!out || !(showResult.value || holdCompare.value)) return null;
  const transparent = out.options.hole === "transparent"; // the option the shown image was made with
  return (
    <div class={`result-overlay${transparent ? " checker" : ""}`} aria-hidden="false">
      <img
        src={out.result.url}
        alt={`Rendered view, ${out.result.width} by ${out.result.height} pixels`}
        width={out.result.width}
        height={out.result.height}
      />
      {showMask.value && out.result.mask_url && (
        <img
          class="hole-mask"
          src={out.result.mask_url}
          alt="Hole mask: bright where the background layer filled the image"
          width={out.result.width}
          height={out.result.height}
          data-testid="hole-mask"
        />
      )}
    </div>
  );
}
