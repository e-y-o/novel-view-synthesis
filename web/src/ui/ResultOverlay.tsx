import { holdCompare, renderState, showMask, showResult } from "../state/render";
import { compareView, outcome as genOutcome, showGenerated } from "../state/infill";

/**
 * The finished render or generation over the viewport. It ignores the pointer and takes no focus, so the camera
 * controls under it stay reachable by mouse and keyboard; moving the camera marks the result outdated (see the
 * panels). A generation result has three views: Preview (nothing shown), Stand-in and Result.
 */
export function ResultOverlay() {
  const gen = genOutcome.value;
  // Space held shows the generation (if any); otherwise the toggle decides
  const genView = gen ? (holdCompare.value ? "result" : compareView.value) : "preview";
  if (gen && genView !== "preview") {
    const src = genView === "standin" ? gen.fillUrl : gen.url;
    return (
      <div class="result-overlay" aria-hidden="false" data-testid="gen-overlay" data-view={genView}>
        <img
          src={src}
          alt={genView === "standin" ? "Stand-in before generation" : "Generated view"}
        />
        {showGenerated.value && (
          <img
            class="hole-mask"
            src={gen.maskUrl}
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
