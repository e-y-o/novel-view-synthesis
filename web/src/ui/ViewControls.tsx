import { viewParams } from "../state/viewParams";
import {
  ZOOM_SLIDER_MAX,
  clampRelief,
  equivalentFocalText,
  reliefLabel,
  reliefValueText,
  sliderToZoom,
  zoomHint,
  zoomLabel,
  zoomToSlider,
  zoomValueText,
} from "./viewHelpers";

interface Props {
  disabled: boolean;
  /** 35 mm equivalent focal length of the photo (EXIF), for the "≈ 52 mm" text. */
  f35: number | null | undefined;
}

/**
 * Field of view ("Zoom") and "Depth strength" sliders. They write the shared `viewParams`; the viewport turns that
 * into uniforms (no layout work per tick), coverage requests and, after the slider settles, new limit probes.
 * Home resets the focused slider; double-click does too. No easing, so nothing to switch off for reduced motion.
 */
export function ViewControls({ disabled, f35 }: Props) {
  const v = viewParams.value;
  const equivalent = equivalentFocalText(f35, v.fScale);
  const hint = zoomHint(v.fScale);
  const resetZoom = (): void => {
    viewParams.value = { ...viewParams.value, fScale: 1 };
  };
  const resetRelief = (): void => {
    viewParams.value = { ...viewParams.value, relief: 1 };
  };
  const homeResets =
    (reset: () => void) =>
    (e: KeyboardEvent): void => {
      if (e.key === "Home") {
        e.preventDefault();
        reset();
      }
    };
  return (
    <div class="view-controls" data-testid="view-controls">
      <label class="slider" for="zoom-slider">
        <span class="slider-label">Zoom</span>
        <output class="slider-value" for="zoom-slider" data-testid="zoom-value">
          {zoomLabel(v.fScale)}
        </output>
      </label>
      <input
        id="zoom-slider"
        type="range"
        min={0}
        max={ZOOM_SLIDER_MAX}
        step={1}
        value={zoomToSlider(v.fScale)}
        disabled={disabled}
        aria-valuetext={zoomValueText(v.fScale)}
        title="Field of view. 1× is the photo as taken. Home or double-click resets."
        onInput={(e) =>
          (viewParams.value = {
            ...viewParams.value,
            fScale: sliderToZoom(Number(e.currentTarget.value)),
          })
        }
        onDblClick={resetZoom}
        onKeyDown={homeResets(resetZoom)}
        data-testid="zoom-slider"
      />
      {equivalent && (
        <p class="muted small" data-testid="zoom-equivalent">
          {equivalent}
        </p>
      )}
      {hint && (
        <p class="muted small" data-testid="zoom-hint">
          {hint}
        </p>
      )}

      <label class="slider" for="relief-slider">
        <span class="slider-label">Depth strength</span>
        <output class="slider-value" for="relief-slider" data-testid="relief-value">
          {reliefLabel(v.relief)}
        </output>
      </label>
      <input
        id="relief-slider"
        type="range"
        min={0}
        max={2}
        step={0.05}
        value={v.relief}
        disabled={disabled}
        aria-valuetext={reliefValueText(v.relief)}
        title="0 = flat, 1 = as measured, 2 = exaggerated. Home or double-click resets."
        onInput={(e) =>
          (viewParams.value = {
            ...viewParams.value,
            relief: clampRelief(Number(e.currentTarget.value)),
          })
        }
        onDblClick={resetRelief}
        onKeyDown={homeResets(resetRelief)}
        data-testid="relief-slider"
      />
    </div>
  );
}
