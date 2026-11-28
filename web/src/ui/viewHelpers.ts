/** Pure helpers of the view sliders (FOV zoom, depth strength): value mapping and the texts shown with them. */
import { F_SCALE_MAX, F_SCALE_MIN, RELIEF_MAX, RELIEF_MIN } from "../camera";

/** Slider range for zoom: positions 0..100 map logarithmically to 0.5..2.0 with 1.0 exactly in the middle. */
export const ZOOM_SLIDER_MAX = 100;

const clamp = (x: number, lo: number, hi: number): number => Math.min(Math.max(x, lo), hi);

/** Slider position (0..100) to zoom factor: `2^((pos - 50) / 50)`, rounded to 2 decimals, in [0.5, 2]. */
export function sliderToZoom(pos: number): number {
  const p = clamp(Number.isFinite(pos) ? pos : 50, 0, ZOOM_SLIDER_MAX);
  if (p === 50) return 1;
  return clamp(Math.round(2 ** ((p - 50) / 50) * 100) / 100, F_SCALE_MIN, F_SCALE_MAX);
}

/** Zoom factor to slider position (inverse of `sliderToZoom`, rounded to whole steps). */
export function zoomToSlider(zoom: number): number {
  const z = clamp(Number.isFinite(zoom) ? zoom : 1, F_SCALE_MIN, F_SCALE_MAX);
  return Math.round(50 + 50 * Math.log2(z));
}

/** Depth strength clamped to the range and to 0.05 steps. */
export function clampRelief(v: number): number {
  const x = clamp(Number.isFinite(v) ? v : 1, RELIEF_MIN, RELIEF_MAX);
  return Math.round(x * 20) / 20;
}

/** "1.25×" (two decimals without trailing zeros beyond one). */
export const zoomLabel = (z: number): string =>
  `${(Math.round(z * 100) / 100).toFixed(2).replace(/0$/, "")}×`;

export const reliefLabel = (s: number): string =>
  (Math.round(s * 100) / 100).toFixed(2).replace(/0$/, "");

/** "≈ 52 mm equivalent" for the zoomed view, or `null` when the photo's 35 mm equivalent is unknown. */
export function equivalentFocalText(f35: number | null | undefined, zoom: number): string | null {
  if (typeof f35 !== "number" || !Number.isFinite(f35) || f35 <= 0) return null;
  return `≈ ${Math.round(f35 * zoom)} mm equivalent`;
}

/** The one-line hint under the zoom slider, or `null` at 1×. */
export function zoomHint(zoom: number): string | null {
  if (zoom < 1) return "Wider: areas outside the photo are invented.";
  if (zoom > 1) return "Closer: resolution drops.";
  return null;
}

/** `aria-valuetext` for the zoom slider. */
export const zoomValueText = (zoom: number): string => `${zoomLabel(zoom).replace("×", "")} times`;

/** `aria-valuetext` for the depth strength slider. */
export function reliefValueText(s: number): string {
  const word = s === 0 ? "flat" : s < 1 ? "reduced" : s === 1 ? "as measured" : "exaggerated";
  return `${reliefLabel(s)}, ${word}`;
}
