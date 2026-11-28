/** Focal-length helpers for the popover (pure). */
import { equivalentMm } from "./helpers";

export const FOCAL_MM_MIN = 8;
export const FOCAL_MM_MAX = 1200;

/** Horizontal field of view in degrees for a 35 mm-equivalent focal length on a `width × height` photo. */
export function horizontalFovDeg(mm: number, width: number, height: number): number {
  const fPx = (mm * Math.hypot(width, height)) / 43.267; // inverse of equivalentMm
  return (2 * Math.atan(width / 2 / fPx) * 180) / Math.PI;
}

/** `null` when valid, else the message for the field. */
export function checkFocalMm(text: string): string | null {
  const v = Number(text);
  if (text.trim() === "" || !Number.isFinite(v)) return "Enter a number of millimetres.";
  if (v < FOCAL_MM_MIN || v > FOCAL_MM_MAX)
    return `Use ${FOCAL_MM_MIN} to ${FOCAL_MM_MAX} mm (35 mm equivalent).`;
  return null;
}

export const currentMm = (fPx: number, w: number, h: number): number =>
  Math.round(equivalentMm(fPx, w, h));

export function sourceText(source: string, assumed: boolean): string {
  switch (source) {
    case "35mm":
    case "focal_plane":
      return "from the photo's EXIF data";
    case "override":
      return "set by you";
    case "estimator":
      return "estimated from the image";
    default:
      return assumed ? "assumed (a typical phone lens)" : "default";
  }
}
