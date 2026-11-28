/**
 * View parameters that change how a pose is rendered without moving the camera (M3 T08). Mirror of
 * `src/nvs/core/view.py`.
 *
 * `fScale = f_target / f_source`, range [0.5, 2], default 1: the canvas keeps the source size and the principal
 * point stays at the centre. Above 1 the view zooms in (a magnified central crop, resolution drops); below 1 it
 * widens (new area outside the frame, soft continuation from the background layer pad up to 15 % per side).
 */

export const F_SCALE_MIN = 0.5;
export const F_SCALE_MAX = 2;

export interface ViewParams {
  fScale: number;
}

/** The view as it appears in the server JSON (snake_case). */
export interface ViewJson {
  f_scale: number;
}

export const defaultView = (): ViewParams => ({ fScale: 1 });

export const isDefaultView = (v: ViewParams): boolean => v.fScale === 1;

/** @throws RangeError for a non-finite `fScale` or one outside [0.5, 2] (the server would answer 422). */
export function checkView(v: ViewParams): ViewParams {
  if (!Number.isFinite(v.fScale) || v.fScale < F_SCALE_MIN || v.fScale > F_SCALE_MAX) {
    throw new RangeError(`fScale must be a number in [${F_SCALE_MIN}, ${F_SCALE_MAX}]`);
  }
  return v;
}

/** Target focal length for a source focal length (both in pixels). */
export const targetFocal = (fSource: number, v: ViewParams): number => fSource * v.fScale;

/** The `view` object for a request body, or `undefined` for the default view (bodies stay identical to M2). */
export function viewToJson(v: ViewParams | undefined): ViewJson | undefined {
  if (!v || isDefaultView(v)) return undefined;
  checkView(v);
  return { f_scale: Math.round(v.fScale * 1e6) / 1e6 };
}
