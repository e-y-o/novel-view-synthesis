/**
 * View parameters that change how a pose is rendered without moving the camera (M3 T08, T09). Mirror of
 * `src/nvs/core/view.py` and `src/nvs/core/depthmap.py`.
 *
 * `fScale = f_target / f_source`, range [0.5, 2], default 1: the canvas keeps the source size and the principal
 * point stays at the centre. Above 1 the view zooms in (a magnified central crop, resolution drops); below 1 it
 * widens (new area outside the frame, soft continuation from the background layer pad up to 15 % per side).
 *
 * `relief` (depth strength) in [0, 2], default 1: `z' = p * (z / p) ** relief` about the session reference depth
 * `p = meta.pivot_z`. 1 is the identity, 0 flattens the scene to a card at `p`, 2 exaggerates it. Positive and
 * monotone for every positive depth (inverse-depth scaling would cross zero for relief > 1).
 */

export const F_SCALE_MIN = 0.5;
export const F_SCALE_MAX = 2;
export const RELIEF_MIN = 0;
export const RELIEF_MAX = 2;
/** The remapped depth is clamped to this range (metres), as in Python. */
export const RELIEF_MIN_Z = 0.05;
export const RELIEF_MAX_Z = 5000;

export interface ViewParams {
  fScale: number;
  relief: number;
}

/** The view as it appears in the server JSON (snake_case); only the non-default fields are sent. */
export interface ViewJson {
  f_scale?: number;
  relief?: number;
}

export const defaultView = (): ViewParams => ({ fScale: 1, relief: 1 });

export const isDefaultView = (v: ViewParams): boolean => v.fScale === 1 && v.relief === 1;

/** @throws RangeError for a non-finite or out-of-range field (the server would answer 422). */
export function checkView(v: ViewParams): ViewParams {
  if (!Number.isFinite(v.fScale) || v.fScale < F_SCALE_MIN || v.fScale > F_SCALE_MAX) {
    throw new RangeError(`fScale must be a number in [${F_SCALE_MIN}, ${F_SCALE_MAX}]`);
  }
  if (!Number.isFinite(v.relief) || v.relief < RELIEF_MIN || v.relief > RELIEF_MAX) {
    throw new RangeError(`relief must be a number in [${RELIEF_MIN}, ${RELIEF_MAX}]`);
  }
  return v;
}

/** Target focal length for a source focal length (both in pixels). */
export const targetFocal = (fSource: number, v: ViewParams): number => fSource * v.fScale;

const r6 = (x: number): number => Math.round(x * 1e6) / 1e6;

/** The `view` object for a request body, or `undefined` for the default view (bodies stay identical to M2). */
export function viewToJson(v: ViewParams | undefined): ViewJson | undefined {
  if (!v || isDefaultView(v)) return undefined;
  checkView(v);
  const json: ViewJson = {};
  if (v.fScale !== 1) json.f_scale = r6(v.fScale);
  if (v.relief !== 1) json.relief = r6(v.relief);
  return json;
}

/** `p * (z / p) ** s`, clamped to [0.05, 5000] m; `s = 1` returns `z` unchanged. */
export function applyRelief(z: number, p: number, s: number): number {
  if (s === 1) return z;
  const out = p * Math.exp(s * Math.log(Math.max(z / p, 1e-12)));
  return Math.min(Math.max(out, RELIEF_MIN_Z), RELIEF_MAX_Z);
}

/**
 * The pivot depth to build the orbit pose from while relief is active, so the scene point the user orbits
 * around keeps its place on screen.
 */
export const pivotForRelief = (pivotZ: number, p: number, s: number): number =>
  applyRelief(pivotZ, p, s);
