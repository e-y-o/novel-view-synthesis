/**
 * Adaptive render scale (M3 T11). While the user drags, the recent frame-time p95 decides the canvas render
 * scale: above `HIGH_MS` it steps down (1.0, 0.8, 0.6), after a calm stretch below `LOW_MS` it steps back up, and on
 * release it returns to 1.0 at once. Pure and clock-free: feed it frame intervals.
 */

export const SCALES = [1, 0.8, 0.6] as const;
export const HIGH_MS = 14;
export const LOW_MS = 9;
const WINDOW = 30; // frames in the p95 window
const MIN_SAMPLES = 20; // frames before any decision
const COOLDOWN = 45; // frames to wait after a change (hysteresis)
const CALM_FRAMES = 90; // frames below LOW_MS before stepping back up

export class QualityController {
  private samples: number[] = [];
  private level = 0;
  private cooldown = 0;
  private calm = 0;
  private interacting = false;

  /** Current render scale (1, 0.8 or 0.6). */
  get scale(): number {
    return SCALES[this.level] as number;
  }

  /** Start or end of a drag. Ending restores full scale; the caller redraws. Returns true if the scale changed. */
  setInteracting(on: boolean): boolean {
    this.interacting = on;
    this.samples = [];
    this.calm = 0;
    this.cooldown = 0;
    if (!on && this.level !== 0) {
      this.level = 0;
      return true;
    }
    return false;
  }

  /** Feed one frame interval in ms (idle gaps above 500 ms are ignored). Returns true if the scale changed. */
  record(frameMs: number): boolean {
    if (!this.interacting || frameMs > 500) return false;
    this.samples.push(frameMs);
    if (this.samples.length > WINDOW) this.samples.shift();
    if (this.cooldown > 0) {
      this.cooldown -= 1;
      return false;
    }
    if (this.samples.length < MIN_SAMPLES) return false;
    const sorted = [...this.samples].sort((a, b) => a - b);
    const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] as number;
    if (p95 > HIGH_MS && this.level < SCALES.length - 1) {
      this.level += 1;
      return this.changed();
    }
    if (p95 < LOW_MS && this.level > 0) {
      this.calm += 1;
      if (this.calm >= CALM_FRAMES) {
        this.level -= 1;
        return this.changed();
      }
    } else {
      this.calm = 0;
    }
    return false;
  }

  private changed(): boolean {
    this.samples = [];
    this.calm = 0;
    this.cooldown = COOLDOWN;
    return true;
  }
}

/** Backing-store size: device pixel ratio capped at 2, long side capped at 4096, times the render scale. */
export function backingSize(
  cssW: number,
  cssH: number,
  dpr: number,
  scale: number,
  maxViewport: number,
): [number, number] {
  const d = Math.min(Math.max(dpr, 1), 2) * scale;
  let w = Math.max(1, Math.round(cssW * d));
  let h = Math.max(1, Math.round(cssH * d));
  const cap = Math.min(4096, maxViewport);
  const k = Math.min(1, cap / Math.max(w, h));
  w = Math.max(1, Math.round(w * k));
  h = Math.max(1, Math.round(h * k));
  return [w, h];
}
