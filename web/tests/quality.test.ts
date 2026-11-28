import { describe, expect, it } from "vitest";
import { HIGH_MS, QualityController, backingSize } from "../src/gl/quality";

const feed = (q: QualityController, ms: number, n: number): number => {
  let changes = 0;
  for (let i = 0; i < n; i += 1) if (q.record(ms)) changes += 1;
  return changes;
};

describe("QualityController", () => {
  it("stays at 1.0 on a fast stream and while not dragging", () => {
    const q = new QualityController();
    feed(q, 30, 200); // slow frames but nobody is dragging: no change
    expect(q.scale).toBe(1);
    q.setInteracting(true);
    expect(feed(q, 4, 500)).toBe(0);
    expect(q.scale).toBe(1);
  });

  it("steps down 1 -> 0.8 -> 0.6 on slow frames and never goes below 0.6", () => {
    const q = new QualityController();
    q.setInteracting(true);
    feed(q, HIGH_MS + 6, 40);
    expect(q.scale).toBe(0.8);
    feed(q, HIGH_MS + 6, 200);
    expect(q.scale).toBe(0.6);
    feed(q, 100, 500);
    expect(q.scale).toBe(0.6);
  });

  it("waits a cooldown between steps (hysteresis) and steps back up only after a calm stretch", () => {
    const q = new QualityController();
    q.setInteracting(true);
    feed(q, 25, 30);
    expect(q.scale).toBe(0.8);
    feed(q, 5, 80);
    expect(q.scale).toBe(0.8); // calm, but not for long enough yet
    feed(q, 5, 200);
    expect(q.scale).toBe(1);
  });

  it("restores 1.0 on release and ignores idle gaps", () => {
    const q = new QualityController();
    q.setInteracting(true);
    feed(q, 25, 40);
    expect(q.scale).toBeLessThan(1);
    expect(q.setInteracting(false)).toBe(true);
    expect(q.scale).toBe(1);
    q.setInteracting(true);
    expect(feed(q, 2000, 100)).toBe(0); // gaps over 500 ms are not frame times
  });
});

describe("backingSize", () => {
  it("caps the pixel ratio at 2 and the long side at 4096, then applies the scale", () => {
    expect(backingSize(1000, 500, 3, 1, 16384)).toEqual([2000, 1000]);
    expect(backingSize(3000, 1500, 2, 1, 16384)).toEqual([4096, 2048]);
    expect(backingSize(1000, 500, 1, 0.8, 16384)).toEqual([800, 400]);
    expect(backingSize(1000, 500, 1, 1, 640)).toEqual([640, 320]);
    expect(backingSize(0, 0, 1, 1, 4096)).toEqual([1, 1]);
  });
});
