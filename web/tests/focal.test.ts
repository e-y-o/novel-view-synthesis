import { describe, expect, it } from "vitest";
import { checkFocalMm, currentMm, horizontalFovDeg, sourceText } from "../src/ui/focal";
import { equivalentMm } from "../src/ui/helpers";

describe("focal helpers", () => {
  it("mm to field of view uses the oriented size (portrait is narrower)", () => {
    const land = horizontalFovDeg(26, 4000, 3000);
    const port = horizontalFovDeg(26, 3000, 4000);
    expect(land).toBeGreaterThan(port);
    expect(land).toBeCloseTo(67.3, 0); // 26 mm eq. on a 4:3 frame
    expect(horizontalFovDeg(50, 6000, 4000)).toBeCloseTo(39.6, 0);
  });
  it("round-trips with equivalentMm", () => {
    const fPx = (50 * Math.hypot(4000, 3000)) / 43.267;
    expect(currentMm(fPx, 4000, 3000)).toBe(50);
    expect(equivalentMm(fPx, 4000, 3000)).toBeCloseTo(50, 9);
  });
  it("validates the field", () => {
    expect(checkFocalMm("50")).toBeNull();
    expect(checkFocalMm("7.9")).toMatch(/8 to 1200/);
    expect(checkFocalMm("1201")).not.toBeNull();
    expect(checkFocalMm("")).not.toBeNull();
    expect(checkFocalMm("abc")).not.toBeNull();
  });
  it("names the source", () => {
    expect(sourceText("35mm", false)).toContain("EXIF");
    expect(sourceText("override", false)).toBe("set by you");
    expect(sourceText("default", true)).toContain("assumed");
  });
});
