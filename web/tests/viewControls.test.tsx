// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/preact";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { defaultView } from "../src/camera";
import { downloadName, poseKey } from "../src/api/render";
import { viewParams } from "../src/state/viewParams";
import { ViewControls } from "../src/ui/ViewControls";
import {
  clampRelief,
  equivalentFocalText,
  reliefValueText,
  sliderToZoom,
  zoomHint,
  zoomLabel,
  zoomToSlider,
  zoomValueText,
} from "../src/ui/viewHelpers";

const ORBIT = { yawDeg: 5.1, pitchDeg: -2.5, dolly: 0, pan: [0, 0] as [number, number], pivotZ: 3 };

describe("slider mapping", () => {
  it("is logarithmic with 1x in the middle and the ends at 0.5x and 2x", () => {
    expect(sliderToZoom(50)).toBe(1);
    expect(sliderToZoom(0)).toBe(0.5);
    expect(sliderToZoom(100)).toBe(2);
    expect(sliderToZoom(25)).toBeCloseTo(0.71, 2);
    expect(sliderToZoom(75)).toBeCloseTo(1.41, 2);
  });
  it("round-trips whole positions and clamps strays", () => {
    for (let p = 0; p <= 100; p += 1)
      expect(zoomToSlider(sliderToZoom(p))).toBeGreaterThanOrEqual(p - 1);
    expect(sliderToZoom(-20)).toBe(0.5);
    expect(sliderToZoom(400)).toBe(2);
    expect(sliderToZoom(NaN)).toBe(1);
    expect(zoomToSlider(9)).toBe(100);
    expect(zoomToSlider(0.01)).toBe(0);
    expect(clampRelief(3)).toBe(2);
    expect(clampRelief(-1)).toBe(0);
    expect(clampRelief(1.234)).toBe(1.25);
  });
  it("texts: equivalent focal length, hints and value text", () => {
    expect(equivalentFocalText(26, 2)).toBe("≈ 52 mm equivalent");
    expect(equivalentFocalText(26, 0.5)).toBe("≈ 13 mm equivalent");
    expect(equivalentFocalText(null, 1)).toBeNull();
    expect(equivalentFocalText(undefined, 1)).toBeNull();
    expect(zoomHint(0.8)).toContain("outside the photo");
    expect(zoomHint(1.5)).toContain("resolution drops");
    expect(zoomHint(1)).toBeNull();
    expect(zoomLabel(1.25)).toBe("1.25×");
    expect(zoomLabel(1)).toBe("1.0×");
    expect(zoomValueText(1.5)).toBe("1.5 times");
    expect(reliefValueText(0)).toContain("flat");
    expect(reliefValueText(1)).toContain("as measured");
    expect(reliefValueText(2)).toContain("exaggerated");
  });
});

describe("request bodies and file names", () => {
  it("the view reaches the stale key and the download name only when not default", () => {
    const opts = { hole: "background" as const, fillSpecks: true };
    expect(poseKey(ORBIT, opts, defaultView())).toBe(poseKey(ORBIT, opts));
    expect(poseKey(ORBIT, opts, { fScale: 1.25, relief: 1 })).not.toBe(poseKey(ORBIT, opts));
    expect(poseKey(ORBIT, opts, { fScale: 1, relief: 0.5 })).not.toBe(poseKey(ORBIT, opts));
    expect(downloadName("a.jpg", ORBIT)).toBe("a-view-yaw+5.1-pitch-2.5.png");
    expect(downloadName("a.jpg", ORBIT, defaultView())).toBe("a-view-yaw+5.1-pitch-2.5.png");
    expect(downloadName("a.jpg", ORBIT, { fScale: 1.25, relief: 1 })).toBe(
      "a-view-yaw+5.1-pitch-2.5-z1.25.png",
    );
    expect(downloadName("a.jpg", ORBIT, { fScale: 1, relief: 0.5 })).toBe(
      "a-view-yaw+5.1-pitch-2.5-d0.5.png",
    );
    expect(downloadName("a.jpg", ORBIT, { fScale: 0.8, relief: 1.5 })).toBe(
      "a-view-yaw+5.1-pitch-2.5-z0.8-d1.5.png",
    );
  });
});

describe("ViewControls", () => {
  beforeEach(() => {
    viewParams.value = defaultView();
  });
  afterEach(() => {
    cleanup();
    viewParams.value = defaultView();
  });

  it("writes the shared view from both sliders and shows value, hint and equivalent focal length", () => {
    render(<ViewControls disabled={false} f35={26} />);
    expect(screen.getByTestId("zoom-value").textContent).toBe("1.0×");
    expect(screen.getByTestId("zoom-equivalent").textContent).toBe("≈ 26 mm equivalent");
    expect(screen.queryByTestId("zoom-hint")).toBeNull();
    const zoom = screen.getByTestId("zoom-slider") as HTMLInputElement;
    fireEvent.input(zoom, { target: { value: "100" } });
    expect(viewParams.value.fScale).toBe(2);
    expect(screen.getByTestId("zoom-hint").textContent).toContain("resolution drops");
    expect(screen.getByTestId("zoom-equivalent").textContent).toBe("≈ 52 mm equivalent");
    expect(zoom.getAttribute("aria-valuetext")).toBe("2.0 times");
    fireEvent.input(zoom, { target: { value: "20" } });
    expect(screen.getByTestId("zoom-hint").textContent).toContain("outside the photo");
    const relief = screen.getByTestId("relief-slider") as HTMLInputElement;
    fireEvent.input(relief, { target: { value: "1.5" } });
    expect(viewParams.value.relief).toBe(1.5);
    expect(relief.getAttribute("aria-valuetext")).toContain("exaggerated");
  });

  it("hides the equivalent focal length when the EXIF has none", () => {
    render(<ViewControls disabled={false} f35={null} />);
    expect(screen.queryByTestId("zoom-equivalent")).toBeNull();
  });

  it("Home and double-click reset a slider to its default", () => {
    viewParams.value = { fScale: 1.7, relief: 0.3 };
    render(<ViewControls disabled={false} f35={null} />);
    fireEvent.keyDown(screen.getByTestId("zoom-slider"), { key: "Home" });
    expect(viewParams.value).toEqual({ fScale: 1, relief: 0.3 });
    fireEvent.dblClick(screen.getByTestId("relief-slider"));
    expect(viewParams.value).toEqual({ fScale: 1, relief: 1 });
  });

  it("is disabled until a viewer exists", () => {
    render(<ViewControls disabled f35={null} />);
    expect((screen.getByTestId("zoom-slider") as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByTestId("relief-slider") as HTMLInputElement).disabled).toBe(true);
  });
});
