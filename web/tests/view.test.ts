import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  checkView,
  defaultView,
  orbitFromJson,
  orbitPose,
  poseToJson,
  project,
  targetFocal,
  transformToTarget,
  unproject,
  viewToJson,
  type Mat3,
  type OrbitJson,
  type Vec3,
} from "../src/camera";
import { buildRenderBody, poseKey } from "../src/api/render";

interface FovPixel {
  u: number;
  v: number;
  z: number;
  u_t: number;
  v_t: number;
  z_t: number;
}
interface FovCase {
  id: number;
  width: number;
  height: number;
  f_src: number;
  f_scale: number;
  f_target: number;
  orbit: OrbitJson;
  R: Mat3;
  t: Vec3;
  pixels: FovPixel[];
  identity: { u: number; v: number; u_t: number; v_t: number };
}
const golden = JSON.parse(
  readFileSync(resolve(import.meta.dirname, "../../tests/golden/camera_vectors_fov.json"), "utf-8"),
) as { cases: FovCase[] };

describe("golden vectors with a virtual field of view (shared with Python)", () => {
  it("has at least 24 cases and most have f_scale != 1", () => {
    expect(golden.cases.length).toBeGreaterThanOrEqual(24);
    expect(golden.cases.filter((c) => c.f_scale !== 1).length).toBeGreaterThanOrEqual(24);
  });

  for (const c of golden.cases) {
    it(`case ${c.id} (f_scale ${c.f_scale}): pose, pixels and identity magnification`, () => {
      const pose = orbitPose(orbitFromJson(c.orbit));
      for (let r = 0; r < 3; r += 1)
        for (let k = 0; k < 3; k += 1)
          expect(Math.abs(pose.R[r]![k]! - c.R[r]![k]!)).toBeLessThan(1e-5);
      expect(targetFocal(c.f_src, { fScale: c.f_scale })).toBeCloseTo(c.f_target, 9);
      for (const px of c.pixels) {
        const P = unproject(px.u, px.v, px.z, c.f_src, c.width, c.height);
        const Q = transformToTarget(P, c.R, c.t);
        const [u, v] = project(Q[0], Q[1], Q[2], c.f_target, c.width, c.height);
        expect(Math.abs(u - px.u_t)).toBeLessThan(1e-3);
        expect(Math.abs(v - px.v_t)).toBeLessThan(1e-3);
        expect(Math.abs(Q[2] - px.z_t)).toBeLessThan(1e-3);
      }
      // identity pose: magnified about the principal point
      const cx = (c.width - 1) / 2;
      const cy = (c.height - 1) / 2;
      const P = unproject(c.identity.u, c.identity.v, 5, c.f_src, c.width, c.height);
      const [u, v] = project(P[0], P[1], P[2], c.f_target, c.width, c.height);
      expect(u).toBeCloseTo(cx + (c.identity.u - cx) * c.f_scale, 6);
      expect(v).toBeCloseTo(cy + (c.identity.v - cy) * c.f_scale, 6);
    });
  }
});

describe("view parameters", () => {
  it("default view adds nothing to request bodies (identical to M2)", () => {
    const pose = orbitPose({ yawDeg: 3, pitchDeg: 0, dolly: 0, pan: [0, 0], pivotZ: 2 });
    expect(poseToJson(pose).view).toBeUndefined();
    expect(poseToJson(pose, undefined, defaultView()).view).toBeUndefined();
    expect(poseToJson(pose, undefined, { fScale: 1.25 }).view).toEqual({ f_scale: 1.25 });
  });

  it("rejects non-finite and out-of-range values before sending", () => {
    for (const bad of [0.49, 2.01, NaN, Infinity, -1]) {
      expect(() => checkView({ fScale: bad })).toThrow(RangeError);
      expect(() => viewToJson({ fScale: bad })).toThrow(RangeError);
    }
    expect(() => checkView({ fScale: 0.5 })).not.toThrow();
    expect(() => checkView({ fScale: 2 })).not.toThrow();
    const orbit = { yawDeg: 1, pitchDeg: 0, dolly: 0, pan: [0, 0] as [number, number], pivotZ: 2 };
    expect(() =>
      buildRenderBody(
        orbitPose(orbit),
        orbit,
        { hole: "background", fillSpecks: true },
        { fScale: 3 },
      ),
    ).toThrow(RangeError);
  });

  it("the render body and the stale key follow the view", () => {
    const orbit = { yawDeg: 1, pitchDeg: 0, dolly: 0, pan: [0, 0] as [number, number], pivotZ: 2 };
    const opts = { hole: "background" as const, fillSpecks: true };
    const a = buildRenderBody(orbitPose(orbit), orbit, opts);
    const b = buildRenderBody(orbitPose(orbit), orbit, opts, { fScale: 0.8 });
    expect(a.view).toBeUndefined();
    expect(b.view).toEqual({ f_scale: 0.8 });
    expect(poseKey(orbit, opts)).not.toBe(poseKey(orbit, opts, { fScale: 0.8 }));
    expect(poseKey(orbit, opts)).toBe(poseKey(orbit, opts, defaultView()));
  });
});
