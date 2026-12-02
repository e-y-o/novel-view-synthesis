import { describe, expect, it, vi } from "vitest";
import { backfillBackground, type BackfillDeps } from "../src/state/background";
import type { PreviewMeta } from "../src/gl/assets";
import type { BackgroundLayerAssets } from "../src/gl";

const layer = { width: 1 } as unknown as BackgroundLayerAssets;
const meta = {} as PreviewMeta;

function deps(states: string[], over: Partial<BackfillDeps> = {}): BackfillDeps {
  let i = 0;
  return {
    request: vi.fn(() => Promise.resolve({ state: "queued" })),
    state: vi.fn(() => Promise.resolve(states[Math.min(i++, states.length - 1)] as never)),
    fetchLayer: vi.fn(() => Promise.resolve(layer)),
    sleep: vi.fn(() => Promise.resolve()),
    ...over,
  };
}

describe("backfillBackground", () => {
  it("requests, polls until ready, then loads the layer", async () => {
    const d = deps(["missing", "missing", "ready"]);
    const got = await backfillBackground(
      "a",
      "/x",
      () => Promise.resolve(meta),
      () => false,
      d,
    );
    expect(got).toBe(layer);
    expect(d.request).toHaveBeenCalledOnce();
    expect(d.sleep).toHaveBeenCalledTimes(2);
  });

  it("gives up quietly when the server reports failure", async () => {
    const d = deps(["failed"]);
    expect(
      await backfillBackground(
        "a",
        "/x",
        () => Promise.resolve(meta),
        () => false,
        d,
      ),
    ).toBeNull();
    expect(d.fetchLayer).not.toHaveBeenCalled();
  });

  it("stops polling when cancelled", async () => {
    let n = 0;
    const d = deps(["missing"]);
    const got = await backfillBackground(
      "a",
      "/x",
      () => Promise.resolve(meta),
      () => n++ > 2,
      d,
    );
    expect(got).toBeNull();
    expect(vi.mocked(d.state).mock.calls.length).toBeLessThanOrEqual(3);
  });

  it("swallows request errors", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const d = deps(["ready"], { request: () => Promise.reject(new Error("409")) });
    expect(
      await backfillBackground(
        "a",
        "/x",
        () => Promise.resolve(meta),
        () => false,
        d,
      ),
    ).toBeNull();
  });
});
