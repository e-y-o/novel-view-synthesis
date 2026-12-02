import { describe, expect, it } from "vitest";
import { HOLES_KEY, HOLE_LEGEND, loadHolesSetting, saveHolesSetting } from "../src/state/holes";

describe("hole overlay setting", () => {
  it("defaults to off and reads what was stored", () => {
    expect(loadHolesSetting({ getItem: () => null })).toBe(false);
    expect(loadHolesSetting({ getItem: (k) => (k === HOLES_KEY ? "1" : null) })).toBe(true);
    expect(loadHolesSetting({ getItem: () => "0" })).toBe(false);
  });
  it("survives blocked storage", () => {
    const blocked = {
      getItem: () => {
        throw new Error("denied");
      },
      setItem: () => {
        throw new Error("denied");
      },
    };
    expect(loadHolesSetting(blocked)).toBe(false);
    expect(() => saveHolesSetting(blocked, true)).not.toThrow();
    expect(loadHolesSetting(null)).toBe(false);
  });
  it("round-trips through a store", () => {
    const m = new Map<string, string>();
    const store = {
      getItem: (k: string) => m.get(k) ?? null,
      setItem: (k: string, v: string) => void m.set(k, v),
    };
    saveHolesSetting(store, true);
    expect(loadHolesSetting(store)).toBe(true);
    saveHolesSetting(store, false);
    expect(loadHolesSetting(store)).toBe(false);
  });
  it("legend names both classes with different hatch descriptions", () => {
    expect(HOLE_LEGEND.map((l) => l.id)).toEqual(["invented", "outside"]);
    expect(new Set(HOLE_LEGEND.map((l) => l.hatch)).size).toBe(2);
  });
});
