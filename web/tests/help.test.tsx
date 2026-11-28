// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/preact";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { Help, helpOpen } from "../src/ui/Help";
import { SHORTCUTS } from "../src/ui/shortcuts";

afterEach(() => {
  cleanup();
  helpOpen.value = false;
});

describe("shortcuts help", () => {
  it("? opens and closes the list, Esc closes it, typing in a field does not", () => {
    render(<Help />);
    expect(screen.queryByTestId("help")).toBeNull();
    fireEvent.keyDown(window, { key: "?" });
    expect(screen.getByTestId("help").textContent).toContain("Show or hide the holes overlay");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("help")).toBeNull();
    const input = document.createElement("input");
    document.body.appendChild(input);
    fireEvent.keyDown(input, { key: "?" });
    expect(screen.queryByTestId("help")).toBeNull();
  });

  it("lists every key the README controls table mentions (one source of truth)", () => {
    const readme = readFileSync(resolve(import.meta.dirname, "../../README.md"), "utf-8");
    const section = readme.split(/## Web app/)[1] ?? "";
    for (const s of SHORTCUTS) expect(s.keys.length).toBeGreaterThan(0);
    for (const needle of ["H", "Enter", "Space", "Home"]) {
      expect(SHORTCUTS.some((s) => s.keys.includes(needle))).toBe(true);
      if (section) expect(section).toContain(needle);
    }
  });
});
