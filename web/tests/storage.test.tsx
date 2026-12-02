// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/preact";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../src/api/client";
import { isBenign } from "../src/api/coverage";
import { describeError } from "../src/ui/helpers";
import { Storage, formatBytes } from "../src/ui/Storage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("recovery and storage", () => {
  it("recomputing is benign for the coverage loop and explained for the render", () => {
    expect(isBenign(new ApiError(409, "recomputing", "x"))).toBe(true);
    expect(describeError("recomputing").title).toBe("Recomputing depth…");
  });

  it("formats sizes", () => {
    expect(formatBytes(4_200_000_000)).toBe("4.2 GB");
    expect(formatBytes(12_000_000)).toBe("12 MB");
    expect(formatBytes(2_000)).toBe("2 kB");
  });

  it("shows the cache size and clears it", async () => {
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string, init?: RequestInit) => {
        calls.push(`${init?.method ?? "GET"} ${url}`);
        const body =
          init?.method === "DELETE"
            ? { bytes: 0, entries: 0, max_bytes: 5e9 }
            : { cache: { bytes: 3e9, entries: 7, max_bytes: 5e9 } };
        return Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));
      }),
    );
    render(<Storage />);
    await waitFor(() =>
      expect(screen.getByTestId("cache-size").textContent).toContain("3.0 GB of 5.0 GB"),
    );
    fireEvent.click(screen.getByTestId("clear-cache"));
    await waitFor(() =>
      expect(screen.getByTestId("cache-size").textContent).toContain("0 kB of 5.0 GB"),
    );
    expect(calls).toContain("DELETE /api/cache");
  });
});
