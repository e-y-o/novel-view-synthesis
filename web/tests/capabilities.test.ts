import { describe, expect, it } from "vitest";
import { isSoftwareRenderer, readCapabilities } from "../src/gl/capabilities";

describe("isSoftwareRenderer", () => {
  const software = [
    "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)",
    "llvmpipe (LLVM 15.0.7, 256 bits)",
    "Mesa Software Rasterizer",
    "ANGLE (Microsoft, Microsoft Basic Render Driver (0x0000008C) Direct3D11 vs_5_0 ps_5_0, D3D11)",
  ];
  const hardware = [
    "ANGLE (NVIDIA, NVIDIA GeForce RTX 5070 Ti (0x00002C05) Direct3D11 vs_5_0 ps_5_0, D3D11)",
    "ANGLE (Apple, ANGLE Metal Renderer: Apple M2, Unspecified Version)",
    "Apple GPU",
    "",
    "WebKit WebGL",
  ];
  it.each(software)("flags %s", (r) => expect(isSoftwareRenderer(r)).toBe(true));
  it.each(hardware)("does not flag %s", (r) => expect(isSoftwareRenderer(r)).toBe(false));
  it("treats null and undefined as unknown", () => {
    expect(isSoftwareRenderer(null)).toBe(false);
    expect(isSoftwareRenderer(undefined)).toBe(false);
  });
});

describe("readCapabilities", () => {
  it("survives a context that blocks the renderer query", () => {
    const gl = {
      RENDERER: 1,
      VENDOR: 2,
      MAX_TEXTURE_SIZE: 3,
      getExtension: () => null,
      getParameter: (p: number) => (p === 3 ? 8192 : "Mesa llvmpipe"),
    } as unknown as WebGL2RenderingContext;
    const c = readCapabilities(gl);
    expect(c.software).toBe(true);
    expect(c.maxTextureSize).toBe(8192);
    expect(c.timerQuery).toBe(false);
  });
});
