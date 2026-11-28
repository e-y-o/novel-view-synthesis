/** What the WebGL context can do, and whether it is rendering on the CPU (software GL). */

const SOFTWARE = /swiftshader|llvmpipe|softpipe|software|basic render/i;

/** True for renderer strings that name a CPU rasteriser. Unknown or empty strings are not flagged. */
export function isSoftwareRenderer(renderer: string | null | undefined): boolean {
  return !!renderer && SOFTWARE.test(renderer);
}

export interface GlCapabilities {
  renderer: string;
  vendor: string;
  software: boolean;
  maxTextureSize: number;
  colorBufferFloat: boolean;
  timerQuery: boolean;
  /** `R16F` texture upload and `texelFetch` sampling were exercised by the renderer itself. */
  r16f: boolean;
}

/** Read the capability summary from a live context. Never throws. */
export function readCapabilities(gl: WebGL2RenderingContext, r16f = true): GlCapabilities {
  let renderer = "";
  let vendor = "";
  try {
    const info = gl.getExtension("WEBGL_debug_renderer_info");
    if (info) {
      renderer = String(gl.getParameter(info.UNMASKED_RENDERER_WEBGL) ?? "");
      vendor = String(gl.getParameter(info.UNMASKED_VENDOR_WEBGL) ?? "");
    } else {
      renderer = String(gl.getParameter(gl.RENDERER) ?? "");
      vendor = String(gl.getParameter(gl.VENDOR) ?? "");
    }
  } catch {
    /* some privacy modes block the query */
  }
  return {
    renderer,
    vendor,
    software: isSoftwareRenderer(renderer),
    maxTextureSize: Number(gl.getParameter(gl.MAX_TEXTURE_SIZE) ?? 0),
    colorBufferFloat: !!gl.getExtension("EXT_color_buffer_float"),
    timerQuery: !!gl.getExtension("EXT_disjoint_timer_query_webgl2"),
    r16f,
  };
}
