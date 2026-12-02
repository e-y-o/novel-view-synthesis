#version 300 es
precision highp float;
precision highp sampler2D;

uniform sampler2D uColor;
uniform sampler2D uSky;     // R8, 255 = sky
uniform bool uShowSky;
uniform int uPass;          // 0: opaque quads (alpha = 1); 1: feathered quads (0 < alpha < 1), blended; 2: layer L1
in vec2 vUv;
flat in float vAlpha;
in float vFade;
uniform float uGrain;       // L1 grain, rms in 1/255 levels (0 = off)
uniform bool uCover;        // coverage mode (hole overlay): write alpha / inside-frame flags instead of colour
uniform vec2 uImg;
uniform vec2 uPad;
uniform vec2 uFrame;
out vec4 outColor;

void main() {
  if (uCover) {
    if (uPass == 2) {                                          // L1: is this the original frame or the pad?
      vec2 px = vUv * uImg;
      bool inside = all(greaterThanEqual(px, uPad)) && all(lessThan(px, uPad + uFrame));
      outColor = vec4(0.0, inside ? 1.0 : 0.0, 0.0, 0.0);
      return;
    }
    if (vAlpha <= 0.002) discard;
    if (!uShowSky && texture(uSky, vUv).r > 0.5) discard;
    if (uPass == 0) {
      if (vAlpha < 0.998) discard;
      outColor = vec4(1.0, 0.0, 0.0, 0.0);
    } else {
      if (vAlpha >= 0.998) discard;
      outColor = vec4(vAlpha, 0.0, 0.0, 0.0);
    }
    return;
  }
  if (uPass == 2) {                                            // background layer: always drawn, premultiplied
    vec3 c = texture(uColor, vUv).rgb;
    if (uGrain > 0.0) {
      // static noise tied to the L1 texel grid, so it moves with the geometry and never shimmers
      vec2 q = floor(vUv * uImg);
      float h = fract(sin(dot(q, vec2(12.9898, 78.233))) * 43758.5453);
      c += (h - 0.5) * 3.4641 * uGrain / 255.0;       // uniform noise of unit variance is (h - 0.5) * sqrt(12)
    }
    outColor = vec4(c * vFade, vFade);
    return;
  }
  if (vAlpha <= 0.002) discard;                                // cut: nothing to draw
  if (!uShowSky && texture(uSky, vUv).r > 0.5) discard;        // sky hidden: the background colour shows
  vec3 rgb = texture(uColor, vUv).rgb;
  if (uPass == 0) {
    if (vAlpha < 0.998) discard;                               // handled by the feather pass
    outColor = vec4(rgb, 1.0);
  } else {
    if (vAlpha >= 0.998) discard;                              // already drawn opaque
    outColor = vec4(rgb * vAlpha, vAlpha);                     // premultiplied: ONE, ONE_MINUS_SRC_ALPHA
  }
}
