#version 300 es
precision highp float;
precision highp sampler2D;
// Hole overlay: hatch on what the generator will have to invent (red, 45 degrees) and on what lies outside the
// photo (blue, -45 degrees, sparser). Not by colour alone: angle and density differ. Lines carry a white halo and
// a thin dark outline so they read on light and dark photos. Pattern size is in CSS pixels (uDpr).
uniform sampler2D uCover;   // eroded coverage: R = coverage, G = inside the original frame
uniform vec2 uCoverSize;    // size of that texture in texels
uniform float uDpr;
uniform bool uFlat;         // debug: flat class colours (red invented, blue outside), no hatch, for mask tests
in vec2 vTex;
out vec4 outColor;

float invented(vec2 uv, vec2 off) {
  // dilate the invented region by taking the MIN of the (eroded) coverage around the pixel
  return 1.0 - smoothstep(0.35, 0.65, texture(uCover, uv + off / uCoverSize).r);
}

void main() {
  vec2 uv = vTex;
  float m = 0.0;
  // 3x3 taps at one texel: grow the region by about one texel (the server dilates by 3 px)
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++)
      m = max(m, invented(uv, vec2(float(dx), float(dy))));
  if (m < 0.01) discard;
  bool outside = texture(uCover, uv).g < 0.5;
  if (uFlat) {
    if (m < 0.5) discard;
    outColor = outside ? vec4(0.0, 0.0, 1.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);
    return;
  }
  vec2 p = gl_FragCoord.xy / uDpr;
  float spacing = outside ? 14.0 : 9.0;
  float s = outside ? (p.x - p.y) : (p.x + p.y);
  float d = abs(fract(s / spacing) - 0.5) * spacing;            // distance from the line centre, CSS px
  float core = 1.0 - smoothstep(0.9, 1.5, d);
  float halo = 1.0 - smoothstep(1.7, 2.6, d);
  vec3 hue = outside ? vec3(0.20, 0.45, 0.95) : vec3(0.93, 0.22, 0.22);
  // soft outline of the region: darker band where the mask is partial
  float edge = smoothstep(0.0, 0.25, m) * (1.0 - smoothstep(0.75, 1.0, m));
  vec3 rgb = mix(vec3(0.0), vec3(1.0), halo);                     // dark outer ring, white halo
  rgb = mix(rgb, hue, core);
  float a = max(halo * 0.85, 0.10) * m;                           // faint tint between the lines
  a = max(a, edge * 0.55);
  outColor = vec4(rgb * a, a);                                    // premultiplied
}
