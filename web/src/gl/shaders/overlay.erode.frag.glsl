#version 300 es
precision highp float;
precision highp sampler2D;
// Speck removal: the "invented" region is where coverage is low, so a 3x3 MAX of the coverage erodes it.
// R = max coverage, G = inside-frame flag taken from the centre texel region (max too: ties go to the frame).
uniform sampler2D uCoverage;
in vec2 vTex;
out vec4 outColor;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  ivec2 sz = textureSize(uCoverage, 0);
  float cov = 0.0;
  float inside = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec4 t = texelFetch(uCoverage, clamp(c + ivec2(dx, dy), ivec2(0), sz - 1), 0);
      cov = max(cov, t.r);
      inside = max(inside, t.g);
    }
  }
  outColor = vec4(cov, inside, 0.0, 1.0);
}
