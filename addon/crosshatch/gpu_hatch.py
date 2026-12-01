"""The hatching on the GPU, for instant redraws in Blender's interface. Draws the same steps as hatch.hatch,
from the same Prepared inputs and Scaled numbers. The gpu module is off in background mode, where
hatch.hatch is used instead."""

import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import hatch

# Parameters, as vec4s in a uniform buffer.
PARAMS = 10

HEADER = """
#define INK 0.067
#define PAPER %(paper).6f
#define LINE_CUT %(cut).6f
#define LW P.v[0].x
#define WIDTH_BY_LIGHT (P.v[0].y > 0.5)
#define COLOR_CODE (P.v[0].z > 0.5)
#define NOISE P.v[0].w
#define EDGE P.v[1].x
#define FEATHER P.v[1].y
#define BLACK_ON (P.v[1].z > 0.5)
#define DOT P.v[1].w
#define FILL P.v[2].x
#define TONE_GAIN P.v[2].y
#define UNDERLAY P.v[2].z
#define OUTER_W P.v[3].x
#define INNER P.v[3].y
#define INNER_FAR P.v[3].z
#define RADIUS int(P.v[3].w)
#define Z0 P.v[4].x
#define Z1 P.v[4].y
#define SPAN P.v[4].z
#define ORTHO (P.v[4].w > 0.5)

// tex0: depth (0 on the background), tone, coverage, pure normal. tex1: unit normal, object ID.
float tol(float z) { return 27.5 * (ORTHO ? SPAN : SPAN * z); }

// Whether pixel t takes ink from the outline of the object at source pixel q. Same rule as
// hatch._takes_outline.
bool takes_outline(float t_id, float t_z, float t_cov, float q_id, float q_z) {
  if (t_id != q_id) return t_z == 0.0 || t_z >= q_z - tol(q_z);
  return t_cov < 0.999;
}
""" % {'paper': hatch.PAPER, 'cut': hatch.LINE_CUT}

# Pass 1: inner line widths and outline sources. Same rules as hatch.edges.
EDGES = HEADER + """
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(tex0, 0);
  vec4 t0 = texelFetch(tex0, px, 0);
  vec4 t1 = texelFetch(tex1, px, 0);
  float z = t0.r, id = t1.w;
  bool solid = z > 0.0 && t0.b > 0.99;
  float order = dot(t1.xyz, vec3(0.31, 0.53, 0.79));
  float span = ORTHO ? SPAN : SPAN * z;
  bool inner = false, source = false;
  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      if (dx == 0 && dy == 0) continue;
      ivec2 q = clamp(px + ivec2(dx, dy), ivec2(0), size - 1);
      vec4 q0 = texelFetch(tex0, q, 0);
      vec4 q1 = texelFetch(tex1, q, 0);
      float d = length(vec2(dx, dy));
      bool jump = abs(z - q0.r) > (6.9 + 20.6 * d) * span;
      bool same = solid && q0.r > 0.0 && q0.b > 0.99 && id == q1.w;
      if (d < 1.5) {
        if (same && jump && z > q0.r) inner = true;
        if (id != 0.0 && id != q1.w && (q1.w == 0.0 || q0.r > z)) source = true;
      }
      float q_order = dot(q1.xyz, vec3(0.31, 0.53, 0.79));
      if (same && !jump && t0.a > 0.5 && q0.a > 0.5 && dot(t1.xyz, q1.xyz) < 0.9 &&
          (order > q_order || (order == q_order && z > q0.r))) inner = true;
    }
  }
  float w = 0.0;
  if (inner) {
    float raw = mix(INNER, INNER_FAR, clamp((z - Z0) / max(Z1 - Z0, 1e-6), 0.0, 1.0));
    w = raw > 0.0 ? max(floor(raw + 0.5), 1.0) : 0.0;
  }
  FragColor = vec4(w, source && OUTER_W > 0.0 ? 1.0 : 0.0, 0.0, 0.0);
}
"""

# Pass 2: along each row, the nearest outline source this row pixel would take ink from, and the nearest
# inner line pixel, scored by reach less distance. Same rules as the row loop in hatch.outlines.
ROWS = HEADER + """
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(tex0, 0);
  vec4 m0 = texelFetch(tex0, px, 0);
  float m_id = texelFetch(tex1, px, 0).w;
  float best_o = -1e9, dx_o = 0.0, best_i = -1e9, dx_i = 0.0;
  for (int dx = -RADIUS; dx <= RADIUS; dx++) {
    ivec2 q = ivec2(clamp(px.x + dx, 0, size.x - 1), px.y);
    vec4 q0 = texelFetch(tex0, q, 0);
    vec4 e = texelFetch(texE, q, 0);
    float score = q0.b - abs(float(dx));
    if (e.g > 0.5 && score > best_o && takes_outline(m_id, m0.r, m0.b, texelFetch(tex1, q, 0).w, q0.r)) {
      best_o = score; dx_o = float(dx);
    }
    score = e.r - abs(float(dx));
    if (e.r > 0.0 && score > best_i) { best_i = score; dx_i = float(dx); }
  }
  FragColor = vec4(dx_o, best_o > -1e8 ? 1.0 : 0.0, dx_i, best_i > -1e8 ? 1.0 : 0.0);
}
"""

# Pass 3: outline and inner line coverage, combining each row's choice down the column.
LINES = HEADER + """
vec2 outlines(ivec2 px, ivec2 size, vec4 t0) {
  if (RADIUS <= 0) return vec2(0.0);
  float z = t0.r, id = texelFetch(tex1, px, 0).w;
  float out_a = 0.0, in_a = 0.0;
  for (int dy = -RADIUS; dy <= RADIUS; dy++) {
    int y = clamp(px.y + dy, 0, size.y - 1);
    vec4 row = texelFetch(texR, ivec2(px.x, y), 0);
    if (row.y > 0.5) {
      ivec2 q = ivec2(clamp(px.x + int(row.x), 0, size.x - 1), y);
      vec4 q0 = texelFetch(tex0, q, 0);
      float q_id = texelFetch(tex1, q, 0).w;
      if (takes_outline(id, z, t0.b, q_id, q0.r)) {
        float d = length(vec2(row.x, float(dy)));
        float a = clamp(OUTER_W + q0.b - d, 0.0, 1.0) * (id == q_id ? 1.0 - t0.b : 1.0);
        out_a = max(out_a, a);
      }
    }
    if (row.w > 0.5) {
      ivec2 q = ivec2(clamp(px.x + int(row.z), 0, size.x - 1), y);
      float zq = texelFetch(tex0, q, 0).r;
      // Lines spread over the edge's own surface and farther ones, never onto a nearer surface.
      if (z == 0.0 || z >= zq - tol(zq)) {
        float d = length(vec2(row.z, float(dy)));
        in_a = max(in_a, clamp(texelFetch(texE, q, 0).r - d, 0.0, 1.0));
      }
    }
  }
  return vec2(out_a, in_a);
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(tex0, 0);
  FragColor = vec4(outlines(px, size, texelFetch(tex0, px, 0)), 0.0, 0.0);
}
"""

# Pass 4: the hatching, then the lines over it.
FRAGMENT = HEADER + """
float rand3(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
float vnoise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(rand3(i), rand3(i + vec3(1, 0, 0)), f.x),
                 mix(rand3(i + vec3(0, 1, 0)), rand3(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(rand3(i + vec3(0, 0, 1)), rand3(i + vec3(1, 0, 1)), f.x),
                 mix(rand3(i + vec3(0, 1, 1)), rand3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

vec3 grid_color(int i) {
  if (i == 0) return vec3(0.839, 0.157, 0.157);
  if (i == 1) return vec3(0.122, 0.435, 0.820);
  return vec3(0.165, 0.616, 0.247);
}

float grid_line(vec2 s, vec2 n, float fw, float width, float fade, float gi, out float tone) {
  float f = fw * dot(s, n);
  float idx = floor(f + 0.5);
  float along = fw * dot(s, vec2(-n.y, n.x));
  float wobble = 0.0, lighten = 0.0;
  if (NOISE > 0.0) {
    wobble = (vnoise(vec3(along * 0.35, 0.0, gi * 3.1)) * 2.0 - 1.0) * 0.12 * NOISE;
    lighten = NOISE * rand3(vec3(idx, gi, 1.7));
  }
  float shift = lighten * 0.03 * 0.9 * LW;
  float t = 1.0, w = width, w_avg = width;
  if (fade > 0.0) {
    t = smoothstep(fade + shift, 2.0 * fade + shift, width);
    w = width * t;
    w_avg = width * smoothstep(fade, 2.0 * fade, width);
  }
  float d = abs(f + wobble - idx) / fw;
  float present = 1.0;
  if (NOISE > 0.0 && fade > 0.0) {
    float cell = 3.0 * DOT;
    float a = along / fw / cell + rand3(vec3(idx, gi, 4.3)) * 17.0;
    present = step(rand3(vec3(idx, floor(a), gi + 9.1)), 1.0 + (t - 1.0) * NOISE);
    float half_len = 0.6 * cell * (1.0 + (smoothstep(0.25, 0.95, t) - 1.0) * NOISE);
    d = length(vec2(max(abs(fract(a) - 0.5) * cell - half_len, 0.0), d));
    float dot_w = clamp(width, 0.6 * DOT, DOT) * smoothstep(0.0, 0.15, t) * (1.0 - smoothstep(0.6, 1.0, t));
    w = max(w, NOISE * dot_w);
  }
  float hw = 0.5 * w;
  float line = present * clamp(min(hw, d + 0.5) - max(-hw, d - 0.5), 0.0, 1.0);
  tone = min(w_avg * fw, 1.0);
  return mix(line, tone, smoothstep(0.12, 0.3, fw));
}

float stipple(vec2 s, float amount, float layer) {
  float turn = 0.6 + layer * 1.1;
  float freq = (1.0 + 0.23 * layer) / (1.6 * DOT);
  vec2 q = vec2(cos(turn) * s.x + sin(turn) * s.y, -sin(turn) * s.x + cos(turn) * s.y) * freq;
  vec2 base = floor(q);
  float cov = 0.0;
  for (int oy = -1; oy <= 1; oy++) {
    for (int ox = -1; ox <= 1; ox++) {
      vec2 c = base + vec2(ox, oy);
      vec2 centre = c + 0.2 + 0.6 * vec2(rand3(vec3(c, layer + 3.7)), rand3(vec3(c, layer + 8.3)));
      float r = 0.5 * DOT * (0.7 + 0.5 * rand3(vec3(c, layer + 5.9)));
      float hit = step(rand3(vec3(c, layer + 0.5)), amount);
      cov = max(cov, hit * clamp(r - length(q - centre) / freq + 0.5, 0.0, 1.0));
    }
  }
  return cov;
}

// Inner line coverage blurred by [1 2 1]², as hatch._soften does.
float soft_lines(ivec2 c, ivec2 size) {
  float b = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      float w = (dx == 0 ? 2.0 : 1.0) * (dy == 0 ? 2.0 : 1.0);
      b += w * texelFetch(texL, clamp(c + ivec2(dx, dy), ivec2(0), size - 1), 0).g;
    }
  }
  return b / 16.0;
}

// Inner lines with their stair steps blurred away, cut back to solid ink. Same as hatch.smooth_lines; the
// slope is taken toward the next column and the row below, as numpy's forward differences do.
float smooth_lines(ivec2 px, ivec2 size) {
  float b = soft_lines(px, size);
  float slope = abs(soft_lines(min(px + ivec2(1, 0), size - 1), size) - b) +
                abs(soft_lines(max(px - ivec2(0, 1), ivec2(0)), size) - b);
  return clamp((b - LINE_CUT) / max(slope, 1e-5) + 0.5, 0.0, 1.0);
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 size = textureSize(tex0, 0);
  vec2 s = gl_FragCoord.xy - 0.5 * vec2(size);
  vec4 t0 = texelFetch(tex0, px, 0);
  bool inside = t0.r > 0.0;
  vec3 under = texelFetch(tex2, px, 0).rgb;
  float light = FILL + (1.0 - FILL) * clamp(t0.g * TONE_GAIN, 0.0, 1.0);
  float width = WIDTH_BY_LIGHT ? LW * (0.1 + 0.9 * (1.0 - light)) : LW;
  vec3 col = mix(vec3(1.0), under, UNDERLAY);
  float bare = 1.0;
  for (int i = 0; i < 3; i++) {
    vec4 g = P.v[5 + i];
    if (P.v[8][i] < 0.5) continue;
    float tone;
    float line = grid_line(s, g.xy, g.z, width, g.w, float(i), tone);
    col = mix(col, COLOR_CODE ? grid_color(i) : vec3(INK), line);
    bare *= 1.0 - tone;
  }
  float dark = 1.0 - bare;
  float dark_w = fwidth(dark);
  // Antialiased over one pixel, however slowly the tone changes, so there is no grey band.
  if (BLACK_ON) col = mix(col, vec3(INK), clamp((dark - EDGE) / max(dark_w, 1e-5) + 0.5, 0.0, 1.0));
  if (FEATHER > 0.0 && inside) {
    float near = smoothstep(EDGE * (1.0 - FEATHER), EDGE, dark);
    float amount = near * near;
    if (amount > 0.0) col = mix(col, vec3(INK), max(stipple(s, amount, 0.0), stipple(s, amount * 0.7, 1.0)));
  }
  if (!inside) col = mix(vec3(PAPER), under, UNDERLAY);
  float lines = max(texelFetch(texL, px, 0).r, smooth_lines(px, size));
  col = mix(col, vec3(INK), lines);
  FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# Each pass's source and the textures it reads.
PASSES = {'edges': (EDGES, ("tex0", "tex1")), 'rows': (ROWS, ("tex0", "tex1", "texE")),
          'lines': (LINES, ("tex0", "tex1", "texE", "texR")), 'final': (FRAGMENT, ("tex0", "tex2", "texL"))}
_shaders = {}


def shader(name):
    if name not in _shaders:
        source, samplers = PASSES[name]
        iface = gpu.types.GPUStageInterfaceInfo(f"crosshatch_{name}_iface")
        iface.smooth('VEC2', "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.typedef_source(f"struct CrosshatchParams {{ vec4 v[{PARAMS}]; }};")
        info.uniform_buf(0, "CrosshatchParams", "P")
        for slot, sampler in enumerate(samplers):
            info.sampler(slot, 'FLOAT_2D', sampler)
        info.vertex_in(0, 'VEC2', "pos")
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', "FragColor")
        info.vertex_source("void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }")
        info.fragment_source(source)
        _shaders[name] = gpu.shader.create_from_info(info)
    return _shaders[name]


def _texture(rgba):
    """An RGBA32F texture from (H, W, 4) values, top row first."""
    h, w = rgba.shape[:2]
    data = np.ascontiguousarray(rgba[::-1], np.float32).ravel()
    return gpu.types.GPUTexture((w, h), format='RGBA32F', data=gpu.types.Buffer('FLOAT', data.size, data))


class Renderer:
    """Holds one render's passes on the GPU and redraws the hatching from them."""

    def __init__(self, frame):
        self.frame = frame
        h, w = frame.depth.shape
        self.size = (w, h)
        self.prep = None
        self.tex0 = None
        under = np.zeros((h, w, 4), np.float32)
        if frame.display is not None:
            under[..., :3] = frame.display
        self.tex2 = _texture(under)
        self.offscreen = gpu.types.GPUOffScreen(w, h, format='RGBA8')
        self.edges = gpu.types.GPUOffScreen(w, h, format='RGBA32F')
        self.rows = gpu.types.GPUOffScreen(w, h, format='RGBA32F')
        self.lines = gpu.types.GPUOffScreen(w, h, format='RGBA32F')
        self.batch = batch_for_shader(shader('final'), 'TRI_FAN', {"pos": ((-1, -1), (1, -1), (1, 1), (-1, 1))})
        # Kept here: a buffer freed before the draw runs reads as zeros.
        self.ubo = gpu.types.GPUUniformBuf(np.zeros((PARAMS, 4), np.float32).tobytes())
        # Readback lands straight in this array. Reading a gpu Buffer through numpy instead scrambles it:
        # Blender reports its strides in the wrong order.
        self.pixels = np.zeros(w * h * 4, np.uint8)
        self.pixels_buf = gpu.types.Buffer('UBYTE', self.pixels.size, self.pixels)

    def _prepare(self, s):
        if self.prep is not None and self.prep.key == hatch.prepare_key(s):
            return
        p = self.prep = hatch.prepare(self.frame, s)
        self.tex0 = _texture(np.stack([p.depth, p.tone, p.coverage, p.pure.astype(np.float32)], -1))
        self.tex1 = _texture(np.concatenate([p.normal, p.ids[..., None]], -1))

    def _params(self, s):
        sc = hatch.scaled(self.size[1], s)
        fr = self.frame
        v = np.zeros((PARAMS, 4), np.float32)
        v[0] = (sc.lw, s.width_by_light, s.color_code, s.noise)
        v[1] = (sc.edge, s.feather, s.black < 1, sc.dot)
        v[2] = (s.fill, sc.tone_gain, s.underlay if fr.display is not None else 0.0, 0.0)
        v[3] = (sc.outer, sc.inner, sc.inner_far, sc.radius)
        v[4] = (self.prep.z0, self.prep.z1, fr.span, fr.ortho)
        for i, (on, nx, ny, fw, fade) in enumerate(sc.grids):
            v[5 + i] = (nx, ny, fw, fade)
            v[8][i] = on
        self.ubo.update(v.tobytes())

    def _pass(self, name, target, textures):
        sh = shader(name)
        with target.bind():
            sh.bind()
            sh.uniform_block("P", self.ubo)
            for sampler, tex in textures.items():
                sh.uniform_sampler(sampler, tex)
            gpu.state.blend_set('NONE')
            self.batch.draw(sh)
            if target is self.offscreen:
                w, h = self.size
                gpu.state.active_framebuffer_get().read_color(0, 0, w, h, 4, 0, 'UBYTE', data=self.pixels_buf)

    def render(self, s):
        """The hatched image as Blender stores pixels: (H, W, 4) floats, bottom row first."""
        self._prepare(s)
        self._params(s)
        texE, texR = self.edges.texture_color, self.rows.texture_color
        self._pass('edges', self.edges, {"tex0": self.tex0, "tex1": self.tex1})
        self._pass('rows', self.rows, {"tex0": self.tex0, "tex1": self.tex1, "texE": texE})
        self._pass('lines', self.lines, {"tex0": self.tex0, "tex1": self.tex1, "texE": texE, "texR": texR})
        self._pass('final', self.offscreen, {"tex0": self.tex0, "tex2": self.tex2, "texL": self.lines.texture_color})
        w, h = self.size
        return (self.pixels.astype(np.float32) * (1 / 255)).reshape(h, w, 4)
