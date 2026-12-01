"""Projected hatching from render passes: docs/index.html's shaders ported to numpy.

Arrays run top row first, as in EXR files. Nothing here imports bpy, so it runs anywhere numpy does.
"""

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

INK = 0.067
PAPER = 0xfa / 255
# Sizes in the settings are for an image this tall; other sizes look the same, scaled.
REF_HEIGHT = 1080
# Lines per pixel per unit of density at that height: the web page's spacing on a 1800-pixel-tall screen.
LINES_PER_PIXEL = 2 * math.tan(math.radians(20)) * 3.6 / 1800
GRID_COLORS = [(0.839, 0.157, 0.157), (0.122, 0.435, 0.820), (0.165, 0.616, 0.247)]


@dataclass
class Grid:
    on: bool = True
    direction: float = 0.0
    density: float = 80.0
    fade: float = 1.0


def default_grids():
    return [Grid(True, 194, 100, 1.55), Grid(True, 261, 70, 1.2), Grid(True, 303, 82.5, 0.85)]


@dataclass
class Settings:
    grids: list = field(default_factory=default_grids)
    line_width: float = 4.8
    width_by_light: bool = True
    color_code: bool = False
    black: float = 0.84
    feather: float = 0.86
    dot: float = 3.3
    noise: float = 0.95
    outer: float = 6.2
    inner: float = 0.7
    inner_far: float = 0.5
    tone_source: str = 'LIGHT'  # 'LIGHT': diffuse light passes; 'IMAGE': brightness of the render
    exposure: float = 0.0       # stops, applied to the light passes
    smooth: float = 1.5         # pixels of blur on the tone, to hide render noise
    fill: float = 0.28
    underlay: float = 0.0       # how much of the render shows under the ink
    scale: float = 1.0          # multiplies every pixel size


@dataclass
class Frame:
    depth: np.ndarray            # (H, W) distance from the camera
    normal: np.ndarray           # (H, W, 3)
    far: float = 1e9             # depth at and beyond which nothing was hit (the camera's clip end)
    ids: np.ndarray = None       # (H, W) each pixel's main object, from Cryptomatte; 0 where none
    id_coverage: np.ndarray = None  # (H, W) the share of each pixel that object covers
    light: np.ndarray = None     # (H, W) linear diffuse light
    display: np.ndarray = None   # (H, W, 3) the render as shown on screen, 0..1
    span: float = 0.001          # size of one pixel at depth 1 (perspective) or anywhere (orthographic)
    ortho: bool = False


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fract(x):
    return x - np.floor(x)


def rand(x, y, z):
    """Hash to 0..1 from multiplies and fractions only, so the GPU and numpy agree. A sine hash, as the web
    page uses, does not: the GPU's sine is coarse for the large angles it takes."""
    k, c = np.float32(0.1031), np.float32(31.32)
    px, py, pz = (fract(np.asarray(v, np.float32) * k) for v in (x, y, z))
    d = px * (pz + c) + py * (py + c) + pz * (px + c)
    return fract((px + d + py + d) * (pz + d))


def vnoise(x, y, z):
    ix, iy, iz = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = (smoothstep(0.0, 1.0, v - i) for v, i in ((x, ix), (y, iy), (z, iz)))
    lerp = lambda a, b, t: a + (b - a) * t
    c = lambda dx, dy, dz: rand(ix + dx, iy + dy, iz + dz)
    return lerp(lerp(lerp(c(0, 0, 0), c(1, 0, 0), fx), lerp(c(0, 1, 0), c(1, 1, 0), fx), fy),
                lerp(lerp(c(0, 0, 1), c(1, 0, 1), fx), lerp(c(0, 1, 1), c(1, 1, 1), fx), fy), fz)


def fwidth(a):
    return (np.abs(np.diff(a, axis=1, append=a[:, -1:])) + np.abs(np.diff(a, axis=0, append=a[-1:, :])))


def blur(a, sigma):
    """Gaussian blur approximated by three box blurs, so the cost does not grow with sigma."""
    if sigma <= 0.3:
        return a
    ideal = math.sqrt(12 * sigma * sigma / 3 + 1)
    lo = int(ideal) - (1 - int(ideal) % 2)
    m = round((12 * sigma * sigma - 3 * lo * lo - 12 * lo - 9) / (-4 * lo - 4))
    for i in range(3):
        r = ((lo if i < m else lo + 2) - 1) // 2
        if r <= 0:
            continue
        for axis in (0, 1):
            c = np.cumsum(np.pad(a, [(r + 1, r) if ax == axis else (0, 0) for ax in (0, 1)], mode='edge'),
                          axis=axis, dtype=np.float64)
            hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
            low = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
            a = ((hi - low) / (2 * r + 1)).astype(np.float32)
    return a


def luminance(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def grid_line(X, Y, n, fw, width, fade, gi, s, lw, dot):
    """Ink coverage of one grid and its average tone. fw is lines per pixel."""
    f = fw * (X * n[0] + Y * n[1])
    idx = np.floor(f + 0.5)
    along = fw * (Y * n[0] - X * n[1])
    if s.noise > 0:
        # Noise depends only on position along the lines, so every line in this layer bends identically.
        wobble = (vnoise(along * 0.35, 0.0, gi * 3.1) * 2.0 - 1.0) * 0.12 * s.noise
        lighten = s.noise * rand(idx, gi, 1.7)
    else:
        wobble = lighten = 0.0
    shift = lighten * 0.03 * 0.9 * lw
    if fade > 0:
        t = smoothstep(fade + shift, 2 * fade + shift, width)
        w = width * t
        w_avg = width * smoothstep(fade, 2 * fade, width)
    else:
        w = w_avg = width
    d = np.abs(f + wobble - idx) / fw
    present = 1.0
    if s.noise > 0 and fade > 0:
        # Stippled taper: where a line thins toward the light it breaks into dashes, then dots.
        cell = 3.0 * dot
        a = along / fw / cell + rand(idx, gi, 4.3) * 17.0
        present = (1.0 + (t - 1.0) * s.noise >= rand(idx, np.floor(a), gi + 9.1)).astype(np.float32)
        half = 0.6 * cell * (1.0 + (smoothstep(0.25, 0.95, t) - 1.0) * s.noise)
        d = np.hypot(np.maximum(np.abs(fract(a) - 0.5) * cell - half, 0.0), d)
        dot_w = np.clip(width, 0.6 * dot, dot) * smoothstep(0.0, 0.15, t) * (1.0 - smoothstep(0.6, 1.0, t))
        w = np.maximum(w, s.noise * dot_w)
    hw = 0.5 * w
    line = present * np.clip(np.minimum(hw, d + 0.5) - np.maximum(-hw, d - 0.5), 0.0, 1.0)
    tone = np.minimum(w_avg * fw, 1.0)
    # As lines near pixel spacing, blend to their average coverage instead of aliasing into moire.
    blend = float(smoothstep(0.12, 0.3, fw))
    return line + (tone - line) * blend, tone


def stipple(X, Y, amount, layer, dot):
    """Dots on a jittered grid; amount, 0..1, is the share of cells holding a dot."""
    turn = 0.6 + layer * 1.1
    freq = (1.0 + 0.23 * layer) / (1.6 * dot)
    qx = (math.cos(turn) * X + math.sin(turn) * Y) * freq
    qy = (-math.sin(turn) * X + math.cos(turn) * Y) * freq
    px_per_cell = 1.0 / freq
    bx, by = np.floor(qx), np.floor(qy)
    cov = np.zeros_like(qx)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            cx, cy = bx + ox, by + oy
            ex = cx + 0.2 + 0.6 * rand(cx, cy, layer + 3.7)
            ey = cy + 0.2 + 0.6 * rand(cx, cy, layer + 8.3)
            r = 0.5 * dot * (0.7 + 0.5 * rand(cx, cy, layer + 5.9))
            hit = amount >= rand(cx, cy, layer + 0.5)
            cov = np.maximum(cov, hit * np.clip(r - np.hypot(qx - ex, qy - ey) * px_per_cell + 0.5, 0.0, 1.0))
    return cov


@dataclass
class Prepared:
    """What both renderers read per pixel. Depends on the render and on Prepared.key's settings."""
    key: tuple
    inside: np.ndarray    # (H, W) bool: the scene, not the background
    depth: np.ndarray     # (H, W), 0 on the background
    normal: np.ndarray    # (H, W, 3), unit length or zero
    coverage: np.ndarray  # (H, W) share of each pixel the scene covers, 0 on the background
    pure: np.ndarray      # (H, W) bool: the normal is one surface's, not Cycles' blend of several
    ids: np.ndarray       # (H, W) each pixel's object; 0 for none. One object for the whole scene without Cryptomatte
    tone: np.ndarray      # (H, W) smoothed brightness, before exposure
    z0: float             # nearest and farthest depth of the scene
    z1: float


def prepare_key(s):
    return (s.tone_source, round(s.smooth * s.scale, 4))


def _soften(mask):
    """A 3×3 [1 2 1] blur, which turns a mask's staircase edges into partial coverage."""
    a = np.pad(mask.astype(np.float32), 1, mode='edge')
    a = (a[:-2] + 2 * a[1:-1] + a[2:]) / 4
    return (a[:, :-2] + 2 * a[:, 1:-1] + a[:, 2:]) / 4


def prepare(fr, s):
    H = fr.depth.shape[0]
    # Background: depth at the clip end (EEVEE stores it only roughly) or no normal at all. A short normal is
    # not enough, since Cycles blends normals at object edges.
    inside = (fr.depth < fr.far * 0.98) & (np.abs(fr.normal).sum(-1) > 1e-6)
    if s.tone_source == 'IMAGE' and fr.display is not None:
        lum = luminance(fr.display)
    elif fr.light is not None:
        lum = fr.light
    elif fr.display is not None:
        lum = luminance(fr.display)  # no light pass, so the render's brightness stands in
    else:
        raise ValueError("No light pass: enable Diffuse Direct, or set the tone source to Image")
    length = np.linalg.norm(fr.normal, axis=-1)
    # Cycles averages the background's zero normal into silhouette pixels, so a normal's length there is the
    # share of the pixel the scene covers. EEVEE does not, so its mask is softened instead.
    near_bg = np.zeros_like(inside)
    pad = np.pad(~inside, 1, mode='edge')
    for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
        near_bg |= pad[dy:dy + inside.shape[0], dx:dx + inside.shape[1]]
    rim = inside & near_bg
    partial = rim.any() and float(((length[rim] > 0.05) & (length[rim] < 0.95)).mean()) > 0.2
    coverage = np.where(inside, np.clip(length, 0.0, 1.0) if partial else _soften(inside), 0.0).astype(np.float32)
    if fr.ids is not None:
        ids = np.where(fr.id_coverage > 0, fr.ids, 0.0).astype(np.float32)
        coverage = np.where(ids != 0, np.clip(fr.id_coverage, 0.0, 1.0), 0.0).astype(np.float32)
    else:
        ids = inside.astype(np.float32)
    depth = np.where(inside, fr.depth, 0.0).astype(np.float32)
    zin = depth[inside]
    z0, z1 = (float(zin.min()), float(zin.max())) if zin.size else (0.0, 1.0)
    return Prepared(key=prepare_key(s), inside=inside, depth=depth,
                    normal=(fr.normal / np.maximum(length, 1e-6)[..., None]).astype(np.float32),
                    coverage=coverage, pure=inside & (length > 0.95), ids=ids, tone=blur(lum.astype(np.float32), s.smooth * H / REF_HEIGHT * s.scale),
                    z0=z0, z1=z1)


@dataclass
class Scaled:
    """Settings turned into pixels for one image size. Both renderers draw from these numbers."""
    lw: float
    dot: float
    grids: list          # (on, nx, ny, lines per pixel, taper in pixels) per grid
    edge: float          # tone at the black edge
    outer: int           # outer outline width, whole pixels, 0 = off
    inner: float         # inner line widths before rounding, nearest and farthest
    inner_far: float
    radius: int          # pixels the outline search reaches
    tone_gain: float     # exposure, as a multiplier on the tone


MAX_RADIUS = 64


def ink_width(w):
    """Pen widths are whole pixels and at least one, so a line is solid ink, never a grey sliver."""
    return np.where(w > 0, np.maximum(np.floor(w + 0.5), 1.0), 0.0)


def scaled(height, s):
    ps = height / REF_HEIGHT * s.scale
    lw = s.line_width * ps
    grids, bare_min = [], 1.0  # bare_min: the lightest the darkest tone can be, every grid at full width
    for g in s.grids:
        fw = g.density * LINES_PER_PIXEL / ps
        r = math.radians(g.direction)
        grids.append((g.on, math.cos(r), math.sin(r), fw, g.fade * ps))
        if g.on:
            bare_min *= 1.0 - min(lw * fw, 1.0)
    outer = int(ink_width(np.float32(s.outer * ps)))
    inner, far = s.inner * ps, s.inner_far * ps
    reach = max(outer + 1 if outer else 0, int(ink_width(np.float32(max(inner, far)))))
    return Scaled(lw=lw, dot=s.dot * ps, grids=grids, edge=s.black * (1.0 - bare_min), outer=outer, inner=inner,
                  inner_far=far, radius=min(reach, MAX_RADIUS),
                  tone_gain=2.0 ** s.exposure if s.tone_source == 'LIGHT' else 1.0)


# Weights that order unit normals, so a crease's line always falls on the same one of its two sides.
NORMAL_ORDER = np.array([0.31, 0.53, 0.79], np.float32)
# Creases are found up to two pixels away, so they are still found where Cycles blends the pixel on the crease.
NEIGHBOURS = tuple((dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if dy or dx)


def _tol(fr, z):
    """How far apart in depth two neighbouring pixels must be to count as a jump, not one surface."""
    return 27.5 * (fr.span if fr.ortho else fr.span * z)


def edges(fr, prep, sc):
    """Per pixel: the pen width of an inner line starting here (0 for none), and whether an object's outline
    starts here. Lines sit on one side of their edge: inner lines on the farther surface at a depth jump and a
    fixed side at a crease; outlines on the object's own silhouette pixels, to spread outward from there.
    Creases are only looked for between pure normals: a blended one at a silhouette reads as a crease. Inner
    lines also skip pixels their object only partly covers: those are silhouettes, which outlines draw."""
    inside, z, n, pure, ids = prep.inside, prep.depth, prep.normal, prep.pure, prep.ids
    solid = inside & (prep.coverage > 0.99)
    H, W = inside.shape
    span = fr.span if fr.ortho else fr.span * z
    order = n @ NORMAL_ORDER
    pad = lambda a: np.pad(a, [(2, 2), (2, 2)] + [(0, 0)] * (a.ndim - 2), mode='edge')
    pz, pn, pin, po, pp, pid, psolid = pad(z), pad(n), pad(inside), pad(order), pad(pure), pad(ids), pad(solid)
    inner = np.zeros((H, W), bool)
    source = np.zeros((H, W), bool)
    for dy, dx in NEIGHBOURS:
        win = (slice(2 + dy, 2 + dy + H), slice(2 + dx, 2 + dx + W))
        qz, qo, qid = pz[win], po[win], pid[win]
        d = math.hypot(dx, dy)
        # Depth tolerance grows with distance and with depth (pixels cover more ground further away).
        jump = np.abs(z - qz) > (6.9 + 20.6 * d) * span
        same = solid & psolid[win] & (ids == qid)
        if d < 1.5:
            inner |= same & jump & (z > qz)
            # An outline starts at an object's pixel next to another object behind it, or next to nothing.
            source |= (ids != 0) & (ids != qid) & ((qid == 0) | (qz > z))
        crease = pure & pp[win] & ((n * pn[win]).sum(-1) < 0.9) & ((order > qo) | ((order == qo) & (z > qz)))
        inner |= same & ~jump & crease
    t = np.clip((z - prep.z0) / max(prep.z1 - prep.z0, 1e-6), 0.0, 1.0)
    widths = np.where(inner, ink_width(sc.inner + (sc.inner_far - sc.inner) * t), 0.0).astype(np.float32)
    return widths, source


def _takes_outline(t_id, t_inside, t_z, t_cov, q_id, q_z, tol_q):
    """Whether a pixel takes ink from an object's outline: it shows something behind that object, or it is
    part of the object's own edge pixel the object does not cover."""
    return ((t_id != q_id) & (~t_inside | (t_z >= q_z - tol_q))) | ((t_id == q_id) & (t_cov < 0.999))


def outlines(fr, prep, sc):
    """Ink coverage of the object outlines and the inner lines. Each pixel finds its nearest source pixel in
    two passes, along rows and then down columns, so the cost grows with the width rather than its square."""
    inside, cov, z, ids = prep.inside, prep.coverage, prep.depth, prep.ids
    H, W = inside.shape
    R = sc.radius
    if R == 0:
        return np.zeros((H, W), np.float32)
    widths, source = edges(fr, prep, sc)
    if not sc.outer:
        source = np.zeros_like(source)
    # Rows: the source nearest along each row, scored by reach (coverage or width) less distance. An outline
    # source only counts if this row pixel would take its ink, which keeps it from being chosen for pixels
    # inside its own object.
    pad = lambda a: np.pad(a, [(0, 0), (R, R)], mode='edge')
    pc, pw, ps, pid, pz = pad(cov), pad(widths), pad(source), pad(ids), pad(z)
    best_o = np.full((H, W), -np.inf, np.float32)
    best_i = np.full((H, W), -np.inf, np.float32)
    dx_o = np.zeros((H, W), np.float32)
    dx_i = np.zeros((H, W), np.float32)
    for dx in range(-R, R + 1):
        win = (slice(None), slice(R + dx, R + dx + W))
        qz = pz[win]
        score = pc[win] - abs(dx)
        better = ps[win] & _takes_outline(ids, inside, z, cov, pid[win], qz, _tol(fr, qz)) & (score > best_o)
        best_o[better] = score[better]
        dx_o[better] = dx
        score = pw[win] - abs(dx)
        better = (pw[win] > 0) & (score > best_i)
        best_i[better] = score[better]
        dx_i[better] = dx
    # Columns: combine each row's choice into a distance, and the ink it lays here.
    rows, cols = np.arange(H)[:, None], np.arange(W)[None, :]
    out_a = np.zeros((H, W), np.float32)
    in_a = np.zeros((H, W), np.float32)
    for dy in range(-R, R + 1):
        qy = np.clip(rows + dy, 0, H - 1)
        ok = np.isfinite(best_o[qy, cols])
        if ok.any():
            qx = np.clip(cols + dx_o[qy, cols].astype(np.int64), 0, W - 1)
            q_id, q_z = ids[qy, qx], z[qy, qx]
            ok &= _takes_outline(ids, inside, z, cov, q_id, q_z, _tol(fr, q_z))
            d = np.sqrt(dx_o[qy, cols] ** 2 + dy * dy)
            a = np.clip(sc.outer + cov[qy, qx] - d, 0.0, 1.0) * np.where(ids == q_id, 1.0 - cov, 1.0)
            np.maximum(out_a, np.where(ok, a, 0.0), out=out_a)
        ok = np.isfinite(best_i[qy, cols])
        if ok.any():
            qx = np.clip(cols + dx_i[qy, cols].astype(np.int64), 0, W - 1)
            zq = z[qy, qx]
            # Lines spread over the edge's own surface and farther ones, never onto a nearer surface.
            ok &= ~inside | (z >= zq - _tol(fr, zq))
            d = np.sqrt(dx_i[qy, cols] ** 2 + dy * dy)
            np.maximum(in_a, np.where(ok, np.clip(widths[qy, qx] - d, 0.0, 1.0), 0.0), out=in_a)
    return np.maximum(out_a, smooth_lines(in_a))


LINE_CUT = 0.4


def smooth_lines(a):
    """Inner lines follow the pixel grid, so their stair steps are blurred away and the result cut back to
    solid ink at LINE_CUT, antialiased over one pixel."""
    b = _soften(a)
    return np.clip((b - LINE_CUT) / np.maximum(fwidth(b), 1e-5) + 0.5, 0.0, 1.0)


def hatch(fr, s, prep=None):
    """The hatched image, (H, W, 3) display values 0..1, top row first."""
    H, W = fr.depth.shape
    if prep is None or prep.key != prepare_key(s):
        prep = prepare(fr, s)
    sc = scaled(H, s)
    inside = prep.inside
    light = s.fill + (1.0 - s.fill) * np.clip(prep.tone * sc.tone_gain, 0.0, 1.0)
    lw, dot = sc.lw, sc.dot
    width = lw * (0.1 + 0.9 * (1.0 - light)) if s.width_by_light else np.full((H, W), lw, np.float32)
    X = (np.arange(W, dtype=np.float32) - W / 2 + 0.5)[None, :]
    Y = (H / 2 - np.arange(H, dtype=np.float32) - 0.5)[:, None]

    under = fr.display if fr.display is not None and s.underlay > 0 else None
    col = np.ones((H, W, 3), np.float32)
    if under is not None:
        col += (under - 1.0) * s.underlay
    bare = np.ones((H, W), np.float32)
    for i, (on, nx, ny, fw, fade) in enumerate(sc.grids):
        if not on:
            continue
        line, tone = grid_line(X, Y, (nx, ny), fw, width, fade, float(i), s, lw, dot)
        ink = np.array(GRID_COLORS[i] if s.color_code else (INK,) * 3, np.float32)
        col += (ink - col) * line[..., None]
        bare *= 1.0 - tone

    dark = 1.0 - bare
    edge = sc.edge
    if s.black < 1:
        # Antialiased over one pixel, however slowly the tone changes, so there is no grey band.
        m = np.clip((dark - edge) / np.maximum(fwidth(dark), 1e-5) + 0.5, 0.0, 1.0)
        col += (INK - col) * m[..., None]
    if s.feather > 0:
        near = smoothstep(edge * (1.0 - s.feather), edge, dark)
        amount = near * near
        sel = (amount > 0) & inside
        if sel.any():
            rows, cols = np.nonzero(sel)
            xs, ys, am = X[0, cols], Y[rows, 0], amount[sel]
            cov = np.maximum(stipple(xs, ys, am, 0.0, dot), stipple(xs, ys, am * 0.7, 1.0, dot))
            col[sel] += (INK - col[sel]) * cov[:, None]

    background = np.full(3, PAPER, np.float32)
    col[~inside] = background if under is None else background + (under[~inside] - background) * s.underlay
    a = outlines(fr, prep, sc)
    col += (INK - col) * a[..., None]
    return np.clip(col, 0.0, 1.0)


def minimize_moire(grids):
    """Directions for the grids that are on, keeping the first, that push beat patterns to fine scales.

    Each grid is a wave with frequency k = density·(cos θ, sin θ). Moiré is any low-order combination
    of them with a low frequency. Returns (new directions, score before, score after), lower is better.
    """
    active = [g for g in grids if g.on]
    n = len(active)
    if n < 2:
        return None
    dens = np.array([g.density for g in active])
    ref = 0.5 * dens.min()
    combos = [c for c in itertools.product(range(-2, 3), repeat=n)
              if sum(1 for v in c if v) >= 2 and sum(abs(v) for v in c) <= 4]
    C = np.array(combos, np.float64)
    w = 0.5 ** (np.abs(C).sum(1) - 2)
    base = active[0].direction

    def score(dirs):
        bad = np.zeros(len(dirs), bool)
        for i in range(n):
            for j in range(i):
                d = np.abs(dirs[:, i] - dirs[:, j]) % 180
                bad |= np.minimum(d, 180 - d) < 20
        r = np.radians(dirs)
        kx, ky = dens * np.cos(r), dens * np.sin(r)
        X, Y = kx @ C.T, ky @ C.T
        total = (w * ref * ref / np.maximum(X * X + Y * Y, 1e-6)).sum(1)
        total[bad] = np.inf
        return total

    offsets = np.stack(np.meshgrid(np.arange(180), np.arange(180), indexing='ij'), -1).reshape(-1, 2) if n == 3 \
        else np.arange(180)[:, None]
    dirs = np.concatenate([np.full((len(offsets), 1), base), base + offsets[:, :n - 1]], 1).astype(np.float64)
    scores = score(dirs)
    best = int(np.argmin(scores))
    before = float(score(np.array([[g.direction for g in active]], np.float64))[0])
    return [round(v) % 360 for v in dirs[best]], before, float(scores[best])
