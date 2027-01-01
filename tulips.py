"""
tulips.py - two 3D tulips made from small text characters.

The characters are the source code of this file. They fly up from the ground,
make the stems and leaves, then make the petals. Then the flowers open.

INSTALL
    pip install moderngl glfw numpy pillow imageio-ffmpeg

RUN
    python tulips.py

BUTTONS (at the bottom of the window)
    Restart          play again from the start
    Save MP4         save the full animation as a video, from the current view.
                     The video goes in the same folder as this file.
                     Click the button again to cancel.

CONTROLS
    Drag the mouse   turn the view          R      play again from the start
    Scroll           zoom                   Space  pause
    F                full screen            S      save a screenshot
    Esc              close

OTHER MODES (no window)
    python tulips.py --snapshot 14 out.png    save one frame at 14 seconds
    python tulips.py --record out.mp4         save a video
"""

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# =============================================================================
# SETTINGS - change these values to change the look
# =============================================================================

WINDOW_SIZE = (900, 1000)
GLYPH_H = 0.0265           # height of one character, in world units
GLYPH_W = GLYPH_H * 0.60   # width of one character
SPEED = 1.0                # animation speed
BLOOM = 0.55               # strength of the glow
AUTO_TURN = 0.42           # size of the slow automatic turn (radians)
BODY = 0.38                # brightness of the petal surface behind the text
MOTES = 320                # number of loose characters in the air

STEM_LIGHT = (0.10, 0.42, 0.21)   # deep forest green, not too dark
STEM_DEEP = (0.045, 0.25, 0.12)

# Colours are (red, green, blue), from 0 to 1.
# "stem" has 4 control points for the stem curve: ground -> flower.
# "leaves" has: direction (degrees), length, width, how far it leans out.
FLOWERS = [
    dict(  # light pink
        light=(1.00, 0.68, 0.81), deep=(0.93, 0.36, 0.56),
        stem=[(-0.14, -1.9, 0.00), (-0.16, -0.9, 0.05),
              (-0.66, -0.1, 0.05), (-0.58, 0.72, 0.00)],
        size=1.00, spin=20, delay=0.0,
        leaves=[(172, 1.80, 0.165, 0.60), (245, 1.45, 0.150, 0.55)],
    ),
    dict(  # light purple
        light=(0.82, 0.70, 1.00), deep=(0.52, 0.30, 0.88),
        stem=[(0.14, -1.9, 0.10), (0.18, -1.1, 0.10),
              (0.66, -0.5, 0.15), (0.68, 0.20, 0.10)],
        size=0.94, spin=52, delay=1.3,
        leaves=[(12, 1.60, 0.160, 0.66), (-70, 1.35, 0.150, 0.60)],
    ),
]

# Timeline, in seconds, for each flower (its "delay" is added to these).
# Each pair is (first character leaves the ground, last character leaves it).
# The stages overlap: the first petals land as the top of the stem is completed.
T_STEM = (0.0, 5.4)        # the stem grows
T_LEAF = (1.8, 7.4)        # the leaves grow
T_PETAL = (4.3, 10.6)      # the petals form, as a closed bud
T_OPEN = (7.6, 17.0)       # the bud opens, while the petals still form
FLY_STEM, FLY_LEAF, FLY_PETAL = 1.7, 2.0, 2.6     # flight time of one character
T_END = 24.0               # length of a saved video
VIDEO_FPS = 60
VIDEO_HEIGHT = 1200        # the width follows the shape of the window

rng = np.random.default_rng(7)

# =============================================================================
# SHAPES - each function changes (u, v) into 3D points
#   u goes from -1 to 1 across the surface, v goes from 0 (base) to 1 (tip)
# =============================================================================


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def bezier(pts, t):
    """Cubic curve: returns the position and the direction at t."""
    p = np.asarray(pts, float)
    t = np.asarray(t, float)[..., None]
    s = 1 - t
    pos = s**3 * p[0] + 3*s*s*t * p[1] + 3*s*t*t * p[2] + t**3 * p[3]
    d = 3*s*s*(p[1]-p[0]) + 6*s*t*(p[2]-p[1]) + 3*t*t*(p[3]-p[2])
    return pos, unit(d)


def frame(direction):
    """Two directions at 90 degrees to the given direction."""
    side = unit(np.cross(direction, np.array([0.0, 0.0, 1.0])))
    return side, np.cross(side, direction)


def stem_surface(flower):
    def f(u, v):
        pos, d = bezier(flower["stem"], v)
        a, b = frame(d)
        ang = (u * math.pi)[..., None]
        # The stem gets wider immediately below the flower.
        r = (0.040 + 0.045 * np.clip((v - 0.95) / 0.05, 0, 1)**2)[..., None]
        return pos + r * (np.cos(ang) * a + np.sin(ang) * b)
    return f


def leaf_surface(flower, direction, length, width, lean):
    """A long tulip leaf. It starts near the ground and bends at the tip."""
    az = math.radians(direction)
    out = np.array([math.cos(az), 0, math.sin(az)])
    side = np.array([-math.sin(az), 0, math.cos(az)])
    up = np.array([0, 1.0, 0])
    base = bezier(flower["stem"], 0.03)[0] + out * 0.03
    pts = [base,
           base + length * (0.42 * up + 0.05 * out),
           base + length * (0.95 * up + 0.35 * lean * out),
           base + length * (0.80 * up + lean * out)]

    def f(u, v):
        pos, d = bezier(pts, v)
        normal = np.cross(d, side)
        w = width * (0.25 + 0.75 * np.sin(math.pi * v**0.8) ** 0.8)
        w = w * np.clip((1 - v) / 0.35, 0, 1) ** 0.6
        # The leaf has a fold along the centre, like a shallow channel.
        fold = -0.45 * w * (np.abs(u) ** 1.5)
        return pos + (u * w)[..., None] * side + fold[..., None] * normal
    return f


def petal_surface(flower, number, is_open):
    """One of 6 petals: 3 inner petals and 3 outer petals."""
    outer = number % 2 == 1
    phase = number * 1.7
    top, axis = bezier(flower["stem"], 1.0)
    ax, az = frame(axis)
    angle0 = math.radians(flower["spin"] + number * 60)
    size = flower["size"]

    def f(u, v):
        if is_open:
            r = 0.60 * v**0.42 * (1 + 0.10 * v - 0.34 * v**3)
            r = r + 0.10 * np.clip(v - 0.72, 0, 1) ** 1.4 * (3.0 if outer else 0.8)
            height = 1.12
        else:
            r = 0.52 * np.sqrt(v) * (1 - 0.74 * v**2.0)
            height = 1.22
        r = r + (0.055 if outer else 0.0) * np.sqrt(v)
        r = r * (1 + 0.07 * u * u)
        r = r + 0.014 * np.sin(3 * math.pi * u + phase) * v**2     # soft waves
        r = r - 0.016 * np.exp(-(u / 0.10) ** 2) * v               # centre line
        h = height * v * (0.96 if outer else 1.03)
        half = (0.84 if outer else 1.0) * np.clip(1 - v**3.2, 0, 1) ** 0.62
        ang = angle0 + u * half
        local = (r * np.cos(ang))[..., None] * ax + (r * np.sin(ang))[..., None] * az
        return top + size * (local + (h - 0.01)[..., None] * axis)
    return f


# =============================================================================
# CHARACTERS - put text on a surface, in rows
# =============================================================================

SOURCE = "".join(c for c in Path(__file__).read_text(encoding="utf-8")
                 if 33 <= ord(c) <= 126)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tangents(f, u, v):
    """Text direction (right) and row direction (up) at each point."""
    e = 1e-3
    right = -unit(f(u + e, v) - f(u - e, v))
    lo, hi = np.clip(v - e, 1e-4, 1), np.clip(v + e, 0, 1 - 1e-4)
    up = f(u, hi) - f(u, lo)
    up = unit(up - (up * right).sum(-1, keepdims=True) * right)
    return right, up


def text_rows(f):
    """Find (u, v) for each character, with equal spacing along the surface."""
    v = np.linspace(1e-3, 0.998, 400)
    line = f(np.zeros_like(v), v)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    rows = np.interp(np.arange(GLYPH_H * 0.5, dist[-1], GLYPH_H), dist, v)
    us, vs = [], []
    for row in rows[::-1]:                       # top row first, to read down
        s = np.linspace(-1, 1, 48)
        p = f(s, np.full_like(s, row))
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = max(1, int(d[-1] / GLYPH_W))
        u = np.interp((np.arange(n) + 0.5) / n * d[-1], d, s)[::-1]
        us.append(u)
        vs.append(np.full(n, row))
    return np.concatenate(us), np.concatenate(vs)


INSTANCE_FORMAT = "3f 3f 3f 3f 3f 3f 3f 3f 4f 2f/i"
INSTANCE_NAMES = ("posA", "posB", "rightA", "rightB", "upA", "upB",
                  "start", "color", "anim", "openT")
MESH_FORMAT = "3f 3f 3f 2f 2f"
MESH_NAMES = ("posA", "posB", "color", "anim", "openT")


def build_part(flower, closed, opened, color_of, birth_of, dur, text_at):
    """Make the characters and the dark backing surface for one part."""
    open_t = np.array(T_OPEN) + flower["delay"]

    # --- characters ---
    u, v = text_rows(opened)
    n = len(u)
    ra, ua = tangents(closed, u, v)
    rb, ub = tangents(opened, u, v)
    # Each character starts low down, in a loose column around the stem.
    sp = bezier(flower["stem"], rng.uniform(0.0, 0.35, n) * v)[0]
    ang, rad = rng.uniform(0, 2 * math.pi, n), 0.05 + 0.30 * rng.random(n) ** 1.5
    start = sp + np.c_[np.cos(ang) * rad, rng.uniform(-0.2, 0.1, n), np.sin(ang) * rad]
    birth = birth_of(u, v) + rng.uniform(0, 0.7, n) + flower["delay"]
    glyph = np.array([ord(SOURCE[(text_at + i) % len(SOURCE)]) - 32 for i in range(n)])
    inst = np.c_[closed(u, v), opened(u, v), ra, rb, ua, ub, start, color_of(u, v),
                 birth, np.full(n, dur), glyph, rng.random(n),
                 np.tile(open_t, (n, 1))].astype("f4")

    # --- dark backing surface: it hides the things behind it ---
    nu, nv = 41, 81
    gu, gv = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(1e-3, 0.998, nv))
    gu, gv = gu.ravel(), gv.ravel()
    gbirth = birth_of(gu, gv) + 0.55 + flower["delay"]
    verts = np.c_[closed(gu, gv), opened(gu, gv), color_of(gu, gv), gbirth,
                  np.full(len(gu), dur), np.tile(open_t, (len(gu), 1))].astype("f4")
    i = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)).ravel()
    tris = np.c_[i, i + 1, i + nu, i + 1, i + nu + 1, i + nu].astype("i4")
    return inst, verts, tris


def build_scene():
    insts, verts, tris = [], [], []
    nvert, text_at = 0, 0

    def add(*args):
        nonlocal nvert, text_at
        a, b, c = build_part(*args, text_at)
        insts.append(a)
        verts.append(b)
        tris.append(c + nvert)
        nvert += len(b)
        text_at += len(a)

    sl, sd = np.array(STEM_LIGHT), np.array(STEM_DEEP)
    for fl in FLOWERS:
        light, deep = np.array(fl["light"]), np.array(fl["deep"])

        def green(u, v):
            k = 0.45 + 0.35 * v + 0.2 * np.abs(u) ** 3
            return sd + (sl - sd) * np.clip(k, 0, 1)[..., None]

        def petal_color(u, v, outer=True):
            # Light edges and tips, deeper colour at the base, soft streaks.
            k = smooth(0.0, 0.62, v) * 0.80 + 0.32 * np.abs(u) ** 4
            k = k - 0.20 * np.exp(-(u / 0.16) ** 2) * (1 - v)
            k = k + 0.07 * np.sin(u * 34) * (1 - v) + 0.15 * smooth(0.8, 1, v)
            c = deep + (light - deep) * np.clip(k, 0, 1)[..., None]
            if not outer:      # shadow where an outer petal covers this one
                c = c * (1 - 0.62 * smooth(0.10, 0.50, np.abs(u))
                         * (1 - smooth(0.70, 0.95, v)))[..., None]
            return c

        def grows(t, late=0.0):
            span = t[1] - t[0]
            return lambda u, v: t[0] + late + v * (span - late)

        stem = stem_surface(fl)
        add(fl, stem, stem, green, grows(T_STEM), FLY_STEM)
        for i, leaf in enumerate(fl["leaves"]):
            f = leaf_surface(fl, *leaf)
            add(fl, f, f, green, grows(T_LEAF, 0.7 * i), FLY_LEAF)
        for i in range(6):
            late = 0.0 if i % 2 == 0 else 0.5     # inner petals form first
            add(fl, petal_surface(fl, i, False), petal_surface(fl, i, True),
                lambda u, v, o=i % 2 == 1: petal_color(u, v, o), grows(T_PETAL, late), FLY_PETAL)

    # Loose characters that float around the flowers.
    heads = [bezier(f["stem"], 1.0)[0] + np.array([0, 0.5, 0]) for f in FLOWERS]
    who = rng.integers(0, len(FLOWERS), MOTES)
    offset = unit(rng.normal(size=(MOTES, 3))) * (0.75 + 0.9 * rng.random((MOTES, 1)))
    center = np.array(heads)[who] + offset
    color = np.array([FLOWERS[w]["light"] for w in who]) * 0.8
    born = np.array([FLOWERS[w]["delay"] for w in who]) + T_OPEN[0] + 9 * rng.random(MOTES)
    motes = np.c_[center, color, born, rng.integers(1, 95, MOTES), rng.random(MOTES)].astype("f4")
    return np.concatenate(insts), np.concatenate(verts), np.concatenate(tris), motes


# =============================================================================
# SHADERS
# =============================================================================

COMMON = """
#version 330
uniform mat4 view, proj;
uniform float time;
float ease(float x) { x = clamp(x, 0., 1.); return x*x*(3.-2.*x); }
float opening(vec2 t) {
    float o = ease((time - t.x) / (t.y - t.x));
    return o * (1. + 0.035 * sin((time - t.y) * 0.9) * smoothstep(t.y, t.y + 2., time));
}
// A light wind moves the top of the plants more than the base.
vec3 wind(vec3 p) {
    float h = max(p.y + 1.9, 0.);
    p.x += 0.0085 * h*h * sin(time * 0.85 + p.x * 0.5);
    p.z += 0.0060 * h*h * sin(time * 0.63 + 1.3 + p.x);
    return p;
}
"""

LIGHT = """
float shade(vec3 n, vec3 p) {
    vec3 N = normalize(n), V = normalize(-p);
    if (dot(N, V) < 0.) N = -N;
    float key  = max(dot(N, normalize(vec3(-.45, .65, .65))), 0.);
    float fill = max(dot(N, normalize(vec3(.8, .1, .4))), 0.);
    float rim  = pow(1. - max(dot(N, V), 0.), 3.);
    return .24 + .74 * key + .16 * fill + .22 * rim;
}
"""

GLYPH_VS = COMMON + LIGHT + """
uniform vec2 glyph_size;
in vec3 posA, posB, rightA, rightB, upA, upB, start, color;
in vec4 anim;      // start time, duration, character, random number
in vec2 openT;
out vec2 uv; out vec4 col; flat out vec2 cell;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    float raw = (time - anim.x) / anim.y, p = ease(raw);
    float o = opening(openT), r = anim.w;

    vec3 target = mix(posA, posB, o);
    vec3 right = normalize(mix(rightA, rightB, o)), up = normalize(mix(upA, upB, o));

    // Flight path: go up in a column, turn around it, then land.
    float q = 1. - p;
    vec3 pos = vec3(mix(start.xz, target.xz, p), mix(start.y, target.y, 1. - q*q)).xzy;
    float a = r * 40. + time * 1.5;
    pos += 0.16 * q * smoothstep(0., .3, raw) * vec3(cos(a), .4 * sin(a * 1.7), sin(a));
    pos = wind(pos);

    vec4 vp = view * vec4(pos, 1.);
    vec3 R = mat3(view) * right, U = mat3(view) * up;
    vec3 N = cross(R, U);
    // In flight, each character spins and looks at the camera.
    float land = smoothstep(.55, 1., p), s = a * 1.3;
    vec3 fr = vec3(cos(s), sin(s), 0.), fu = vec3(-sin(s), cos(s), 0.);
    R = mix(fr, R, land); U = mix(fu, U, land);
    vec2 k = (c - .5) * glyph_size * mix(.85, 1.06, land);
    vp.xyz += R * k.x + U * k.y;
    gl_Position = proj * vp;
    gl_Position.z -= 0.0015 * gl_Position.w;     // in front of the backing

    float lit = mix(.60, shade(N, vp.xyz), land);
    float twinkle = .88 + .24 * fract(r * 91.7) + .10 * sin(time * 2. + r * 60.);
    col = vec4(color * lit * twinkle * 1.95, smoothstep(0., .12, raw));
    uv = vec2(c.x, 1. - c.y);
    cell = vec2(mod(anim.z, 16.), floor(anim.z / 16.));
}
"""

MOTE_VS = COMMON + """
uniform vec2 glyph_size;
in vec3 center, color; in vec3 info;   // start time, character, random number
out vec2 uv; out vec4 col; flat out vec2 cell;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    float r = info.z, a = r * 50.;
    vec3 p = center + .16 * vec3(sin(time*.31 + a), sin(time*.23 + a*1.7), cos(time*.27 + a*2.3));
    vec4 vp = view * vec4(wind(p), 1.);
    float s = a + time * (r - .5);
    vec2 k = (c - .5) * glyph_size * (.7 + .6 * fract(r * 7.));
    vp.xy += mat2(cos(s), sin(s), -sin(s), cos(s)) * k;
    gl_Position = proj * vp;
    float on = smoothstep(info.x, info.x + 1.5, time);
    col = vec4(color, on * (.35 + .5 * pow(.5 + .5 * sin(time * .8 + a), 2.)));
    uv = vec2(c.x, 1. - c.y);
    cell = vec2(mod(info.y, 16.), floor(info.y / 16.));
}
"""

GLYPH_FS = """
#version 330
uniform sampler2D atlas;
in vec2 uv; in vec4 col; flat in vec2 cell;
out vec4 frag;
void main() {
    float a = texture(atlas, (cell + uv) / vec2(16., 6.)).r * col.a;
    if (a < .01) discard;
    frag = vec4(col.rgb, a);
}
"""

MESH_VS = COMMON + """
in vec3 posA, posB, color; in vec2 anim, openT;
out float ready; out vec3 col, vpos;
void main() {
    vec4 vp = view * vec4(wind(mix(posA, posB, opening(openT))), 1.);
    gl_Position = proj * vp;
    ready = (time - anim.x) / anim.y; col = color; vpos = vp.xyz;
}
"""

MESH_FS = "#version 330\n" + LIGHT + """
uniform float body;
in float ready; in vec3 col, vpos; out vec4 frag;
void main() {
    if (ready < 1.) discard;
    vec3 n = cross(dFdx(vpos), dFdy(vpos));
    frag = vec4(col * shade(n, vpos) * body * smoothstep(1., 1.5, ready), 1.);
}
"""

SCREEN_VS = """
#version 330
out vec2 uv;
void main() {
    uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(uv * 2. - 1., 0., 1.);
}
"""

BLUR_FS = """
#version 330
uniform sampler2D tex; uniform vec2 dir;
in vec2 uv; out vec4 frag;
void main() {
    vec3 s = vec3(0.); float w = 0.;
    for (int i = -8; i <= 8; i++) {
        float k = exp(-float(i*i) / 22.);
        s += texture(tex, uv + dir * float(i)).rgb * k; w += k;
    }
    frag = vec4(s / w, 1.);
}
"""

FINAL_FS = """
#version 330
uniform sampler2D scene, glow1, glow2; uniform float bloom;
in vec2 uv; out vec4 frag;
void main() {
    vec3 c = texture(scene, uv).rgb;
    c += bloom * (.60 * texture(glow1, uv).rgb + .55 * texture(glow2, uv).rgb);
    c = mix(c, 1. - exp(-c * 1.6), smoothstep(.6, 1.4, c));   // soft limit
    frag = vec4(c, 1.);
}
"""


# =============================================================================
# RENDERER
# =============================================================================


def make_atlas(ctx):
    """One picture that holds all the characters."""
    cw, ch = 48, 80
    font = None
    for name in ("consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf",
                 "Menlo.ttc", "cour.ttf"):
        try:
            font = ImageFont.truetype(name, 72)
            break
        except OSError:
            pass
    font = font or ImageFont.load_default(72)
    img = Image.new("L", (cw * 16, ch * 6), 0)
    for i in range(1, 95):
        tile = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(tile).text((cw / 2, ch * 0.72), chr(32 + i), 255, font, anchor="ms",
                                  stroke_width=2)
        img.paste(tile, ((i % 16) * cw, (i // 16) * ch))
    tex = ctx.texture(img.size, 1, img.tobytes(), alignment=1)
    tex.build_mipmaps(max_level=4)
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    return tex


class Scene:
    def __init__(self, ctx):
        self.ctx = ctx
        inst, verts, tris, motes = build_scene()
        self.count = len(inst)
        self.p_glyph = ctx.program(vertex_shader=GLYPH_VS, fragment_shader=GLYPH_FS)
        self.p_mote = ctx.program(vertex_shader=MOTE_VS, fragment_shader=GLYPH_FS)
        self.p_mesh = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.p_blur = ctx.program(vertex_shader=SCREEN_VS, fragment_shader=BLUR_FS)
        self.p_final = ctx.program(vertex_shader=SCREEN_VS, fragment_shader=FINAL_FS)

        self.glyphs = ctx.vertex_array(
            self.p_glyph, [(ctx.buffer(inst.tobytes()), INSTANCE_FORMAT, *INSTANCE_NAMES)])
        self.motes = ctx.vertex_array(
            self.p_mote, [(ctx.buffer(motes.tobytes()), "3f 3f 3f/i", "center", "color", "info")])
        self.nmotes = len(motes)
        self.mesh = ctx.vertex_array(
            self.p_mesh, [(ctx.buffer(verts.tobytes()), MESH_FORMAT, *MESH_NAMES)],
            index_buffer=ctx.buffer(tris.tobytes()))
        self.blur = ctx.vertex_array(self.p_blur, [])
        self.final = ctx.vertex_array(self.p_final, [])
        self.atlas = make_atlas(ctx)
        self.p_glyph["glyph_size"] = self.p_mote["glyph_size"] = (GLYPH_W, GLYPH_H)
        self.p_final["scene"], self.p_final["glow1"], self.p_final["glow2"] = 0, 1, 2
        self.p_mesh["body"] = BODY
        self.p_final["bloom"] = BLOOM
        self.targets = {}

    def release_targets(self, slot):
        for o in self.targets.pop(slot, {}).get("owned", []):
            o.release()

    def use_targets(self, slot, size):
        """Get the off-screen pictures for a slot ("window" or "video")."""
        if self.targets.get(slot, {}).get("size") != size:
            self.release_targets(slot)
            ctx, owned = self.ctx, []

            def target(s):
                tex = ctx.texture(s, 4, dtype="f2")
                tex.repeat_x = tex.repeat_y = False
                fbo = ctx.framebuffer([tex])
                owned.extend([fbo, tex])
                return tex, fbo

            color = ctx.renderbuffer(size, 4, samples=4, dtype="f2")
            depth = ctx.depth_renderbuffer(size, samples=4)
            msaa = ctx.framebuffer([color], depth)
            owned.extend([msaa, color, depth])
            levels = []
            for div in (4, 12):
                s = (max(1, size[0] // div), max(1, size[1] // div))
                levels.append((s, target(s), target(s)))
            self.targets[slot] = dict(size=size, owned=owned, msaa=msaa,
                                      scene=target(size), levels=levels)
        t = self.targets[slot]
        self.size, self.msaa, self.levels = size, t["msaa"], t["levels"]
        self.scene_tex, self.scene_fbo = t["scene"]

    def camera(self, yaw, pitch, zoom):
        aspect = self.size[0] / self.size[1]
        fov = math.radians(32)
        dist = 7.9 * zoom * max(1.0, 0.86 / aspect)
        f, near, far = 1 / math.tan(fov / 2), 0.5, 40.0
        proj = np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                         [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                         [0, 0, -1, 0]])
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1.0]])
        rx = np.array([[1, 0, 0, 0], [0, cp, -sp, 0], [0, sp, cp, 0], [0, 0, 0, 1.0]])
        look = np.eye(4)
        look[1, 3] = -0.02          # height of the point that the camera looks at
        move = np.eye(4)
        move[2, 3] = -dist
        for p in (self.p_glyph, self.p_mote, self.p_mesh):
            p["proj"].write(proj.T.astype("f4").tobytes())
            p["view"].write((move @ rx @ ry @ look).T.astype("f4").tobytes())

    def render(self, out, size, t, yaw=0.0, pitch=0.16, zoom=1.0, slot="window"):
        ctx = self.ctx
        self.use_targets(slot, size)
        self.camera(yaw + AUTO_TURN * math.sin(t * 0.28), pitch, zoom)
        for p in (self.p_glyph, self.p_mote, self.p_mesh):
            p["time"] = t

        self.msaa.use()
        self.msaa.clear(0, 0, 0, 1, depth=1.0)
        ctx.enable_only(moderngl.DEPTH_TEST)
        self.mesh.render(moderngl.TRIANGLES)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.msaa.depth_mask = False
        self.atlas.use(0)
        self.glyphs.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=self.count)
        self.motes.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=self.nmotes)
        self.msaa.depth_mask = True
        ctx.copy_framebuffer(self.scene_fbo, self.msaa)

        ctx.enable_only(moderngl.NOTHING)
        src = self.scene_tex
        for s, (tex_a, fbo_a), (tex_b, fbo_b) in self.levels:
            for tex, fbo, d in ((src, fbo_a, (1 / s[0], 0)), (tex_a, fbo_b, (0, 1 / s[1]))):
                fbo.use()
                tex.use(0)
                self.p_blur["dir"] = d
                self.blur.render(moderngl.TRIANGLES, vertices=3)
            src = tex_b

        out.use()
        out.viewport = (0, 0, *size)
        self.scene_tex.use(0)
        self.levels[0][2][0].use(1)
        self.levels[1][2][0].use(2)
        self.final.render(moderngl.TRIANGLES, vertices=3)


def read_image(fbo, size):
    img = Image.frombytes("RGB", size, fbo.read(components=3, alignment=1))
    return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


# =============================================================================
# BUTTONS AND VIDEO
# =============================================================================

OVERLAY_VS = """
#version 330
uniform vec4 rect;      // left, bottom, width, height, from 0 to 1
out vec2 uv;
void main() {
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    gl_Position = vec4((rect.xy + uv * rect.zw) * 2. - 1., 0., 1.);
}
"""

OVERLAY_FS = """
#version 330
uniform sampler2D tex;
in vec2 uv; out vec4 frag;
void main() { frag = texture(tex, uv); }
"""


def ui_font(px):
    for name in ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default(px)


class Buttons:
    """A row of small buttons in the bottom centre of the window."""
    W, H, GAP, BOTTOM = 112, 30, 10, 16

    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=OVERLAY_VS, fragment_shader=OVERLAY_FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.cache = {}

    def rects(self, size, scale):
        """(left, top, width, height) of each button, in pixels."""
        w, h, gap = (round(n * scale) for n in (self.W, self.H, self.GAP))
        x = (size[0] - 2 * w - gap) // 2
        y = size[1] - h - round(self.BOTTOM * scale)
        return {"restart": (x, y, w, h), "save": (x + w + gap, y, w, h)}

    def hit(self, pos, size, scale):
        for name, (x, y, w, h) in self.rects(size, scale).items():
            if x <= pos[0] < x + w and y <= pos[1] < y + h:
                return name
        return None

    def picture(self, name, label, state, fill, w, h):
        key = (label, state, round(fill, 2), w, h)
        old_key, tex = self.cache.get(name, (None, None))
        if key == old_key:
            return tex
        k = 3                                    # draw large, then make smaller
        img = Image.new("RGBA", (w * k, h * k), (30, 30, 36, 0))
        d = ImageDraw.Draw(img)
        box, rad = (k, k, w * k - k - 1, h * k - k - 1), h * k // 2
        back = {"hover": (52, 50, 62, 235), "off": (18, 18, 22, 160)}.get(state, (28, 28, 34, 215))
        d.rounded_rectangle(box, rad, fill=back)
        if fill > 0:                             # progress of the video
            bar = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(bar).rounded_rectangle(box, rad, fill=(112, 84, 168, 255))
            edge = int(w * k * fill)
            img.paste(bar.crop((0, 0, edge, h * k)), (0, 0), bar.crop((0, 0, edge, h * k)))
        d.rounded_rectangle(box, rad, outline=(150, 145, 165, 90 if state == "off" else 170), width=k)
        d.text((w * k / 2, h * k / 2), label, font=ui_font(round(h * k * 0.43)), anchor="mm",
               fill=(235, 232, 240, 90 if state == "off" else 255))
        img = img.resize((w, h), Image.Resampling.LANCZOS).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if tex:
            tex.release()
        tex = self.ctx.texture((w, h), 4, img.tobytes(), alignment=1)
        self.cache[name] = (key, tex)
        return tex

    def quad(self, tex, x, y, w, h, size):
        tex.use(0)
        self.prog["rect"] = (x / size[0], 1 - (y + h) / size[1], w / size[0], h / size[1])
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4)

    def draw(self, size, scale, labels, states, fills):
        self.ctx.enable_only(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        for name, (x, y, w, h) in self.rects(size, scale).items():
            tex = self.picture(name, labels[name], states[name], fills.get(name, 0), w, h)
            self.quad(tex, x, y, w, h, size)


def find_ffmpeg():
    """Use the ffmpeg on this computer, or the one from imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            raise RuntimeError("ffmpeg not found. Run: pip install imageio-ffmpeg") from None
    return exe


class VideoWriter:
    """Makes the animation again from the start, one frame at a time."""

    def __init__(self, scene, path, size, fps, view=(0.0, 0.16, 1.0)):
        self.scene, self.path, self.size, self.fps, self.view = scene, Path(path), size, fps, view
        self.frame, self.total = 0, int(T_END * fps / SPEED)
        cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
               "-vf", "vflip", "-c:v", "libx264", "-crf", "18", "-preset", "fast",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
        self.ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.tex = scene.ctx.texture(size, 4)
        self.fbo = scene.ctx.framebuffer([self.tex])

    def step(self):
        """Write one frame. Returns True when the video is complete."""
        t = self.frame / self.fps * SPEED
        self.scene.render(self.fbo, self.size, t, *self.view, slot="video")
        self.ff.stdin.write(self.fbo.read(components=3, alignment=1))
        self.frame += 1
        return self.frame >= self.total

    def close(self, cancel=False):
        """Complete the file. Returns True if the file is good."""
        try:
            self.ff.stdin.close()
        except OSError:
            pass
        good = self.ff.wait() == 0 and not cancel
        if not good:
            self.path.unlink(missing_ok=True)
        self.fbo.release()
        self.tex.release()
        self.scene.release_targets("video")
        return good


# =============================================================================
# WINDOW
# =============================================================================


def run_window():
    import glfw

    if not glfw.init():
        sys.exit("GLFW did not start.")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    win = glfw.create_window(*WINDOW_SIZE, "Tulips", None, None)
    if not win:
        glfw.terminate()
        sys.exit("The window did not open. Update the graphics driver.")
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    ctx = moderngl.create_context(require=330)
    scene = Scene(ctx)
    buttons = Buttons(ctx)
    hand = glfw.create_standard_cursor(glfw.HAND_CURSOR)
    print(f"{scene.count:,} characters on {ctx.info['GL_RENDERER']}")

    st = dict(t=0.0, yaw=0.0, pitch=0.16, zoom=1.0, paused=False, drag=None, shot=False,
              full=False, rect=(100, 100, *WINDOW_SIZE), video=None, note="", note_end=0.0)

    def ui():
        """Window size in pixels, button scale, and mouse position in pixels."""
        size, win_size = glfw.get_framebuffer_size(win), glfw.get_window_size(win)
        x, y = glfw.get_cursor_pos(win)
        k = size[0] / max(1, win_size[0])
        return size, glfw.get_window_content_scale(win)[0], (x * k, y * k)

    def note(text, seconds=4.0):
        st["note"], st["note_end"] = text, time.perf_counter() + seconds

    def start_video():
        size = ui()[0]
        width = min(2560, VIDEO_HEIGHT * size[0] / size[1])
        height = width * size[1] / size[0]
        path = Path(__file__).resolve().parent / time.strftime("tulips_%Y%m%d_%H%M%S.mp4")
        try:
            st["video"] = VideoWriter(scene, path, (int(width) // 2 * 2, int(height) // 2 * 2),
                                      VIDEO_FPS, (st["yaw"], st["pitch"], st["zoom"]))
        except (RuntimeError, OSError) as err:
            print(err)
            note("No ffmpeg")

    def stop_video(cancel=False):
        video, st["video"] = st["video"], None
        if video.close(cancel):
            print("Saved", video.path)
            note("Saved")
        else:
            note("Cancelled" if cancel else "Save failed")

    def press(name):
        if name == "save":
            stop_video(cancel=True) if st["video"] else start_video()
        elif name == "restart" and not st["video"]:
            st["t"], st["paused"] = 0.0, False

    def on_key(w, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_R:
            press("restart")
        elif key == glfw.KEY_SPACE:
            st["paused"] = not st["paused"]
        elif key == glfw.KEY_S:
            st["shot"] = True
        elif key == glfw.KEY_F:
            if st["full"]:
                glfw.set_window_monitor(w, None, *st["rect"], 0)
            else:
                st["rect"] = (*glfw.get_window_pos(w), *glfw.get_window_size(w))
                mon = glfw.get_primary_monitor()
                m = glfw.get_video_mode(mon)
                glfw.set_window_monitor(w, mon, 0, 0, m.size.width, m.size.height, m.refresh_rate)
            st["full"] = not st["full"]
            glfw.swap_interval(1)

    def on_button(w, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            size, scale, pos = ui()
            name = buttons.hit(pos, size, scale) if action == glfw.PRESS else None
            if name:
                press(name)
                return
            st["drag"] = glfw.get_cursor_pos(w) if action == glfw.PRESS else None

    def on_move(w, x, y):
        if st["drag"]:
            px, py = st["drag"]
            st["yaw"] += (x - px) * 0.008
            st["pitch"] = min(1.3, max(-0.3, st["pitch"] + (y - py) * 0.006))
            st["drag"] = (x, y)

    def on_scroll(w, dx, dy):
        st["zoom"] = min(2.0, max(0.35, st["zoom"] * 0.9 ** dy))

    glfw.set_key_callback(win, on_key)
    glfw.set_mouse_button_callback(win, on_button)
    glfw.set_cursor_pos_callback(win, on_move)
    glfw.set_scroll_callback(win, on_scroll)

    last = time.perf_counter()
    while not glfw.window_should_close(win):
        now = time.perf_counter()
        if not st["paused"] and not st["video"]:
            st["t"] += min(now - last, 0.1) * SPEED
        last = now
        size, scale, mouse = ui()
        if st["video"]:
            # Make as many video frames as possible, but keep the window alive.
            try:
                while time.perf_counter() - now < 0.05:
                    if st["video"].step():
                        stop_video()
                        break
            except OSError as err:
                print("ffmpeg stopped:", err)
                stop_video()
        if size[0] > 0 and size[1] > 0:       # the size is 0 when minimised
            video = st["video"]
            if video:                         # show the frame that was saved
                ctx.screen.use()
                ctx.screen.viewport = (0, 0, *size)
                ctx.screen.clear()
                ctx.enable_only(moderngl.NOTHING)
                k = min(size[0] / video.size[0], size[1] / video.size[1])
                w, h = video.size[0] * k, video.size[1] * k
                buttons.quad(video.tex, (size[0] - w) / 2, (size[1] - h) / 2, w, h, size)
            else:
                scene.render(ctx.screen, size, st["t"], st["yaw"], st["pitch"], st["zoom"])
            if st["shot"]:
                name = time.strftime("tulips_%Y%m%d_%H%M%S.png")
                read_image(ctx.screen, size).save(name)
                print("Saved", name)
                st["shot"] = False

            over = buttons.hit(mouse, size, scale)
            glfw.set_cursor(win, hand if over else None)
            states = {n: "hover" if over == n else "" for n in ("restart", "save")}
            label, fill = "Save MP4", 0.0
            if video:
                fill = video.frame / video.total
                label = "Cancel" if over == "save" else f"Saving {fill:.0%}"
                states["restart"] = "off"
            elif now < st["note_end"]:
                label = st["note"]
            buttons.draw(size, scale, {"restart": "Restart", "save": label},
                         states, {"save": fill})
        glfw.swap_buffers(win)
        glfw.poll_events()
    if st["video"]:
        stop_video(cancel=True)
    glfw.terminate()


def headless(size):
    extra = {"backend": "egl"} if sys.platform.startswith("linux") else {}
    ctx = moderngl.create_context(require=330, standalone=True, **extra)
    return Scene(ctx), ctx.framebuffer([ctx.texture(size, 4)])


def main():
    ap = argparse.ArgumentParser(description="Two tulips made from text characters.")
    ap.add_argument("--snapshot", nargs=2, metavar=("SECONDS", "FILE"))
    ap.add_argument("--record", metavar="FILE")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default=f"{WINDOW_SIZE[0]}x{WINDOW_SIZE[1]}")
    args = ap.parse_args()
    size = tuple(int(n) // 2 * 2 for n in args.size.split("x"))

    if args.snapshot:
        scene, fbo = headless(size)
        scene.render(fbo, size, float(args.snapshot[0]))
        read_image(fbo, size).save(args.snapshot[1])
    elif args.record:
        scene, _ = headless(size)
        video = VideoWriter(scene, args.record, size, args.fps)
        while not video.step():
            pass
        if not video.close():
            sys.exit("ffmpeg did not save the video.")
    else:
        run_window()


if __name__ == "__main__":
    main()
