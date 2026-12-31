"""Domain-coloring renderer for the site's hero backgrounds.

Every pixel is a numerical evaluation of a complex function; no generative models.

    python tools/domain_coloring.py --out assets/hero-bg --masters /path/to/png-masters

Hue   H = (arg(w) / 2pi + h0) mod 1
A     HSV: S = sech(alpha * log|w|), V = 1          (pastel, white at 0 and inf)
B     HSL: S = 1, L = (2/pi) * arctan|w|            (black zeros, white poles)

Requires numpy, scipy, pillow (mpmath only for --check).
"""
import argparse
import math
import os

import numpy as np
from PIL import Image
from scipy.special import gamma, loggamma

# ── Functions ────────────────────────────────────────────────────────────────


def tan_minus_sq(z):
    return np.tan(z) - z * z


def gamma_root_principal_loggamma(z):
    # Gamma(z^2)^(1/z^2) = exp(logGamma(z^2) / z^2), with scipy's loggamma: the analytic
    # continuation of log Gamma (cuts only along the negative real axis of z^2).
    u = z * z
    return np.exp(loggamma(u) / u)


def gamma_root_principal_log(z):
    # Same expression, but log taken as the principal log of the *value* Gamma(z^2).
    # Extra branch cuts wherever Gamma(z^2) crosses the negative reals.
    u = z * z
    return np.exp(np.log(gamma(u)) / u)


def rational(z):
    return (z ** 3 - 1) / (z * z + 0.65j)


# Blaschke products. The first zero in each list is the one the mouse carries on the live
# page (index.html), at its resting place; keep these lists in step with the shader there.
DISK_ZEROS = [0, 0.55 + 0.35j, -0.50 + 0.45j, -0.25 - 0.60j, 0.45 - 0.40j]
HALF_ZEROS = [-4.2 + 1.4j, -5.0 + 0.9j, -3.2 + 0.5j, -1.0 + 1.2j, 1.5 + 0.6j, 3.6 + 1.1j, 5.2 + 0.5j]


def blaschke_disk(z):
    # Zeros a inside the unit circle, poles at 1/conj(a); |w| = 1 on the circle.
    w = np.ones_like(z)
    for a in DISK_ZEROS:
        w *= (z - a) / (1 - np.conj(a) * z)
    return w


def blaschke_half(z):
    # Zeros a above the real axis, poles at conj(a); |w| = 1 on the axis.
    w = np.ones_like(z)
    for a in HALF_ZEROS:
        w *= (z - a) / (z - np.conj(a))
    return w


def _borwein_coeffs(n):
    # Borwein (1991), algorithm 2: d_k = n * sum_{i<=k} (n+i-1)! 4^i / ((n-i)! (2i)!)
    d, acc = [], 0
    for i in range(n + 1):
        acc += math.factorial(n + i - 1) * 4 ** i * n // (math.factorial(n - i) * math.factorial(2 * i))
        d.append(acc)
    return [float(x) for x in d]


def _zeta_right(s, n=80):
    # Valid for Re(s) >= 1/2 (we only call it there), s != 1.
    d = _borwein_coeffs(n)
    acc = np.zeros_like(s)
    for k in range(n):
        acc += (-1) ** k * (d[k] - d[n]) * np.exp(-s * math.log(k + 1))
    return -acc / (d[n] * (1 - np.exp((1 - s) * math.log(2))))


def zeta(z):
    z = np.asarray(z, dtype=complex)
    out = np.empty_like(z)
    right = z.real >= 0.5
    out[right] = _zeta_right(z[right])
    s = z[~right]
    # Functional equation: zeta(s) = 2^s pi^(s-1) sin(pi s / 2) Gamma(1-s) zeta(1-s)
    logpre = s * math.log(2) + (s - 1) * math.log(math.pi) + loggamma(1 - s)
    out[~right] = np.exp(logpre) * np.sin(np.pi * s / 2) * _zeta_right(1 - s)
    return out


# ── Color ────────────────────────────────────────────────────────────────────


def hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def hsl_to_rgb(h, s, l):
    c = (1 - np.abs(2 * l - 1)) * s
    hp = h * 6
    x = c * (1 - np.abs(hp % 2 - 1))
    i = np.floor(hp).astype(int) % 6
    z = np.zeros_like(c)
    r = np.choose(i, [c, x, z, z, x, c])
    g = np.choose(i, [x, c, c, x, z, z])
    b = np.choose(i, [z, z, x, c, c, x])
    m = l - c / 2
    return np.stack([r + m, g + m, b + m], -1)


def colorize(w, scheme, alpha=0.6, h0=0.0):
    with np.errstate(all="ignore"):
        mod = np.abs(w)
        arg = np.angle(w)
    bad = ~np.isfinite(w)
    mod = np.where(np.isnan(mod), np.inf, mod)          # NaN at poles/overflow -> treat as infinity
    arg = np.where(bad, 0.0, arg)
    h = (arg / (2 * np.pi) + h0) % 1.0
    if scheme == "A":
        with np.errstate(all="ignore"):
            lg = np.log(mod)
        lg = np.clip(np.nan_to_num(lg, nan=0.0, posinf=700, neginf=-700), -700, 700)
        s = 1 / np.cosh(np.clip(alpha * lg, -700, 700))
        return hsv_to_rgb(h, s, np.ones_like(s))
    lum = (2 / np.pi) * np.arctan(mod)
    return hsl_to_rgb(h, np.ones_like(lum), lum)


# ── Variants ─────────────────────────────────────────────────────────────────

W, H = 3600, 1200  # 3:1, matches a full-width hero band

VARIANTS = [
    # name,              f,                               center,        half-width, scheme, alpha, h0, rot (deg)
    ("tan-a",            tan_minus_sq,                    0 + 0j,        6.0,  "A", 0.6,  0.00, 0),
    ("tan-b",            tan_minus_sq,                    0 + 0j,        6.0,  "B", None, 0.00, 0),
    ("tan-zoom-a",       tan_minus_sq,                    0.8 + 0.2j,    3.4,  "A", 0.9,  0.55, 0),
    ("gamma-a",          gamma_root_principal_loggamma,   0 + 0j,        3.6,  "A", 0.6,  0.10, 0),
    ("gamma-b",          gamma_root_principal_loggamma,   0 + 0j,        3.6,  "B", None, 0.10, 0),
    ("gamma-cut-a",      gamma_root_principal_log,        0.4 + 0.2j,    3.0,  "A", 0.5,  0.70, 0),
    # zeta: rotated 90 deg so the critical line runs left-right through the band
    ("zeta-a",           zeta,                            0.5 + 32j,     18.0, "A", 0.5,  0.00, 90),
    ("zeta-b",           zeta,                            0.5 + 32j,     18.0, "B", None, 0.00, 90),
    ("zeta-strip-a",     zeta,                            0.5 + 40j,     9.0,  "A", 0.8,  0.35, 90),
    ("rational-a",       rational,                        0 + 0j,        3.0,  "A", 0.6,  0.00, 0),
    ("rational-b",       rational,                        0 + 0j,        3.0,  "B", None, 0.00, 0),
    ("rational-off-a",   rational,                        0.9 - 0.4j,    1.6,  "A", 1.2,  0.80, 0),
    # Off-center so that z = 0 sits 12% of the way across, left of the hero text
    ("blaschke-disk-a",  blaschke_disk,                   4.56 + 0j,     6.0,  "A", 0.6,  0.00, 0),
    ("blaschke-half-a",  blaschke_half,                   0 + 0j,        6.0,  "A", 0.6,  0.00, 0),
]
HEIGHTS = {"blaschke-disk-a": 1020}  # 12 x 3.4 units; everything else uses H


def grid(center, half_w, w=W, h=H, rot=0):
    half_h = half_w * h / w   # square pixels: preserve the plane's aspect ratio
    x = np.linspace(-half_w, half_w, w)
    y = np.linspace(half_h, -half_h, h)   # row 0 = top
    # Rigid rotation of the viewing window (angles preserved); rot=90 puts the +imag axis left-to-right.
    return center + np.exp(1j * math.radians(rot)) * (x[None, :] + 1j * y[:, None])


def render(f, center, half_w, scheme, alpha, h0, rot=0, w=W, h=H):
    z = grid(center, half_w, w, h, rot)
    with np.errstate(all="ignore"):
        val = f(z)
    rgb = colorize(val, scheme, alpha or 0.6, h0)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def check_zeta():
    import mpmath
    rng = np.random.default_rng(0)
    pts = rng.uniform(-12, 13, 400) + 1j * rng.uniform(0, 45, 400)
    ours = zeta(pts)
    ref = np.array([complex(mpmath.zeta(complex(p))) for p in pts])
    rel = np.abs(ours - ref) / np.maximum(np.abs(ref), 1e-12)
    print(f"zeta check: median rel err {np.median(rel):.2e}, max {rel.max():.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/hero-bg", help="web JPEGs go here")
    ap.add_argument("--masters", default=None, help="optional dir for full-res PNG masters")
    ap.add_argument("--only", nargs="*", help="render only these variant names")
    ap.add_argument("--check", action="store_true", help="validate zeta against mpmath")
    a = ap.parse_args()
    if a.check:
        return check_zeta()
    os.makedirs(a.out, exist_ok=True)
    if a.masters:
        os.makedirs(a.masters, exist_ok=True)
    thumbs = []
    for name, f, c, hw, sch, al, h0, rot in VARIANTS:
        if a.only and name not in a.only:
            continue
        img = Image.fromarray(render(f, c, hw, sch, al, h0, rot, h=HEIGHTS.get(name, H)))
        if a.masters:
            img.save(os.path.join(a.masters, name + ".png"))
        img.resize((2400, 2400 * img.height // img.width), Image.LANCZOS).save(os.path.join(a.out, name + ".jpg"), quality=86, optimize=True, progressive=True)
        thumbs.append((name, img.resize((600, 200), Image.LANCZOS)))
        print("rendered", name)
    if a.masters and thumbs:
        sheet = Image.new("RGB", (1200, 200 * ((len(thumbs) + 1) // 2)), "white")
        for i, (_, t) in enumerate(thumbs):
            sheet.paste(t, ((i % 2) * 600, (i // 2) * 200))
        sheet.save(os.path.join(a.masters, "_contact-sheet.png"))


if __name__ == "__main__":
    main()
