"""Poster-style cards for boabe.diary: code-drawn cinematic scenes + big red text."""
import math, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

W, H = 1080, 1350
S = 2  # supersample
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
RED = (232, 52, 38)


def grad(top, bottom, w=W * S, h=H * S):
    t = np.linspace(0, 1, h)[:, None, None]
    a = np.array(top, float)[None, None]; b = np.array(bottom, float)[None, None]
    return np.repeat(a * (1 - t) + b * t, w, axis=1)


def to_img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def stars(arr, n, rng, ymax=1.0, bright=255):
    h, w, _ = arr.shape
    for _ in range(n):
        x, y = rng.integers(0, w), rng.integers(0, int(h * ymax))
        v = rng.uniform(0.2, 1) ** 2 * bright
        r = 1 if rng.random() < 0.9 else 2
        arr[max(0, y - r):y + r, max(0, x - r):x + r] += v
    return arr


def glow(img, center, radius, color, strength=1.0):
    w, h = img.size
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - center[0]) ** 2 + (yy - center[1]) ** 2) / radius
    m = np.exp(-d ** 2 * 2.2) * strength
    a = np.asarray(img).astype(float)
    a += m[..., None] * np.array(color, float)[None, None]
    return to_img(a)


def ridge(rng, w, base, amp, octaves=7, rough=0.55):
    x = np.linspace(0, 1, w)
    y = np.zeros(w)
    a, f = amp, 1.5
    for _ in range(octaves):
        y += a * np.sin(2 * math.pi * f * x + rng.uniform(0, 6.28))
        y += a * 0.6 * np.abs(np.sin(math.pi * f * 1.7 * x + rng.uniform(0, 6.28)))
        a *= rough; f *= 2.1
    return base - y


def fill_below(img, ys, color, alpha=255):
    w, h = img.size
    layer = Image.new("L", (w, h), 0)
    pts = [(i, ys[i]) for i in range(0, w, 2)] + [(w, h), (0, h)]
    ImageDraw.Draw(layer).polygon(pts, fill=alpha)
    img.paste(Image.new("RGB", (w, h), color), (0, 0), layer)


def person(d, x, y, h, lean=0.0, pack=False, col=(8, 8, 10)):
    """Standing silhouette; (x, y) = feet centre, h = height in px."""
    u = h / 100.0
    lx = lambda v, yy: x + (v + lean * (y - yy) / u * 0.25) * u
    def P(px, py):
        yy = y - py * u
        return (lx(px, yy), yy)
    # legs
    d.polygon([P(-9, 0), P(-4, 0), P(-1, 46), P(1, 46), P(4, 0), P(9, 0), P(8, 50), P(-8, 50)], fill=col)
    # torso (jacket)
    d.polygon([P(-10, 46), P(10, 46), P(13, 70), P(11, 80), P(5, 84), P(-5, 84), P(-11, 80), P(-13, 70)], fill=col)
    # arms
    d.polygon([P(-13, 79), P(-17, 62), P(-16, 48), P(-11, 48), P(-11, 64)], fill=col)
    d.polygon([P(13, 79), P(17, 62), P(16, 48), P(11, 48), P(11, 64)], fill=col)
    # neck + head (hood)
    d.polygon([P(-3, 83), P(3, 83), P(3, 88), P(-3, 88)], fill=col)
    hx, hy = P(0, 93)
    d.ellipse([hx - 6.5 * u, hy - 7.5 * u, hx + 6.5 * u, hy + 7.5 * u], fill=col)
    if pack:
        d.polygon([P(-11, 52), P(-19, 56), P(-21, 78), P(-15, 86), P(-8, 82)], fill=col)


def snow(img, rng, n, angle=-0.35, length=(6, 40), alpha=(30, 140)):
    w, h = img.size
    lay = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(lay)
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        L = rng.uniform(*length)
        d.line([(x, y), (x + L * math.cos(angle), y + L * math.sin(angle))],
               fill=int(rng.uniform(*alpha)), width=int(rng.choice([2, 2, 3, 4])))
    lay = lay.filter(ImageFilter.GaussianBlur(1.5))
    img.paste(Image.new("RGB", (w, h), (235, 238, 245)), (0, 0), lay)


def finish(img, rng, grain=20, vignette=0.55, bw=True, tint=(1.0, 1.0, 1.0)):
    img = img.resize((W, H), Image.LANCZOS)
    a = np.asarray(img).astype(float)
    if bw:
        g = a @ np.array([0.3, 0.59, 0.11])
        a = np.stack([g * tint[0], g * tint[1], g * tint[2]], -1)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    a *= (1 - vignette * np.clip(d - 0.35, 0, 1) ** 1.6)[..., None]
    n = rng.normal(0, grain, (H, W))
    a += n[..., None]
    return to_img(a)


def text_block(img, lines, sizes, cy, color=RED, track=-0.022, lead=0.86, x_align="center", shadow=True):
    d = ImageDraw.Draw(img)
    fonts = [ImageFont.truetype(FONT, s) for s in sizes]

    def width(t, f):
        return sum(f.getlength(c) for c in t) + track * f.size * (len(t) - 1)

    total = sum(s * lead for s in sizes)
    y = cy - total / 2
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(lay)
    for t, f, s in zip(lines, fonts, sizes):
        wdt = width(t, f)
        x = (W - wdt) / 2 if x_align == "center" else x_align
        for c in t:
            ld.text((x, y), c, font=f, fill=color + (255,), anchor="la")
            x += f.getlength(c) + track * f.size
        y += s * lead
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sh.paste((0, 0, 0, 110), (0, 0), lay.split()[3])
        sh = sh.filter(ImageFilter.GaussianBlur(14))
        img = Image.alpha_composite(img.convert("RGBA"), sh)
    # slight print texture on the letters
    out = Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")
    return out


def handle(img):
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", 24)
    t = "@boabe.diary"
    d.text((W / 2, H - 46), t, font=f, fill=(235, 235, 235), anchor="mm")
    return img


def regrain_text(img, rng, amt=10):
    a = np.asarray(img).astype(float) + rng.normal(0, amt, (H, W))[..., None]
    return to_img(a)
