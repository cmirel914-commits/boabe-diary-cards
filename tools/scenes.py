import math, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, "/home/claude/gen")
from poster import *

WS, HS = W * S, H * S


def mountain(seed, lines, sizes, cy=300):
    rng = np.random.default_rng(seed)
    a = grad((70, 74, 82), (200, 204, 210))
    img = to_img(a)
    layers = [(0.50, 260, (150, 156, 164)), (0.60, 230, (115, 120, 128)),
              (0.70, 200, (80, 84, 92)), (0.80, 170, (50, 53, 58))]
    for base, amp, col in layers:
        ys = ridge(rng, WS, HS * base, amp)
        fill_below(img, ys, col)
        # fog band above next layer
        fog = Image.new("L", (WS, HS), 0)
        fd = ImageDraw.Draw(fog)
        fd.rectangle([0, HS * base + 60, WS, HS * base + 360], fill=95)
        fog = fog.filter(ImageFilter.GaussianBlur(120))
        img.paste(Image.new("RGB", (WS, HS), (205, 208, 214)), (0, 0), fog)
    # foreground ridge with a peak where the figure stands
    x = np.linspace(0, 1, WS)
    px = 0.62
    fg = HS * 0.86 - 330 * np.exp(-((x - px) / 0.22) ** 2) + 25 * np.sin(x * 40 + seed)
    fill_below(img, fg, (16, 17, 19))
    # snow highlights on the ridge edge
    d = ImageDraw.Draw(img)
    for i in range(0, WS, 3):
        if rng.random() < 0.5:
            d.line([(i, fg[i] + 2), (i, fg[i] + 2 + rng.uniform(4, 30))], fill=(215, 218, 222), width=3)
    fx = int(WS * px)
    person(d, fx, fg[fx] + 6, 300, lean=0.6, pack=True)
    # ice axe
    d.line([(fx + 40, fg[fx] - 130), (fx + 75, fg[fx] + 4)], fill=(8, 8, 10), width=9)
    snow(img, rng, 2600, angle=-0.25)
    img = finish(img, rng, grain=22, vignette=0.6)
    img = text_block(img, lines, sizes, cy)
    return handle(regrain_text(img, rng, 6))


def road(seed, lines, sizes, cy=380):
    rng = np.random.default_rng(seed)
    a = grad((4, 5, 8), (22, 24, 30))
    a = stars(a, 2200, rng, ymax=0.55, bright=200)
    img = to_img(a)
    hor = int(HS * 0.56)
    # distant hills
    ys = ridge(rng, WS, hor, 40, rough=0.5)
    fill_below(img, ys, (10, 11, 14))
    d = ImageDraw.Draw(img)
    # road (perspective)
    vx = WS * 0.5
    d.polygon([(vx - 14, hor), (vx + 14, hor), (WS * 1.15, HS), (-WS * 0.15, HS)], fill=(28, 29, 33))
    # centre dashes
    for i in range(14):
        t0, t1 = (i / 14) ** 2.2, ((i + 0.45) / 14) ** 2.2
        y0, y1 = hor + (HS - hor) * t0, hor + (HS - hor) * t1
        w0, w1 = 2 + 22 * t0, 2 + 22 * t1
        d.polygon([(vx - w0, y0), (vx + w0, y0), (vx + w1, y1), (vx - w1, y1)], fill=(150, 150, 150))
    # car (rear view), low and wide
    cx, cb, cw = WS * 0.5, HS * 0.80, 760
    body = (6, 6, 8)
    d.polygon([(cx - cw / 2, cb - 60), (cx - cw / 2 + 20, cb - 210), (cx - 230, cb - 250),
               (cx - 150, cb - 390), (cx + 150, cb - 390), (cx + 230, cb - 250),
               (cx + cw / 2 - 20, cb - 210), (cx + cw / 2, cb - 60)], fill=body)
    for s in (-1, 1):
        d.rounded_rectangle([cx + s * (cw / 2 - 40) - 75, cb - 90, cx + s * (cw / 2 - 40) + 75, cb + 20], 20, fill=body)
    d.rectangle([cx - cw / 2 + 60, cb - 70, cx + cw / 2 - 60, cb - 10], fill=body)
    # rear window faint reflection
    d.polygon([(cx - 205, cb - 262), (cx - 138, cb - 372), (cx + 138, cb - 372), (cx + 205, cb - 262)], fill=(22, 23, 28))
    # taillight bar
    tl = Image.new("RGB", (WS, HS), (0, 0, 0))
    td = ImageDraw.Draw(tl)
    td.rounded_rectangle([cx - cw / 2 + 40, cb - 200, cx + cw / 2 - 40, cb - 178], 10, fill=(255, 40, 30))
    blur = tl.filter(ImageFilter.GaussianBlur(40))
    blur2 = tl.filter(ImageFilter.GaussianBlur(160))
    img = ImageChops.add(img, tl)
    img = ImageChops.add(img, blur)
    img = ImageChops.add(img, blur2)
    # wet road reflection
    refl = tl.transpose(Image.FLIP_TOP_BOTTOM).filter(ImageFilter.GaussianBlur(30))
    off = int(2 * (cb + 20) - HS)
    r2 = Image.new("RGB", (WS, HS), (0, 0, 0)); r2.paste(refl, (0, off))
    r2 = r2.resize((WS, HS)).point(lambda v: v * 0.45)
    img = ImageChops.add(img, r2.filter(ImageFilter.GaussianBlur(25)))
    img = finish(img, rng, grain=20, vignette=0.55, bw=False)
    # mostly desaturated, keep the red lights
    arr = np.asarray(img).astype(float)
    g = arr @ np.array([0.3, 0.59, 0.11])
    redness = np.clip((arr[..., 0] - arr[..., 1]) / 120, 0, 1)[..., None]
    arr = g[..., None] * (1 - redness) + arr * redness
    img = to_img(arr)
    img = text_block(img, lines, sizes, cy)
    return handle(regrain_text(img, rng, 6))


def spotlight(seed, lines, sizes, cy=330):
    rng = np.random.default_rng(seed)
    a = np.zeros((HS, WS, 3)) + 12
    img = to_img(a)
    img = glow(img, (WS / 2, HS * 0.42), WS * 0.55, (235, 235, 235), 1.0)
    d = ImageDraw.Draw(img)
    floor = HS * 0.84
    # floor shading
    fl = Image.new("L", (WS, HS), 0)
    ImageDraw.Draw(fl).rectangle([0, floor, WS, HS], fill=200)
    fl = fl.filter(ImageFilter.GaussianBlur(40))
    img.paste(Image.new("RGB", (WS, HS), (20, 20, 20)), (0, 0), fl)
    d = ImageDraw.Draw(img)
    person(d, WS / 2, floor, 560, lean=0.0)
    # shadow on the floor
    sh = Image.new("L", (WS, HS), 0)
    ImageDraw.Draw(sh).ellipse([WS / 2 - 260, floor - 30, WS / 2 + 260, floor + 40], fill=210)
    sh = sh.filter(ImageFilter.GaussianBlur(30))
    img.paste(Image.new("RGB", (WS, HS), (5, 5, 5)), (0, 0), sh)
    img = finish(img, rng, grain=24, vignette=0.75)
    img = text_block(img, lines, sizes, cy, shadow=False)
    return handle(regrain_text(img, rng, 6))


if __name__ == "__main__":
    out = "/home/claude/gen/out"
    import os; os.makedirs(out, exist_ok=True)
    mountain(3, ["EARNED,", "NOT GIVEN."], [150, 150]).save(f"{out}/p-mountain.jpg", quality=92)
    road(7, ["FULL", "SEND."], [260, 260]).save(f"{out}/p-road.jpg", quality=92)
    spotlight(5, ["STAY", "HUNGRY."], [190, 190]).save(f"{out}/p-spot.jpg", quality=92)
    print("ok")
