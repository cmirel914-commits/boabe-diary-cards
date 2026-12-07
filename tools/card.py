"""Tweet-style burgundy card built from card-007's header (TwoStep logo + handle)."""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
BASE = 'cards/card-007.jpg'
F = ImageFont.truetype('/usr/share/fonts/opentype/inter/Inter-Medium.otf', 51)
def wrap(t, maxw=680):
    out, cur = [], ''
    for w in t.split():
        nxt = (cur + ' ' + w).strip()
        if F.getlength(nxt) <= maxw: cur = nxt
        else: out.append(cur); cur = w
    return out + [cur]
def card(text, path):
    a = np.asarray(Image.open(BASE).convert('RGB')).astype(float)
    y0, y1 = 652, 980
    top = a[y0-6:y0-1].mean(0); bot = a[y1+1:y1+6].mean(0)
    t = np.linspace(0, 1, y1-y0)[:, None, None]
    a[y0:y1] = top[None]*(1-t) + bot[None]*t + np.random.default_rng(1).normal(0, .8, (y1-y0, 1080, 1))
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for i, l in enumerate(wrap(text)): d.text((204, 662 + i*69), l, font=F, fill=(255, 255, 255))
    im.save(path, quality=95)
