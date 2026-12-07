"""Silent boabe.diary reels in the account's tweet-card style (matches the user's reel-01 template)."""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

REF = "/home/claude/ref"
FPS = 30
TXT = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Regular.otf", 62)
FOOT = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", 35)
X0, Y0, LH, MAXW = 137, 928, 82, 820

empty = np.asarray(Image.open(f"{REF}/full_0.png").convert("RGB")).astype(float)
full = np.asarray(Image.open(f"{REF}/full_1.0.png").convert("RGB")).astype(float)
m = (np.abs(full - empty).max(-1) > 25).astype(np.uint8) * 255
m[900:] = 0
hmask = np.asarray(Image.fromarray(m).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(2))).astype(float)[..., None] / 255


def wrap(words):
    lines, cur = [], []
    for w in words:
        if cur and TXT.getlength(" ".join(cur + [w])) > MAXW:
            lines.append(cur); cur = [w]
        else:
            cur.append(w)
    return lines + [cur]


def ease(x):
    x = min(1, max(0, x)); return x * x * (3 - 2 * x)


def render(text, out_mp4, tmpdir):
    os.makedirs(tmpdir, exist_ok=True)
    for f in os.listdir(tmpdir): os.remove(os.path.join(tmpdir, f))
    words = text.split()
    lines = wrap(words)
    # positions of each word
    places, k = [], 0
    for li, ln in enumerate(lines):
        x = X0
        for w in ln:
            places.append((w, x, Y0 + li * LH)); x += TXT.getlength(w + " ")
    t_first, step = 1.4, 0.27
    appear = [t_first + i * step for i in range(len(words))]
    foot_t = appear[-1] + 0.8
    dur = max(9.0, foot_t + 4.5)
    fw = FOOT.getlength("follow @boabe.diary")
    for i in range(int(dur * FPS)):
        t = i / FPS
        h = ease((t - 0.3) / 0.4)
        base = empty * (1 - hmask * h) + full * (hmask * h)
        img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        for (w, x, y), ta in zip(places, appear):
            a = ease((t - ta) / 0.12)
            if a > 0: d.text((x, y), w, font=TXT, fill=(255, 255, 255, int(255 * a)))
        fa = ease((t - foot_t) / 0.4)
        if fa > 0: d.text((540 - fw / 2, 1568), "follow @boabe.diary", font=FOOT, fill=(217, 217, 217, int(255 * fa)))
        Image.alpha_composite(img, lay).convert("RGB").save(f"{tmpdir}/{i:04d}.png", compress_level=1)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmpdir}/%04d.png",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-shortest",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
                    "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", out_mp4], check=True)
    return dur


if __name__ == "__main__":
    print(render(sys.argv[1], sys.argv[2], "/tmp/rc"))
