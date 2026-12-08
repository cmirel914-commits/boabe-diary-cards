"""Original dark 'Russian gangsta' hip-hop instrumental, synthesized from scratch.
E harmonic minor, 96 BPM, 4 bars (10 s): 808 sub, boom-bap kick/snare, trap hats,
balalaika-style tremolo pluck melody, dark string pad."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter

SR = 44100
BPM = 96
BEAT = 60 / BPM
BAR = 4 * BEAT
BARS = 4
N = int(SR * BAR * BARS)
rng = np.random.default_rng(7)


def midi(n):
    return 440 * 2 ** ((n - 69) / 12)


def lp(x, fc, order=2):
    b, a = butter(order, fc / (SR / 2), "low")
    return lfilter(b, a, x)


def hp(x, fc, order=2):
    b, a = butter(order, fc / (SR / 2), "high")
    return lfilter(b, a, x)


def place(buf, sig, t):
    i = int(t * SR)
    j = min(len(buf), i + len(sig))
    if i < len(buf):
        buf[i:j] += sig[: j - i]


def kick():
    d = 0.45
    t = np.arange(int(SR * d)) / SR
    f = 50 + 120 * np.exp(-t * 35)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-t * 7)
    click = rng.standard_normal(len(t)) * np.exp(-t * 300) * 0.3
    return np.tanh(2.2 * (s + click))


def snare():
    d = 0.35
    t = np.arange(int(SR * d)) / SR
    noise = hp(rng.standard_normal(len(t)), 1200) * np.exp(-t * 14)
    body = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 25)
    return 0.7 * noise + 0.6 * body


def hat(open_=False):
    d = 0.25 if open_ else 0.05
    t = np.arange(int(SR * d)) / SR
    n = hp(rng.standard_normal(len(t)), 7000, 4)
    return n * np.exp(-t * (12 if open_ else 90))


def sub808(note, dur, slide_to=None):
    t = np.arange(int(SR * dur)) / SR
    f0 = midi(note)
    f = np.full_like(t, f0)
    if slide_to is not None:
        k = t > dur * 0.6
        f[k] = f0 + (midi(slide_to) - f0) * np.clip((t[k] - dur * 0.6) / (dur * 0.25), 0, 1)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1, t * 200) * np.exp(-t * 0.9)
    return np.tanh(1.8 * np.sin(ph)) * env


def pluck(note, dur, bright=0.5):
    """Karplus-Strong string (balalaika-ish)."""
    f = midi(note)
    p = int(SR / f)
    n = int(SR * dur)
    buf = rng.uniform(-1, 1, p) * bright + rng.uniform(-1, 1, p) * (1 - bright) * 0.3
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % p]
        buf[i % p] = 0.5 * (buf[i % p] + buf[(i + 1) % p]) * 0.994
    return out


def pad(notes, dur):
    t = np.arange(int(SR * dur)) / SR
    s = np.zeros_like(t)
    for n in notes:
        for det in (-0.08, 0, 0.08):
            f = midi(n + det)
            s += 2 * (t * f % 1) - 1  # saw
    env = np.minimum(1, t / 0.6) * np.minimum(1, (dur - t) / 0.4)
    return lp(s, 900) * env / (len(notes) * 3)


drums = np.zeros(N)
bass = np.zeros(N)
mel = np.zeros(N)
pads = np.zeros(N)

K, S = kick(), snare()
# drums: boom-bap kick pattern (16ths), snare on 2 & 4, trap hats with rolls
kick_steps = [0, 7, 10]
for b in range(BARS):
    t0 = b * BAR
    for st in kick_steps + ([14] if b % 2 else []):
        place(drums, K, t0 + st * BEAT / 4)
    for st in (4, 12):
        place(drums, S, t0 + st * BEAT / 4)
    for st in range(16):
        v = 0.55 if st % 2 == 0 else 0.35
        place(drums, hat() * v, t0 + st * BEAT / 4)
    if b % 2 == 1:  # hat roll at end of bar
        for r in range(6):
            place(drums, hat() * 0.3, t0 + 14 * BEAT / 4 + r * BEAT / 12)
    place(drums, hat(True) * 0.25, t0 + 6 * BEAT / 4)

# chords: Em - C - Am - B (harmonic minor)
prog = [(40, [52, 55, 59]), (36, [48, 52, 55]), (33, [45, 48, 52]), (35, [47, 51, 54])]
for b, (root, ch) in enumerate(prog):
    t0 = b * BAR
    bass_hits = [(0, 1.6 * BEAT, None), (7 / 4 * BEAT, 1.2 * BEAT, None),
                 (10 / 4 * BEAT, 1.5 * BEAT, root + (7 if b == 3 else -2) if b in (1, 3) else None)]
    for off, d, sl in bass_hits:
        place(bass, sub808(root, d, sl), t0 + off)
    place(pads, pad(ch, BAR), t0)

# melody: E harmonic minor, tremolo-picked on long notes (balalaika feel)
E = 64
phrase = [  # (16th step, semitone offset from E4, length in 16ths)
    (0, 0, 2), (2, 3, 2), (4, 7, 4), (8, 8, 2), (10, 7, 2), (12, 3, 2), (14, 2, 2),
    (16, 0, 2), (18, 3, 2), (20, 4, 4), (24, 3, 2), (26, 0, 2), (28, -1, 4),
    (32, -4, 2), (34, 0, 2), (36, 3, 4), (40, 5, 2), (42, 3, 2), (44, 0, 4),
    (48, -1, 2), (50, 3, 2), (52, 6, 4), (56, 7, 2), (58, 6, 2), (60, 3, 2), (62, -1, 2),
]
s16 = BEAT / 4
for st, off, ln in phrase:
    t0 = st * s16
    if ln >= 4:  # tremolo picking
        for r in range(ln * 2):
            place(mel, pluck(E + off, 0.25) * (0.8 if r % 2 else 1.0), t0 + r * s16 / 2)
    else:
        place(mel, pluck(E + off, ln * s16 + 0.3) * 1.1, t0)
mel = lp(mel, 4500)

# simple echo on melody
d = int(SR * BEAT * 0.75)
echo = np.zeros_like(mel)
echo[d:] = mel[:-d] * 0.3
mel = mel + echo


def norm(x):
    return x / (np.max(np.abs(x)) + 1e-9)


mix = 0.85 * norm(drums) + 0.8 * norm(bass) + 0.45 * norm(mel) + 0.3 * norm(pads)
mix = np.tanh(1.3 * mix)
# vinyl-ish dark tone + tiny crackle
mix = lp(mix, 12000) + hp(rng.standard_normal(N), 3000) * 0.004 * (rng.random(N) > 0.9995) * 30
mix = mix / np.max(np.abs(mix)) * 0.89
stereo = np.stack([mix, np.roll(mix, int(SR * 0.0004))], 1)
wavfile.write("/home/claude/beat/beat.wav", SR, (stereo * 32767).astype(np.int16))
print("ok", N / SR)
