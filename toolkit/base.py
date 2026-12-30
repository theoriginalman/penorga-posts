"""Shared pieces for a Penorga video poster (1080x1350, 30 fps, 12 s loop).

from base import *            (run from a work/ folder with toolkit/ on sys.path)
BASE = word_poster("Solace", "SOL-uhs", "noun", ["The comfort you find", "when you are sad."])
BASE = quote_poster(["The only way to have a friend", "is to be one."], "Ralph Waldo Emerson", y=320)
Then draw the moving parts over a copy of BASE in frame(t) and call run(frame, "score.wav", "Penorga_Name.mp4").
"""
import os, sys, math, subprocess, wave
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, DUR = 1080, 1350, 30, 12.0
TAU = 2 * math.pi
INK, BROWN = np.array((40, 40, 44), np.float32), np.array((140, 86, 48), np.float32)
F = lambda n, s: ImageFont.truetype(f"{HERE}/fonts/CrimsonText-{n}.ttf", s)

def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def pulse(t, a, b, c, d):
    return float(sm(a, b, t) * (1 - sm(c, d, t)))

def _text(rows):
    paper = np.asarray(Image.open(f"{HERE}/paper.png").convert("RGB"), np.float32).copy()
    for txt, font, y, col, op in rows:
        assert "\u2014" not in txt and "\u2013" not in txt, "no long dashes"
        im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im); bb = d.textbbox((0, 0), txt, font=font, features=["-liga"])
        assert bb[2] - bb[0] < 940, f"line too wide: {txt}"
        d.text(((W - (bb[2] - bb[0])) / 2 - bb[0], y), txt, font=font, fill=255, features=["-liga"])
        a = np.asarray(im, np.float32)[..., None] / 255 * op; paper = paper * (1 - a) + col * a
    la = np.asarray(Image.open(f"{HERE}/logo.png"), np.float32)[..., 3] / 255
    a = np.zeros((H, W, 1), np.float32); a[66:66 + la.shape[0], 778:778 + la.shape[1], 0] = la
    return paper * (1 - a) + np.array((42, 40, 40), np.float32) * a

def word_poster(word, say, part, lines, y=240):
    return _text([(word, F("SemiBold", 96), y, INK, .95), (f"{say}  \u00b7  {part}", F("Bold", 34), y + 128, BROWN, 1)]
                 + [(l, F("SemiBold", 50), y + 190 + i * 62, INK, .95) for i, l in enumerate(lines)])
def quote_poster(lines, author=None, y=300):
    r = [(l, F("SemiBold", 60), y + i * 76, INK, .95) for i, l in enumerate(lines)]
    return _text(r + ([(author, F("Bold", 36), y + len(lines) * 76 + 30, BROWN, 1)] if author else []))

def cutout(raw, box, th=20, holes=()):
    """RGBA sprite of the biggest painted shape in box=(x0,x1,y0,y1). holes: points of bare paper inside it to keep open."""
    x0, x1, y0, y1 = box; pap = np.median(raw[:60].reshape(-1, 3), axis=0)
    d = np.abs(cv2.GaussianBlur(raw, (0, 0), .8) - pap).max(2)[y0:y1, x0:x1]
    _, l = cv2.connectedComponents((d < th).astype(np.uint8), connectivity=4)
    m = (~np.isin(l, [l[0, 0]] + [l[y - y0, x - x0] for x, y in holes])).astype(np.uint8)
    _, l, s, _ = cv2.connectedComponentsWithStats(m); m = (l == 1 + np.argmax(s[1:, 4])).astype(np.float32)
    a = np.clip((cv2.GaussianBlur(m, (0, 0), .9) - .35) / .6, 0, 1)
    return np.dstack([raw[y0:y1, x0:x1], a * 255]).astype(np.float32)
def over(img, spr, x0, y0):
    h, w = spr.shape[:2]; a = spr[..., 3:] / 255; img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - a) + spr[..., :3] * a

def check(frame, times, out="check.png"):
    f0 = frame(0).astype(np.float32); d = float(np.abs(f0 - frame(DUR - 1e-6)).max())   # just before the end, because frame(DUR) wraps to frame(0) and always matches
    assert d < 12, f"loop does not close: {d}"
    Image.fromarray(np.vstack([np.hstack([cv2.resize(frame(t), (540, 675), interpolation=cv2.INTER_AREA) for t in times[i:i + 3]]) for i in range(0, len(times) // 3 * 3, 3)])).save(out)
def run(frame, score, out, crf=11):   # low crf, no mbtree: otherwise painted texture flickers where the loop restarts
    tmp = out.replace(".mp4", "_tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", score,
        "-map", "0:v", "-map", "1:a", "-shortest", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-x264-params", f"ipratio=1.0:pbratio=1.0:keyint={int(DUR*FPS)}:scenecut=0:mbtree=0:aq-mode=0",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    for i in range(int(DUR * FPS)): p.stdin.write(frame(i / FPS).tobytes())
    p.stdin.close(); assert p.wait() == 0; os.replace(tmp, out)

class Score:
    """Seamless loop: every tone completes whole cycles and piano tails wrap round. Add to .sig, then .save()."""
    SR = 44100
    def __init__(s, seed=1):
        s.N = int(s.SR * DUR); s.t = np.arange(s.N) / s.SR; s.sig = np.zeros(s.N); s.rng = np.random.default_rng(seed)
    def tone(s, f, h=((1, 1), (2, .45), (3, .2), (4, .08))):
        f = round(f * DUR) / DUR; return sum(a * np.sin(TAU * f * k * s.t) for k, a in h)
    def piano(s, f, start, amp=.25, dec=2.0):
        L = int(6 * s.SR); tt = np.arange(L) / s.SR
        n = sum(a * np.exp(-tt / (dec / k ** .8)) * np.sin(TAU * f * k * tt) for k, a in [(1, 1), (2, .34), (3, .1), (4, .03)]) * np.minimum(1, tt / .008) * amp
        np.add.at(s.sig, (int(start * s.SR) + np.arange(L)) % s.N, n)
    def noise(s, lo, hi):
        z = s.rng.normal(size=s.N // 2 + 1) + 1j * s.rng.normal(size=s.N // 2 + 1); fr = np.fft.rfftfreq(s.N, 1 / s.SR)
        x = np.fft.irfft(z * ((fr > lo) & (fr < hi)), s.N); return x / np.abs(x).max()
    def save(s, path):
        tt = np.arange(int(2.4 * s.SR)) / s.SR; ir = np.zeros(s.N); ir[:tt.size] = s.rng.normal(size=tt.size) * np.exp(-tt / .9)
        wet = np.fft.irfft(np.fft.rfft(s.sig) * np.fft.rfft(ir), s.N); wet *= np.abs(s.sig).max() / np.abs(wet).max()
        x = .78 * s.sig + .32 * wet; x *= .85 / np.abs(x).max(); assert abs(x[0] - x[-1]) < .05, "audible seam"
        w = wave.open(path, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(s.SR); w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close()
