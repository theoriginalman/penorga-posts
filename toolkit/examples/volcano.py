"""Penorga: "When angry, count four; when very angry, swear." Mark Twain, Pudd'nhead Wilson, chapter 10. Framed oil painting.
A sleeping volcano lets out four careful puffs, which hang in the sky in a row, holds its breath, and then says what it really thinks.
python volcano.py check T T T | still T"""
import os, sys
sys.path[:0] = ["../../toolkit", "../toolkit"]
from base import *
import book_page, volcano_smoke as smoke, numba as nb
Fw, Fh, X0, Y0, S = 952, 635, 64, 548, 952 / 1380
if not os.path.exists("page.png"): book_page.still("raw.png", (60, 60, 1440, 980), ["When angry, count four;", "when very angry, swear."], "Mark Twain", "page.png")
PAGE = np.asarray(Image.open("page.png").convert("RGB"), np.float32); P0 = PAGE[Y0:Y0 + Fh, X0:X0 + Fw].copy()
f = lambda pts: np.array([((x - 60) * S, (y - 60) * S) for x, y in pts], np.float32)
Yg, Xg = np.mgrid[0:Fh, 0:Fw].astype(np.float32); HOR = (732 - 60) * S
# --- the mountain, read off the painting ---
def silhouette():
    g = cv2.GaussianBlur(P0, (0, 0), 1.0); lum = g @ np.array((.3, .59, .11), np.float32); pts = []
    out = np.full(Fw, HOR, np.float32)
    guess = np.interp(np.arange(Fw), *f([(60, 625), (100, 603), (200, 552), (300, 483), (345, 450), (404, 405), (580, 405), (640, 440), (700, 495), (760, 512), (850, 568), (950, 615), (1080, 680), (1190, 731)]).T)
    for x in range(Fw):
        if x > (1188 - 60) * S: continue
        a, b = int(guess[x] - 9), int(guess[x] + 10); d = lum[a - 3:b - 3, x] - lum[a + 3:b + 3, x]; out[x] = a + np.argmax(d - .02 * np.abs(np.arange(b - a) - 9) * d.max()) + .5
    o = cv2.medianBlur(out[None], 5)[0]; return o
SIL = silhouette(); MTN = np.clip(Yg - SIL[None] + .5, 0, 1) * (Yg < HOR)
FRONT = f([(404, 409), (407, 418), (412, 424), (428, 426), (432, 430), (447, 433), (462, 433), (474, 431), (480, 434), (490, 436), (502, 438), (515, 436), (530, 434), (545, 431), (560, 427), (567, 421), (577, 421), (579, 410)])
BACK = f([(579, 410), (572, 404), (560, 405), (540, 404), (520, 407), (500, 405), (480, 405), (460, 404), (450, 406), (441, 403), (430, 403), (416, 401), (404, 409)])
m = np.zeros((Fh * 4, Fw * 4), np.uint8); cv2.fillPoly(m, [np.round(np.vstack([FRONT, BACK]) * 4).astype(np.int32)], 255)
HOLE = cv2.resize(m, (Fw, Fh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; FLANK = MTN * (1 - HOLE)   # inside of the crater; everything that hides what is inside
VX, VY = 298., 262.
TEX = np.clip(P0 / np.maximum(cv2.GaussianBlur(P0, (0, 0), 6), 4), .8, 1.25); TEX = 1 + (cv2.GaussianBlur(TEX, (0, 0), .6).mean(2, keepdims=True) - 1) * .9
TEX = np.where((MTN > .02)[..., None], 1, TEX)
# --- time ---
COUNT = (.85, 1.85, 2.85, 3.85); BLOW, STOP = 5.55, 8.15
def force(t):
    """how hard it is erupting: one huge shout, then three shorter ones"""
    return sum(a * sm(b, b + .14, t) * (1 - sm(b + .25, b + d, t)) for a, b, d in ((1, BLOW, 1.0), (.86, 6.35, .9), (.92, 7.0, .85), (.5, 7.62, .7)))
def heat(t):
    """light in the crater: a breath for every number, a slow build, the shout, then a long cooling"""
    t = t % DUR; e = 0.
    for k, c in enumerate(COUNT): e += (.16 + .04 * k) * sm(c - .32, c + .02, t) * np.exp(-max(0, t - c) / .28)
    e += .55 * sm(4.75, BLOW, t) ** 2 * (1 - sm(BLOW, BLOW + .3, t))
    e += .52 * sm(BLOW - .02, BLOW + .22, t) * (1 - sm(STOP - .2, 12.0, t)) ** 1.05 + .55 * force(t)
    return float(.055 + e)
# --- smoke ---
rng = np.random.default_rng(11); WIND = 116.
drift = lambda a, tau: WIND * (a - tau * (1 - np.exp(-a / tau)))
def puffs(t):
    R = []
    for k, c in enumerate(COUNT):
        for w in (0, DUR):
            a = t + w - c + .38
            if not 0 < a < 8.5: continue
            up = 1 - np.exp(-a / .78); g = 1 - np.exp(-a / 1.1); r = 11 + 27 * g + 1.2 * a
            x, y = VX - 4 + drift(a, .75), VY + 14 - (132, 141, 134, 139)[k] * up - 3.5 * a; e = .10 + .12 * sm(.4, 3, a) + .95 * sm(5.0, 8.0, a)
            # one main ball and four smaller ones that spread out from it
            for j, (dx, dy, dz, q) in enumerate(((0, 0, 0, 1), (-.60, .16, -.25, .74), (.58, .20, -.2, .72), (.12, -.34, -.15, .78), (-.16, .30, .3, .70))):
                sp = .35 + .65 * g; R.append((x + dx * r * sp, y + dy * r * sp, dz * r * sp, r * q, 1.7 * k + 2.9 * j + 1, 9 * g + 3.0 * a, e + (.05 if j else 0), 21 * q ** .5, .92, .20 + .05 * sm(1, 4, a), 1.05 + .10 * sm(.5, 5, a)))
    N = 40; r1 = np.random.default_rng(4); U = r1.random((N, 6))
    for i in range(N):
        c = BLOW - .02 + (.02 * i if i < 6 else (i - 6 + .6 * U[i, 0]) / (N - 6) * (STOP - BLOW))      # six together at the start, so it bursts out ragged
        for w in (0, DUR):
            a = t + w - c
            if not 0 < a < 5.2: continue
            fo = .55 + .45 * force(c + .1); up = 1 - np.exp(-a / 1.25); g = 1 - np.exp(-a / 1.6)
            x = VX + (U[i, 1] - .5) * ((74 if i < 6 else 30) + 120 * g) + drift(a, .55) * 1.12; y = VY + 10 - (330 * fo + 90 * U[i, 2]) * up - 12 * a; r = 8 + (84 + 30 * U[i, 3]) * g
            R.append((x, y, (U[i, 4] - .5) * (20 + 130 * g) + 12, r, 3.3 * i + 2, 13 * g + 4 * a, .10 + 1.25 * sm(2.0 + .9 * U[i, 5], 4.2 + .9 * U[i, 5], a), 26, .40, .30 + .30 * math.exp(-a / .3), 1.0))
    return np.array(R, np.float64).reshape(-1, 11)
V = None
def draw_smoke(t, q=2):
    global V
    if V is None:
        if not os.path.exists("vol.npy"): np.save("vol.npy", smoke.volume())
        V = np.load("vol.npy")
    P = puffs(t)
    if not len(P): return np.zeros((Fh, Fw, 4), np.float32)
    o = smoke.render(V, P, Fw // q, (Fh + q - 1) // q, float(q), VX, VY, heat(t) * 1.25); return np.maximum(cv2.resize(o, (Fw, Fh), interpolation=cv2.INTER_CUBIC), 0)
# --- lava thrown into the air ---
NP = 9000; r2 = np.random.default_rng(8); tb = np.sort(BLOW + (STOP + .1 - BLOW) * r2.random(NP)); fb = np.array([force(b) for b in tb]); keep = r2.random(NP) < np.clip(fb, 0, 1) ** .8; tb, fb = tb[keep], fb[keep]; NP = len(tb)
GR = 235.; spd = (120 + 215 * r2.random(NP) ** .75) * (.35 + .65 * np.clip(fb, 0, 1.1)); ang = r2.normal(0, .135, NP) + (r2.random(NP) < .16) * r2.normal(0, .25, NP)
vx0, vy0 = spd * np.sin(ang) + 5, spd * np.cos(ang); xs = VX + r2.normal(0, 12, NP); fr = r2.random(NP) < .55; siz = r2.random(NP) ** 3; tau = .9 + 1.5 * r2.random(NP); du = r2.random(NP); br = .5 + r2.random(NP)
yt = VY + 6 - .010 * (xs - VX) ** 2
def land():
    tt = np.linspace(0, 4, 400); X = xs[:, None] + vx0[:, None] * tt; Y = yt[:, None] - vy0[:, None] * tt + .5 * GR * tt ** 2
    gy = np.interp(X, np.arange(Fw), SIL); gy = np.where(np.abs(X - VX) < 62, np.maximum(gy, 262), gy) + 4 + 75 * (du ** 1.6)[:, None]
    hit = (Y > gy) & (tt > vy0[:, None] / GR); i = np.where(hit.any(1), hit.argmax(1), 399); return tt[i]
TL = land()
@nb.njit(fastmath=True, cache=True)
def splat(A, x, y, c, r):
    h, w = A.shape[:2]
    for k in range(len(x)):
        rr = r[k]; a, b = int(x[k] - rr * 2.5), int(x[k] + rr * 2.5) + 2; q, d = int(y[k] - rr * 2.5), int(y[k] + rr * 2.5) + 2
        for j in range(max(q, 0), min(d, h)):
            for i in range(max(a, 0), min(b, w)):
                g = np.exp(-((i - x[k]) ** 2 + (j - y[k]) ** 2) / (rr * rr))
                for l in range(3): A[j, i, l] += g * c[k, l]
def hot(T):
    """colour of glowing rock, from dull red to yellow white"""
    T = np.clip(T, 0, 1.3)[..., None]; return np.concatenate([1.15 * T ** 1.1, .62 * T ** 2.3, .26 * T ** 4.6], -1)
def fountain(t):
    air, ground = np.zeros((Fh, Fw, 3), np.float32), np.zeros((Fh, Fw, 3), np.float32)
    a = (t - tb) % DUR; i = np.where(a < TL)[0]
    for k in range(6):
        b = np.maximum(a[i] - k * .009, 0); x = xs[i] + vx0[i] * b; y = yt[i] - vy0[i] * b + .5 * GR * b * b; T = np.exp(-b / tau[i]) * 1.12
        down = fr[i] & (GR * b > vy0[i]); c = hot(T) * (br[i] * (.16 + .42 * sm(.02, .45, b)))[:, None]; r = .75 + 1.5 * siz[i]
        for A, s in ((air, ~down), (ground, down)): splat(A, x[s], y[s], c[s] / 2.2, r[s])
    j = np.where((a >= TL) & (a < TL + 2.6) & fr)[0]; b = a[j] - TL[j]; tl = TL[j]
    x = xs[j] + vx0[j] * tl + np.sign(vx0[j]) * 9 * (1 - np.exp(-b)); y = yt[j] - vy0[j] * tl + .5 * GR * tl ** 2 + 11 * (1 - np.exp(-b * 1.2))
    T = np.exp(-tl / tau[j]) * 1.05 * (1 - b / 2.6) ** 1.3; splat(ground, x, y, hot(T) * (br[j] * .8)[:, None], .8 + 1.3 * siz[j]); return air, ground
# --- lava running down the gullies ---
PATHS = [([(500, 434), (506, 450), (518, 474), (528, 494), (537, 515), (545, 535), (559, 560), (572, 581), (585, 606), (597, 634), (614, 649), (629, 664), (641, 692), (650, 712)], 5.95, 118, 5.2),
         ([(436, 428), (426, 452), (414, 474), (401, 498), (387, 526), (372, 552), (354, 574), (338, 592)], 6.25, 84, 3.6),
         ([(556, 426), (570, 452), (588, 486), (606, 522), (627, 548), (650, 577), (680, 606)], 6.15, 92, 3.8)]
def field(pts):
    p = f(pts); u = np.linspace(0, len(p) - 1, len(p) * 60); from scipy.interpolate import PchipInterpolator as C
    q = np.stack([C(np.arange(len(p)), p[:, 0])(u), C(np.arange(len(p)), p[:, 1])(u)], 1); q[:, 0] += 1.6 * np.sin(u * 5.1) + .9 * np.sin(u * 11.7 + 1)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; from scipy.spatial import cKDTree
    x0, y0 = np.maximum(q.min(0) - 26, 0).astype(int); x1, y1 = (q.max(0) + 26).astype(int); g = np.stack([Xg[y0:y1, x0:x1], Yg[y0:y1, x0:x1]], -1); d, i = cKDTree(q).query(g.reshape(-1, 2)); sh = g.shape[:2]
    return (x0, x1, y0, y1), d.reshape(sh).astype(np.float32), s[i].reshape(sh).astype(np.float32), s[-1]
FIELDS = [field(p[0]) for p in PATHS]; nz = np.random.default_rng(3).normal(size=(256, 1024)).astype(np.float32)
nz = np.real(np.fft.ifft2(np.fft.fft2(nz) * np.exp(-(np.fft.fftfreq(256)[:, None] ** 2 * 90 + np.fft.fftfreq(1024)[None] ** 2 * 900)))).astype(np.float32); nz /= nz.std()
def streams(t):
    A = np.zeros((Fh, Fw), np.float32)
    for (box, d, s, Ln), (_, t0, v, w0), k in zip(FIELDS, PATHS, range(3)):
        x0, x1, y0, y1 = box; ys, xs_ = np.mgrid[y0:y1, x0:x1]
        a = (t - t0) % DUR; reach = v * a * np.exp(-a / 5.5); reach = min(reach if a < 5.5 else v * 5.5 / math.e, Ln * .97)
        rough = cv2.remap(nz, (s * 6 + 40 * k).astype(np.float32), (d * 3 + 60 * k + 20 + (xs_ % 2) * 0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        flow = cv2.remap(nz, ((s - v * .55 * a) * 7).astype(np.float32), (d * 7 + 90 * k + 128).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        since = a - s / v * (1 + s / v / 5.5)      # time since the front passed this point
        wid = w0 * (.62 + .38 * np.exp(-s / 70)) * (1 + .22 * rough) * np.clip((reach - s) / 9, 0, 1) ** .5
        body = np.clip((wid - d) / 1.1 + .4, 0, 1) * (s < reach) * (since > 0)
        feed = STOP + .1 - t0 + s / v * .9; cool = np.exp(-np.maximum(a - feed, 0) / 1.0) * (1 - sm(4.3, 5.75, a))   # cools once nothing more is coming down
        core = np.clip(1 - d / np.maximum(wid, .5), 0, 1); T = (.62 + .42 * core ** .7 + .13 * flow - .10 * s / Ln) * cool
        A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], np.clip(T, 0, 1.2) * body)
    return A * FLANK
# --- sea ---
def ripples(seed, n=26):
    r = np.random.default_rng(seed); z = np.maximum(Yg[int(HOR) + 1:] - HOR, 1) / (Fh - HOR); return r, z
r3, Z = ripples(5); X_, Yp = Xg[int(HOR) + 1:], 1 / (Z + .10)
WAVES = [(r3.uniform(.012, .06), r3.uniform(20, 62) * r3.choice([-1, 1]), int(r3.integers(3, 10)), r3.uniform(0, TAU)) for _ in range(40)]
NEAR, LOGZ = 1.1 / (Z + .15), np.log(Z + .15)      # waves look smaller and closer together towards the horizon; all of them travel right, with the wind
def slope(t): return (sum(np.sin((X_ - VX) * kx * NEAR ** .8 + LOGZ * ky - TAU * n * t / DUR + ph) for kx, ky, n, ph in WAVES) / math.sqrt(len(WAVES) / 2)).astype(np.float32)
SEA0 = P0[int(HOR) + 1:]; YS = Yg[int(HOR) + 1:] - int(HOR) - 1; BR = SEA0.mean(2); BR = (BR - cv2.GaussianBlur(BR, (0, 0), 7)) / 3.2      # the painter's own strokes catch the light
def sea(t, light):
    s = slope(t); b = cv2.remap(SEA0, X_ + .7 * s, np.clip(YS + (.3 + 1.7 * Z) * s, 0, None).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    path = np.exp(-((X_ - VX - 4) / (34 + 62 * Z)) ** 2) * sm(0, .10, Z) * (1 - .45 * Z); br = cv2.remap(BR, X_ + .7 * s, YS, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); gl = sm(.55, 1.9, s + .35 * br + .75 * path - .2) * path
    return b + (gl * light * 165)[..., None] * np.array((1.25, .50, .13), np.float32) + (path * light * 26)[..., None] * np.array((1.2, .42, .12), np.float32)
# --- light on the rock ---
g = cv2.GaussianBlur(P0, (0, 0), 1.2); D = np.hypot((Xg - VX), (Yg - VY + 6) * 1.25); RIM = np.exp(-np.maximum(Yg - np.interp(Xg[0], FRONT[:, 0], FRONT[:, 1])[None], 0) / 13) * np.exp(-((Xg - VX) / 74) ** 4)
INNER = HOLE * cv2.GaussianBlur(cv2.erode((MTN > .9).astype(np.float32), np.ones((2, 2))), (0, 0), .7) * (.55 + .45 * np.clip((Yg - 238) / 18, 0, 1))
def scene(t):
    t = t % DUR; h = heat(t); sk = draw_smoke(t); air, gr = fountain(t); st = streams(t); im = P0.copy()
    # sky, then smoke
    a = sk[..., 3:]; vis = (1 - FLANK)[..., None]; rgb = 255 * (1 - np.exp(-1.25 * sk[..., :3])); im = im * (1 - a * vis) + rgb * vis * TEX
    # rock lit from above and by its own lava
    stl = cv2.GaussianBlur(st, (0, 0), 13); lg = h * (1.2 * np.exp(-D / 62) + 1.1 * RIM) + 2.4 * stl
    im += (P0 * lg[..., None] * np.array((4.6, 1.55, .42), np.float32)) * FLANK[..., None]
    im += (INNER * (1 - .55 * a[..., 0]) * min(h, 1.25) * 215)[..., None] * np.array((1.05, .36, .08), np.float32) * (.55 + .9 * (g.mean(2) / 60))[..., None]
    em = air * vis + gr + hot(st) * 1.15 * (st > 0)[..., None]
    bloom = cv2.GaussianBlur(em, (0, 0), 5) * .55 + cv2.GaussianBlur(em, (0, 0), 20) * .55
    e = 1 - np.exp(-1.7 * em); im = im * (1 - np.clip(e.max(2, keepdims=True) * .9, 0, 1)) + 255 * e; im += bloom * np.array((205, 150, 90), np.float32) * (1 - e)
    y0 = int(HOR) + 1; im[y0:] = sea(t, max(h - .05, 0)); return im
def frame(t):
    o = PAGE.copy(); im = scene(t); o[Y0:Y0 + Fh, X0:X0 + Fw] = im; return np.clip(o + .5, 0, 255).astype(np.uint8)
OUT = "count-four-volcano"
if __name__ == "__main__":
    a = [float(x) for x in sys.argv[2:]]
    if sys.argv[1] == "still": Image.fromarray(frame(a[0])).save("still.png")
    else:
        L = [cv2.resize(np.clip(scene(t), 0, 255).astype(np.uint8), (634, 423), interpolation=cv2.INTER_AREA) for t in a]
        L += [L[-1] * 0] * (-len(L) % 3); Image.fromarray(np.vstack([np.hstack(L[i:i + 3]) for i in range(0, len(L), 3)])).save("check.png")
