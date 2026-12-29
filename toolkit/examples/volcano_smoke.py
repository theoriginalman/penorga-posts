"""Volumetric smoke as a closed formula of time (nothing is simulated, so any moment can be drawn and the loop closes by itself).
Every puff is a ball of cauliflower noise in 3D that rises, slows, is carried by one steady wind and is eaten away from the edges, never faded."""
import numpy as np, numba as nb
from scipy.spatial import cKDTree
def worley(n, cells, rng):
    c = n / cells; g = np.stack(np.meshgrid(*[np.arange(cells)] * 3, indexing="ij"), -1).reshape(-1, 3); pts = (g + rng.random(g.shape)) * c
    q = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d, _ = cKDTree(pts, boxsize=n).query(q, workers=2); d = d.reshape(n, n, n) / c; return np.clip(1 - d, 0, 1)
def volume(n=96, seed=5):
    r = np.random.default_rng(seed); v = .56 * worley(n, 3, r) + .28 * worley(n, 7, r) + .16 * worley(n, 16, r)
    v = (v - v.mean()) / v.std(); return v.astype(np.float32)

@nb.njit(fastmath=True, cache=True)
def tri(V, x, y, z):
    n = V.shape[0]; fx, fy, fz = np.floor(x), np.floor(y), np.floor(z); u, v, w = x - fx, y - fy, z - fz
    a, b, c = int(fx) % n, int(fy) % n, int(fz) % n; a1, b1, c1 = (a + 1) % n, (b + 1) % n, (c + 1) % n
    return (((V[a, b, c] * (1 - u) + V[a1, b, c] * u) * (1 - v) + (V[a, b1, c] * (1 - u) + V[a1, b1, c] * u) * v) * (1 - w)
            + ((V[a, b, c1] * (1 - u) + V[a1, b, c1] * u) * (1 - v) + (V[a, b1, c1] * (1 - u) + V[a1, b1, c1] * u) * v) * w)
@nb.njit(fastmath=True, cache=True)
def dens(V, P, L, m, x, y, z):
    best = 0.; alb = 0.
    for k in range(m):
        i = L[k]; r = P[i, 3]; dx, dy, dz = (x - P[i, 0]) / r / P[i, 10], (y - P[i, 1]) / r, (z - P[i, 2]) / r; q = dx * dx + dy * dy * 1.12 + dz * dz
        if q > 1.9: continue
        q = np.sqrt(q); f = P[i, 7]; o = P[i, 4]
        # the surface keeps boiling: the noise climbs through the ball and turns over slowly
        n = tri(V, 13 + dx * f + o * 7.3, 40 + dy * f + P[i, 5] + q * q * 5, 77 + dz * f + o * 3.1)
        d = (1 - q) * 1.75 + n * P[i, 9] - P[i, 6]
        if d > best: best = d; alb = P[i, 8]
    return min(best * 1.7, 1.), alb
@nb.njit(fastmath=True, cache=True)
def render(V, P, w, h, s, vx, vy, glow):
    """P rows: x y z r seed roll erosion noise_scale albedo ruggedness width. s: frame pixels per output pixel. Returns premultiplied rgb (0..1) and alpha."""
    out = np.zeros((h, w, 4), np.float32); n = P.shape[0]; L = np.zeros(n, np.int64); step = 5.0
    for j in range(h):
        y = (j + .5) * s
        for i in range(w):
            x = (i + .5) * s; m = 0; z0 = 1e9; z1 = -1e9
            for k in range(n):
                r = P[k, 3] * 1.38 * P[k, 10]
                if (x - P[k, 0]) ** 2 + (y - P[k, 1]) ** 2 < r * r:
                    L[m] = k; m += 1; z0 = min(z0, P[k, 2] - r); z1 = max(z1, P[k, 2] + r)
            if m == 0: continue
            T = 1.; R = G = B = 0.; z = z0; st = max(2.2, min(step, (z1 - z0) / 34))
            while z < z1 and T > .02:
                d, a = dens(V, P, L, m, x, y, z)
                if d > .01:
                    # last cold light, from the upper left and a little in front
                    s1 = 0.
                    for q in (4., 10., 21.): s1 += dens(V, P, L, m, x - .66 * q, y - .56 * q, z - .50 * q)[0] * q * .5
                    key = np.exp(-s1 * .15)
                    gx, gy, gz = vx - x, vy - y, -z; gd = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-3; s2 = 0.
                    if glow > .01:
                        for q in (5., 14.): s2 += dens(V, P, L, m, x + gx / gd * q, y + gy / gd * q, z + gz / gd * q)[0] * q * .6
                    fire = glow * np.exp(-s2 * .10) / (1 + (gd / 95.) ** 2)
                    c = 1 - np.exp(-d * st * .115); e = T * c
                    amb = .115 + .05 * (1 if y < 0 else 0)
                    R += e * (a * (.72 * key + amb * .70) + fire * 1.75); G += e * (a * (.64 * key + amb * .95) + fire * .60); B += e * (a * (.56 * key + amb * 1.42) + fire * .14)
                    T *= 1 - c
                z += st
            out[j, i, 0] = R; out[j, i, 1] = G; out[j, i, 2] = B; out[j, i, 3] = 1 - T
    return out
