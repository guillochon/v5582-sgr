"""Make the daily sky maps on the GPU.
usage: python -m novae.build <A|B> [--limit N] [--days D0 D1] [--inject SEED --out DIR]

For every frame: subtract the median of each detector pixel over three days (glare, detector pattern; stars move ~50 px a day and drop out), then a
wide smooth background; measure the flux at every sky node with the image of a star placed at its exact position, no pixel is interpolated.
The day's value is the mean over its ~36 frames, each limited to 4 sigma from the median, so that cosmic rays and faulty pixels count little."""
import sys, os, argparse, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
from . import days, fakes
from vulcanoids import geom, images as I
GAIN, SK, MINF = 10., .8, 8
_S = r"""
extern "C" __global__ void flux(const float* __restrict__ H, const float* __restrict__ bg, const int nx, const int ny, const float x0, const float y0,
    const float* __restrict__ c, const float* __restrict__ B, const float* __restrict__ lon, const float* __restrict__ lat, const int nlon, const int nlat, const float sk, float* F, float* E) {
    int a = blockIdx.x*blockDim.x + threadIdx.x, b = blockIdx.y*blockDim.y + threadIdx.y; if (a >= nlat || b >= nlon) return; int o = b*nlat + a; F[o] = 0.f/0.f; E[o] = F[o];
    float cl = cosf(lat[a]), n0 = cl*cosf(lon[b]), n1 = cl*sinf(lon[b]), n2 = sinf(lat[a]), z = B[6]*n0 + B[7]*n1 + B[8]*n2; if (z < .5f) return;
    float u = ((B[0]*n0 + B[1]*n1 + B[2]*n2)/z - .24f)/.2f, v = (B[3]*n0 + B[4]*n1 + B[5]*n2)/z/.2f, px = 0, py = 0, xi = 1; int k = 0;
    if (u < -.95f || u > 1.03f || fabsf(v) > .9f) return;
    for (int i = 0; i <= 5; i++) { float yj = xi; for (int j = 0; j <= 5 - i; j++) { px += c[2*k]*yj; py += c[2*k+1]*yj; yj *= v; k++; } xi *= u; }
    px -= x0; py -= y0; int ix = (int)rintf(px), iy = (int)rintf(py); if (ix < 3 || iy < 3 || ix > nx - 4 || iy > ny - 4) return;
    float gx[7], gy[7], q = .70710678f/sk; for (int i = 0; i < 7; i++) { float d = ix + i - 3 - px, e = iy + i - 3 - py; gx[i] = .5f*(erff((d + .5f)*q) - erff((d - .5f)*q)); gy[i] = .5f*(erff((e + .5f)*q) - erff((e - .5f)*q)); }
    float s = 0, w = 0, t = 0; for (int j = 0; j < 7; j++) for (int i = 0; i < 7; i++) { float p = gx[i]*gy[j], h = H[(iy + j - 3)*nx + ix + i - 3]; t += p*p; if (h < 1e8f) { s += p*h; w += p*p; } }
    if (w < .8f*t) return; F[o] = s/w; E[o] = sqrtf(bg[iy*nx + ix]/w); }
"""
class Failed(Exception):
    """a day that has data could not be mapped: nothing is stored, so that the next run tries again"""
_m = None
def kernel():
    global _m
    if _m is None: import cupy as cp; _m = cp.RawModule(code=_S)
    return _m.get_function("flux")
def background(H, bg):
    """subtract the smooth background of each frame in place"""
    import cupy as cp, cupyx.scipy.ndimage as nd
    ny, nx = H.shape[1:]; lim = 4*cp.sqrt(bg/GAIN)
    for n in range(len(H)):
        d = H[n]; m = nd.uniform_filter(nd.median_filter(d[::4, ::4], 7), 3); m = nd.map_coordinates(m, cp.stack(cp.meshgrid(cp.arange(ny)/4, cp.arange(nx)/4, indexing="ij")), order=1, mode="nearest")
        for w in (6., 4.): m = m + nd.gaussian_filter(cp.clip(d - m, -lim, lim), w, mode="nearest", truncate=3)
        H[n] = d - m
def mask(H, box, sol):
    """mark the pixels around planets and bright known asteroids (1e9)"""
    from vulcanoids.frames import xy
    b = I.Block.__new__(I.Block)
    for k in ("t", "S", "side", "coef"): setattr(b, k, np.array([s[k] for s in sol]))
    b.B = np.array([geom.basis(s, q) for s, q in zip(b.S, b.side)]); y, x = np.ogrid[box[2]:box[3], box[0]:box[1]]; import cupy as cp; x, y = cp.asarray(x), cp.asarray(y)
    for X, Y, V in b.planets().values():
        for n in np.flatnonzero(X > -200):
            r = float(np.clip(6*10**(.15*(6 - V[n])), 8, 110)); H[n][(x - X[n])**2 + (y - Y[n])**2 < r*r] = 1e9
            if V[n] < 2: a = int(X[n]) - box[0]; H[n, :, max(a - 5, 0):max(a + 7, 0)] = 1e9
    for u, v, V in b.small_bodies(vmax=13.).values():
        if V[0] > 50: continue
        for n in np.flatnonzero(np.isfinite(u)): X = xy(b.coef[n], u[n:n+1], v[n:n+1])[0]; r = 8 if V[n] < 11 else 5; H[n][(x - X[0])**2 + (y - X[1])**2 < r*r] = 1e9
def day_map(cur, sol, near, el=(3., 17.)):
    """cur: (names, box, frames) of the day, sol: its solutions, near: the same for the days beside it (or None), el: range of distances from the Sun (deg).  None if fewer than MINF frames are solved; Failed if there are enough but no node got a value"""
    import cupy as cp
    sol = days.facing(sol); names, box, D = cur; k = [i for i, n in enumerate(names) if n in sol]; s = [sol[names[i]] for i in k]
    if len(k) < MINF: return None
    e = np.array([1200/float(q["exp"]) for q in s], np.float32); H = cp.asarray(D[k])*cp.asarray(e)[:, None, None]; ny, nx = H.shape[1:]; Q = [H]
    for nb in near:
        if nb is None: continue
        d, b = nb[2], nb[1]; a = cp.full((len(d), ny, nx), cp.nan, cp.float32); x0, x1, y0, y1 = max(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), min(box[3], b[3])
        a[:, y0-box[2]:y1-box[2], x0-box[0]:x1-box[0]] = cp.asarray(d[:, y0-b[2]:y1-b[2], x0-b[0]:x1-b[0]]); Q.append(a)
    med = cp.empty((ny, nx), cp.float32)
    for y in range(0, ny, 64): q = cp.sort(cp.concatenate([a[:, y:y+64] for a in Q]), 0); c = cp.isfinite(q).sum(0); med[y:y+64] = cp.take_along_axis(q, cp.maximum(c - 1, 0)[None]//2, 0)[0]
    H -= med; bg = cp.maximum(med, 1000); background(H, bg); mask(H, box, s)
    B = np.array([geom.basis(q["S"], q["side"]) for q in s]); lonS = np.degrees(np.unwrap(np.arctan2(B[:, 2, 1], B[:, 2, 0]))); side = int(s[0]["side"])
    lo, hi = (lonS.min() + el[0], lonS.max() + el[1]) if side > 0 else (lonS.min() - el[1], lonS.max() - el[0]); c0 = int(lo/days.STEP); nc = int((hi - lo)/days.STEP) + 1
    lon, lat = cp.asarray(np.radians((c0 + np.arange(nc))*days.STEP), cp.float32), cp.asarray(np.radians(days.LAT), cp.float32); F = cp.empty((len(s), nc, days.NLAT), cp.float32); E = cp.empty_like(F); kr = kernel(); grid = (-(-days.NLAT//16), -(-nc//16)); bg = bg/GAIN
    for n, q in enumerate(s): kr(grid, (16, 16), (H[n], bg, np.int32(nx), np.int32(ny), np.float32(box[0]), np.float32(box[2]), cp.asarray(q["coef"], cp.float32), cp.asarray(B[n], cp.float32), lon, lat, np.int32(nc), np.int32(days.NLAT), np.float32(SK), F[n], E[n]))
    M, S = combine(F, E); g = np.flatnonzero(np.isfinite(M).any(1))
    if not len(g): raise Failed(f"no node of the sky got a value from {len(s)} frames")
    a, b = g[0], g[-1] + 1; return (M[a:b], S[a:b]), (c0 + int(a)) % days.NLON, dict(t=np.mean([q["t"] for q in s]), side=side, lonS=lonS.mean() % 360, S=np.mean([q["S"] for q in s], 0), nf=len(s))
def combine(F, E, lim=4.):
    """mean over the frames, each value limited to lim sigma from the median, and its error"""
    import cupy as cp
    def med(a): q = cp.sort(a, 0); c = cp.isfinite(q).sum(0); return cp.take_along_axis(q, cp.maximum(c - 1, 0)[None]//2, 0)[0], c
    m, c = med(F); sc = cp.maximum(1.4826*med(cp.abs(F - m))[0], med(E)[0]); w = cp.where(cp.isfinite(F), 1/E**2, 0); G = cp.where(cp.isfinite(F), m + cp.clip(F - m, -lim*sc, lim*sc), 0)
    W = w.sum(0); M = (w*G).sum(0)/W; S = cp.sqrt((w*w*sc*sc).sum(0))/W; bad = c < MINF; return cp.asnumpy(cp.where(bad, cp.nan, M)), cp.asnumpy(cp.where(bad, cp.nan, S))
def todo(sc, root=days.MAPS, rng=None):
    """days without an up-to-date map; an empty map of a day with enough solved frames comes from a failure and is made again"""
    o = []
    for d in days.available(sc):
        if rng and not rng[0] <= d <= rng[1]: continue
        f = days.path(sc, d, root); g = days.signature(sc, d)
        if os.path.exists(f):
            with np.load(f) as z:
                if str(z["sig"]) == g and (int(z["nf"]) or len(days.facing(days.solutions(sc, d))) < MINF): continue
        o.append((d, g))
    return o
def run(sc, jobs, root=days.MAPS, fake=None, say=print):
    """jobs: (day, signature) in order; fake: fakes.Fakes to add to the raw pixels.  Returns the days that failed: they, and days whose neighbour could not be read, get no map and are tried again by the next run"""
    have = set(days.available(sc)); t0 = time.time(); ok = 0; bad = []
    def get(d):
        for k in range(3):
            try:
                r = days.read(sc, d)
                if fake is not None: fake.add(r, days.solutions(sc, d))
                return r
            except Exception as e: err = e; time.sleep(1)
        raise Failed(f"cannot read {d}: {err!r}"[:160])
    with ThreadPoolExecutor(2) as ex:
        C = {}
        for i, (d, g) in enumerate(jobs):
            for x in [y for e, _ in jobs[i:i+2] for y in (days.shift(e, -1), e, days.shift(e, 1)) if y in have]:
                if x not in C: C[x] = ex.submit(get, x)
            for x in [x for x in C if x < days.shift(d, -1)]: C.pop(x)
            r = lambda x: C[x].result() if x in C else None; f = days.path(sc, d, root)
            for k in range(2):
                try: m = day_map(r(d), days.solutions(sc, d), [r(days.shift(d, -1)), r(days.shift(d, 1))]); break
                except Failed as e: m = e
            if isinstance(m, Failed): bad.append(d); say(f"{sc} {d}: NOT MAPPED, {m}"); continue
            if m is None: m = (np.full((8, days.NLAT), np.nan, np.float32),)*2, 0, dict(t=0., side=0, lonS=0., S=np.zeros(3), nf=0)       # remembered as empty
            else: ok += 1
            days.save(f, m[0], m[1], dict(m[2], sig=g))
    say(f"{sc}: {ok} of {len(jobs)} days mapped in {time.time()-t0:.0f} s, up to {jobs[-1][0]}" + (f"; {len(bad)} failed, run again to retry: {' '.join(bad)}" if bad else "")); return bad
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("sc"); p.add_argument("--limit", type=int, default=10**6); p.add_argument("--days", nargs=2); p.add_argument("--inject", type=int); p.add_argument("--out", default=days.MAPS); a = p.parse_args()
    j = todo(a.sc, a.out, a.days)[:a.limit]; fk = None
    if a.inject is not None: fk = fakes.Fakes(a.inject, a.sc, *a.days); os.makedirs(os.path.join(a.out, a.sc), exist_ok=True); fk.save(os.path.join(a.out, f"fakes_{a.sc}_{a.days[0]}.npz"))
    if j: run(a.sc, j, a.out, fk, lambda *x: print(*x, flush=True))
