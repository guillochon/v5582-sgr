"""Compare the passes of the Sun over every piece of sky and list what is brighter in one pass than in the others.
usage: python -m novae.sky <A|B> [--alt DIR]      -> cache/sky/<A|B>/<strip>.npz (or DIR/sky/...), redone only where the maps changed

A star at 5 deg from the ecliptic or less is watched for about 12 days in each orbit of the spacecraft (346 days for A).  For every pass, the
reference is the median of the other passes; the difference is averaged over 1, 2, 4, 8 days and the whole pass and compared with the noise, which
includes how much the node varies from pass to pass.  The same is done for the inverted difference: the control."""
import sys, os, glob, argparse, warnings, hashlib, time, numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from . import days, ROOT
W, PAD = 200, 8                                 # strip width and margin, nodes
WINDOWS = (1, 2, 4, 8, 99)
ZMIN, RISE, MINREF, FSYS = 6., .75, 3, .04      # lowest significance listed; excess over the reference flux (0.75 = 0.6 mag brighter); passes needed in the reference; error of a steady star, fraction of its flux
ZP = 20.56                                      # V of a star with map value 1 DN (from Gaia stars of V 6-11 in the maps of A; the same stars are 0.027 mag fainter in B)
ZBAR = 8.                                       # significance asked of a candidate
MAGS = np.arange(8, 15.5, .5)
warnings.filterwarnings("ignore", "(All-NaN|Mean of empty|Degrees of freedom)")
def index(sc, alt=None):
    """(day, file, first column, columns, t, side, lonS) of every non-empty map; maps in alt replace the normal ones"""
    o = []; al = {os.path.basename(f): f for f in glob.glob(os.path.join(alt, sc, "????????.npz"))} if alt else {}; cf = os.path.join(ROOT, "cache", f"index_{sc}.npy"); known = np.load(cf, allow_pickle=True).item() if os.path.exists(cf) else {}
    for f in sorted(glob.glob(os.path.join(days.MAPS, sc, "????????.npz"))):
        f = al.get(os.path.basename(f), f); k = (f, os.path.getmtime(f))
        if k not in known:
            with np.load(f) as z: known[k] = (int(z["col0"]), int(z["shape"][0]), float(z["t"]), int(z["side"]), float(z["lonS"]), str(z["sig"]), int(z["nf"]), z["S"].copy())
        if known[k][6]: o.append((os.path.basename(f)[:8], f, *known[k]))
    if not alt: np.save(cf, known)
    return o
def turns(ix):
    """number of the orbit in which each day falls, for a sky longitude: function lon -> array"""
    L = np.unwrap([x[6] for x in ix], period=360.) if ix else np.zeros(0)
    # gaps longer than half an orbit defeat unwrap: use the time
    t = np.array([x[4] for x in ix]); yr = 346.6 if ix and ix[0][1].replace("\\", "/").split("/")[-2] == "A" else 388.
    n = np.rint(((t - t[0])/yr*360 - (np.array([x[6] for x in ix]) - ix[0][6]))/360); L = np.array([x[6] for x in ix]) + 360*n; return lambda lon: np.rint((L - lon)/360).astype(int)
def strip_days(ix, k):
    """indices of the maps that touch strip k (with margin)"""
    return [i for i, x in enumerate(ix) if min((k*W - PAD - x[2]) % days.NLON, (x[2] - k*W + PAD) % days.NLON) < 2000 and ((k*W - PAD - x[2] + 9000) % days.NLON - 9000) < x[3] and ((k*W + W + PAD - x[2] + 9000) % days.NLON - 9000) > 0]
def cube(ix, sel, k):
    n = W + 2*PAD; F = np.full((len(sel), n, days.NLAT), np.nan, np.float32); S = F.copy()
    for a, i in enumerate(sel):
        r = days.load(ix[i][1]); o = (k*W - PAD - r["col0"] + 9000) % days.NLON - 9000; m = len(r["F"]); x0, x1 = max(o, 0), min(o + n, m)
        if x1 > x0: F[a, x0-o:x1-o], S[a, x0-o:x1-o] = r["F"][x0:x1], r["s"][x0:x1]
    return F, S
def tiles(a, f, nx=24, ny=26):
    """f over tiles of the last two axes, expanded again"""
    X, Y = a.shape[-2:]; o = np.empty_like(a); ex, ey = np.linspace(0, X, max(1, round(X/nx)) + 1).astype(int), np.linspace(0, Y, round(Y/ny) + 1).astype(int)
    for x0, x1 in zip(ex, ex[1:]):
        for y0, y1 in zip(ey, ey[1:]): q = a[..., x0:x1, y0:y1]; o[..., x0:x1, y0:y1] = f(q.reshape(*q.shape[:-2], -1))[..., None, None]
    return o
def passes(F, S, tid):
    """mean of the days of each pass, robust: (pass ids, means, number of days)"""
    ids = np.unique(tid); M = np.full((len(ids), *F.shape[1:]), np.nan, np.float32); N = np.zeros(M.shape, np.int16)
    for a, p in enumerate(ids): q = F[tid == p]; N[a] = np.isfinite(q).sum(0); M[a] = np.nanmedian(q, 0)
    return ids, M, N
def gains(F, R):
    """brightness scale of each day from the steady stars, in three bands of latitude"""
    g = np.ones(len(F), np.float32); G = np.ones((len(F), 1, days.NLAT), np.float32); ok = (R > 4000) & (R < 3e5) & (R >= maximum_filter(np.nan_to_num(R), 3)); e = np.linspace(0, days.NLAT, 4).astype(int)
    for d in range(len(F)):
        for a, b in zip(e, e[1:]):
            q = (F[d, :, a:b][ok[:, a:b]])/R[:, a:b][ok[:, a:b]]; q = q[np.isfinite(q)]
            if len(q) >= 15: G[d, 0, a:b] = np.clip(np.median(q), .7, 1.4)
    return G
ELONG = np.arange(1, 20, 2.)                    # deg from the Sun
STEADY = {"A": np.array([.072, .054, .049, .033, .0205, .016, .015, .016, .019, .027]), "B": np.array([.075, .0555, .052, .041, .032, .029, .029, .030, .031, .043])}     # normal scatter of steady stars in a daily map (medians over 4600 days of A, 2807 of B)
UNSTEADY = 2.                                   # a day is left out of a strip when its stars scatter this many times more than normal
def unsteady(F, R, el, sc="A"):
    """days whose steady stars disagree with the reference: poor pointing, or a comet or cloud over the strip"""
    G = F/gains(F, R); ok = (R > 4000) & (R < 3e5) & (R >= maximum_filter(np.nan_to_num(R), 3)); o = np.zeros(len(F), bool)
    for d in range(len(F)):
        q = G[d][ok]/R[ok]; q = q[np.isfinite(q)]
        if len(q) >= 15: o[d] = np.median(abs(q - np.median(q))) > UNSTEADY*np.interp(el[d], ELONG, STEADY[sc])
    return o
_x = np.arange(-3, 4); PSF = np.exp(-.5*(_x[:, None]**2 + _x[None]**2)/1.06**2)
def shape(D):
    """how much a 7 x 7 cutout looks like a star (correlation with the star's image, best of small offsets), and the offset"""
    D = np.where(np.isfinite(D), D, 0); best = (-1., 0., 0.)
    for a in np.arange(-.6, .61, .2):
        for b in np.arange(-.6, .61, .2):
            p = np.exp(-.5*((_x[:, None] - a)**2 + (_x[None] - b)**2)/1.06**2); p = p - p.mean(); d = D - D.mean(); c = float((p*d).sum()/np.sqrt((p*p).sum()*max((d*d).sum(), 1e-9)))
            if c > best[0]: best = (c, float(a), float(b))
    return best
def around(D):
    """13 x 13 cutout of a peak: deepest negative within 4 px, and mean level along its detector column 4-6 px away, as fractions of the peak"""
    p = np.nanmax(D[5:8, 5:8]); y, x = np.mgrid[-6:7, -6:7]; q = D[(x*x + y*y <= 16)]; ends = [np.nanmean(e) for e in (D[6, :3], D[6, -3:]) if np.isfinite(e).any()]
    return float(-np.nanmin(q)/p), float(max(ends)/p) if ends else 0.
def search(F, S, tid, t, only=None):
    """candidates of one strip (both signs), and the coverage of each pass"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); ids, M, N = passes(F, S, tid); F = F/gains(F, np.nanmedian(M, 0)); S = np.maximum(S, 1.); ids, M, N = passes(F, S, tid); cand, cov, series = [], [], []
        for a, p in enumerate(ids):
            if only is not None and p not in only: continue
            oth = np.arange(len(ids)) != a; O = np.where(N[oth] >= 2, M[oth], np.nan); n = np.isfinite(O).sum(0); R = np.nanmedian(O, 0); sc = 1.4826*np.nanmedian(abs(O - R), 0); sc = np.sqrt(uniform_filter(np.nan_to_num(sc)**2, 3)); R[n < MINREF] = np.nan
            if not np.isfinite(R).any(): continue
            d = np.flatnonzero(tid == p); d = d[np.argsort(t[d])]; D = F[d] - R; D = D - tiles(D, lambda q: np.nanmedian(q, -1)); s = np.maximum(S[d], 1.4826*tiles(abs(D), lambda q: np.nanmedian(q, -1))); w = np.where(np.isfinite(D), 1/s**2, 0); D0 = np.nan_to_num(D)
            sys2 = sc**2 + (FSYS*maximum_filter(np.nan_to_num(abs(R)), 3))**2; best = {1: None, -1: None}; cw, cd = (np.concatenate([np.zeros((1, *w.shape[1:])), np.cumsum(q, 0, dtype=np.float64)]) for q in (w, w*D0))
            for L in WINDOWS:
                L = min(L, len(d))
                for i in range(len(d) - L + 1):
                    if t[d[i+L-1]] - t[d[i]] > L + 2: continue
                    sw = cw[i+L] - cw[i]; m = np.where(sw > 0, (cd[i+L] - cd[i])/np.maximum(sw, 1e-12), 0); z = np.where((sw > 0) & np.isfinite(R), m/np.sqrt(1/np.maximum(sw, 1e-12) + sys2), 0)
                    for g in (1, -1):
                        if best[g] is None: best[g] = [np.zeros_like(z), np.zeros_like(z), np.zeros(z.shape, np.int16), np.zeros(z.shape, np.int16)]
                        b = best[g]; k = g*z > b[0]; b[0][k] = (g*z)[k]; b[1][k] = m[k]; b[2][k] = i; b[3][k] = L
                if L == len(d): break
            full = np.sqrt(1/np.maximum(cw[-1], 1e-12) + sys2); seen = (cw[-1] > 0) & np.isfinite(R); inn = np.zeros(seen.shape, bool); inn[PAD:-PAD] = True; nd = (w > 0).sum(0)
            lim = lambda q: [float((inn & seen & (nd >= 2) & (ZBAR*q < 10**(-.4*(v - ZP))) & (RISE*np.nan_to_num(R) < 10**(-.4*(v - ZP)))).sum()/(W*days.NLAT)) for v in MAGS]
            cov.append((p, float(t[d].mean()), len(d), float(nd[inn].mean()), float((inn & seen & (nd >= 2)).sum()/(W*days.NLAT)), *lim(full)))
            for g in (1, -1):
                z, m, i0, L = best[g]; pk = np.argwhere((z > ZMIN) & (z >= maximum_filter(z, 7)) & (abs(m) > RISE*np.clip(R, 0, None)) & inn)
                for x, y in pk:
                    if not 3 <= y < days.NLAT - 3: continue
                    q = slice(i0[x, y], i0[x, y] + L[x, y]); ww = w[q][:, x-3:x+4, y-3:y+4]; im = g*(ww*D0[q][:, x-3:x+4, y-3:y+4]).sum(0)/np.maximum(ww.sum(0), 1e-12); c, dx, dy = shape(im); big = np.full((13, 13), np.nan); x0, y0, y1 = x - 6, max(y - 6, 0), min(y + 7, days.NLAT); ww = w[q][:, x0:x+7, y0:y1]; u = ww.sum(0); big[:, y0-y+6:y1-y+6] = np.where(u > 0, g*(ww*D0[q][:, x0:x+7, y0:y1]).sum(0)/np.maximum(u, 1e-12), np.nan); neg, col = around(big); o = M[oth][:, x, y] - R[x, y]
                    ds = np.full(40, np.nan, np.float32); es = ds.copy(); ts = np.full(40, np.nan); kk = min(40, len(d)); ds[:kk], es[:kk], ts[:kk] = D[:kk, x, y], s[:kk, x, y], t[d[:kk]]; series.append((ts, ds, es))
                    cand.append((g, p, x, y, z[x, y], m[x, y], R[x, y], np.sqrt(sys2[x, y]), i0[x, y], L[x, y], (w[q][:, x, y] > 0).sum(), int(((g*D0[:, x, y]*np.sqrt(w[:, x, y])) > 3).sum()), n[x, y], int(np.nansum(g*o > .4*abs(m[x, y]))), c, dx, dy, neg, col))
    return cand, cov, series
def do(args):
    sc, k, alt, out, sig = args; ix = index(sc, alt); sel = strip_days(ix, k); lon = (k + .5)*W*days.STEP; tid = turns(ix)(lon)[sel]; t = np.array([ix[i][4] for i in sel]); F, S = cube(ix, sel, k)
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); bad = unsteady(F, np.nanmedian(passes(F, S, tid)[1], 0), np.array([abs((lon - ix[i][6] + 180) % 360 - 180) for i in sel]), sc); F[bad] = np.nan
    only = None if alt is None else set(tid[[i for i, j in enumerate(sel) if os.path.abspath(ix[j][1]).startswith(os.path.abspath(alt))]].tolist()); c, v, s = search(F, S, tid, t, only)
    c = np.array(c, float).reshape(-1, 19); c[:, 2] = (c[:, 2] + k*W - PAD) % days.NLON; f = os.path.join(out, sc, f"{k:03d}.npz"); os.makedirs(os.path.dirname(f), exist_ok=True); tm = f + ".tmp.npz"
    np.savez_compressed(tm, cand=c, cov=np.array(v, float).reshape(-1, 5 + len(MAGS)), bad=np.array([ix[i][0] for i, b in zip(sel, bad) if b], 'U8'), ts=np.array([x[0] for x in s]).reshape(-1, 40), ds=np.array([x[1] for x in s]).reshape(-1, 40), es=np.array([x[2] for x in s]).reshape(-1, 40), sig=sig); os.replace(tm, f); return k, len(c)
def main(sc, alt=None, workers=2, strips=None):
    from concurrent.futures import ProcessPoolExecutor
    code = open(os.path.abspath(__file__), "rb").read(); ix = index(sc, alt); out = os.path.join(alt, "sky") if alt else os.path.join(ROOT, "cache", "sky"); J = []; T = time.time()
    for k in range(days.NLON//W) if strips is None else strips:
        sel = strip_days(ix, k)
        if not sel or (alt and not any(os.path.abspath(ix[i][1]).startswith(os.path.abspath(alt)) for i in sel)): continue
        sig = hashlib.md5(code + repr([(ix[i][0], ix[i][7]) for i in sel]).encode()).hexdigest(); f = os.path.join(out, sc, f"{k:03d}.npz")
        if os.path.exists(f):
            with np.load(f) as z:
                if str(z["sig"]) == sig: continue
        J.append((sc, k, alt, out, sig))
    with ProcessPoolExecutor(workers) as ex: r = list(ex.map(do, J))
    print(f"{sc}: {len(J)} strips searched in {time.time()-T:.0f} s, {sum(x[1] for x in r)} raw peaks", flush=True)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("sc"); a.add_argument("--alt"); a.add_argument("--strips", type=int, nargs="*"); a = a.parse_args(); main(a.sc, a.alt, strips=a.strips)
