"""Daily brightness of a known nova in the pass nearest its discovery.   usage: python -m novae.lightcurve <A|B> "V5582 Sgr"   -> results/lc_<name>_<sc>.csv

For every day the image of a star (plus a sloping background) is fitted to the 7 x 7 nodes around the place, after subtracting the median map of the other passes at the
same distance from the Sun, because the background there changes along a pass.  The same measurement on each other pass, against the rest, gives the error; so do 40 places nearby."""
import sys, os, warnings, numpy as np, pandas as pd
from . import ROOT, days, sky, catalogues
def fit(D, dx, dy):
    """flux of a star at the offset (dx, dy) from the middle of each 7 x 7 cutout, with a free sloping background"""
    x = np.arange(-3, 4); p = np.exp(-.5*((x[:, None] - dx)**2 + (x[None] - dy)**2)/1.06**2); X, Y = np.meshgrid(x, x, indexing="ij"); A = np.stack([p.ravel(), np.ones(49), X.ravel(), Y.ravel()], 1); o = np.full(len(D), np.nan)
    for i, d in enumerate(D.reshape(len(D), 49)):
        g = np.isfinite(d)
        if g.sum() > 40: o[i] = np.linalg.lstsq(A[g], d[g], rcond=None)[0][0]
    return o
def measure(G, x, y):
    """G: flux by (pass, elongation bin, column, row) -> excess of each pass over the median of the others"""
    i, j = int(round(x)), int(round(y)); C = G[:, :, i-3:i+4, j-3:j+4]; return np.stack([fit(C[a] - np.nanmedian(np.delete(C, a, 0), 0), x - i, y - j) for a in range(len(C))])
def main(sc, nm):
    warnings.simplefilter("ignore"); n = catalogues.novae(); n = n[n["name"] == nm].iloc[0]; ix = sky.index(sc); k = int(n.lon // 4); sel = sky.strip_days(ix, k); F, S = sky.cube(ix, sel, k); t = np.array([ix[i][4] for i in sel]); tid = sky.turns(ix)((k + .5)*4)[sel]
    F = F/sky.gains(F, np.nanmedian(sky.passes(F, S, tid)[1], 0)); el = np.array([abs((n.lon - ix[i][6] + 180) % 360 - 180) for i in sel]); ids = np.unique(tid); E = np.arange(4, 17); G = np.full((len(ids), len(E), *F.shape[1:]), np.nan, np.float32); T = np.full(G.shape[:2], np.nan)
    for i in range(len(F)):
        a, e = np.searchsorted(ids, tid[i]), int(round(el[i])) - E[0]
        if 0 <= e < len(E): G[a, e], T[a, e] = F[i], t[i]
    x, y = n.lon/days.STEP - k*sky.W + sky.PAD, (n.lat - days.LAT[0])/days.STEP; M = measure(G, x, y); p = np.nanargmin(np.nanmin(abs(T - n.jd), 1)); err = 1.4826*np.nanmedian(abs(np.delete(M, p, 0)), 0)
    r = np.random.default_rng(1); Q = [measure(G, x + a, y + b)[p] for a, b in r.uniform(-30, 30, (60, 2)) if np.hypot(a, b) > 7 and 4 < x + a < F.shape[1] - 5 and 4 < y + b < days.NLAT - 5][:40]; near = 1.4826*np.nanmedian(abs(np.array(Q)), 0)
    e = np.fmax(err, near); f = M[p]; V = lambda q: sky.ZP - 2.5*np.log10(np.maximum(q, 1.)); from astropy.time import Time; g = np.isfinite(f); o = pd.DataFrame(dict(jd=T[p], date=[Time(q, format="jd").iso[:16] if np.isfinite(q) else "" for q in T[p]], days_from_discovery=T[p] - n.jd, elongation=E, flux=f, error=e, scatter_passes=err, scatter_places=near, V=np.where(f > 2*e, V(f), np.nan), V_bright=V(f + e), V_faint=np.where(f > e, V(f - e), np.nan)))[g].sort_values("jd")
    print(o.round(3).to_string(index=False)); print("the other passes, flux:"); [print("%+6.0f d" % np.nanmean(T[a] - n.jd), " ".join("%6.0f" % v for v in M[a])) for a in range(len(ids)) if a != p]; o.round(4).to_csv(os.path.join(ROOT, "results", f"lc_{nm.replace(' ', '_')}_{sc}.csv"), index=False); return o
if __name__ == "__main__": main(*sys.argv[1:3])
