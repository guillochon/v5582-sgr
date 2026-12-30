"""Which days are on disk, their frames and plate solutions, and the store of daily sky maps.

A daily sky map holds, for every node of a grid fixed on the sky (ecliptic J2000, 0.02 deg = 1 px), the mean flux in DN per frame that a
point source at the node would have.  Files: cache/maps/<A|B>/<YYYYMMDD>.npz, about 0.1 MB each."""
import os, glob, re, datetime as dt, numpy as np
from . import ROOT, VULC
STEP = .02                                      # node spacing, deg
NLON, NLAT = 18000, 520                         # longitude 0..360, latitude -5.2..5.2 (column i is at i*STEP, row j at (j + .5)*STEP - 5.2)
LAT = (np.arange(NLAT) + .5)*STEP - NLAT*STEP/2
BLK = 8                                         # noise is stored per 8 x 8 nodes
SOFT, UNIT = 33., 1.5                            # stored fluxes have steps of 1.5 sigma, growing to 3% of the flux for bright stars
MAPS = os.path.join(ROOT, "cache", "maps")
def packed(sc): return os.path.join(VULC, "cache", "packed", sc)
def available(sc): return sorted(os.path.basename(f)[:8] for f in glob.glob(os.path.join(packed(sc), "????????.npz")))
def shift(day, k): return f"{dt.datetime.strptime(day, '%Y%m%d') + dt.timedelta(k):%Y%m%d}"
_sol = {}
def solutions(sc, day):
    """plate solutions of the good frames of a day, {frame name: dict}, merged over the blocks that hold the day"""
    if (sc, None) not in _sol: _sol[sc, None] = sorted(re.search(r"_(\d{8})_ast", f).group(1) for f in glob.glob(os.path.join(VULC, "cache", f"{sc}_????????_ast.npz")))
    o = {}
    for a in _sol[sc, None]:
        if not a <= day <= shift(a, 21): continue
        if (sc, a) not in _sol:
            for k in [k for k in _sol if k[1] and k[1] < shift(a, -40)]: _sol.pop(k)
            with np.load(os.path.join(VULC, "cache", f"{sc}_{a}_ast.npz")) as z: z = {k: z[k] for k in z.files}
            g = np.flatnonzero((z["rms"] < .2) & (z["maperr"] < .1)); D = {}
            for i in g: n = re.split(r"[\\/]", str(z["path"][i]))[-1]; D.setdefault(n[:8], {})[n] = {k: z[k][i] for k in ("t", "S", "side", "coef", "exp", "dur", "rms")}
            _sol[sc, a] = D
        for n, s in _sol[sc, a].get(day, {}).items():
            if n not in o or s["rms"] < o[n]["rms"]: o[n] = s
    return o
def facing(sol):
    """the solutions of the frames that look to the same side of the Sun as most of the day: on 51 days (23 of A, 28 of B) the spacecraft was turned over for some hours and saw the sky on the other side"""
    side = 1 if sum(int(s["side"]) for s in sol.values()) >= 0 else -1; return {n: s for n, s in sol.items() if int(s["side"]) == side}
def read(sc, day):
    """(names, box, float32 frames cropped to the box); the file is open only while its bytes are read"""
    from vulcanoids import pack
    f = os.path.join(packed(sc), day + ".npz")
    with open(f, "rb") as h: b = h.read()
    import io
    with np.load(io.BytesIO(b)) as z: z = {k: z[k] for k in z.files}
    n, q = zip(*pack.quanta(z)); return list(n), tuple(int(v) for v in z["box"]), np.stack([pack.dequant(x).astype(np.float32) for x in q])
def signature(sc, day):
    """changes when the day's frames or solutions change, or when a neighbouring day (used for the background) appears"""
    s = solutions(sc, day); f = lambda d: os.path.exists(os.path.join(packed(sc), d + ".npz")); return f"{len(s)}{int(f(shift(day, -1)))}{int(f(shift(day, 1)))}{'turned' if len(facing(s)) < len(s) else ''}"
def path(sc, day, root=MAPS): return os.path.join(root, sc, day + ".npz")
def save(f, F, col0, meta):
    """F (ncol, NLAT, NaN = no data), s: noise (same shape)"""
    F, s = F; n = -(-F.shape[0]//BLK)*BLK; F = np.pad(F, ((0, n - F.shape[0]), (0, 0)), constant_values=np.nan); s = np.pad(s, ((0, n - len(s)), (0, 0)), constant_values=np.nan)
    b = s.reshape(n//BLK, BLK, NLAT//BLK, BLK).transpose(0, 2, 1, 3).reshape(n//BLK, NLAT//BLK, -1); import warnings
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); m = np.nanmedian(b, -1).astype(np.float32)
    S = np.kron(m, np.ones((BLK, BLK), np.float32)); ok = np.isfinite(F) & np.isfinite(S) & (S > 0); q = np.zeros(F.shape, np.int32); q[ok] = np.rint(SOFT*np.arcsinh(F[ok]/S[ok]/SOFT/UNIT)); q = np.where(ok, np.clip(q, -999, 9999), -9999).astype(np.int16)
    import lzma
    os.makedirs(os.path.dirname(f), exist_ok=True); t = f + ".tmp.npz"; lo = q.astype(np.int8); hi = ((q - lo) >> 8).astype(np.int8)
    np.savez(t, q=np.frombuffer(lzma.compress(lo.tobytes() + hi.tobytes(), preset=4), np.uint8), shape=np.array(q.shape), s=m, col0=col0, **meta); os.replace(t, f)
def load(f):
    """dict with F, s (ncol, NLAT; NaN = no data), col0 and the other stored values"""
    import lzma
    with np.load(f) as z: r = {k: z[k] for k in z.files}
    v = np.frombuffer(lzma.decompress(r.pop("q").tobytes()), np.int8).reshape(2, *r["shape"]); q = v[0].astype(np.int16) + (v[1].astype(np.int16) << 8)
    S = np.kron(r["s"], np.ones((BLK, BLK), np.float32)); r["F"] = np.where(q == -9999, np.nan, S*SOFT*UNIT*np.sinh(np.maximum(q, -999)/SOFT)).astype(np.float32); r["s"] = S; r["col0"] = int(r["col0"]); return r
