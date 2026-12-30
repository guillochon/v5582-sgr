"""Where the known planets, asteroids and comets were, and the reflections of Venus and Jupiter, as distances from a fixed point of the sky."""
import os, re, glob, numpy as np
from . import VULC, days
from vulcanoids import geom, images as I
def block(sc, t0, t1):
    """images.Block with the good frames of the days between two times (JD)"""
    from astropy.time import Time
    d = Time([t0 - .5, t1 + .5], format="jd").strftime("%Y%m%d"); x = str(d[0]); s = []
    while x <= str(d[1]): s += list(days.solutions(sc, x).values()); x = days.shift(x, 1)
    s = sorted((q for q in s if t0 - .3 <= q["t"] <= t1 + .3), key=lambda q: q["t"])[::4]; b = I.Block.__new__(I.Block)
    for k in ("t", "S", "side", "coef"): setattr(b, k, np.array([q[k] for q in s]))
    b.B = np.array([geom.basis(a, q) for a, q in zip(b.S, b.side)]); return b
def planet(name, t):
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    T = Time(t, format="jd", scale="utc"); e = np.radians(23.4392911); R = np.array([[1, 0, 0], [0, np.cos(e), np.sin(e)], [0, -np.sin(e), np.cos(e)]]); return (get_body_barycentric(name, T) - get_body_barycentric("sun", T)).xyz.to_value("au").T @ R.T
def mirror(c):
    """point of the tangent plane through which the camera of STEREO-A reflects a planet, from a frame's astrometry: near the centre of the detector; its vertical offset changes sign while the camera flies upside down"""
    from vulcanoids.frames import xy; from scipy.optimize import fsolve
    a, s = (fsolve(lambda p: np.asarray(xy(c, p[:1], p[1:]))[0] - X, [.246, 0.]) for X in ([511.5, 511.5], [611.5, 511.5])); return a + [-.00319, -.00168 if s[0] < a[0] else .00168]
def reflections(sc, b):
    """[(frames, tangent-plane positions)] of the compact reflections inside the camera; laws fitted in vulcanoids' scripts/check.py (commits bea6394, 6c0b6fa).
    A: Venus mirrored about 0.81 and 1.53 times as far out, and Jupiter 0.81 times (found by the comet search).  B: Venus only, 0.61 times"""
    o = []
    for p in ("venus", "jupiter") if sc == "A" else ("venus",):
        v = np.einsum("nij,nj->ni", b.B, planet(p, b.t) - b.S); k = v[:, 2] > 0; w = v[k, :2]/v[k, 2:]
        if not k.any(): continue
        if sc == "B": o.append((k, np.array([.40141, .00111]) - .6078*w)); continue
        a = mirror(b.coef[len(b.t)//2]); d = w - a; r = (d**2).sum(1)[:, None]; g = a - d*(.81426 - 2.4999*r + 34.574*r**2); g[r[:, 0] > .04] = 9.; o.append((k, g))      # planets over 11 deg from the axis are outside the image and the fit
        if p == "venus": c = np.array([.24804, 0]); o.append((k, c - 1.53*(w - c)))
    return o
_z = {}
def table(name):
    if name not in _z: _z[name] = dict(np.load(os.path.join(VULC, "data", name + ".npz")))
    return _z[name]
def nearest(sc, lon, lat, t0, t1, vmax=15.):
    """(distance in px, name, V) of the known body that came closest to the point between the two times; and of the reflections of Venus and Jupiter"""
    from scipy.interpolate import CubicSpline
    b = block(sc, t0, t1); a, c = np.radians(lon), np.radians(lat); n = np.array([np.cos(c)*np.cos(a), np.cos(c)*np.sin(a), np.sin(c)]); best = (999., "", 99.)
    if not len(b.t): return best, 999.
    sep = lambda P: np.degrees(np.arccos(np.clip(((P - b.S)/np.linalg.norm(P - b.S, axis=-1)[..., None]) @ n, -1, 1)))/days.STEP
    for p in ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"):
        d = sep(planet(p, b.t)); best = min(best, (float(d.min()), p, 0.))
    for f, cm in (("small_bodies", 0), ("comets", 1)):
        z = table(f); g = float(z["t0"]) + float(z["dt"])*np.arange(z["pos"].shape[1]); k = np.flatnonzero((g > b.t[0] - 45) & (g < b.t[-1] + 45)); P = CubicSpline(g[k], np.nan_to_num(z["pos"][:, k].astype(float), nan=1e3), axis=1)(b.t); r = np.linalg.norm(P, axis=2); D = np.linalg.norm(P - b.S, axis=2)
        com = np.ones(len(P), bool) if cm else z["comet"].astype(bool); H = z["M1"] if cm else z["H"]; V = np.where(com[:, None], 5*np.log10(D) + 10*np.log10(r) + (H[:, None] if cm else 0), H[:, None] + 5*np.log10(r*D)); d = np.where(V < vmax + (2 if cm else 0), sep(P), 999); j = int(np.argmin(d.min(1))); best = min(best, (float(d[j].min()), str(z["name"][j]), float(V[j].min())))
    q = np.einsum("nij,j->ni", b.B, n); gh = min((float(np.hypot(*(q[k, :2]/q[k, 2:] - g).T).min()/I.DU/2) for k, g in reflections(sc, b)), default=999.); return best, gh
