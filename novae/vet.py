"""Cut the raw peaks to star-like brightenings, name the known variables, novae and moving bodies among them.
usage: python -m novae.vet <A|B>     -> results/candidates_<sc>.csv (real), and the counts of the inverted control

Cuts: star-like (shape > 0.8), above 3 sigma on at least two days (a faulty pixel crosses 50 px of sky a day and cannot do this), above the bar ZBAR, no dark side as deep as NEG of the
peak (a star that is only displaced, or a variable neighbour), and not part of a bleeding column (level COL of the peak 4-6 px along the column)."""
import sys, os, glob, numpy as np, pandas as pd
from . import ROOT, days, sky, catalogues, bodies
COLS = "sign turn x y z flux ref sys first ndays nseen n3 npass nother shape dx dy neg col".split()
NEAR = {"A": 8, "B": 10}
SHAPE, N3, ZBAR, NEG, COL = .8, 2, sky.ZBAR, .5, .35
def load(sc, root=None):
    o = []
    for f in sorted(glob.glob(os.path.join(root or os.path.join(ROOT, "cache"), "sky", sc, "???.npz"))):
        with np.load(f) as z: c, ts, ds, es = z["cand"], z["ts"], z["ds"], z["es"]
        if not len(c): continue
        d = pd.DataFrame(c, columns=COLS); g = d.sign.values[:, None]*ds/es; on = g > 3; i = d["first"].astype(int).values; j = i + d.ndays.astype(int).values - 1; r = np.arange(len(d)); d["t0"], d["t1"], d["p0"], d["p1"] = ts[r, i], ts[r, j], np.nanmin(ts, 1), np.nanmax(ts, 1); d["peak"] = np.nanmax(np.where(np.isfinite(g), d.sign.values[:, None]*ds, np.nan), 1); d["frac"] = on.sum(1)/np.isfinite(g).sum(1); o.append(d)
    d = pd.concat(o, ignore_index=True); d["lon"] = (d.x + d.dx)*days.STEP % 360; d["lat"] = days.LAT[d.y.astype(int)] + d.dy*days.STEP; d["V"] = sky.ZP - 2.5*np.log10(d.flux.abs()); d["ra"], d["dec"] = catalogues.equ(d.lon.values, d.lat.values); return d
def cuts(d, zbar=ZBAR):
    """star-like peaks above the bar, strongest first; a second peak within 5 px in the same pass belongs to the first"""
    d = d[(d["shape"] > SHAPE) & (d.n3 >= N3) & (d.z > zbar) & (d.neg < NEG) & (d.col < COL)].sort_values("flux", key=abs, ascending=False); keep = []; seen = {}
    for r in d.itertuples():
        k = (r.sign, r.turn); near = any((abs((r.lon - a + 180) % 360 - 180) < .1) and abs(r.lat - b) < .1 for a, b in seen.get(k, []))
        if not near: seen.setdefault(k, []).append((r.lon, r.lat)); keep.append(r.Index)
    return d.loc[keep]
def tree(lon, lat):
    from scipy.spatial import cKDTree
    a, b = np.radians(lon), np.radians(lat); p = np.c_[np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)]; return cKDTree(p), p
def name(d, sc):
    """adds the match with variables, novae and moving bodies.  HI-1 sees red light, in which a Mira is 2-5 mag brighter than in V or blue, so Miras and other long-period variables count at any listed magnitude if they are within 1.2 px"""
    v = catalogues.vsx(); n = catalogues.novae(); tv, _ = tree(v.lon.values, v.lat.values); tn, _ = tree(n.lon.values, n.lat.values); _, p = tree(d.lon.values, d.lat.values); r = lambda px: np.radians(px*days.STEP); out = []
    for q, c in zip(p, d.itertuples()):
        m = v.iloc[tv.query_ball_point(q, r(2.))]; red = m.variability_type.astype(str).str.match("M(?!ISC)|SR|L(?!ERI)"); m = m[(m.max_mag < c.V + 1.5) | (red & (np.hypot((m.lon - c.lon)*np.cos(np.radians(c.lat)), m.lat - c.lat) < 1.2*days.STEP)) | m.variability_type.astype(str).str.match("N(?!SIN)")].sort_values("max_mag"); big = m[(m.min_mag - m.max_mag > .8) | (m.min_mag < m.max_mag) | m.min_mag.isna() | m.variability_type.astype(str).str.match("M|N|UG|SR|L|ZAND")]; m = big.assign(px=np.hypot((big.lon - c.lon)*np.cos(np.radians(c.lat)), big.lat - c.lat)).sort_values("px"); k = tn.query(q)
        nv = n.iloc[k[1]] if k[0] < r(2.5) else None; (bd, bn, bv), gh = bodies.nearest(sc, c.lon, c.lat, c.t0, c.t1)
        out.append((m["name"].iloc[0] if len(m) else "", m.variability_type.iloc[0] if len(m) else "", m.max_mag.iloc[0] if len(m) else np.nan, nv["name"] if nv is not None else "", c.t0 - nv.jd if nv is not None else np.nan, bn if bd < 6 else "", bd, gh))
    o = d.copy(); o[["vsx", "vsx_type", "vsx_max", "nova", "days_after", "body", "body_px", "venus_ghost_px"]] = pd.DataFrame(out, index=d.index, columns=list("abcdefgh")); return o
def label(o, near=8):          # reflections: the laws are good to about 3 px, for STEREO-B to 10
    return np.where(o.nova != "", "nova", np.where(o.vsx != "", "variable", np.where((o.body != "") | (o.venus_ghost_px < near), "body", "")))
def chance(p, sc):
    """fraction of the candidates that would get a name by chance: the same places shifted by 0.2-0.4 deg"""
    return float(np.mean([(label(name(p.assign(lon=(p.lon + a) % 360, lat=p.lat + b), sc), NEAR[sc]) != "").mean() for a, b in ((.2, 0), (-.2, 0), (.3, .1), (-.3, -.1), (.4, 0), (-.4, 0))]))
def main(sc):
    d = load(sc); c = cuts(d); p, q = c[c.sign > 0], c[c.sign < 0]; o = name(p, sc); o["known"] = label(o, NEAR[sc]); os.makedirs(os.path.join(ROOT, "results"), exist_ok=True); o.round(4).to_csv(os.path.join(ROOT, "results", f"candidates_{sc}.csv"), index=False); q.round(4).to_csv(os.path.join(ROOT, "results", f"control_{sc}.csv"), index=False)
    print(f"{sc}: {len(p)} brightenings above {ZBAR} sigma, control {len(q)}; known: {o.known.value_counts().to_dict()}; {chance(p, sc):.3f} of them would be named by chance", flush=True); return o, q
if __name__ == "__main__": main(sys.argv[1])
