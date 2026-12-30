"""Recovery of the fakes, sky and time covered, part hidden from Earth, and the limit on missed novae.
usage: python -m novae.report <A|B>     -> results/limits_<sc>.md, results/fakes_<sc>.csv
       python -m novae.report A B       -> results/limits_AB.md: both spacecraft together"""
import sys, os, glob, numpy as np, pandas as pd
from . import ROOT, days, sky, vet, bodies, catalogues, fakes
from vulcanoids import geom
BINS = [(0, .6, "0.25-0.5 d"), (.6, 1.5, "1 d"), (1.5, 3, "2 d"), (3, 6, "4 d"), (6, 30, "over 6 d")]
def recovered(sc):
    """every fake with the time it was in the field (dseen), and the peak found at its place.  V is on the scale of the maps: a fake was given fewer counts than a real star of its nominal magnitude"""
    from scipy.interpolate import interp1d
    alt = os.path.join(ROOT, "cache", "inj"); d = vet.cuts(vet.load(sc, alt)); d = d[d.sign > 0]; ix = sky.index(sc, alt); out = []
    for f in sorted(glob.glob(os.path.join(alt, f"fakes_{sc}_*.npz"))):
        z = dict(np.load(f)); a = f[-12:-4]; b = [x for x in ix if a <= x[0] <= days.shift(a, 17)]
        for i in range(len(z["lon"])):
            seen = [x for x in b if 4 < abs((z["lon"][i] - x[6] + 180) % 360 - 180) < 15.5]
            if not seen: continue
            t = np.array([x[4] for x in seen]); T = float(np.clip(np.minimum(t + .5, z["t0"][i] + z["dur"][i]) - np.maximum(t - .5, z["t0"][i]), 0, 1).sum()); el = np.mean([abs((z["lon"][i] - x[6] + 180) % 360 - 180) for x in seen])
            q = d[(abs((d.lon - z["lon"][i] + 180) % 360 - 180) < .05) & (abs(d.lat - z["lat"][i]) < .05) & (d.t1 > t[0] - 1) & (d.t0 < t[-1] + 1)]; out.append((a, z["lon"][i], z["lat"][i], z["V"][i] + sky.ZP - fakes.ZP, z["dur"][i], T, el, len(q) > 0, q.V.iloc[0] if len(q) else np.nan, q.z.iloc[0] if len(q) else np.nan))
    return pd.DataFrame(out, columns="block lon lat V dur dseen elong found Vfound z".split())
def coverage(sc):
    """per strip and pass: longitude, mean time, days, fraction of the strip usable at each magnitude, elongation from the Sun seen from Earth"""
    o = []
    for f in sorted(glob.glob(os.path.join(ROOT, "cache", "sky", sc, "???.npz"))):
        k = int(os.path.basename(f)[:3])
        with np.load(f) as z: c = z["cov"]
        for r in c: o.append(((k + .5)*sky.W*days.STEP, *r))
    c = pd.DataFrame(o, columns=["lon", "turn", "t", "ndays", "dayseen", "seen", *[f"m{m:.1f}" for m in sky.MAGS]]); E = -bodies.planet("earth", c.t.values); L = np.degrees(np.arctan2(E[:, 1], E[:, 0])); c["earth_elong"] = abs((c.lon - L + 180) % 360 - 180); return c
def years(c, m, D, emax=999.):
    """effective years of watch over new stars that stay brighter than V = m for D days, averaged over the places of the known novae in the strip: an outburst counts if at least two of its days fall in a pass"""
    n = catalogues.novae(); n = n[abs(n.lat) < 5.]; k = (n.lon.values % 360 // (sky.W*days.STEP)).astype(int); q = c[c.earth_elong < emax]; e = (q[f"m{m:.1f}"]*np.clip(q.dayseen + D - 3, 0, None)/365.25).groupby((q.lon // (sky.W*days.STEP)).astype(int)).sum(); return float(np.mean([e.get(i, 0.) for i in k])), len(n)
def main(sc):
    F = recovered(sc); F.round(4).to_csv(os.path.join(ROOT, "results", f"fakes_{sc}.csv"), index=False); L = [f"# Sensitivity, spacecraft {sc}", "", f"{len(F)} fake new stars in {F.block.nunique()} blocks, added to the raw pixels at random places 4-15.5 deg from the Sun. Recovered (same cuts as the real search):", "", "| V | " + " | ".join(b[2] for b in BINS) + " |", "|---|" + "---|"*len(BINS)]
    e = np.arange(7, 14.6, .5)
    for a, b in zip(e, e[1:]): L.append(f"| {a:.1f}-{b:.1f} | " + " | ".join((lambda q: f"{int(q.found.sum())}/{len(q)}")(F[(F.V >= a) & (F.V < b) & (F.dseen > lo) & (F.dseen <= hi)]) for lo, hi, _ in BINS) + " |")
    A = sky.W*days.STEP*days.NLAT*days.STEP; c = coverage(sc); L += ["", f"## Sky and time covered", "", f"{len(c)} strip passes with a reference of {sky.MINREF} or more other passes. One strip is {A:.0f} square degrees. Exposure in square degree years at which a star that stays at the given V for the whole pass passes {vet.ZBAR:.0f} sigma, by elongation from the Sun as seen from Earth:", "", "| V | all | < 30 deg | < 20 deg | < 10 deg |", "|---|---|---|---|---|"]
    for m in (9., 10., 11., 12., 12.5, 13., 13.5, 14.): L.append(f"| {m:.1f} | " + " | ".join(f"{(c[f'm{m:.1f}']*c.dayseen/365.25*A)[c.earth_elong < x].sum():.0f}" for x in (999, 30, 20, 10)) + " |")
    L += ["", "## Limit on missed novae", "", f"Effective years of watch over a nova in the strip (places drawn from the {years(c, 10., 30)[1]} known novae within 5 deg of the ecliptic), by how long it stays brighter than V. With no new nova found, the 95% upper limit on the rate of unnoticed novae in the strip is 3 divided by the years (before the loss of about the fraction of fakes not recovered).", "", "| V, days brighter | years, any time | limit per year | years, < 30 deg from the Sun for Earth | limit per year |", "|---|---|---|---|---|"]
    for m in (9., 10., 11., 12.):
        for D in (10, 30, 60): a, b = years(c, m, D)[0], years(c, m, D, 30.)[0]; L.append(f"| {m:.0f}, {D} d | {a:.2f} | {3/max(a, 1e-9):.1f} | {b:.2f} | {3/max(b, 1e-9):.1f} |")
    open(os.path.join(ROOT, "results", f"limits_{sc}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); return F, c
def shared(a, b, m, D, emax=999.):
    """years of outburst dates that both spacecraft would have seen, averaged like years(): they count once"""
    n = catalogues.novae(); n = n[abs(n.lat) < 5.]; w = sky.W*days.STEP; o = {}
    for k in set((n.lon.values % 360 // w).astype(int)):
        p, q = (c[((c.lon // w).astype(int) == k) & (c.earth_elong < emax)] for c in (a, b)); h, g = (np.clip(c.dayseen.values + D - 3, 0, None)/2 for c in (p, q)); t, u = p.t.values[:, None], q.t.values[None]
        o[k] = float((np.clip(np.minimum(t + h[:, None], u + g[None]) - np.maximum(t - h[:, None], u - g[None]), 0, None)*p[f"m{m:.1f}"].values[:, None]*q[f"m{m:.1f}"].values[None]).sum()/365.25)
    return float(np.mean([o[k] for k in (n.lon.values % 360 // w).astype(int)]))
def both(scs=("A", "B")):
    """exposure and years of watch of the two spacecraft together; outburst dates that both would have seen count once"""
    A = sky.W*days.STEP*days.NLAT*days.STEP; C = [coverage(s) for s in scs]; ex = lambda c, m, x: (c[f"m{m:.1f}"]*c.dayseen/365.25*A)[c.earth_elong < x].sum(); L = ["# STEREO-" + " and ".join(scs) + " together", "", "Exposure in square degree years (" + " + ".join(scs) + "):", "", "| V | all | < 30 deg | < 20 deg | < 10 deg |", "|---|---|---|---|---|"]
    for m in (9., 10., 11., 12., 12.5, 13.): L.append(f"| {m:.1f} | " + " | ".join(" + ".join(f"{ex(c, m, x):.0f}" for c in C) + f" = {sum(ex(c, m, x) for c in C):.0f}" for x in (999, 30, 20, 10)) + " |")
    L += ["", "Effective years of watch over a nova in the strip (" + " + ".join(scs) + " - seen by both), and the 95% limit (3 divided by the years, before the loss):", "", "| V, days brighter | years, any time | limit per year | years, < 30 deg from the Sun for Earth | limit per year |", "|---|---|---|---|---|"]
    for m in (9., 10., 11., 12.):
        for D in (10, 30, 60): q = [([years(c, m, D, x)[0] for c in C], shared(*C, m, D, x)) for x in (999., 30.)]; L.append(f"| {m:.0f}, {D} d | " + " | ".join(" + ".join(f"{v:.2f}" for v in r) + f" - {h:.2f} = {sum(r) - h:.2f} | {3/max(sum(r) - h, 1e-9):.1f}" for r, h in q) + " |")
    open(os.path.join(ROOT, "results", "limits_" + "".join(scs) + ".md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
if __name__ == "__main__": both(sys.argv[1:]) if len(sys.argv) > 2 else main(sys.argv[1])
