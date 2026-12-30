"""Known objects near the ecliptic, fetched once from public services into cache/: variable stars (AAVSO VSX, from HEASARC) and novae (list of K. Mukai).
usage: python -m novae.catalogues"""
import io, os, re, time, numpy as np, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from . import ROOT, days
from vulcanoids import geom
TAP = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"; VSX, NOVAE = (os.path.join(ROOT, "cache", f) for f in ("vsx.csv", "novae.html"))
def tap(q):
    from astropy.io.votable import parse_single_table
    for k in range(4):
        try: r = requests.post(TAP, data=dict(REQUEST="doQuery", LANG="ADQL", QUERY=q, MAXREC=1000000), timeout=200); r.raise_for_status(); return parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
        except Exception as e: err = e; time.sleep(4*(k + 1))
    raise err
def ecl(ra, de): n = geom.eq2ecl(np.asarray(ra, float), np.asarray(de, float)); return np.degrees(np.arctan2(n[..., 1], n[..., 0])) % 360, np.degrees(np.arcsin(n[..., 2]))
def equ(lon, lat): a, b = np.radians(lon), np.radians(lat); return geom.ecl2eq(np.stack([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)], -1))
def vsx():
    """variables that reach V = 14.5 at most 5.4 deg from the ecliptic, all novae, dwarf novae and Miras there, and named red variables to 18"""
    if not os.path.exists(VSX):
        def get(a, w=3.):
            """one slice of right ascension; the server cuts long answers without a word, so the rows are counted first and long slices halved"""
            l = np.linspace(0, 360, 3601); r, d = equ(l, 0*l); k = (abs((r - a - w/2 + 180) % 360 - 180) <= w/2 + 1); lo, hi = d[k].min() - 6.2, d[k].max() + 6.2
            q = f"FROM aavsovsx WHERE ra >= {a} AND ra < {a+w} AND dec BETWEEN {lo:.3f} AND {hi:.3f} AND (max_mag < 14.5 OR variability_type LIKE 'N%' OR variability_type LIKE 'UG%' OR variability_type LIKE 'SRA%' OR (variability_type LIKE 'M%' AND variability_type NOT LIKE 'MISC%') OR ((variability_type LIKE 'SR%' OR variability_type LIKE 'L%') AND max_mag < 18 AND name NOT LIKE 'Gaia%'))"; n = int(tap("SELECT COUNT(*) AS n " + q).iloc[0, 0])
            if n > 20000: return pd.concat([get(a, w/2), get(a + w/2, w/2)])
            o = tap("SELECT name, ra, dec, variability_type, max_mag, min_mag, period, epoch " + q)
            if len(o) != n: raise RuntimeError(f"variables at RA {a}: {len(o)} of {n} rows")
            return o
        with ThreadPoolExecutor(4) as ex: d = pd.concat(ex.map(get, range(0, 360, 3)))
        d["lon"], d["lat"] = ecl(d.ra, d.dec); d = d[abs(d.lat) < 5.4]; d.to_csv(VSX, index=False)
    return pd.read_csv(VSX)
def novae():
    """name, date (JD), listed magnitude, lon, lat of the novae in Mukai's list"""
    from astropy.time import Time
    o = []; t = open(NOVAE, encoding="utf8").read()
    for row in re.split(r"<TR>", t, flags=re.I)[1:]:
        c = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", x)).strip() for x in re.split(r"<TD[^>]*>", row, flags=re.I)[1:]]
        if len(c) < 4: continue
        p = re.match(r"(\d+) (\d+) ([\d.]+) ([+-]?)(\d+) (\d+) ?([\d.]*)", c[1].replace("\u2212", "-")); d = re.match(r"(\d{4})-(\d\d)-(\d\d)", c[2]); m = re.search(r"[\d.]+", c[3])
        if not p or not d: continue
        ra = 15*(int(p[1]) + int(p[2])/60 + float(re.sub(r"\.+", ".", p[3]))/3600); de = (int(p[5]) + int(p[6])/60 + float(re.sub(r"\.+", ".", p[7]) or 0)/3600)*(-1 if p[4] == "-" else 1); l, b = ecl(ra, de); o.append((re.split(r" (?:Nova|Nove|\(|PNV)", c[0])[0], Time(d[0]).jd, float(m[0]) if m else np.nan, float(l), float(b)))
    return pd.DataFrame(o, columns=["name", "jd", "mag", "lon", "lat"])
if __name__ == "__main__":
    d = vsx(); print(len(d), "variables;", d.variability_type.astype(str).str.match("N").sum(), "novae,", d.variability_type.astype(str).str.match("M").sum(), "Miras")
    r = requests.get("https://asd.gsfc.nasa.gov/Koji.Mukai/novae/novae.html", timeout=60); print(r.status_code, len(r.text)); r.ok and open(NOVAE, "w", encoding="utf8").write(r.text)
