import os, numpy as np, pytest
from novae import bodies, catalogues, days, VULC
have = os.path.exists(os.path.join(VULC, "data", "small_bodies.npz")) and len(days.available("A")) > 0
def test_ecliptic_round_trip():
    ra, de = catalogues.equ(np.array([10., 266.]), np.array([1., -4.])); l, b = catalogues.ecl(ra, de); assert np.allclose(l, [10, 266]) and np.allclose(b, [1, -4])
@pytest.mark.skipif(not have, reason="needs the STEREO data")
def test_planet_is_recognised():
    """a point placed on a planet in the field is matched with it, and a point 1 deg beside it is not"""
    for d in days.available("A")[::5]:
        s = list(days.solutions("A", d).values())
        if not s: continue
        t = s[0]["t"]; S = s[0]["S"]; z = -S/np.linalg.norm(S)
        for p in ("mercury", "venus", "jupiter", "saturn"):
            q = bodies.planet(p, np.array([t]))[0] - S; q /= np.linalg.norm(q); e = np.degrees(np.arccos(q @ z))
            if 5 < e < 14:
                lo, la = np.degrees(np.arctan2(q[1], q[0])), np.degrees(np.arcsin(q[2])); assert bodies.nearest("A", lo, la, t, t + .1)[0][1] == p; assert bodies.nearest("A", lo, la + 1, t, t + .1)[0][0] > 5 or bodies.nearest("A", lo, la + 1, t, t + .1)[0][1] != p; return
    pytest.fail("no planet found in the field")
@pytest.mark.skipif(not have, reason="needs the STEREO data")
def test_reflection_of_venus():
    """same place as the law of vulcanoids' check.py gives, for a day with Venus near the axis"""
    from vulcanoids import geom
    for d in days.available("A")[::3]:
        s = list(days.solutions("A", d).values())
        if not s: continue
        t = s[0]["t"]; b = bodies.block("A", t, t + .1); o = bodies.reflections("A", b) if len(b.t) else []
        if not o or not o[0][0].all(): continue
        v = np.einsum("nij,nj->ni", b.B, bodies.planet("venus", b.t) - b.S); w = (v[:, :2]/v[:, 2:])[0]; a = bodies.mirror(b.coef[len(b.t)//2])
        if np.hypot(*(w - a)) > .1: continue
        r = ((w - a)**2).sum(); g = a - (w - a)*(.81426 - 2.4999*r + 34.574*r**2); assert np.allclose(o[0][1][0], g); assert len(o) >= 2
        n = np.array([g[0], g[1], 1.]) @ b.B[0]; n /= np.linalg.norm(n); lo, la = np.degrees(np.arctan2(n[1], n[0])), np.degrees(np.arcsin(n[2])); assert bodies.nearest("A", lo, la, b.t[0], b.t[0])[1] < 4; assert bodies.nearest("A", lo, la + 1, b.t[0], b.t[0])[1] > 8; return
    pytest.fail("Venus never near the axis")
