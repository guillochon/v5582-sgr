"""Fake new stars added to the raw pixels: constant brightness between two times, at a fixed place on the sky."""
import numpy as np
from . import days
from vulcanoids import geom
from vulcanoids.frames import xy
from vulcanoids.images import add_sources
ZP = 20.23                                      # V of a solar-colour star giving 1 DN per frame (survey photometry in ../stereo-data)
class Fakes:
    def __init__(self, seed, sc, d0, d1, n=220, mags=(7., 14.5), durs=(.25, .5, 1., 2., 4., 8., 99.)):
        """n fakes in the sky swept between the two days, at least 0.25 deg apart; duration 99 = the whole pass"""
        r = np.random.default_rng(seed); s = [q for d in days.available(sc) if d0 <= d <= d1 for q in days.solutions(sc, d).values()]; t = np.array([q["t"] for q in s]); o = np.argsort(t); t = t[o]; B = np.array([geom.basis(s[i]["S"], s[i]["side"]) for i in o])
        L = np.degrees(np.unwrap(np.arctan2(B[:, 2, 1], B[:, 2, 0]))); sd = np.array([s[i]["side"] for i in o]); self.lon, self.lat, self.t0, self.dur = (np.zeros(0),)*4
        while len(self.lon) < n:
            a, b = r.uniform(L[0] - 16, L[-1] + 16), r.uniform(-4.9, 4.9); e = (a - L)*sd; k = np.flatnonzero((e > 4) & (e < 15.5))
            if len(k) < 100 or (len(self.lon) and np.hypot(self.lon - a, self.lat - b).min() < .25): continue
            D = r.choice(durs); t0 = t[k[0]] - 1 if D > 90 else r.uniform(t[k[0]], max(t[k[0]], t[k[-1]] - D)); self.lon, self.lat, self.t0, self.dur = (np.r_[x, y] for x, y in zip((self.lon, self.lat, self.t0, self.dur), (a, b, t0, D)))
        self.V = r.uniform(*mags, n); self.n = np.stack([np.cos(np.radians(self.lat))*np.cos(np.radians(self.lon)), np.cos(np.radians(self.lat))*np.sin(np.radians(self.lon)), np.sin(np.radians(self.lat))], -1)
    def add(self, day, sol):
        names, (x0, x1, y0, y1), D = day
        for i, nm in enumerate(names):
            if nm not in sol: continue
            s = sol[nm]; on = (s["t"] >= self.t0) & (s["t"] <= self.t0 + self.dur); q = self.n[on] @ geom.basis(s["S"], s["side"]).T; k = q[:, 2] > .5; u, v = q[k, 0]/q[k, 2], q[k, 1]/q[k, 2]; g = (u > .05) & (u < .33) & (abs(v) < .18)
            if not g.any(): continue
            P = xy(s["coef"], u[g], v[g]); F = 10**(-.4*(self.V[on][k][g] - ZP))*float(s["exp"])/1200; im = np.zeros((1024, 1024), np.float32); add_sources(im, P[:, 0], P[:, 1], F); D[i] += im[y0:y1, x0:x1]
    def save(self, f): np.savez(f, lon=self.lon % 360, lat=self.lat, t0=self.t0, dur=self.dur, V=self.V)
