import numpy as np
from novae import days, sky
def star(F, i, j, f, w=1.06):
    x, y = np.mgrid[:F.shape[-2], :F.shape[-1]]; return F + f*np.exp(-.5*((x - i)**2 + (y - j)**2)/w**2).astype(np.float32)
def made(seed=0, npass=6, nday=10):
    """a strip with steady stars and noise: F, S, turn of each day, times"""
    r = np.random.default_rng(seed); n = sky.W + 2*sky.PAD; base = np.zeros((n, days.NLAT), np.float32)
    for _ in range(250): base = star(base, r.uniform(0, n), r.uniform(0, days.NLAT), 10**r.uniform(2.5, 4.5))
    F = base + r.normal(0, 60, (npass*nday, n, days.NLAT)).astype(np.float32); return F, np.full(F.shape, 60, np.float32), np.repeat(np.arange(npass), nday), np.concatenate([1000 + 346*p + np.arange(nday) for p in range(npass)]).astype(float)
def test_new_star_found_and_only_that():
    F, S, tid, t = made(); q = np.flatnonzero(tid == 2)[3:7]; F[q] = star(F[q], 90.3, 200.2, 1500); c, v, s = sky.search(F, S, tid, t); c = np.array(c); top = c[c[:, 4].argmax()]
    assert top[0] == 1 and top[1] == 2 and abs(top[2] - 90) <= 1 and abs(top[3] - 200) <= 1 and top[9] == 4 and top[8] == 3 and top[14] > .9; assert (c[:, 0] == -1).sum() == 0 and len(c) <= 3
def test_steady_and_repeating_stars():
    F, S, tid, t = made(1); q = np.flatnonzero((tid == 1) | (tid == 4)); F[q] = star(F[q], 60, 300, 3000); c = np.array(sky.search(F, S, tid, t)[0]); assert set(c[:, 1]) <= {1, 4} and (c[:, 13] >= 1).all()
def test_unsteady_day_is_flagged():
    F, S, tid, t = made(4); F[13] = np.roll(F[13], 1, 1); F[20] = star(F[20], 60, 300, 9000); b = sky.unsteady(F, np.median(F, 0), np.full(len(F), 12.)); assert np.flatnonzero(b).tolist() == [13]
def test_too_few_passes_gives_nothing():
    F, S, tid, t = made(2, 3); assert sky.search(F, S, tid, t)[0] == []
def test_day_file_round_trip(tmp_path):
    r = np.random.default_rng(3); F = r.normal(0, 400, (100, days.NLAT)).astype(np.float32); F[20:30, 50:60] = 2e6; F[5] = np.nan; s = np.full(F.shape, 50, np.float32); f = str(tmp_path/"A"/"20100101.npz"); days.save(f, (F, s), 17990, dict(sig="x")); z = days.load(f); g = np.isfinite(F)
    assert z["col0"] == 17990 and np.isnan(z["F"][5]).all() and (abs(z["F"][:100][g] - F[g]) <= 40 + .02*abs(F[g])).all()
def test_shape_of_star_and_streak():
    x, y = np.mgrid[-3:4, -3:4]; g = lambda a, b: np.exp(-.5*((x/a)**2 + (y/b)**2)); assert sky.shape(g(1.06, 1.06))[0] > .99; assert sky.shape(g(9, 1.))[0] < .75; assert sky.shape(g(.3, .3))[0] < .85
def test_turns_across_zero():
    ix = [("d", "m/A/x", 0, 640, 1000. + k*346.6/36, 1, (350 + 10*k) % 360, "", 30) for k in range(80)]; f = sky.turns(ix); T = f(5.); L = 350 + 10*np.arange(80); assert (T == np.rint((L - 5)/360)).all()
def test_displaced_star_and_column():
    x, y = np.mgrid[-6:7, -6:7]; g = lambda a, b, s=1.06, u=1.06: np.exp(-.5*(((x - a)/s)**2 + ((y - b)/u)**2)); n, c = sky.around(g(0, 0)); assert n < .01 and c < .01
    n, c = sky.around(g(0, 0) - .9*g(-1.5, 0)); assert n > .5; D = g(0, 0, 1.06, 30); D[:, 9:] = np.nan; assert sky.around(D)[1] > .9
def test_outburst_seen_by_both_counts_once():
    import pandas as pd; from novae import report, catalogues
    c = pd.DataFrame([(l, 100., 13., 1., 90.) for l in np.arange(2, 360, 4.)], columns="lon t dayseen m10.0 earth_elong".split())
    y = report.years(c, 10., 30)[0]; assert np.isclose(y, 40/365.25) and np.isclose(report.shared(c, c, 10., 30), y) and report.shared(c, c.assign(t=200.), 10., 30) == 0
