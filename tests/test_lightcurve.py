import numpy as np
from novae import lightcurve
def test_flux_of_a_nova_on_a_star_and_a_slope():
    r = np.random.default_rng(0); x, y = np.mgrid[:40, :40]; s = lambda f, a, b: f*np.exp(-.5*((x - a)**2 + (y - b)**2)/1.06**2); G = np.stack([[s(8000, 21, 20) + s(3000, 12, 25) + 50*e*x + r.normal(0, 20, x.shape) for e in range(5)] for _ in range(7)]).astype(np.float32); G[2, 1:4] += s(2000, 20.3, 19.8)
    M = lightcurve.measure(G, 20.3, 19.8); assert np.allclose(M[2, 1:4], 2000, atol=120) and np.nanmax(abs(np.delete(M, 2, 0))) < 120 and abs(M[2, 0]) < 120
