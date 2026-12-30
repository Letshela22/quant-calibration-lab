"""Bounded raw-SVI fits, total-variance interpolation and static checks."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Smile:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    @classmethod
    def from_floor(cls, v, b, rho, m, sigma):
        # v is the minimum total variance over the whole smile.
        return cls(v - b * sigma * np.sqrt(1 - rho**2), b, rho, m, sigma)

    def terms(self, k):
        """Return total variance and its first two derivatives in log-moneyness."""
        x = np.asarray(k) - self.m
        h = np.hypot(x, self.sigma)
        w = self.a + self.b * (self.rho * x + h)
        return w, self.b * (self.rho + x / h), self.b * self.sigma**2 / h**3


def calibrate(k, iv, t):
    """Fit in IV units with equal quote weights and three deterministic starts."""
    k, iv = np.asarray(k), np.asarray(iv)
    if (k.ndim != 1 or k.shape != iv.shape or len(np.unique(k)) < 6
            or not np.isfinite([*k, *iv, t]).all() or min(iv) <= 0 or t <= 0):
        raise ValueError("need at least six distinct valid strikes and positive IV and T")

    def residual(x):
        variance = Smile.from_floor(*x).terms(k)[0]
        return 1e4 * (np.sqrt(variance / t) - iv)

    def jacobian(x):
        # Chain rule through the variance floor. Columns: v, b, rho, m, sigma.
        v, b, rho, m, sigma = x
        z = k - m
        h, c = np.hypot(z, sigma), np.sqrt(1 - rho**2)
        shape = rho*z + h - sigma*c
        dw = np.column_stack([np.ones_like(z), shape, b*(z + sigma*rho/c),
                              -b*(rho + z/h), b*(sigma/h - c)])
        return dw * (5e3 / np.sqrt(t * (v + b*shape)))[:, None]

    candidates = []
    for rho, m, sigma in [(-.65, .01, .10), (-.3, -.04, .2), (.2, .06, .06)]:
        x0 = [min(.99, t * min(iv)**2), .06 * np.sqrt(min(t, 1)), rho, m, sigma]
        opt = least_squares(residual, x0, jac=jacobian, x_scale="jac", max_nfev=2500,
                            bounds=([1e-10, 1e-8, -.999, -.6, .002],
                                    [1., .999, .999, .6, 1.5]))
        if opt.success and np.isfinite(opt.cost):
            candidates.append(opt)
    if not candidates:
        raise RuntimeError(f"no fit converged at T={t}")
    best = min(candidates, key=lambda x: x.cost)
    return Smile.from_floor(*best.x), len(candidates), int(best.nfev)


def bracket(knots, days):
    if not np.isfinite(days) or days < knots[0] or days > knots[-1]:
        raise ValueError("maturity outside fitted interval")
    j = max(1, int(np.searchsorted(knots, days)))
    lo, hi = knots[j-1], knots[j]
    return lo, hi, (days - lo)/(hi - lo)


class Surface:
    def __init__(self, smiles, domain=(-.16, .16)):
        self.smiles = dict(smiles)
        self.days = sorted(smiles)
        self.domain = domain
        if len(self.days) < 2 or self.days[0] <= 0 or domain[0] >= domain[1]:
            raise ValueError("invalid surface grid")

    def terms(self, k, days):
        k = np.asarray(k)
        if (not np.isfinite(k).all() or np.any(k < self.domain[0]-1e-10)
                or np.any(k > self.domain[1]+1e-10)):
            raise ValueError("log-moneyness outside shared strike range")
        lo, hi, u = bracket(self.days, days)
        a, b = self.smiles[lo].terms(k), self.smiles[hi].terms(k)
        return tuple((1-u)*x + u*y for x, y in zip(a, b))

    def iv(self, k, days):
        return np.sqrt(self.terms(k, days)[0] * 365 / days)

    def check(self, n=321):
        """Check g(k) and calendar increments at daily intervals on a finite grid."""
        k = np.linspace(*self.domain, n)
        dates = sorted(set(np.arange(self.days[0], self.days[-1], 1.)) | set(self.days))
        w, wp, wpp = np.array([self.terms(k, d) for d in dates]).transpose(1, 0, 2)
        if not np.isfinite(w).all() or w.min() <= 0:
            raise ValueError("invalid total variance grid")
        g = (1 - k*wp/(2*w))**2 - (wp**2/4)*(1/w + .25) + wpp/2
        dw = np.diff(w, axis=0)
        return dict(k_min=float(k[0]), k_max=float(k[-1]), k_count=n, days_count=len(dates),
                    min_g=float(g.min()), min_delta_w=float(dw.min()),
                    negative_g=int((g < -1e-10).sum()), calendar_decreases=int((dw < -1e-10).sum()))
