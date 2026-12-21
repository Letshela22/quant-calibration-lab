"""Heston (1993) stochastic volatility model: characteristic function, COS pricing, calibration.

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW^S_t
    dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW^v_t,   d<W^S, W^v>_t = rho dt

Parameters: v0 (initial variance), kappa (mean reversion), theta (long-run variance),
xi (vol of vol), rho (spot-vol correlation).
"""
from dataclasses import dataclass, astuple
import numpy as np
from scipy.optimize import least_squares

from .black_scholes import bs_vega, implied_vol


@dataclass
class HestonParams:
    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def feller(self) -> float:
        """Feller ratio 2*kappa*theta / xi^2. Above 1 keeps variance strictly positive."""
        return 2 * self.kappa * self.theta / self.xi**2


def char_func(u, T, p: HestonParams, r=0.0, q=0.0):
    """Characteristic function of log(S_T/S_0), 'little Heston trap' form (Albrecher et al., 2007),
    which avoids the branch-cut discontinuity of the original formulation."""
    v0, kappa, theta, xi, rho = astuple(p)
    iu = 1j * u
    d = np.sqrt((rho * xi * iu - kappa) ** 2 + xi**2 * (iu + u**2))
    g = (kappa - rho * xi * iu - d) / (kappa - rho * xi * iu + d)
    e = np.exp(-d * T)
    C = (kappa * theta / xi**2) * ((kappa - rho * xi * iu - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = ((kappa - rho * xi * iu - d) / xi**2) * ((1 - e) / (1 - g * e))
    return np.exp(iu * (r - q) * T + C + D * v0)


def _chi_psi(k, a, b, c, d):
    """COS payoff coefficients (Fang & Oosterlee, 2008)."""
    w = k * np.pi / (b - a)
    chi = (1.0 / (1 + w**2)) * (
        np.cos(w * (d - a)) * np.exp(d) - np.cos(w * (c - a)) * np.exp(c)
        + w * np.sin(w * (d - a)) * np.exp(d) - w * np.sin(w * (c - a)) * np.exp(c))
    psi = np.where(k == 0, d - c,
                   (np.sin(w * (d - a)) - np.sin(w * (c - a))) / np.where(k == 0, 1, w))
    return chi, psi


def _cumulants(T, p: HestonParams, r=0.0, q=0.0):
    """Mean and variance (first two cumulants) of log(S_T/S_0)."""
    v0, kappa, theta, xi, rho = astuple(p)
    e = np.exp(-kappa * T)
    c1 = (r - q) * T + (1 - e) * (theta - v0) / (2 * kappa) - 0.5 * theta * T
    c2 = (1 / (8 * kappa**3)) * (
        xi * T * kappa * e * (v0 - theta) * (8 * kappa * rho - 4 * xi)
        + kappa * rho * xi * (1 - e) * (16 * theta - 8 * v0)
        + 2 * theta * kappa * T * (-4 * kappa * rho * xi + xi**2 + 4 * kappa**2)
        + xi**2 * ((theta - 2 * v0) * e**2 + theta * (4 * e - 5) + 2 * v0)
        + 8 * kappa**2 * (v0 - theta) * (1 - e))
    return c1, c2


def cos_price(S, K, T, p: HestonParams, r=0.0, q=0.0, call=True, N=512, L=20):
    """European option prices for a vector of strikes at one maturity by the COS method.
    Prices the put (bounded payoff, numerically stable) and gets calls by put-call parity.

    Raise N for extreme parameters (e.g. xi above 1.5), where the density is sharply peaked."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    x = np.log(S / K)                          # shape (nK,)
    # Truncation range for log(S_T/K) = x + log(S_T/S_0). It must be shifted by x, so take the
    # widest range over the strikes; it must also contain 0, where the payoff has its kink.
    c1, c2 = _cumulants(T, p, r, q)
    width = L * np.sqrt(c2)
    a = min(x.min() + c1 - width, -width)
    b = max(x.max() + c1 + width, width)

    k = np.arange(N)
    u = k * np.pi / (b - a)
    phi = char_func(u, T, p, r, q)            # log(S_T/S_0)
    chi, psi = _chi_psi(k, a, b, a, 0.0)
    Vk = 2.0 / (b - a) * (-chi + psi)          # put payoff coefficients (per unit strike)
    terms = (phi * Vk)[None, :] * np.exp(1j * np.outer(x - a, u))
    terms[:, 0] *= 0.5
    put = K * np.exp(-r * T) * np.real(terms.sum(axis=1))
    put = np.maximum(put, 0.0)
    if call:
        return put + S * np.exp(-q * T) - K * np.exp(-r * T)
    return put


def model_vols(S, quotes, p: HestonParams, r=0.0, q=0.0):
    """Heston implied vols for a quotes table with columns T, K, from out-of-the-money options
    (puts below the forward, calls above). nan where the option is worth too little to invert."""
    out = np.empty(len(quotes))
    for T in np.unique(quotes["T"]):
        m = quotes["T"].values == T
        Ks = quotes["K"].values[m]
        is_call = Ks >= S * np.exp((r - q) * T)
        prices = np.where(is_call, cos_price(S, Ks, T, p, r, q, call=True),
                          cos_price(S, Ks, T, p, r, q, call=False))
        out[m] = [implied_vol(pr, S, k_, T, r, q, call=c) if pr > 1e-10 else np.nan
                  for pr, k_, c in zip(prices, Ks, is_call)]
    return out


BOUNDS = (np.array([1e-4, 0.05, 1e-4, 0.01, -0.99]),
          np.array([1.0, 15.0, 1.0, 3.0, 0.99]))


def calibrate(S, quotes, r=0.0, q=0.0, x0=None, vega_weighted=True, feller_penalty=0.0):
    """Calibrate Heston to market implied vols.

    quotes: DataFrame with columns T (years), K, iv (market implied vol).
    Objective: price errors divided by BS vega (a fast, smooth proxy for implied-vol errors),
    optionally with a soft penalty when the Feller condition is violated.
    Returns (HestonParams, scipy result).
    """
    from .black_scholes import bs_price
    Ts, Ks, ivs = quotes["T"].values, quotes["K"].values, quotes["iv"].values
    mkt = bs_price(S, Ks, Ts, r, q, ivs, call=True)
    vega = np.maximum(bs_vega(S, Ks, Ts, r, q, ivs), 1e-4) if vega_weighted else np.ones_like(Ks)
    groups = [(T, np.where(Ts == T)[0]) for T in np.unique(Ts)]

    def resid(x):
        p = HestonParams(*x)
        model = np.empty_like(mkt)
        for T, idx in groups:
            model[idx] = cos_price(S, Ks[idx], T, p, r, q, call=True)
        res = (model - mkt) / vega
        if feller_penalty:
            res = np.append(res, feller_penalty * max(0.0, 1 - p.feller()))
        return res

    if x0 is None:
        atm = ivs[np.argmin(np.abs(np.log(Ks / S)))]
        x0 = [atm**2, 2.0, atm**2, 0.5, -0.5]
    # Dividing by a tiny wing vega magnifies rounding error, so the default finite-difference step
    # (about 1e-8) gives a noisy Jacobian and a start-dependent stopping point. Use a larger step.
    res = least_squares(resid, x0, bounds=BOUNDS, method="trf", x_scale="jac", max_nfev=500,
                        diff_step=1e-5)
    return HestonParams(*res.x), res
