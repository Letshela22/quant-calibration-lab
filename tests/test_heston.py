import numpy as np
import pandas as pd
from scipy.integrate import quad

from calib import HestonParams, bs_price, char_func, cos_price, implied_vol, calibrate, model_vols
from calib.heston import _cumulants

P = HestonParams(v0=0.04, kappa=1.5, theta=0.05, xi=0.6, rho=-0.7)
S, r, q = 100.0, 0.08, 0.03


def lewis_call(K, T, p):
    """Lewis (2001) single-integral formula. Checks the COS step only: it shares char_func."""
    k = np.log(S / K) + (r - q) * T
    f = lambda u: np.real(np.exp(1j * u * k) * char_func(u - 0.5j, T, p, 0, 0)) / (u**2 + 0.25)
    integral = quad(f, 0, 200, limit=500)[0]
    return S * np.exp(-q * T) - np.sqrt(S * K) * np.exp(-(r + q) * T / 2) / np.pi * integral


def test_bs_implied_vol_roundtrip():
    price = bs_price(S, 110, 0.5, r, q, 0.23)
    assert abs(implied_vol(price, S, 110, 0.5, r, q) - 0.23) < 1e-8


def test_char_func_normalised():
    assert abs(char_func(0.0, 1.0, P, r, q) - 1) < 1e-12


def test_cos_matches_lewis_integral():
    for T in (0.25, 1.0, 3.0):
        Ks = np.array([70, 90, 100, 110, 140.0])
        cos = cos_price(S, Ks, T, P, r, q)
        ref = np.array([lewis_call(K, T, P) for K in Ks])
        assert np.max(np.abs(cos - ref)) < 1e-6, (T, cos, ref)


def test_put_call_parity():
    Ks = np.linspace(60, 150, 10)
    c = cos_price(S, Ks, 1.0, P, r, q, call=True)
    p = cos_price(S, Ks, 1.0, P, r, q, call=False)
    assert np.allclose(c - p, S * np.exp(-q) - Ks * np.exp(-r), atol=1e-10)


def test_calibration_recovers_parameters():
    rows = []
    for T in (0.25, 0.5, 1.0, 2.0):
        for m in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2):
            K = S * m * np.exp((r - q) * T)
            price = cos_price(S, [K], T, P, r, q)[0]
            rows.append((T, K, implied_vol(price, S, K, T, r, q)))
    quotes = pd.DataFrame(rows, columns=["T", "K", "iv"])
    fit, res = calibrate(S, quotes, r, q)
    true = np.array([P.v0, P.kappa, P.theta, P.xi, P.rho])
    got = np.array([fit.v0, fit.kappa, fit.theta, fit.xi, fit.rho])
    assert np.allclose(got, true, rtol=0.02), got


def qe_terminal_spot(T, p, steps, paths, seed=1):
    """Andersen (2008) quadratic-exponential simulation. Uses the SDE only, never char_func."""
    rng = np.random.default_rng(seed)
    dt, e = T / steps, np.exp(-p.kappa * T / steps)
    k0 = -p.rho * p.kappa * p.theta / p.xi * dt
    k1 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) - p.rho / p.xi
    k2 = 0.5 * dt * (p.kappa * p.rho / p.xi - 0.5) + p.rho / p.xi
    k3 = 0.5 * dt * (1 - p.rho**2)
    x, v = np.full(paths, (r - q) * T), np.full(paths, p.v0)
    for _ in range(steps):
        m = p.theta + (v - p.theta) * e
        s2 = v * p.xi**2 * e / p.kappa * (1 - e) + p.theta * p.xi**2 / (2 * p.kappa) * (1 - e) ** 2
        psi = s2 / m**2
        c = 2 / np.minimum(psi, 1.5)
        b2 = c - 1 + np.sqrt(c * (c - 1))
        quadratic = m / (1 + b2) * (np.sqrt(b2) + rng.standard_normal(paths)) ** 2
        pr = np.maximum((psi - 1) / (psi + 1), 0.0)
        u = rng.random(paths)
        exponential = np.where(u <= pr, 0.0, np.log((1 - pr) / (1 - u)) * m / (1 - pr))
        v_new = np.where(psi <= 1.5, quadratic, exponential)
        x += k0 + k1 * v + k2 * v_new + np.sqrt(k3 * (v + v_new)) * rng.standard_normal(paths)
        v = v_new
    return S * np.exp(x)


def test_cos_matches_monte_carlo():
    """Fully independent of the characteristic function: within 4 standard errors."""
    T = 1.0
    ST = qe_terminal_spot(T, P, steps=100, paths=200_000)
    for K, call in ((80, False), (95, False), (105, True), (125, True)):
        pay = np.exp(-r * T) * np.maximum(ST - K if call else K - ST, 0)
        se = pay.std() / np.sqrt(len(pay))
        assert abs(cos_price(S, K, T, P, r, q, call=call)[0] - pay.mean()) < 4 * se, (K, call)


def test_cumulants_match_char_func():
    """Mean and variance agree with numerical derivatives of log(char_func), including low kappa,
    and the variance stays positive over the calibration bounds."""
    h = 1e-3
    for p in (P, HestonParams(0.04, 0.3, 0.06, 0.7, -0.7), HestonParams(0.04, 0.05, 0.05, 0.7, -0.7)):
        for T in (1 / 12, 1.0, 5.0):
            up, dn = np.log(char_func(h, T, p, r, q)), np.log(char_func(-h, T, p, r, q))
            c1, c2 = _cumulants(T, p, r, q)
            assert np.isclose(c1, ((up - dn) / (2j * h)).real, rtol=1e-4)
            assert np.isclose(c2, (-(up + dn) / h**2).real, rtol=1e-4)
    rng = np.random.default_rng(0)
    for x in rng.uniform([1e-4, 0.05, 1e-4, 0.01, -0.99], [1, 15, 1, 3, 0.99], (2000, 5)):
        for T in (1 / 365, 1 / 12, 1.0, 10.0):
            assert _cumulants(T, HestonParams(*x))[1] > 0


def test_far_strikes_short_maturity():
    """A 1-week call at K = 2S is worthless and a call at K = S/2 is worth its forward value."""
    p, T = HestonParams(0.045, 2.0, 0.055, 0.7, -0.75), 1 / 52
    assert abs(cos_price(S, 200, T, p, r, q)[0]) < 1e-10
    assert abs(cos_price(S, 50, T, p, r, q)[0] - (S * np.exp(-q * T) - 50 * np.exp(-r * T))) < 1e-8
    low_kappa = HestonParams(0.04, 0.5, 0.05, 0.7, -0.7)
    for K in (50, 75, 100, 125, 200):
        assert abs(cos_price(S, K, 1 / 12, low_kappa, r, q)[0] - lewis_call(K, 1 / 12, low_kappa)) < 1e-5


def test_calibration_independent_of_start():
    Ts = (1 / 12, 0.5, 2.0)
    quotes = pd.DataFrame([(T, S * m) for T in Ts for m in np.linspace(0.75, 1.25, 11)], columns=["T", "K"])
    quotes["iv"] = model_vols(S, quotes, P, r, q)
    assert quotes["iv"].notna().all()
    quotes["iv"] += np.random.default_rng(7).normal(0, 0.003, len(quotes))
    kappas = [calibrate(S, quotes, r, q, x0=x0)[0].kappa
              for x0 in ([0.02, 0.5, 0.1, 0.3, 0.0], [0.15, 6.0, 0.03, 1.5, -0.3], [0.05, 3.0, 0.15, 1.0, -0.9])]
    assert np.ptp(kappas) < 1e-3, kappas
