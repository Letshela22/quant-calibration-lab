import numpy as np
import pandas as pd
from scipy.integrate import quad

from calib import HestonParams, bs_price, char_func, cos_price, implied_vol, calibrate

P = HestonParams(v0=0.04, kappa=1.5, theta=0.05, xi=0.6, rho=-0.7)
S, r, q = 100.0, 0.08, 0.03


def lewis_call(K, T, p):
    """Independent benchmark: Lewis (2001) single-integral formula."""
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
