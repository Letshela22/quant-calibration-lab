"""Black-Scholes-Merton pricing and implied volatility (continuous dividend / foreign rate q)."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S, K, T, r, q, sigma, call=True):
    """European option price under Black-Scholes-Merton."""
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_vega(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S, K, T, r, q, call=True, lo=1e-4, hi=5.0):
    """Implied volatility by Brent's method. Returns nan if price is outside no-arbitrage bounds."""
    intrinsic = max(0.0, (S * np.exp(-q * T) - K * np.exp(-r * T)) * (1 if call else -1))
    upper = S * np.exp(-q * T) if call else K * np.exp(-r * T)
    if not (intrinsic - 1e-12 < price < upper):
        return np.nan
    f = lambda s: bs_price(S, K, T, r, q, s, call) - price
    try:
        return brentq(f, lo, hi, xtol=1e-10)
    except ValueError:
        return np.nan
