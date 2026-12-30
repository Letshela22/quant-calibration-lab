"""European Black pricing and midpoint implied volatility in forward coordinates."""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def price(forward, strike, years, discount, vol, side):
    """Discounted European option price. Vol is annual in decimal units."""
    if side not in ("C", "P"):
        raise ValueError("side must be C or P")
    if not np.isfinite([forward, strike, years, discount, vol]).all():
        raise ValueError("non-finite Black input")
    if min(forward, strike, years, discount) <= 0 or vol < 0:
        raise ValueError("expected positive F, K, T, D and non-negative vol")
    sign = 1 if side == "C" else -1
    intrinsic = max(sign * (forward - strike), 0.)
    if vol == 0:
        return discount * intrinsic
    s = vol * math.sqrt(years)
    d1 = math.log(forward / strike) / s + .5 * s
    d2 = d1 - s
    # Compute the OTM option first to reduce cancellation and use parity.
    otm = 1 if strike >= forward else -1
    tv = otm * (forward * ndtr(otm * d1) - strike * ndtr(otm * d2))
    return float(discount * (intrinsic + tv))


def implied_vol(mid, forward, strike, years, discount, side):
    """Invert a strictly interior quote by bracketing the positive solution."""
    lower = price(forward, strike, years, discount, 0, side)
    upper = discount * (forward if side == "C" else strike)
    if not lower < mid < upper:
        raise ValueError(f"midpoint outside open price bounds ({lower}, {upper})")

    def residual(v):
        return price(forward, strike, years, discount, v, side) - mid

    hi = .5
    while residual(hi) < 0 and hi < 16:
        hi *= 2
    if residual(hi) < 0:
        raise ValueError("no root below the 1600% volatility cap")
    return brentq(residual, 0., hi, xtol=1e-13, rtol=1e-13)
