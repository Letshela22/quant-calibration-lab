"""Create a repeatable option chain from a jump diffusion independent of SVI."""
from math import exp, sqrt
from pathlib import Path
import numpy as np
import pandas as pd
from .pricing import price

ROOT = Path(__file__).resolve().parent
EXPIRIES = (30, 60, 90, 135, 180, 270, 365)
SPOT, RATE, YIELD = 75000., .08, .03  # illustrative constants only


def mixture(forward, strike, t, discount, side):
    """Poisson mixture conditional on n lognormal jumps; parameters are annual."""
    intensity, mu, jump_sd, diffusion = .85, -.095, .12, .165
    h = mu + .5 * jump_sd**2
    compensator = intensity * (exp(h) - 1) * t
    prob, total, mass = exp(-intensity * t), 0., 0.
    for n in range(32):
        conditional_f = forward * exp(n * h - compensator)
        conditional_iv = sqrt(diffusion**2 + n * jump_sd**2 / t)
        total += prob * price(conditional_f, strike, t, discount, conditional_iv, side)
        mass += prob
        prob *= intensity * t / (n + 1)
    if abs(1 - mass) > 1e-13:
        raise ArithmeticError("increase Poisson truncation")
    return total


def generate(seed=2026):
    rng = np.random.default_rng(seed)
    rows = []
    for days in EXPIRIES:
        t = days / 365
        f, d = SPOT * exp((RATE - YIELD) * t), exp(-RATE * t)
        for i in range(-8, 9):
            strike, side = f * exp(i * .02), ("P" if i < 0 else "C")
            fair = mixture(f, strike, t, d, side)
            half = min(.2 * fair, .25 + .005 * fair)
            mid = fair + half * rng.uniform(-.75, .75)
            split = "tenor" if days == 135 else ("strike" if abs(i) in (2, 6) else "fit")
            rows.append((days, f, d, strike, side, round(mid-half, 4), round(mid+half, 4), split))
    return pd.DataFrame(rows, columns="days forward discount strike side bid ask split".split())


if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    generate().to_csv(ROOT / "data" / "quotes.csv", index=False, float_format="%.15g")
