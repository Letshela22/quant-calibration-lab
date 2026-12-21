# Quant Calibration Lab

A model calibration library in Python, built one asset class at a time: equity (Heston), interest
rates (Hull-White 1F) and FX (SABR). Each model gets a pricer tested against an independent
benchmark, a calibration routine, and a written note on where the model breaks.

**Status:** Heston is done. Hull-White and SABR are next.

## Heston (equity)

```
dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW^S_t
dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW^v_t,     d<W^S, W^v>_t = rho dt
```

| Piece | Implementation |
| --- | --- |
| Characteristic function | "Little Heston trap" form (Albrecher et al., 2007), so no branch-cut jumps at long maturities |
| Pricing | COS method (Fang & Oosterlee, 2008), pricing the put and using put-call parity for calls, with a cumulant-based truncation range shifted for strike |
| Benchmarks | Lewis (2001) integral, within 1e-6 of COS at the tested parameters; Andersen QE Monte Carlo, which does not use the characteristic function, within 4 standard errors |
| Calibration | `scipy.optimize.least_squares` (trust-region reflective, bounded) minimising price error divided by Black-Scholes vega, a fast stand-in for implied-vol error |
| Checks | Feller ratio reported; optional soft Feller penalty |

### Results on a synthetic surface (55 quotes, 30 bp noise)

The demo builds a surface from known parameters across 5 maturities (1 month to 2 years), adds
30 vol bp of random noise to imitate bid-ask and stale quotes, then calibrates.

| Param | True | Fitted |
| --- | --- | --- |
| v0 | 0.0450 | 0.0442 |
| kappa | 2.000 | 2.078 |
| theta | 0.0550 | 0.0550 |
| xi | 0.700 | 0.709 |
| rho | -0.750 | -0.756 |

RMSE is 25 vol bp against the noisy quotes, in line with the noise added. Against the noise-free
surface it is 13 vol bp, so the fit recovers the true surface better than the quotes do. Exact fitted values can shift slightly with NumPy/SciPy versions.

![Heston fit](results/heston_fit.png)

### Known limitations (what a validator would raise)

1. **Short-dated skew:** Heston struggles to produce steep skew under 1 month. Fixes are adding
   jumps (Bates) or using local-stochastic vol.
2. **kappa is weakly identified:** across 200 noisy surfaces its fitted value varies by about 7%,
   the most of any parameter. Its errors offset theta (correlation -0.83) and xi (0.60). Test day-to-day stability before trusting it for hedging.
3. **Feller is violated (0.46):** this is common in equity calibrations. Simulation schemes must
   handle v = 0, e.g. Andersen QE rather than plain Euler.
4. **Vega weighting:** dividing by vega approximates implied-vol error but slightly distorts the
   deep wings. Full implied-vol residuals are more accurate but slower.
5. **Extreme parameters need more COS terms:** with xi of 1.5 or more, prices at the default N = 512
   were off by up to 0.08 on a spot of 100 in stress tests. Raise `N` in `cos_price` for these.

## Project layout

```
calib/
  black_scholes.py   Black-Scholes-Merton price, vega, implied vol (Brent)
  heston.py          Heston characteristic function, COS pricer, calibration
tests/
  test_heston.py     9 tests (see below)
scripts/
  heston_demo.py     calibrate to a surface, print a report, save the fit chart
data/                synthetic surface written by the demo; put your own CSVs here
results/             fit report, fitted vols and chart
```

## Run it

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest -q                                  # 9 tests
python scripts/heston_demo.py                        # synthetic surface
python scripts/heston_demo.py data/my_surface.csv    # your own: columns T,K,iv (edit S, r, q in the script)
```

## Tests

| Test | What it checks |
| --- | --- |
| `test_bs_implied_vol_roundtrip` | Black-Scholes price → implied vol recovers the input vol to 1e-8 |
| `test_char_func_normalised` | Heston characteristic function equals 1 at u = 0 |
| `test_cos_matches_lewis_integral` | COS prices match the Lewis (2001) integral to 1e-6 at 3 maturities and 5 strikes |
| `test_put_call_parity` | COS calls and puts satisfy put-call parity to 1e-10 |
| `test_calibration_recovers_parameters` | Calibrating to a noise-free Heston surface recovers all 5 parameters within 2% |
| `test_cos_matches_monte_carlo` | COS prices match an Andersen QE simulation within 4 standard errors |
| `test_cumulants_match_char_func` | Truncation mean and variance match derivatives of the characteristic function; variance is positive across the calibration bounds |
| `test_far_strikes_short_maturity` | Far strikes at 1 week and low kappa at 1 month price correctly |
| `test_calibration_independent_of_start` | Three different starting points give the same kappa to 1e-3 on noisy quotes |

## Roadmap

- [x] Black-Scholes pricer and implied vol
- [x] Heston: COS pricer, Lewis benchmark, calibration, fit plot
- [ ] Heston on real data: calibrate across 20 dates and chart parameter stability
- [x] Heston Monte Carlo check (Andersen QE) against the COS prices
- [ ] Hull-White 1F: zero curve bootstrap, Jamshidian swaption pricing, calibrate sigma to co-terminal swaptions
- [ ] SABR: Hagan formula, calibrate per expiry to a USDZAR smile (ATM, 25D RR, 25D BF)
- [ ] Limitations write-up per model

## Data

Uses only public or synthetic data. No employer or client data.

## References

- Andersen (2008), *Simple and Efficient Simulation of the Heston Stochastic Volatility Model*.
- Albrecher, Mayer, Schoutens, Tistaert (2007), *The Little Heston Trap*.
- Fang & Oosterlee (2008), *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*.
- Lewis (2001), *A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes*.
- Gatheral (2006), *The Volatility Surface*.
- Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility*.
