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
| Pricing | COS method (Fang & Oosterlee, 2008), pricing the put and using put-call parity for calls, with cumulant-based truncation |
| Benchmark | Lewis (2001) single-integral formula; agrees with COS to within 1e-6 |
| Calibration | `scipy.optimize.least_squares` (trust-region reflective, bounded) minimising price error divided by Black-Scholes vega, a fast stand-in for implied-vol error |
| Checks | Feller ratio reported; optional soft Feller penalty |

### Results on a synthetic surface (55 quotes, 30 bp noise)

The demo builds a surface from known parameters across 5 maturities (1 month to 2 years), adds
30 vol bp of random noise to imitate bid-ask and stale quotes, then calibrates.

| Param | True | Fitted |
| --- | --- | --- |
| v0 | 0.0450 | 0.0442 |
| kappa | 2.000 | 2.079 |
| theta | 0.0550 | 0.0550 |
| xi | 0.700 | 0.709 |
| rho | -0.750 | -0.756 |

RMSE is 25 vol bp, below the 30 bp of noise that was added, so the fit captures the surface
without chasing the noise. Exact fitted values can shift slightly with NumPy/SciPy versions.

![Heston fit](results/heston_fit.png)

### Known limitations (what a validator would raise)

1. **Short-dated skew:** Heston struggles to produce steep skew under 1 month. Fixes are adding
   jumps (Bates) or using local-stochastic vol.
2. **kappa and xi trade off:** they partly offset each other, so kappa is the parameter recovered
   least accurately. Test day-to-day stability before trusting it for hedging.
3. **Feller is violated (0.46):** this is common in equity calibrations. Simulation schemes must
   handle v = 0, e.g. Andersen QE rather than plain Euler.
4. **Vega weighting:** dividing by vega approximates implied-vol error but slightly distorts the
   deep wings. Full implied-vol residuals are more accurate but slower.

## Project layout

```
calib/
  black_scholes.py   Black-Scholes-Merton price, vega, implied vol (Brent)
  heston.py          Heston characteristic function, COS pricer, calibration
tests/
  test_heston.py     5 tests (see below)
scripts/
  heston_demo.py     calibrate to a surface, print a report, save the fit chart
data/                synthetic surface written by the demo; put your own CSVs here
results/             fit report, fitted vols and chart
```

## Run it

Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest -q                                  # 5 tests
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

## Roadmap

- [x] Black-Scholes pricer and implied vol
- [x] Heston: COS pricer, Lewis benchmark, calibration, fit plot
- [ ] Heston on real data: calibrate across 20 dates and chart parameter stability
- [ ] Heston Monte Carlo check (Andersen QE) against the COS prices
- [ ] Hull-White 1F: zero curve bootstrap, Jamshidian swaption pricing, calibrate sigma to co-terminal swaptions
- [ ] SABR: Hagan formula, calibrate per expiry to a USDZAR smile (ATM, 25D RR, 25D BF)
- [ ] Limitations write-up per model

## Data

Uses only public or synthetic data. No employer or client data.

## References

- Albrecher, Mayer, Schoutens, Tistaert (2007), *The Little Heston Trap*.
- Fang & Oosterlee (2008), *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*.
- Lewis (2001), *A Simple Option Formula for General Jump-Diffusion and Other Exponential Lévy Processes*.
- Gatheral (2006), *The Volatility Surface*.
- Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility*.
