# Implied volatility surface calibration

Python, SciPy and SQL · [Worked notebook](walkthrough.ipynb) · [Validation results](results/metrics.csv)

**Can a model recover an entire missing expiry?** I removed every 135-day quote from a synthetic European index option chain and calibrated six Stochastic Volatility Inspired (SVI) smiles. For the missing expiry, SVI achieved **5.29 volatility basis points** of error versus **6.14** for linear interpolation. Across all withheld quotes, linear interpolation performed better.

![Fitted volatility surface and selected expiry smiles, including withheld quotes](results/surface.png)

## What the test measures

The sample contains 119 simulated bid–ask quotes at seven expiries. The optimiser sees 78 quotes. The other 41 are split into two disjoint tests.

- **Strike interpolation** removes four quotes at each fitted expiry, at log-moneyness ±0.04 and ±0.12.
- **Expiry interpolation** removes all 17 quotes at 135 days. Each method interpolates total variance between 90 and 180 days at fixed log-moneyness.

| Withheld sample | Quotes | SVI | Linear | Flat | SVI prices inside spread |
|---|---:|---:|---:|---:|---:|
| Selected strikes | 24 | 10.90 | **6.68** | 202.04 | 17 |
| Entire 135-day expiry | 17 | **5.29** | 6.14 | 136.53 | 11 |
| Combined | 41 | 9.01 | **6.46** | 177.83 | 28 |

Errors are root mean square errors (RMSE) against implied volatility from the price midpoint. One volatility basis point equals 0.0001 in decimal volatility. The combined figure uses all 41 squared errors with equal weight. The linear benchmark interpolates training IV against log-moneyness. The flat benchmark uses the mean training IV at each expiry.

![Held-out errors by task and the concentration of large misses at 30 days](results/validation.png)

**Where does the fit break down?** The four biggest absolute SVI errors all occur at 30 days. The largest is a put with log-moneyness −0.12. SVI underestimates IV by 29.63 volatility basis points and prices it at 163.41 against a bid of 170.10. The largest price shortfall occurs on a different option, the 30-day call at +0.04. The two rankings answer different risk questions.

For a missing strike in this sample I would start with linear interpolation. For the missing expiry I would compare SVI and linear again on more dates before selecting a method. A single simulated snapshot cannot establish performance on live markets.

## Reproduce the results

Run these commands from the root of the repository with Python 3.12. Create a virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r volatility_surface/requirements.txt
python -m volatility_surface.run
python -m unittest discover -s volatility_surface/tests -t . -v
```

The bundled [option chain](data/quotes.csv) works offline after installation. Run `python -m volatility_surface.simulate` to regenerate it with seed 2026. The notebook includes saved outputs for GitHub. To rerun it locally, install JupyterLab with `python -m pip install jupyterlab` and launch `jupyter lab volatility_surface/walkthrough.ipynb` in the same environment.

## From a quote to a price

1. [Generate prices](simulate.py) using a compensated Merton jump diffusion. This keeps the quote generator independent of the SVI fitting formula. The illustrative index starts at 75,000 with continuously compounded rates of 8% and dividend yield of 3%. Diffusion volatility is 16.5%, jump intensity is 0.85 per year and normally distributed log jumps have mean −0.095 and standard deviation 0.12. A seeded perturbation moves each midpoint within a simulated spread.
2. [Validate the chain](run.py) and [invert Black’s forward price](pricing.py) with Brent’s method. Reject crossed or negative quotes, duplicate contracts, inconsistent forwards, invalid splits and midpoints outside the open European price bounds.
3. [Fit raw SVI](surface.py) by bounded nonlinear least squares, using an analytic Jacobian and three initial guesses per expiry. Minimise equally weighted errors in annualised implied volatility. Select the converged fit with the lowest cost.

$$
k=\log(K/F),\qquad w(k,T)=\sigma_{IV}^2 T=a+b\left[\rho(k-m)+\sqrt{(k-m)^2+s^2}\right].
$$

Here $s$ is the width parameter labelled `sigma` in the [parameter file](results/parameters.csv). The solver optimises the positive floor $v=a+bs\sqrt{1-\rho^2}$, so a negative $a$ may still yield positive variance. The 270-day fit reaches the upper bound on $m$. Treat the parameter estimates cautiously and check their stability before interpreting them.

4. Interpolate total variance linearly in time at fixed $k$. Reject extrapolation. For the 135-day at-the-money call, the predicted IV is **20.4117%** and the observed midpoint IV is **20.4335%**. Repricing gives **3,670.91** inside the spread of **3,656.23–3,693.40**.
5. [Reconcile exceptions in SQLite](exceptions.sql). The query independently flags held-out prices below bid or above ask and ranks them by absolute IV error within each expiry. The pipeline checks the expiry and strike keys against pandas. See the [13 exceptions](results/exceptions.csv) and the full [quote-level audit trail](results/residuals.csv).

## What the controls establish

The [grid checks](results/checks.json) examine 321 log-moneyness points from −0.16 to +0.16 on each day from 30 through 365. At the sampled points, the minimum butterfly diagnostic was 0.2463 and total variance never decreased with maturity. The diagnostic uses the first two derivatives of total variance with respect to $k$.

$$
g(k)=\left(1-\frac{k w'}{2w}\right)^2-\frac{(w')^2}{4}\left(\frac{1}{w}+\frac14\right)+\frac{w''}{2}.
$$

These are finite-grid screens. Arbitrage could still arise between nodes or outside the sampled domain. The model does not enforce a global arbitrage guarantee. The [15 tests](tests/test_surface.py) include deliberately invalid surfaces, quote perturbations that must leave training unchanged, and independent price and variance checks.

## Using a different synthetic chain

Run `python -m volatility_surface.run --input volatility_surface/data/quotes.csv --output trial` with a separate output folder to keep the reference results. Prices, forwards and strikes share index-point units. Provide one row per expiry and strike, with at least two fitted expiries and six distinct training strikes at each.

| Column | Convention |
|---|---|
| `days` | Positive integer days to expiry, ACT/365 |
| `forward`, `discount` | Positive forward and discount factor, each constant within an expiry |
| `strike`, `side` | Positive strike, with C for call or P for put |
| `bid`, `ask` | Non-negative option prices with bid at or below ask |
| `split` | `fit` for training, `strike` for missing strikes, `tenor` for a whole withheld expiry |

Keep all evaluation points inside the shared fitted log-moneyness range and the first and last fitted expiries. The bundled charts and notebook focus on the reference synthetic experiment.

## References

- Fischer Black (1976), [The pricing of commodity contracts](https://www.sciencedirect.com/science/article/pii/0304405X76900246).
- Robert C. Merton (1976), [Option pricing when underlying stock returns are discontinuous](https://www.sciencedirect.com/science/article/pii/0304405X76900222).
- Jim Gatheral and Antoine Jacquier (2013), [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646), especially equations 2.1 and 3.1.
