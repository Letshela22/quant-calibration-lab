"""Calibrate Heston to an implied-vol surface and plot the fit.

Usage:
    python scripts/heston_demo.py                      # synthetic surface (known true parameters)
    python scripts/heston_demo.py data/my_surface.csv  # your own quotes: columns T,K,iv; set S, r, q below
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calib import HestonParams, calibrate, cos_price, implied_vol, model_vols

S, r, q = 100.0, 0.075, 0.03   # spot, ZAR-like risk-free rate, dividend yield
ROOT = Path(__file__).resolve().parents[1]


def synthetic_surface(seed=7, noise_bp=30):
    """Equity-index-like skew from known parameters, plus noise of +/- noise_bp vol basis points
    to imitate bid-ask and stale quotes."""
    true = HestonParams(v0=0.045, kappa=2.0, theta=0.055, xi=0.7, rho=-0.75)
    rng = np.random.default_rng(seed)
    rows = []
    for T in (1 / 12, 0.25, 0.5, 1.0, 2.0):
        for m in np.linspace(0.75, 1.25, 11):
            K = S * m * np.exp((r - q) * T)
            iv = implied_vol(cos_price(S, [K], T, true, r, q)[0], S, K, T, r, q)
            if np.isfinite(iv):
                rows.append((T, K, iv + rng.normal(0, noise_bp / 1e4)))
    return pd.DataFrame(rows, columns=["T", "K", "iv"]), true


def main():
    if len(sys.argv) > 1:
        quotes, true = pd.read_csv(sys.argv[1]), None
    else:
        quotes, true = synthetic_surface()
        quotes.to_csv(ROOT / "data" / "synthetic_surface.csv", index=False)

    fit, res = calibrate(S, quotes, r, q)
    quotes["model_iv"] = model_vols(S, quotes, fit, r, q)
    err_bp = (quotes["model_iv"] - quotes["iv"]) * 1e4
    rmse = np.sqrt(np.nanmean(err_bp**2))

    lines = ["Heston calibration", "=" * 40]
    for name in ("v0", "kappa", "theta", "xi", "rho"):
        t = f"   (true {getattr(true, name):.4f})" if true else ""
        lines.append(f"{name:>6}: {getattr(fit, name):8.4f}{t}")
    n_ok = int(np.isfinite(err_bp).sum())
    lines += [f"Feller ratio 2*kappa*theta/xi^2: {fit.feller():.2f} "
              f"({'satisfied' if fit.feller() >= 1 else 'violated: variance can touch zero'})",
              f"RMSE: {rmse:.1f} vol bp over {n_ok} of {len(quotes)} quotes; max abs error {np.nanmax(np.abs(err_bp)):.1f} bp",
              f"Optimiser: {res.nfev} function evaluations, status {res.status}"]
    if true:
        clean_bp = (quotes["model_iv"] - model_vols(S, quotes, true, r, q)) * 1e4
        lines.append(f"RMSE against the noise-free surface: {np.sqrt(np.nanmean(clean_bp**2)):.1f} vol bp")
    report = "\n".join(lines)
    print(report)
    (ROOT / "results" / "heston_fit.txt").write_text(report + "\n")
    quotes.to_csv(ROOT / "results" / "heston_fit.csv", index=False)

    Ts = np.unique(quotes["T"])
    fig, axes = plt.subplots(1, len(Ts), figsize=(3.2 * len(Ts), 3.4), sharey=True)
    for ax, T in zip(np.atleast_1d(axes), Ts):
        d = quotes[quotes["T"] == T].sort_values("K")
        mny = np.log(d["K"] / (S * np.exp((r - q) * T)))
        ax.plot(mny, d["iv"] * 100, "o", ms=4, color="#4472C4", label="market")
        ax.plot(mny, d["model_iv"] * 100, "-", color="#C55A11", label="Heston")
        ax.set_title(f"T = {T:.2f}y", fontsize=10)
        ax.set_xlabel("log-moneyness ln(K/F)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("implied vol (%)")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.suptitle(f"Heston fit: RMSE {rmse:.0f} vol bp", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "heston_fit.png", dpi=150)


if __name__ == "__main__":
    main()
