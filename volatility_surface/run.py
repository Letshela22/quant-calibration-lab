"""Run quote checks, calibration, independent comparisons and reporting."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import sqlite3
from contextlib import closing
import numpy as np
import pandas as pd
from .pricing import price, implied_vol
from .surface import Surface, calibrate, bracket

ROOT = Path(__file__).resolve().parent


def prepare(raw):
    """Fail before calibration if the quotes or validation split are inconsistent."""
    df = raw.copy()
    numeric = "days forward discount strike bid ask".split()
    if set(numeric + ["side", "split"]).difference(df.columns):
        raise ValueError("missing quote columns")
    x = df[numeric].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x[:, :4] <= 0).any() or (df.days % 1 != 0).any():
        raise ValueError("non-finite data or invalid contract terms")
    if (df.bid < 0).any() or (df.ask < df.bid).any():
        raise ValueError("negative or crossed quote")
    if not df.side.isin(["C", "P"]).all() or not df.split.isin(["fit", "strike", "tenor"]).all():
        raise ValueError("invalid side or split")
    if df.duplicated(["days", "strike"]).any():
        raise ValueError("duplicate expiry and strike")
    for _, group in df.groupby("days"):
        if group.forward.nunique() != 1 or group.discount.nunique() != 1:
            raise ValueError("inconsistent forward or discount for an expiry")
        if not (group.split.eq("tenor").all() or
                (group.split.eq("fit").any() and not group.split.eq("tenor").any())):
            raise ValueError("a held-out expiry must contain only tenor rows")
    df["t"] = df.days / 365
    df["k"] = np.log(df.strike / df.forward)
    df["mid"] = (df.bid + df.ask) / 2
    df["iv"] = [implied_vol(r.mid, r.forward, r.strike, r.t, r.discount, r.side)
                for r in df.itertuples()]
    return df.sort_values(["days", "k"]).reset_index(drop=True)


def fit(training):
    """Only rows labelled fit can enter the optimiser or either benchmark."""
    if not training.split.eq("fit").all():
        raise ValueError("holdout in the training data")
    smiles, rows, refs = {}, [], {}
    for days, part in training.groupby("days"):
        k, vol = part.k.to_numpy(), part.iv.to_numpy()
        smile, converged, nfev = calibrate(k, vol, days/365)
        smiles[days] = smile
        refs[days] = k, vol
        rows.append(dict(days=days, quotes=len(part), **asdict(smile),
                         converged_starts=converged, best_evaluations=nfev))
    domain = (max(a.min() for a,b in refs.values()), min(a.max() for a,b in refs.values()))
    surf = Surface(smiles, domain)

    def baseline(k, days, flat=False):
        lo, hi, u = bracket(surf.days, days)
        def variance(d):
            knots, iv = refs[d]
            v = np.mean(iv) if flat else np.interp(k, knots, iv)
            return d * v**2
        return np.sqrt(((1-u)*variance(lo) + u*variance(hi))/days)

    return surf, baseline, pd.DataFrame(rows)


def evaluate(raw):
    q = prepare(raw)
    surf, ref, params = fit(q.loc[q.split.eq("fit")])
    q["svi"] = [surf.iv(r.k, r.days) for r in q.itertuples()]
    q["linear"] = [ref(r.k, r.days) for r in q.itertuples()]
    q["flat"] = [ref(r.k, r.days, True) for r in q.itertuples()]
    for model in ("svi", "linear", "flat"):
        q[model+"_error_bp"] = 1e4*(q[model] - q.iv)
    q["model_price"] = [price(r.forward, r.strike, r.t, r.discount, r.svi, r.side)
                         for r in q.itertuples()]
    q["price_error"] = q.model_price - q.mid
    q["in_spread"] = q.model_price.between(q.bid, q.ask)
    rows = []
    for split in ("fit", "strike", "tenor", "holdout"):
        part = q[q.split != "fit"] if split == "holdout" else q[q.split == split]
        if part.empty:
            continue
        item = dict(split=split, quotes=len(part))
        for model in ("svi", "linear", "flat"):
            item[model+"_rmse_bp"] = np.sqrt((part[model+"_error_bp"]**2).mean())
        item.update(max_abs_bp=part.svi_error_bp.abs().max(),
                    price_mae=part.price_error.abs().mean(), in_spread=int(part.in_spread.sum()))
        rows.append(item)
    return q, surf, params, pd.DataFrame(rows), surf.check()


def exceptions(q):
    """Run an independent bid/ask check over the withheld predictions."""
    with closing(sqlite3.connect(":memory:")) as conn:
        q.to_sql("quotes", conn, index=False)
        breaks = pd.read_sql_query((ROOT / "exceptions.sql").read_text(encoding="utf-8"), conn)
    flagged = q.loc[q.split.ne("fit") & ~q.in_spread]
    keys = ["days", "strike"]
    if set(map(tuple, breaks[keys].values)) != set(map(tuple, flagged[keys].values)):
        raise ArithmeticError("SQL and pandas identified different spread exceptions")
    return breaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "quotes.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    q, surf, params, metrics, checks = evaluate(pd.read_csv(args.input))
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    for name, table in [("residuals", q), ("parameters", params),
                        ("metrics", metrics), ("exceptions", exceptions(q))]:
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
    (out/"checks.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(json.dumps(checks, indent=2))
    if checks["negative_g"] or checks["calendar_decreases"]:
        for name in ("surface.png", "validation.png"):
            (out / name).unlink(missing_ok=True)
        raise SystemExit("Surface failed finite-grid checks. Inspect checks.json.")
    from .charts import render
    render(q, surf, metrics, out)


if __name__ == "__main__":
    main()
