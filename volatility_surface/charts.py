"""Generate the two figures embedded in the README and walkthrough."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np

INK, MUTED, GRID, TEAL, GOLD, BLUE = "#112B44", "#506478", "#DDE6EB", "#007C77", "#A64C15", "#355ABA"
CMAP = LinearSegmentedColormap.from_list("iv", ["#F5F2CF", "#84D5BF", "#239D9B", "#166583", "#112542"])


def frame(title, subtitle, height=5.9):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top":False,
        "axes.spines.right":False, "axes.edgecolor":GRID, "axes.labelcolor":MUTED,
        "text.color": INK, "xtick.color":MUTED, "ytick.color":MUTED,
        "xtick.major.size":0, "ytick.major.size":0, "axes.labelpad":8})
    fig = plt.figure(figsize=(12, height), facecolor="#ffffff")
    fig.text(.052, .91, title, weight="bold", size=19)
    fig.text(.052, .853, subtitle, color=MUTED, size=11)
    return fig


def render(q, surf, metrics, out):
    grid = np.linspace(*surf.domain, 321)
    days = np.linspace(surf.days[0], surf.days[-1], 336)
    z = np.vstack([100*surf.iv(grid, d) for d in days])
    fig = frame("Implied volatility by strike and expiry",
                "European index options   /   Synthetic bid–ask quotes   /   Annualised volatility")
    left, right = fig.add_axes([.084,.235,.388,.51]), fig.add_axes([.588,.235,.369,.51])
    left.set_title("Fitted surface", loc="left", fontsize=12, weight="bold", pad=14)
    pic = left.pcolormesh(grid, days, z, cmap=CMAP, shading="auto", rasterized=True)
    left.set_ylabel("Days to expiry")
    left.set_yticks(sorted(q.days.unique()))
    if days[0] < 135 < days[-1] and 135 in q.loc[q.split.eq("tenor"), "days"].values:
        left.axhline(135, color=INK, linestyle=(0,(4,4)), lw=1.05)
    left.axvline(0, color=INK, lw=.7, alpha=.5)
    cb = fig.colorbar(pic, cax=fig.add_axes([.084,.087,.388,.024]), orientation="horizontal")
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    right.set_title("Selected smiles", loc="left", fontsize=12, weight="bold", pad=14)
    chosen = sorted(set([int(days[0]), int(days[-1]), int(sorted(q.days.unique())[q.days.nunique()//2])]))
    for d, color in zip(chosen, [BLUE, TEAL, GOLD]):
        sl = q[q.days == d]
        right.plot(grid, surf.iv(grid, d)*100, color=color, lw=2.5, label=f"{d}d")
        hold = sl[sl.split != "fit"]
        right.scatter(hold.k, hold.iv*100, s=28, marker='o', zorder=4,
                      edgecolor=color, facecolor="white", lw=1.25)
    right.set_ylabel("Implied volatility")
    right.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
    right.grid(axis="y", color=GRID)
    right.legend(frameon=False, loc="upper right", ncol=len(chosen), handlelength=1.5, columnspacing=1.2)
    for ax in (left, right):
        ax.set_xticks(np.linspace(*surf.domain, 5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x)<1e-9 else f"{x:.2f}"))
        ax.set_xlim(*surf.domain)
        ax.set_xlabel("Log-moneyness   ln(K/F)")
    fig.text(.588, .09, "Circles mark quotes withheld from calibration.", color=MUTED, size=10)
    if 135 in q.loc[q.split.eq("tenor"), "days"].values and days[0] < 135 < days[-1]:
        fig.text(.588, .047, "The dashed line marks the withheld 135-day expiry.", color=MUTED, size=10)
    fig.savefig(out / "surface.png", dpi=165)
    plt.close(fig)
    if not {"tenor", "strike"}.issubset(set(metrics.split)):
        (out/"validation.png").unlink(missing_ok=True)
        return
    fig = frame("How well does the surface fill gaps?",
                "Held-out quotes only   /   One volatility basis point equals 0.01 percentage points",5.5)
    a, b = fig.add_axes([.07,.19,.37,.52]), fig.add_axes([.576,.19,.382,.52])
    a.set_title("Root mean square error  (vol bp)", loc="left", weight="bold", fontsize=12, pad=15)
    sel = metrics.set_index("split").loc[["strike","tenor","holdout"]]
    x = np.arange(len(sel))
    for model, offset, color, lab in [("svi", -.18, TEAL, "SVI"), ("linear", .18, BLUE, "Linear")]:
        bars = a.bar(x + offset, sel[model+"_rmse_bp"], .33, color=color, label=lab)
        a.bar_label(bars, fmt="%.2f", padding=4, size=10)
    a.set_ylim(0, max(sel.svi_rmse_bp.max(), sel.linear_rmse_bp.max())*1.35 + .05)
    a.set_xticks(x, [f"{name}\n{n} quotes" for name, n in zip(["Strikes", "Expiry", "Combined"], sel.quotes)])
    a.grid(axis="y", color=GRID)
    a.set_axisbelow(True)
    a.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.4)
    b.set_title("SVI error by expiry  (vol bp)", loc="left", weight="bold", fontsize=12, pad=15)
    b.axhline(0, color=INK, lw=1)
    hold = q[q.split.ne("fit")]
    dlist = sorted(hold.days.unique())
    for j, d in enumerate(dlist):
        pts = hold[hold.days.eq(d)]
        off = .25 * pts.k / max(abs(q.k).max(), .001)
        b.scatter(j+off, pts.svi_error_bp, color=TEAL if pts.split.iloc[0]=='strike' else GOLD,
                  s=33, linewidths=.55, edgecolor="white", zorder=4)
    b.set_xticks(range(len(dlist)), [f"{d}d" for d in dlist])
    b.grid(axis="y", color=GRID)
    b.margins(x=.1, y=.12)
    fig.text(.576,.06, "Above zero, SVI overestimates the midpoint IV.", color=MUTED)
    fig.savefig(out/"validation.png", dpi=165)
    plt.close(fig)
