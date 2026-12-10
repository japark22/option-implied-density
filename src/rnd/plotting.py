"""Matplotlib helpers with a consistent, restrained style (light background, PNG output)."""
from __future__ import annotations

import sys

import matplotlib

if "ipykernel" not in sys.modules:      # headless scripts and CI; notebooks keep inline plots
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
S1 = "#2a78d6"   # blue   - estimate
S2 = "#eb6834"   # orange - alternative / comparison
S3 = "#1baf7a"   # aqua   - third series


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2.0,
    })


def plot_implied(d, path=None):
    """One-panel chart of an ``rnd.Implied``: density, band, 68% range and reference price."""
    import numpy as np

    style()
    lo_x, hi_x = d.rnd.quantile([0.003, 0.997])
    x = np.linspace(lo_x, hi_x, 500)
    pt, lo, hi = d.tu.interval(lambda r: np.maximum(r.pdf(x), 0))
    q16, q84 = d.interval(0.68)
    q05, q95 = d.interval(0.90)
    ref = d.reference

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    inner = (x >= q16) & (x <= q84)
    ax.fill_between(x[inner], 0, pt[inner], color=S1, alpha=0.16, lw=0,
                    label=f"68% of the weight: {q16:,.0f} to {q84:,.0f}")
    ax.fill_between(x, lo, hi, color=S1, alpha=0.28, lw=0, label="Band: bid-ask noise x smile model")
    ax.plot(x, pt, color=S1, label=f"Option-implied density ({d.tu.best})")
    top = float(np.max(pt))             # markers stop at the peak, clear of the legend
    ax.vlines(ref, 0, top, color=INK_2, lw=1, ls=":", label=f"{'Spot' if d.spot else 'Forward'} {ref:,.1f}")
    ax.vlines([q05, q95], 0, top, color=S2, lw=1, ls="--", label=f"5% / 95%: {q05:,.0f} / {q95:,.0f}")
    ax.set_ylim(0, 1.42 * float(np.max(hi)))        # headroom so the legend never sits on the curve
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if hi_x > 50 else f"{v:,.2f}"))
    ax.set_xlabel(f"{d.name} at expiry")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.set_title(f"{d.name}: what option prices imply for {d.expiry:%Y-%m-%d} ({d.days:.0f} days out)", loc="left")
    fig.text(0.012, 0.012, f"Quotes as of {d.asof:%Y-%m-%d %H:%M} ET ({d.root}). "
             "Risk-neutral: what prices imply, not a forecast.", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
