"""Figures for the Distance to Drift paper. Run after analysis.py:
    python figures.py
Reads results/ and writes fig_example.pdf, fig_limit.pdf and fig_prob.pdf there.
"""
import os
import pickle

import matplotlib
import matplotlib.dates as md
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, BETA, T, A0 = "results", 0.5826, 130, 0.10


def figures(fig, out):
    N = dict(stocks="Stocks", fx="Exchange rates", crypto="Cryptocurrencies", levels="Market indicators")
    COL = dict(stocks="#0072B2", fx="#D55E00", crypto="#009E73", levels="#CC79A7"); MK = dict(stocks="o", fx="s", crypto="^", levels="D")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                         "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4, "font.family": "serif",
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    limit, ttd = out["limit"], out["ttd"]

    # Figure 1: one monitoring cycle
    e = fig["stocks"]["example"]; d = e["dates"]; n = int(e["first"]); f, ax = plt.subplots(1, 3, figsize=(7, 2.1))
    ax[0].plot(d[:n + 1], e["Y"][:n + 1], color=COL["stocks"]); ax[0].plot(d[n:n + 30], e["Y"][n:n + 30], color=COL["stocks"], alpha=.35)
    for sgn in (1, -1): ax[0].axhline(sgn * e["L"], color="black", lw=1, ls="--")
    ax[0].plot(d[n], e["Y"][n], "o", color=COL["fx"]); ax[0].set(title="(a) Series and boundary", ylabel="Log price minus reference", xlabel="2020")
    ax[1].plot(d[e["t"]], e["p30"], color=COL["stocks"]); ax[1].set(title="(b) Probability, 30 days", ylim=(0, 1))
    ax[2].plot(d[e["t"]], np.minimum(e["med"], 240), color=COL["stocks"]); ax[2].set(title="(c) Median time to crossing", ylabel="Days", yscale="log")
    for a in ax:
        a.axvline(d[n], color=COL["fx"], lw=.8, ls=":"); a.set_xlim(d[0], d[n + 29])
        a.xaxis.set_major_locator(md.MonthLocator()); a.xaxis.set_major_formatter(md.DateFormatter("%b"))
    f.tight_layout(); f.savefig(os.path.join(OUT, "fig_example.pdf")); plt.close()

    # Figure 2: boundary calibration
    f, ax = plt.subplots(1, 3, figsize=(7, 2.3))
    for g, x in fig.items():
        grid, k, split = x["kpath"]; ax[0].plot(grid, k, color=COL[g]); ax[0].plot(grid[grid >= split][0], k[grid >= split][0], MK[g], color=COL[g])
        for a, rule in ((ax[1], "normal"), (ax[2], "feedback")):
            r = limit[(limit["sample"] == g) & (limit.boundary == rule)]
            a.plot(r.alpha, r.ratio * r.alpha, marker=MK[g], color=COL[g], label=N[g])
    ax[0].axhline(norm.ppf(1 - A0 / 4) * np.sqrt(T) - BETA, color="black", lw=1, ls="--")
    ax[0].set(title=r"(a) Learned multiplier, $\alpha=0.10$", ylabel="Boundary in daily volatilities")
    ax[0].xaxis.set_major_locator(md.YearLocator(5)); ax[0].xaxis.set_major_formatter(md.DateFormatter("%Y"))
    for a, t in ((ax[1], "(b) Normal multiplier"), (ax[2], "(c) Feedback boundary")):
        a.plot([0, .4], [0, .4], color="black", lw=1, ls="--"); a.set(title=t, xlabel=r"Target probability $\alpha$", xlim=(0, .4), ylim=(0, .4))
    ax[1].set_ylabel("Observed crossing frequency"); ax[2].legend(fontsize=7, loc="lower right")
    f.tight_layout(); f.savefig(os.path.join(OUT, "fig_limit.pdf")); plt.close()

    # Figure 3: probability and time to crossing
    f, ax = plt.subplots(1, 3, figsize=(7, 2.3))
    for g, x in fig.items():
        for a, k in ((ax[0], "p30"), (ax[1], "q")):
            r = x["rel"][k]; r = r[r.n >= 50]; a.plot(r.pred, r.obs, marker=MK[g], color=COL[g], label=N[g])
        r = ttd[(ttd["sample"] == g) & (ttd.rows >= 50)]; ax[2].plot(r.p, r.observed, marker=MK[g], color=COL[g])
    for a, t in ((ax[0], "(a) Formula, 30 days"), (ax[1], "(b) Isotonic map, 30 days")):
        a.plot([.001, 1], [.001, 1], color="black", lw=1, ls="--")
        a.set(title=t, xscale="log", yscale="log", xlabel="Predicted crossing probability", xlim=(.0008, 1), ylim=(.002, 1))
    ax[0].set_ylabel("Observed frequency"); ax[0].legend(fontsize=7, loc="lower right")
    ax[2].plot([0, 1], [0, 1], color="black", lw=1, ls="--")
    ax[2].set(title="(c) Time to crossing", xlabel=r"Probability $p$", ylabel=r"Share crossing within $h(p)$", xlim=(0, 1), ylim=(0, 1))
    f.tight_layout(); f.savefig(os.path.join(OUT, "fig_prob.pdf")); plt.close()


if __name__ == "__main__":
    fig = pickle.load(open(os.path.join(OUT, "figdata.pkl"), "rb"))
    figures(fig, {k: pd.read_csv(os.path.join(OUT, f"{k}.csv")) for k in ("limit", "ttd")})
