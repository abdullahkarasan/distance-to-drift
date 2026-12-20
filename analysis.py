"""Tables and figures for the Distance to Drift paper. Run after download_data.py:
    pip install numpy pandas scipy scikit-learn
    python analysis.py
Reads dd_data/<group>/<name>.csv and writes the tables to results/ as CSV, plus results/figdata.pkl for figures.py.

Design (fixed before running). A cycle starts every 21 observations on each sample's calendar. The feedback boundary is
L = sigma_EWMA * k(alpha), where k is the (1 - alpha) quantile of the standardised largest departures over T = 130
observations completed in the last five years (normal multiplier until 100 are available). Forecasts are made every fifth
observation within a 240-observation cycle, with a 60-observation volatility window and horizons 5, 15, 30, 60. The isotonic
map is fitted on cycles that end before the split. Results refer to cycles that start after the split. Intervals come from a
bootstrap over blocks of seven consecutive start dates, 999 draws.
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv
from scipy.special import ndtr
from scipy.stats import kurtosis, norm
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

DATA, OUT = "dd_data", "results"
SAMPLES = {"stocks": dict(window=("2006-01-03", "2025-12-31"), log=True, split="2016-01-01", exclude=[]),
           "fx": dict(window=("1999-01-04", "2025-12-31"), log=True, split="2013-01-01",
                      exclude=["hong_kong", "china", "malaysia", "venezuela"]),
           "crypto": dict(window=("2018-01-01", "2025-12-31"), log=True, split="2022-01-01", exclude=[]),
           "levels": dict(window=("2004-01-02", "2025-12-31"), log=False, split="2015-01-01", exclude=[])}
BETA, T, G, W, TM, STEP, LAM, BLOCK = 0.5826, 130, 21, 60, 240, 5, 0.94, 7
A0, ALPHAS, HS, PS = 0.10, [0.05, 0.10, 0.15, 0.20, 0.25, 0.30], [5, 15, 30, 60], np.round(np.arange(0.1, 0.91, 0.1), 2)
ALERT = 0.25
rng = np.random.default_rng(2026)


def load(group, c):
    """Series with a complete history: starts and ends within 10 days of the window and no gap over 10 days."""
    a, b = map(pd.Timestamp, c["window"]); out = {}
    for f in sorted(glob.glob(os.path.join(DATA, group, "*.csv"))):
        n = os.path.basename(f)[:-4]; d = pd.read_csv(f, parse_dates=["date"]).dropna()
        d = d[(d.date >= a) & (d.date <= b)].sort_values("date")
        if c["log"]: d = d[d.close > 0]
        if (len(d) < 300 or n in c["exclude"] or (d.date.iloc[0] - a).days > 10 or (b - d.date.iloc[-1]).days > 10
                or d.date.diff().dt.days.max() > 10):
            continue
        x = np.log(d.close.to_numpy()) if c["log"] else d.close.to_numpy(float)
        if group == "fx" and (np.diff(x) == 0).mean() > 0.2:  # managed rates that rarely move
            continue
        out[n] = (d.date.to_numpy(), x)
    return out


def fp(y, L, s, h):
    """Probability of a crossing within h observations (two boundaries, discrete-monitoring correction)."""
    sh = s * np.sqrt(h); a = L + BETA * s
    return np.minimum(2 * (ndtr(-(a - y) / sh) + ndtr(-(a + y) / sh)), 1)


def ci(num, den, block, scale=1.0):
    """Ratio of sums with a block-bootstrap 95% interval."""
    g = pd.DataFrame(dict(n=num, d=den, b=block)).groupby("b").sum(); idx = rng.integers(0, len(g), (999, len(g)))
    r = g.n.to_numpy()[idx].sum(1) / g.d.to_numpy()[idx].sum(1) / scale
    return g.n.sum() / g.d.sum() / scale, *np.quantile(r, [.025, .975])


def ewma(r):
    v = np.full(len(r), np.var(r[:20], ddof=1))
    for i in range(20, len(r)): v[i] = LAM * v[i - 1] + (1 - LAM) * r[i] ** 2
    return v


def analyse(group, c):
    s = load(group, c); split = np.datetime64(c["split"]); ann = 365 if group == "crypto" else 252
    cal = np.unique(np.concatenate([d for d, _ in s.values()])); grid = cal[250:len(cal) - TM - 1:G]
    stats = pd.DataFrame([dict(obs=len(x), vol=np.diff(x).std() * np.sqrt(ann), kurt=kurtosis(np.diff(x)),
                               big=(np.abs(np.diff(x)) > 4 * np.diff(x).std()).mean() / (2 * norm.sf(4)),
                               acf=np.corrcoef(np.diff(x)[1:] ** 2, np.diff(x)[:-1] ** 2)[0, 1]) for _, x in s.values()]).median()

    # Largest departures over the review horizon and the feedback multiplier at each start date
    cyc = []
    for name, (dates, x) in s.items():
        v = ewma(np.diff(x))
        for i, d in enumerate(grid):
            m = np.searchsorted(dates, d, side="right") - 1
            if m < 250 or m + TM >= len(x): continue
            mv = x[m + 1:m + T + 1] - x[m]; j = np.abs(mv).argmax()
            cyc.append((name, i, m, dates[m], dates[m + T], np.sqrt(v[m - 1]), abs(mv[j]) / np.sqrt(v[m - 1]), np.sign(mv[j])))
    C = pd.DataFrame(cyc, columns=["series", "i", "m", "start", "done", "sig", "M", "sign"])
    K = {}
    for i, d in enumerate(grid):
        past = C.M[(C.done <= d) & (C.start >= d - np.timedelta64(365 * 5, "D"))]
        K[i] = {a: np.quantile(past, 1 - a) if len(past) >= 100 else norm.ppf(1 - a / 4) * np.sqrt(T) - BETA for a in ALPHAS}
    C["post"] = grid[C.i] >= split; C["block"] = C.i // BLOCK; P = C[C.post]

    limit = []
    for a in ALPHAS:
        for rule, k in (("normal", norm.ppf(1 - a / 4) * np.sqrt(T) - BETA), ("feedback", P.i.map(lambda i: K[i][a]).to_numpy())):
            limit.append(dict(sample=group, alpha=a, boundary=rule,
                              **dict(zip(("ratio", "lo", "hi"), ci((P.M > k).astype(float), np.ones(len(P)), P.block, a)))))
    k0 = P.i.map(lambda i: K[i][A0]); by = (P.M > k0).groupby(P.i).mean()
    info = dict(sample=group, series=len(s), cycles=len(P), k_mean=np.mean([K[i][A0] for i in P.i.unique()]),
                median_boundary=(k0 * P.sig).median(), upper_share=(P[P.M > k0].sign > 0).mean(),
                top10_share=by.nlargest(max(1, len(by) // 10)).sum() / by.sum(), no_crossing_dates=(by == 0).mean(), **stats)

    # Forecasts within cycles under the feedback boundary with alpha = 0.10
    parts, alerts, example = [], [], None
    for name, i, m, _, _, sig, _, _ in cyc:
        dates, x = s[name]; L = K[i][A0] * sig
        Y = x[m - W:m + TM + 1] - x[m]; roll = np.sqrt(swv(np.diff(Y), W).var(axis=1, ddof=1)) + 1e-12
        hit = np.flatnonzero(np.abs(Y[W:]) > L); first = W + hit[0] if len(hit) else np.inf
        td = np.arange(W, int(min(first, len(Y) - 1)))
        if not len(td): continue
        p30 = fp(Y[td], L, roll[td - W], 30)
        if grid[i] >= split:
            fl = np.flatnonzero(p30 >= ALERT)
            alerts.append((np.isfinite(first), len(fl) > 0, first - td[fl[0]] if len(fl) and np.isfinite(first) else np.nan))
        t = td[::STEP]; y, sg, tau = Y[t], roll[t - W], first - t; cs = np.concatenate([[0], np.cumsum(np.diff(Y) ** 2)])
        row = dict(i=i, post=grid[i] >= split, pre=dates[m + TM] < split, level=np.abs(y) / L, gap=L - np.abs(y), sg=sg,
                   rem=len(Y) - 1 - t, tau=tau, vr=np.where(t + 60 <= len(Y) - 1, (cs[np.minimum(t + 60, len(Y) - 1)] - cs[t]) / 60, np.nan) / sg ** 2)
        for h in HS:
            seen = t + h <= len(Y) - 1
            row |= {f"in{h}": np.where(seen, tau <= h, np.nan), f"p{h}": np.where(seen, fp(y, L, sg, h), np.nan)}
        parts.append(pd.DataFrame(row))
        if group == "stocks" and name == "JPM" and grid[i] == grid[grid < np.datetime64("2020-01-10")][-1]:
            example = dict(dates=dates[m:m + TM + 1], Y=Y[W:], L=L, t=td - W, p30=p30, first=first - W,
                           med=((L - np.abs(Y[td]) + BETA * roll[td - W]) / (roll[td - W] * norm.ppf(.75))) ** 2)
    D = pd.concat(parts, ignore_index=True); D["block"] = D.i // BLOCK; tr, te = D[D.pre], D[D.post]

    prob, rel = [], {}
    for h in HS:
        a, b = tr.dropna(subset=[f"in{h}"]), te.dropna(subset=[f"in{h}"]); y, p = b[f"in{h}"].to_numpy(), b[f"p{h}"].to_numpy()
        q = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(a[f"p{h}"], a[f"in{h}"]).predict(p)
        brier = lambda z: 1 - np.mean((z - y) ** 2) / np.mean((y.mean() - y) ** 2)
        dif = [roc_auc_score(k[f"in{h}"], k[f"p{h}"]) - roc_auc_score(k[f"in{h}"], k.level)
               for _, k in b.groupby("block") if 0 < k[f"in{h}"].sum() < len(k)]
        prob.append(dict(sample=group, h=h, observed=y.mean(), **dict(zip(("po", "po_lo", "po_hi"), ci(p, y, b.block))),
                         **dict(zip(("po_map", "map_lo", "map_hi"), ci(q, y, b.block))), brier_skill=brier(p),
                         auc_dd=roc_auc_score(y, p), auc_proximity=roc_auc_score(y, b.level),
                         gain_t=np.mean(dif) / (np.std(dif, ddof=1) / np.sqrt(len(dif)))))
        if h == 30:
            edges = [0, .01, .02, .05, .10, .20, .35, .50, .75, 1.0001]; b = b.assign(q=q)
            rel = {k: b.groupby(pd.cut(b[k], edges, right=False)).agg(pred=(k, "mean"), obs=("in30", "mean"), n=("in30", "size"))
                   for k in ("p30", "q")}
            low = b.p30 < .01; info |= dict(low_share=low.mean(), low_pred=b.p30[low].mean(), low_obs=b.in30[low].mean(),
                                            low_crossings=b.in30[low].sum() / b.in30.sum())

    ttd = []
    for pp in PS:
        hp = ((te.gap + BETA * te.sg) / (te.sg * norm.ppf(1 - pp / 2))) ** 2; ok = hp <= te.rem; k = te[ok]
        ttd.append(dict(sample=group, p=pp, rows=int(ok.sum()), median_h=hp[ok].median(),
                        **dict(zip(("observed", "lo", "hi"), ci((k.tau <= hp[ok]).astype(float), np.ones(len(k)), k.block)))))
    A = pd.DataFrame(alerts, columns=["crossed", "alert", "lead"])
    info |= dict(vr_mean=te.vr.mean(), vr_median=te.vr.median(), alert_coverage=A[A.crossed].alert.mean(),
                 lead_median=A.lead.median(), lead_5plus=(A[A.crossed].lead >= 5).mean(), alert_no_crossing=A[~A.crossed].alert.mean())
    kpath = (grid, np.array([K[i][A0] for i in range(len(grid))]), split)
    return info, limit, prob, ttd, dict(kpath=kpath, rel=rel, example=example)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = {k: [] for k in ("samples", "limit", "prob", "ttd")}; fig = {}
    for group, c in SAMPLES.items():
        info, limit, prob, ttd, fig[group] = analyse(group, c)
        rows["samples"].append(info); rows["limit"] += limit; rows["prob"] += prob; rows["ttd"] += ttd
        print(group, "done", flush=True)
    out = {k: pd.DataFrame(v) for k, v in rows.items()}
    for k, v in out.items():
        v.to_csv(os.path.join(OUT, f"{k}.csv"), index=False)
    pickle.dump(fig, open(os.path.join(OUT, "figdata.pkl"), "wb"))
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for k, v in out.items():
        print(f"\n{k}\n{v.to_string(index=False)}")
