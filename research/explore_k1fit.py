"""Exp 258 (rerun as exp 259 with the current repo): kind 1 choice. (a) joint in-sample weight fit of a linear candidate score over half-gridlines; (b) a pair score that
treats the level as a horizontal line through the body pivots near it. All windows with a Finviz kind 1 in sets 1-4 and
after_close_2026-12-11. Candidates = half-gridlines in the range (detect's set); target = Finviz's row.
Usage: python3 explore_k1fit.py [build]   (the first run of exp 258 saved the joint weights under the name of the last family;
the all-feature weights are LOGGED_JOINT below, copied from its log)"""
import os, sys, json, glob, re, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import finviz_patterns as fp

B = os.path.expanduser("~/fvr/finviz_samples")
SETS = ("", "new_2026-12-10", "new_2026-12-10b", "new_2026-12-10c", "after_close_2026-12-11")
CACHE = os.path.expanduser(os.environ.get("K1FIT_CACHE", "~/fvr/k1fit_cache2.npz"))
KS = (5, 8, 10, 12, 15, 20, 25)
NAMES = [f"votes{k}" for k in KS] + ["logord", "nr", "ns", "bmax", "bmin", "near3", "near5", "near10", "straddle", "cross",
                                     "dclose", "dmid", "age", "first", "npiv", "span", "ord1", "ord2", "pcross", "plast"]


def orders(series):
    return np.array([min(fp.extremity(series, k, True)) for k in range(len(series))])


def window_table(w):
    o, c = np.array(w["open"][-200:], float), np.array(w["close"][-200:], float)
    hi, lo = max(w["high"][-200:]), min(w["low"][-200:])
    low_r, high_r = fp.nice_range(hi, lo); unit = fp.nice_unit(hi, lo); ppp = fp.CANVAS_HEIGHT / (high_r - low_r)
    tops, bots = np.maximum(o, c), np.minimum(o, c)
    otop, obot = orders(-tops), orders(bots)
    rtop, rbot = np.round(tops / (unit / 2)), np.round(bots / (unit / 2))
    tpx, bpx, cpx = (high_r - tops) * ppp, (high_r - bots) * ppp, (high_r - c) * ppp
    v = max(np.abs(np.diff(cpx)).mean(), 1e-6)
    piv_t, piv_b = np.flatnonzero(otop >= 3), np.flatnonzero(obot >= 3)

    def bounces(gap):
        return len(fp._bounce_bars(gap, 0, -1)) if (np.abs(gap) <= fp.BOUNCE_TOL_PX).any() else 0
    levels = list(range(int(math.ceil(low_r / (unit / 2) - 1e-9)), int(math.floor(high_r / (unit / 2) + 1e-9)) + 1))
    rows, ys = [], []
    for L in levels:
        y = (high_r - L * unit / 2) * ppp
        f = [((rtop == L) & (otop >= K)).sum() + ((rbot == L) & (obot >= K)).sum() for K in KS]
        f.append(np.log1p(np.minimum(otop[(rtop == L) & (otop >= 5)], 200)).sum() + np.log1p(np.minimum(obot[(rbot == L) & (obot >= 5)], 200)).sum())
        nr, ns = bounces(tpx - y), bounces(y - bpx)
        dist = np.minimum(np.abs(tpx - y), np.abs(bpx - y))
        near = lambda d: int((dist <= d).sum())
        straddle = int(((tpx < y) & (bpx > y)).sum())
        side = np.sign(cpx - y); cross = int((side[1:] * side[:-1] < 0).sum())
        touched = np.flatnonzero(dist <= 5)
        age = (199 - touched[-1]) / 200 if len(touched) else 1.0
        first = touched[0] / 200 if len(touched) else 1.0
        pv = sorted(set(piv_t[np.abs(tpx[piv_t] - y) <= 9.5]) | set(piv_b[np.abs(bpx[piv_b] - y) <= 9.5]))
        po = sorted([min(otop[k] if abs(tpx[k] - y) <= 9.5 else 0, 200) if k in piv_t else 0 for k in pv] +
                    [min(obot[k], 200) for k in pv if k in piv_b and abs(bpx[k] - y) <= 9.5], reverse=True)
        span = (pv[-1] - pv[0]) / 200 if len(pv) >= 2 else 0.0
        if len(pv) >= 2:
            s = side[pv[0]:pv[-1] + 1]; pcross = int((s[1:] * s[:-1] < 0).sum())
        else:
            pcross = 0
        plast = (199 - pv[-1]) / 200 if pv else 1.0
        f += [nr, ns, max(nr, ns), min(nr, ns), near(3), near(5), near(10), straddle, cross, abs(cpx[-1] - y) / v, abs(y - 150) / 150,
              age, first, len(pv), span, math.log1p(po[0]) if po else 0.0, math.log1p(po[1]) if len(po) > 1 else 0.0, pcross, plast]
        rows.append(f); ys.append(math.floor(y + 1e-9))
    return np.array(rows, float), np.array(ys)


def build():
    X, Y, G, S, T = [], [], [], [], []
    g = 0
    for si, d in enumerate(SETS):
        for path in sorted(glob.glob(os.path.join(B, d, "daily_*.json"))):
            if re.search(r"_(b\d+|t\d+)\.json$", path):
                continue
            w = json.load(open(path))
            if "_error" in w or len(w.get("close", [])) != 200 or not w.get("patterns"):
                continue
            f1 = [p for p in w["patterns"] if p["kind"] == 1]
            if not f1:
                continue
            feats, ys = window_table(w)
            X.append(feats); Y.append(ys == f1[0]["y1"]); G.append(np.full(len(ys), g)); S.append(si); T.append(ys)
            g += 1
    np.savez(CACHE, X=np.vstack(X), Y=np.concatenate(Y), G=np.concatenate(G), S=np.array(S))


LOGGED_JOINT = {"votes5": 0.212, "votes8": -0.088, "votes10": 0.584, "votes12": 0.202, "votes15": 0.029, "votes20": 0.167,
                "votes25": 0.050, "nr": 0.209, "ns": 0.108, "bmax": 0.301, "near3": 0.015, "near5": 0.012, "near10": -0.056,
                "straddle": 0.001, "cross": -0.009, "dclose": -0.057, "dmid": 0.254, "age": -1.836, "first": -0.786, "npiv": -0.087,
                "span": 2.080, "ord1": 0.601, "ord2": 0.470, "pcross": -0.088, "plast": 0.916}  # exp 258 log, 3 decimals

TIE = None  # close distance column of the full table, set in main


def top1(score, X, Y, G):
    """Hits per window (argmax; ties broken by the smallest close distance, as in detect)."""
    hits = np.zeros(G.max() + 1)
    order = np.lexsort((TIE, -score, G))
    first = np.r_[True, G[order][1:] != G[order][:-1]]
    hits[G[order][first]] = Y[order][first]
    return hits


def clogit(X, Y, G, l2=1e-3, iters=3000, lr=0.5):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd
    w = np.zeros(Z.shape[1]); n = G.max() + 1
    for _ in range(iters):
        s = Z @ w; s -= np.array([0])  # numerical: subtract group max
        mx = np.full(n, -np.inf); np.maximum.at(mx, G, s); e = np.exp(s - mx[G])
        den = np.zeros(n); np.add.at(den, G, e); p = e / den[G]
        grad = Z.T @ (Y - p) / n - l2 * w
        w += lr * grad
    return w / sd


def coord_ascent(w, X, Y, G, rounds=4):
    best = top1(X @ w, X, Y, G).sum()
    for _ in range(rounds):
        for j in range(len(w)):
            for f in (0.0, 0.5, 0.8, 1.25, 2.0, -1.0):
                for add in (0.0,):
                    w2 = w.copy(); w2[j] = w[j] * f if w[j] != 0 else (0.05 if f > 0 else -0.05)
                    h = top1(X @ w2, X, Y, G).sum()
                    if h > best:
                        best, w = h, w2
    return w, best


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "build" or not os.path.exists(CACHE):
        build()
    global TIE
    D = np.load(CACHE); X, Y, G, S = D["X"], D["Y"].astype(float), D["G"], D["S"]
    TIE = X[:, NAMES.index("dclose")]
    nwin = G.max() + 1
    oracle = np.zeros(nwin); np.maximum.at(oracle, G, Y)
    print(f"windows with a Finviz kind 1: {nwin}; Finviz's row among the half-gridline candidates in {oracle.sum():.0f}")
    col = lambda n: X[:, NAMES.index(n)]

    def per_set(h):
        return " ".join(f"{int(h[S == s].sum())}/{(S == s).sum()}" for s in range(len(SETS)))
    cur = col("votes15") + 0.5 * col("bmax")
    h0 = top1(cur, X, Y, G); print(f"current rule (votes15 + 0.5 max bounces): {h0.sum():.0f}/{nwin} = {h0.mean():.3f}   per set {per_set(h0)}")
    wl = np.array([LOGGED_JOINT.get(n, 0.0) for n in NAMES])
    hl = top1(X @ wl, X, Y, G); print(f"logged joint weights (3 decimals): {hl.sum():.0f}/{nwin} = {hl.mean():.3f}   per set {per_set(hl)}")
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        return
    fams = {"joint (all features)": list(range(len(NAMES))),
            "pair score (pivot line features)": [NAMES.index(n) for n in ("npiv", "span", "ord1", "ord2", "pcross", "plast", "near5", "dclose")],
            "joint without pair features": [NAMES.index(n) for n in NAMES if n not in ("npiv", "span", "ord1", "ord2", "pcross", "plast")]}
    for name, idx in fams.items():
        Xs = X[:, idx]
        w = clogit(Xs, Y, G)
        h1 = top1(Xs @ w, Xs, Y, G)
        w2, best = coord_ascent(w, Xs, Y, G)
        h2 = top1(Xs @ w2, Xs, Y, G)
        print(f"{name:36s} clogit {h1.sum():.0f} ({h1.mean():.3f}); + direct search {h2.sum():.0f} ({h2.mean():.3f})  per set {per_set(h2)}")
        print("   weights:", ", ".join(f"{NAMES[i]} {v:+.3f}" for i, v in zip(idx, w2) if abs(v) > 1e-6))
    # GBM-free measuring stick: oracle choice among the top-3 of the joint score
        np.save(os.path.expanduser(f"~/fvr/k1fit2_weights_{'_'.join(name.split()[:3])}.npy"), w2)


if __name__ == "__main__":
    main()
