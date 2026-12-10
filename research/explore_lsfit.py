"""Hypothesis: a Finviz line = least-squares fit through `bounces` swing pivots of a price series. Reconstruct and compare endpoints."""
import numpy as np, itertools
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
def swing(v, k, top):
    n=len(v); m=np.zeros(n,bool)
    for i in range(n):
        win=v[max(0,i-k):i+k+1]
        m[i]= v[i]<=win.min() if top else v[i]>=win.max()   # pixel space: top (resistance) = min y
    return m
bars = np.arange(200)
for series, k, xc in itertools.product(("close","body"), (1,2,3,5), (0,1,1.5)):
    errs=[]; first_ok=[]
    for w in W:
        o,c = np.asarray(w["open"],float), np.asarray(w["close"],float)
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            v = c if series=="close" else (np.maximum(o,c) if p["kind"]==2 else np.minimum(o,c))
            s = px(v, w); x = 3*bars + xc
            line = p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
            m = swing(s, k, p["kind"]==2) & (x >= p["x1"]-2)
            idx = np.flatnonzero(m)
            if len(idx) < 2: errs.append(99); continue
            near = idx[np.argsort(np.abs(s[idx]-line[idx]))[:p["bounces"]]]
            A = np.c_[x[near], np.ones(len(near))]
            a,b = np.linalg.lstsq(A, s[near], rcond=None)[0]
            e = max(abs(a*p["x1"]+b - p["y1"]), abs(a*600+b - p["y2"]))
            errs.append(e)
            first_ok.append(abs(x[near.min()] - p["x1"]) <= 2)
    e=np.array(errs)
    print(f"{series:5s} k={k} xc={xc}: endpoint max err median {np.median(e):.2f}  share<=1px {(e<=1).mean():.2f}  <=2px {(e<=2).mean():.2f}  first pivot at x1(+-2): {np.mean(first_ok):.2f}")
