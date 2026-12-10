import numpy as np
from load import load_windows
from touches import touch_clusters
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
for w in W:
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]==p["y2"] and p["bounces"]<=3:
            reps,g,i0=touch_clusters(w,p)
            seg=[round(float(g[a:b+1].max()),1) for a,b in zip(reps[:-1],reps[1:])]
            print(f"{w['ticker']:6s} k{p['kind']} b={p['bounces']} S={p['strength']:9.2f} x1={p['x1']:3d} L={600-p['x1']:3d} touches(bar)={reps} seg_max={seg} S/L={p['strength']/(600-p['x1']):.3f}")
