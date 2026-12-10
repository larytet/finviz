import numpy as np, sys
from load import load_windows
from feats import X, px, line_y
W = {w["ticker"]:w for w in load_windows() if w["patterns"]}
for t,x1 in (("TQQQ",66),("F",66),("BAC",45),("FDX",66),("ESGE",69),("IEMG",66),("EEM",66)):
    w=W[t]; p=[p for p in w["patterns"] if p["kind"]==3 and p["x1"]==x1][0]
    P={k:px(w[k],w) for k in ("open","close","high","low")}; ly=line_y(p)
    print(f"== {t} S={p['strength']:.1f} b={p['bounces']} y={p['y1']} st={p['status']} range={w['patternsMinRange']}-{w['patternsMaxRange']}")
    for j in range(200):
        g={k:ly[j]-v[j] for k,v in P.items()}   # support: >0 above line
        if min(g["open"],g["close"])<=6 or g["low"]<=1:
            print(f"   bar {j:3d} o {g['open']:6.1f} c {g['close']:6.1f} h {g['high']:6.1f} l {g['low']:6.1f}")
