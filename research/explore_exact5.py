import numpy as np, sys
from hz_common import windows
from rules import X, original_lines, line_from, pxw
from pairs_common import identified_pairs_px
want={("ECL",2),("ACN",2),("IWM",3),("QQQ",3),("GPIX",3),("EEMV",3),("LQD",3),("TOTL",3),("SPY",3),("IVV",3)}
for w in windows():
    Ol=original_lines(w)
    for d in identified_pairs_px(w):
        q=d["p"]
        if (w["ticker"],q["kind"]) not in want or q["bounces"]!=2: continue
        sg=1 if d["top"] else -1; ly=line_from(Ol[id(q)]); g=sg*(d["body"]-ly); i,j=d["i"],d["j"]
        wick=sg*(pxw(w["high"] if d["top"] else w["low"],w)-ly)
        print(f"{w['ticker']} k{q['kind']} S {q['strength']:.1f} st {q['status']} i {i} j {j} x1 {q['x1']} y1 {q['y1']} y2 {q['y2']}")
        print("   body gap i..199:", " ".join(f"{v:.0f}" for v in g[i:]))
        print("   wick gap i..199:", " ".join(f"{v:.0f}" for v in wick[i:]))
