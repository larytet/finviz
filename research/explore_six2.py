import numpy as np
from hz_common import windows
from rules import X, original_lines, line_from
for w in windows():
    if w["ticker"] not in ("SPY","IVV","IWM","GPIX","EEMV","QQQ","DIA","QQQE","HELO","IOO"): continue
    Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]
    P={k:(M-np.array(w[k],float))*300/(M-m) for k in ("open","close")}
    for q in w["patterns"]:
        if q["kind"]!=3 or q["x1"]!=66: continue
        b=np.maximum(P["open"],P["close"]); g=-(b-line_from(Ol[id(q)]))
        print(f"{w['ticker']:5s} S {q['strength']:7.1f} st {q['status']} b {q['bounces']} pre(0..21): "+" ".join(f"{v:.0f}" for v in g[:22]),"| last5:"," ".join(f"{v:.0f}" for v in g[195:]))
