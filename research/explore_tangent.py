import numpy as np
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
bars = np.arange(200)
rows=[]
for w in W[:6]:
    s = px(w["close"], w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        x = 3*bars + 1.5
        line = p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
        sg = (s - line) if p["kind"]==2 else (line - s)  # >0 intact side
        b0 = int(p["x1"]//3)
        idx = np.argsort(np.abs(sg[b0:]))[:6] + b0
        print(w["ticker"], p["kind"], "x1", p["x1"], "y1", p["y1"], "y2", p["y2"], "b", p["bounces"], "st", p["status"], "str", round(p["strength"]), "| min intact", sg[b0:].min().round(2), "| near:", [(int(i), round(float(sg[i]),1)) for i in sorted(idx)])
        print("    sg first 8 from b0-3:", np.round(sg[max(0,b0-3):b0+8],1))
