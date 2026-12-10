"""Which x mapping / price series makes Finviz lines pass through bar prices? Count bars within 0.75 px of the line."""
import numpy as np
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
bars = np.arange(200)
for series in ("close","open","high","low","hl2","ohlc4"):
    for c in (0, 0.5, 1, 1.5, 2, 3):
        tot = 0; n = 0; first_hit = 0
        for w in W:
            if series == "hl2": v = (np.array(w["high"])+np.array(w["low"]))/2
            elif series == "ohlc4": v = (np.array(w["high"])+np.array(w["low"])+np.array(w["open"])+np.array(w["close"]))/4
            else: v = w[series]
            s = px(v, w)
            x = 3*bars + c
            for p in w["patterns"]:
                if p["kind"] not in (2,3): continue
                line = p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
                m = (np.abs(s-line) <= 0.75) & (x >= p["x1"]-1.5)
                tot += m.sum(); n += 1
                first_hit += bool(m[(x >= p["x1"]-1.5) & (x <= p["x1"]+1.5)].any())
        print(f"{series:6s} c={c:3}: mean bars within .75px {tot/n:.2f}   x1-bar hit {first_hit/n:.2f}")
