"""Were patterns computed on a window shifted by k bars (e.g. cached from an earlier session)? Measure tangency for shifts."""
import numpy as np, datetime, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
print("last bar dates:", collections.Counter(datetime.datetime.utcfromtimestamp(w["date"][-1]).strftime("%Y-%m-%d") for w in W).most_common(3))
print("lastClose == close[-1]:", sum(abs(w["lastClose"]-w["close"][-1])<1e-3 for w in W), "/", len(W))
bars = np.arange(200)
for k in range(-2, 6):
    for c in (0, 1, 1.5, 2):
        mins=[]; over=[]
        for w in W:
            s = px(w["close"], w)
            for p in w["patterns"]:
                if p["kind"] not in (2,3): continue
                x = 3*(bars + k) + c   # bar i drawn at x of bar i+k
                line = p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
                sg = (s - line) if p["kind"]==2 else (line - s)
                m = (x >= p["x1"]-1) & (x <= 600)
                if m.sum() < 3: continue
                mins.append(np.abs(sg[m]).min()); over.append(-sg[m].min())
        mins=np.array(mins); over=np.array(over)
        print(f"k={k:+d} c={c}: median min|gap| {np.median(mins):.2f}  share min|gap|<1px {(mins<1).mean():.2f}  median overshoot {np.median(over):.2f}  share overshoot<=1 {(over<=1).mean():.2f}")
