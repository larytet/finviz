import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
bars = np.arange(200)
R = collections.defaultdict(list)
for w in W:
    s = px(w["close"], w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        x = 3*bars + 1
        line = p["y1"] + (p["y2"]-p["y1"])*(x - p["x1"])/(p["x2"]-p["x1"])
        sg = (s - line) if p["kind"]==2 else (line - s)
        b0 = int(p["x1"]//3)
        seg = sg[b0:]
        # overshoot within the "trusted" part: before the last 10 bars
        R[p["status"]].append((-seg[:-10].min() if len(seg)>10 else np.nan, -seg.min(), int(np.argmin(seg)) / max(len(seg)-1,1), (seg < -3).sum(), len(seg)))
for st in sorted(R):
    a = np.array(R[st])
    print(f"status {st:+d} n={len(a)}: overshoot excl last10 median {np.nanmedian(a[:,0]):.2f} p75 {np.nanpercentile(a[:,0],75):.1f} p90 {np.nanpercentile(a[:,0],90):.1f}; bars beyond 3px: median {np.median(a[:,3]):.0f} mean {a[:,3].mean():.1f}; position of max overshoot (0=start,1=end) median {np.median(a[:,2]):.2f}")
