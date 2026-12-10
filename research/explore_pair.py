"""Best-matching 2-point line through body (or close/extreme) bars for each Finviz line: is there an exact pair? which bars?"""
import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
bars = np.arange(200)
for series in ("body","close","extreme"):
  for xc in (0, 1, 1.5):
    errs=[]; info=[]
    for w in W:
        o,c,h,l = (np.asarray(w[k],float) for k in ("open","close","high","low"))
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            v = {"body": np.maximum(o,c) if p["kind"]==2 else np.minimum(o,c), "close": c, "extreme": h if p["kind"]==2 else l}[series]
            s = px(v, w); x = 3*bars + xc
            best=(1e9,None)
            for i in range(200):
                if abs(x[i]-p["x1"])>4.5: continue
                for j in range(i+2,200):
                    a=(s[j]-s[i])/(x[j]-x[i]); 
                    e=max(abs(s[i]+a*(p["x1"]-x[i])-p["y1"]), abs(s[i]+a*(600-x[i])-p["y2"]))
                    if e<best[0]: best=(e,(i,j))
            errs.append(best[0]); info.append((w,p,best[1],s,x))
    e=np.array(errs)
    print(f"{series:7s} xc={xc}: best pair (first bar near x1) endpoint err median {np.median(e):.2f} share<=0.5 {(e<=0.5).mean():.2f} <=1 {(e<=1).mean():.2f} <=2 {(e<=2).mean():.2f}")
    if series=="body" and xc==1:
        INFO=info; E=e
import pickle; pickle.dump([(i[0]["ticker"], i[1], i[2]) for i in INFO], open("/tmp/pairs.pkl","wb"))
# describe the second bar: is it a swing? what rank?
