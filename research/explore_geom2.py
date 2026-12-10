import numpy as np, collections, datetime
from load import load_windows
from feats import px, X
from explore_geom import consistent
W = [w for w in load_windows() if w["patterns"]]
rows=[]
for w in W:
    o,c=px(w["open"],w),px(w["close"],w); a=[]; k=[]
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]!=p["y2"]:
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            a.append(np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]); k.append(len(consistent(w,p,0,("open","close"))[1])>0)
    if a: rows.append((w["ticker"], w["_universe"], datetime.datetime.utcfromtimestamp(w["date"][-1]).strftime("%m-%d"), np.mean(a), np.mean(k), len(a), abs(c[-1]-c[-2])))
by=collections.defaultdict(list)
for r in rows: by[(r[1],r[2])].append(r)
for key,v in sorted(by.items()): print(key, "n", len(v), "anchor ok", np.mean([r[3] for r in v]).round(2), "2nd pt ok", np.mean([r[4] for r in v]).round(2))
fa=np.array([r[3] for r in rows]); print("per-window anchor rate distribution:", collections.Counter(np.round(fa,1)))
bad=[r for r in rows if r[3]==0 and r[5]>=2]; print("windows with all anchors wrong (>=2 lines):", [(r[0],r[2]) for r in bad][:30])
