exec(open("explore_t2sel.py").read().split("import collections")[0])
from rules import pxw, order
for t,kx in (("FDX",223),("MRK",373)):
    for s in (J(f"{B}/daily_{t}.json"), J(f"{B}/new_2026-12-10b/daily_{t}_t2.json")):
        p=[p for p in s["patterns"] if p["kind"]==2 and p["x1"]==kx][0]
        O,C,H=pxw(s["open"],s),pxw(s["close"],s),pxw(s["high"],s); top=np.minimum(O,C)
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); y0=min(O[i],C[i],key=lambda v:abs(v-(p["y1"]+0.5)))
        a=(p["y2"]+0.5-y0)/(600-X[i]); ly=y0+a*(X-X[i]); g=top-ly
        print(t,s["close"][-1],"y2",p["y2"],"bounces",p["bounces"],"anchor i",i,"y0 %.2f"%y0)
        near=[k for k in range(i,200) if abs(g[k])<=12]
        print("   bars within 12px (bar, g, order):", [(k,round(g[k],1),order(top,k,True)) for k in near])
        print("   min g after i:", round(g[i+1:].min(),1), "at", i+1+int(np.argmin(g[i+1:])), " high-based min:", round((H-ly)[i+1:].min(),1))
