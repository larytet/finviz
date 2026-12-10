import numpy as np, collections
from load import load_windows
from feats import X, px
from explore_zig import order
W = [w for w in load_windows() if w["patterns"]]
R=collections.Counter(); ords=[]; rel=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        src=[k for k in ("close","open") if np.floor(P[k][i])==p["y1"]]
        if not src: continue
        top=p["kind"]==2; s=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        y0=P[src[0]][i]
        js=np.arange(i+2,200)
        # consistent j: line through (X_i,y0) and (X_j,s_j) gives floor(y2)==p.y2
        y2p=y0+(s[js]-y0)*(600-X[i])/(X[js]-X[i]); cj=js[np.floor(y2p)==p["y2"]]
        R[min(len(cj),3)]+=1
        if len(cj)==1:
            j=int(cj[0]); sl=(s[js]-y0)/(X[js]-X[i]); jt=int(js[np.argmin(sl) if top else np.argmax(sl)])
            L,Rr=order(s,j,top); ords.append((L,Rr)); rel.append(((j-i)/(199-i), j==jt, 199-j))
print("anchored lines: #consistent second body bars", sorted(R.items()))
o=np.array(ords); r=np.array(rel,float)
print("second point = hull tangent point:", r[:,1].mean().round(3), " n", len(r))
print("second point left/right order quantiles", np.percentile(o[:,0],[10,50,90]), np.percentile(o[:,1],[10,50,90]))
print("second point bars before end quantiles", np.percentile(r[:,2],[10,25,50,75,90]))
