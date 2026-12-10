"""Unanchored lines: (a) wider contact band (+-1.5 px) vs chance; (b) fitted lines (OLS, Theil-Sen, LAD) through body points near the line,
scored on exact reproduction of floor(y1), floor(y2); control = the same procedure run on the line shifted by +-3 px."""
import sys, glob, json, os, collections, numpy as np
from scipy.stats import theilslopes
from scipy.optimize import linprog
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def lad(x,y):
    n=len(x); c=np.r_[0,0,np.ones(n),np.ones(n)]; A=np.c_[x,np.ones(n),np.eye(n),-np.eye(n)]
    r=linprog(c,A_eq=A,b_eq=y,bounds=[(None,None)]*2+[(0,None)]*(2*n),method="highs"); return r.x[0],r.x[1]
res=collections.Counter(); n=collections.Counter()
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        for p in w["patterns"]:
            if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            anch=np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]
            g="unanchored" if not anch else "anchored"; n[g]+=1
            top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            for dy in (0,3,-3):
                y1,y2=p["y1"]+dy,p["y2"]+dy; ly=y1+0.5+(y2-y1)*(X-X[i])/(600-X[i])
                # (a) wide band contacts after start
                m=np.zeros(200,bool)
                for k in ("open","close"): m|=np.abs(P[k]-ly)<=1.5
                m[:i+1]=False; res[(g,"band1.5 >=2 contacts",dy)]+=m.sum()>=2
                # (b) fits through bodies within tol px of the line, from start
                for tol in (3,6):
                    sel=np.abs(body-ly)<=tol; sel[:i]=False
                    if sel.sum()<3: continue
                    x,yv=X[sel]-X[i],body[sel]
                    fits={"OLS":np.polyfit(x,yv,1),"TheilSen":theilslopes(yv,x)[:2],"LAD":lad(x,yv)}
                    for nm,(b,a) in fits.items():
                        ok=np.floor(a)==y1 and np.floor(a+b*(600-X[i]))==y2
                        res[(g,f"{nm} tol{tol} exact",dy)]+=ok
for g in ("unanchored","anchored"):
    print(f"== {g}: {n[g]}")
    for key in sorted({k[1] for k in res}):
        print(f"  {key:26s} real {res[(g,key,0)]/n[g]:.3f}   chance {res[(g,key,3)]/n[g]:.3f} / {res[(g,key,-3)]/n[g]:.3f}")
