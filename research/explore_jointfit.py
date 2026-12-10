"""Joint parallel fit: common slope, separate intercepts, fitted through the body points near each line (from its start).
Score: floor endpoints of BOTH lines reproduced exactly / within 1 px. Control: same procedure with both lines shifted +-3 px."""
import sys, glob, json, os, collections, itertools, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def sl(p): return (p["y2"]-p["y1"])/(p["x2"]-p["x1"])
def anch(w,p):
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); return np.floor(pxw(w["open"],w)[i])==p["y1"] or np.floor(pxw(w["close"],w)[i])==p["y1"]
pairs=[]
for d in sys.argv[1:]:
    for w in load(d):
        R=[p for p in w["patterns"] if p["kind"]==2 and p["y1"]!=p["y2"] and not anch(w,p)]
        S=[p for p in w["patterns"] if p["kind"]==3 and p["y1"]!=p["y2"] and not anch(w,p)]
        for r in R:
            for s in S:
                if abs(sl(r)-sl(s))<=1/(600-r["x1"])+1/(600-s["x1"]): pairs.append((w,r,s))
print("pairs", len(pairs))
res=collections.Counter()
for (w,r,s),ser,tol,swing in itertools.product(pairs,("body","close"),(2,4,6,8),(False,True)):
    P={k:pxw(w[k],w) for k in ("open","close")}
    for dy in (0,3,-3):
        pts=[]; ok=True
        for g,line in enumerate((r,s)):
            top=line["kind"]==2
            v={"body":np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]),"close":P["close"]}[ser]
            ly=line["y1"]+dy+0.5+sl(line)*(X-line["x1"]); i0=int(np.flatnonzero(np.floor(X)==line["x1"])[0])
            m=np.abs(v-ly)<=tol; m[:i0]=False
            if swing:
                m&=np.array([v[j]==(v[max(0,j-2):j+3].min() if top else v[max(0,j-2):j+3].max()) for j in range(200)])
            if m.sum()<1: ok=False; break
            pts.append((X[m],v[m],g))
        if not ok or sum(len(p[0]) for p in pts)<3: continue
        A=np.vstack([np.c_[x,np.full(len(x),g==0),np.full(len(x),g==1)] for x,_,g in pts]); y=np.concatenate([v for _,v,_ in pts])
        b,a0,a1=np.linalg.lstsq(A,y,rcond=None)[0]
        e=0
        for line,a in ((r,a0),(s,a1)):
            e=max(e,abs(np.floor(a+b*line["x1"])-(line["y1"]+dy)),abs(np.floor(a+b*600)-(line["y2"]+dy)))
        res[(ser,tol,swing,dy,"exact")]+=e==0; res[(ser,tol,swing,dy,"<=1")]+=e<=1
n=len(pairs)
for ser,tol,swing in itertools.product(("body","close"),(2,4,6,8),(False,True)):
    print(f"{ser:5s} tol={tol} swing={swing!s:5s}: both lines exact real {res[(ser,tol,swing,0,'exact')]/n:.2f} (ctrl {res[(ser,tol,swing,3,'exact')]/n:.2f}/{res[(ser,tol,swing,-3,'exact')]/n:.2f}); <=1px real {res[(ser,tol,swing,0,'<=1')]/n:.2f} (ctrl {res[(ser,tol,swing,3,'<=1')]/n:.2f}/{res[(ser,tol,swing,-3,'<=1')]/n:.2f})")
