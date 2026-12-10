"""Fit strength coefficients on set A using ORIGINAL lines, test on set B (and reverse). Selection top-1 scored against original geometry."""
import sys, glob, json, os, math, collections, numpy as np
from rules import X, pxw, original_lines, line_from, gaps_for, order
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def rows(d):
    F=[]; Y=[]; SEL=[0,0,0]
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close")}; O=original_lines(w)
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
            body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); ly=line_from(O[id(p)]); g=sg*(body-ly)
            reps=gaps_for(g,i)
            if len(reps)==p["bounces"] and len(reps)>=2:
                t=X[np.array(reps)]; dd=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; L=600-X[i]
                F.append([1,len(reps),np.log(dd).sum(),np.sum(np.log(np.array(segs)+1)),np.log(L),abs(ly[-1]-ly[i])/L]); Y.append(math.log(p["strength"]))
        # selection vs original geometry of the strongest line
        for kind in (2,3):
            Lk=[p for p in w["patterns"] if p["kind"]==kind]
            if not Lk: continue
            best=max(Lk,key=lambda p:p["strength"]); x0,y0,b=O[id(best)]; y2o=y0+b*(600-x0)
            top=kind==2; s=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); sg=1 if top else -1
            ords=[order(s,j,top) for j in range(200)]; j=max(range(140,200),key=lambda j:ords[j][0]); C=[]
            for ii in range(0,j-2):
                if min(ords[ii])<10: continue
                a=(s[j]-s[ii])/(X[j]-X[ii]); l2=s[ii]+a*(X-X[ii]); gg=sg*(s-l2)
                if (gg[ii:]<-3).sum()>6: continue
                C.append((len(gaps_for(gg,ii)),600-X[ii],int(np.floor(X[ii])),s[ii]+a*(600-X[ii])))
            SEL[2]+=1
            if C:
                c=max(C); SEL[0]+= abs(c[2]-best["x1"])<=6 and abs(c[3]-best["y2"])<=8; SEL[1]+= abs(c[2]-best["x1"])<=6 and abs(c[3]-y2o)<=8
    return np.array(F),np.array(Y),SEL
A=rows(sys.argv[1]); B=rows(sys.argv[2])
for name,(tr,te) in (("fit set1 -> test set2",(A,B)),("fit set2 -> test set1",(B,A))):
    co=np.linalg.lstsq(tr[0],tr[1],rcond=None)[0]; pr=te[0]@co; r2=1-((te[1]-pr)**2).sum()/((te[1]-te[1].mean())**2).sum()
    print(f"{name}: test R^2 {r2:.3f} (n test {len(te[1])})  coef {np.round(co,3)}")
co=np.linalg.lstsq(np.vstack([A[0],B[0]]),np.r_[A[1],B[1]],rcond=None)[0]; print("pooled coefficients (intercept, n, sum log gap, sum log(1+excursion), log L, abs slope):", np.round(co,3))
for nm,S in (("set1",A[2]),("set2",B[2])): print(f"selection {nm}: top-1 vs drawn line {S[0]}/{S[2]}={S[0]/S[2]:.3f}; vs original line {S[1]}/{S[2]}={S[1]/S[2]:.3f}")
