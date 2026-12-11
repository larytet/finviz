"""Held-out checks on FV_SETS (default 5 = fresh part of collection 4): pixel-point lines, strength (exp 183 fixed coefs vs exp 69), H&S rules."""
import math, sys, numpy as np, collections
sys.path.insert(0,"..")
import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw, order, gaps_for, original_lines, line_from
# 1. pixel-point construction
n=a=0
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        if any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(p["x1"],p["y1"]) or (q["x3"],q["y3"])==(p["x1"],p["y1"])) for q in w["patterns"]): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
        b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        if np.floor(b[i])!=p["y1"]: continue
        n+=1; js=np.arange(i+2,200); pred=p["y1"]+(np.floor(b[js])-p["y1"])*(600-np.floor(X[i]))/(np.floor(X[js])-np.floor(X[i]))
        a+=(np.floor(pred+1e-9)==p["y2"]).any()
print(f"pixel-point construction reproduces y2: {a}/{n} = {a/n:.3f}")
# 2. strength on Finviz's own (original) lines
ys=[];p69=[];p183=[]
c69=(10.709,-2.519,0.609,0.342,-0.650,-1.333); c183=fp.STRENGTH_COEF
for w in windows():
    Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close")}
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); sl=abs(Ol[id(q)][2]); L=600-X[i]
        def pr(c,tol,gap):
            r=gaps_for(g,i,tol=tol,gap=gap)
            if len(r)<2: return None
            d=np.diff(X[np.array(r)]); e=[max(g[a:bb+1].max(),0) for a,bb in zip(r[:-1],r[1:])]
            return c[0]+c[1]*len(r)+c[2]*np.log(d).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(L)+c[5]*sl
        u,v=pr(c69,9,8),pr(c183,10,3)
        if u is None or v is None: continue
        ys.append(math.log(q["strength"])); p69.append(u); p183.append(v)
ys=np.array(ys)
for nm,pv in (("exp 69 (tol 9, merge 8)",p69),("exp 183 (tol 10, merge 3)",p183)):
    pv=np.array(pv); r2=1-((ys-pv)**2).sum()/((ys-ys.mean())**2).sum()
    print(f"strength {nm}: fixed-coefficient R^2 {r2:.3f}, corr {np.corrcoef(ys,pv)[0,1]:.3f}, within x2 {np.mean(np.abs(ys-pv)<=math.log(2)):.3f} (n={len(ys)})")
# 3. H&S
C=collections.Counter(); ex=0
for w in windows():
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    truth={q["kind"]:q for q in w["patterns"] if q["kind"] in (16,17)}
    for kind in (16,17):
        top=kind==16; b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-b if top else b
        o=[order(b,k,top) for k in range(200)]; H=int(np.argmax(v)); t=truth.get(kind)
        LS=[k for k in range(1,H) if o[k][0]>=k and o[k][1]>=20]; RS=[k for k in range(H+1,200) if o[k][1]>=199-k and o[k][0]>=20]
        cand=100<=H<=150 and bool(LS) and bool(RS)
        lines=[p for p in w["patterns"] if p["kind"]==(2 if top else 3)]
        cand_line=100<=H<=150 and any(abs(int(np.flatnonzero(np.floor(X)==p["x1"])[0])-H)<=1 for p in lines)
        C["H&S true"]+=t is not None; C["triple rule tp"]+=cand and t is not None; C["triple rule fp"]+=cand and t is None
        C["line-at-extreme rule tp"]+=cand_line and t is not None; C["line-at-extreme rule fp"]+=cand_line and t is None
        if t is not None:
            if t is not None and cand:
                xs=[int(np.flatnonzero(np.floor(X)==t["x%d"%k])[0]) for k in (1,2,3)]
                ex+=abs(xs[1]-H)<=1 and abs(xs[0]-LS[-1])<=1 and abs(xs[2]-RS[0])<=1
            xs=[int(np.flatnonzero(np.floor(X)==t["x%d"%k])[0]) for k in (1,2,3)]
            C["LS prefix extreme"]+=o[xs[0]][0]>=xs[0]; C["RS suffix extreme"]+=o[xs[2]][1]>=199-xs[2]; C["head = window extreme"]+=abs(xs[1]-H)<=1
print(dict(C), "all three points exact (latest LS, earliest RS)",ex)
