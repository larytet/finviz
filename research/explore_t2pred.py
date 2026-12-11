import os, sys, json, glob, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from rules import X, original_lines
B=os.path.expanduser("~/fvr/finviz_samples"); rows=[]
def feats(w,p):
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; f=np.float32
    P={k:((f(M)-np.array(w[k][-200:],f))*f(300)/(f(M)-f(m))).astype(float) for k in ("open","close")}
    O=original_lines(w); x0,y0,b=O[id(p)]; ly=y0+b*(X-x0); sg=1 if p["kind"]==2 else -1
    body=np.minimum(P["open"],P["close"]) if sg==1 else np.maximum(P["open"],P["close"]); g=sg*(body-ly)
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); v=max(np.abs(np.diff(P["close"])).mean(),1e-6)
    reps=fp._bounce_bars(g,i,-1)
    if len(reps)<2: return None
    return fp._log_strength_of(g,reps,i,v,abs(b)), g[-1]/v, sg*(P["close"][-1]-(y0+b*(600-x0)))
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    if a["patternsMaxRange"]!=b["patternsMaxRange"] or a["patternsMinRange"]!=b["patternsMinRange"]: continue
    for pa in a["patterns"]:
        if pa["kind"] not in (2,3): continue
        pb=[q for q in b["patterns"] if q["kind"]==pa["kind"] and (q["x1"],q["y1"],q["y2"])==(pa["x1"],pa["y1"],pa["y2"])]
        if not pb: continue
        fa,fb=feats(a,pa),feats(b,pb[0])
        if fa is None or fb is None: continue
        rows.append((t,math.log(pb[0]["strength"]/pa["strength"]),fb[0]-fa[0],fb[1]-fa[1],fb[2]-fa[2]))
R=np.array([r[1:] for r in rows]); print("matched line pairs",len(R))
print("finviz dlogS vs our predicted dlogS: corr %.3f  sign agreement %.3f"%(np.corrcoef(R[:,0],R[:,1])[0,1],np.mean(np.sign(R[:,0])==np.sign(R[:,1]))))
print("finviz dlogS vs d(close distance px): corr %.3f"%np.corrcoef(R[:,0],R[:,3])[0,1])
for r in rows[:25]: print(r[0],"finviz %.4f ours %.4f dclose %.2f px"%(r[1],r[2],r[4]))
print("--- beta = dlogS / dlog(distance) per line (distance = close's intact distance from the line end, px)")
B2=[]
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    if a["patternsMaxRange"]!=b["patternsMaxRange"] or a["patternsMinRange"]!=b["patternsMinRange"]: continue
    for pa in a["patterns"]:
        if pa["kind"] not in (1,2,3): continue
        pb=[q for q in b["patterns"] if q["kind"]==pa["kind"] and (q["x1"],q["y1"],q["y2"])==(pa["x1"],pa["y1"],pa["y2"])]
        if not pb: continue
        M,m=a["patternsMaxRange"],a["patternsMinRange"]
        if pa["kind"]==1:
            lvl=M-(pa["y1"]+0.5)*(M-m)/300; da=abs(a["close"][-1]-lvl); db=abs(b["close"][-1]-lvl)
        else:
            O=original_lines(a); x0,y0,bb=O[id(pa)]; end=M-(y0+bb*(600-x0))*(M-m)/300; sg=1 if pa["kind"]==2 else -1
            da=sg*(end-a["close"][-1]); db=sg*(end-b["close"][-1])
        r=math.log(pb[0]["strength"]/pa["strength"])
        if da>0 and db>0 and abs(math.log(db/da))>1e-4: B2.append((t,pa["kind"],r,math.log(db/da),r/math.log(db/da),da,db,a["close"][-1],b["close"][-1]))
for x in B2: print("%s k%d dlogS %+.4f dlogd %+.4f beta %+.2f  d %.3f -> %.3f  close %.3f -> %.3f"%x)
print("--- kappa = dlogS / (signed close move toward the line in mean daily moves)")
K=[]
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    if a["patternsMaxRange"]!=b["patternsMaxRange"] or a["patternsMinRange"]!=b["patternsMinRange"]: continue
    ca=np.array(a["close"][-200:]); v=np.abs(np.diff(ca)).mean(); dc=b["close"][-1]-a["close"][-1]
    if abs(dc)<1e-9: continue
    vals=[]
    for pa in a["patterns"]:
        if pa["kind"] not in (1,2,3): continue
        pb=[q for q in b["patterns"] if q["kind"]==pa["kind"] and (q["x1"],q["y1"],q["y2"])==(pa["x1"],pa["y1"],pa["y2"])]
        if not pb: continue
        M_,m_=a["patternsMaxRange"],a["patternsMinRange"]; lvl=M_-(pa["y1"]+0.5)*(M_-m_)/300
        sg=1 if pa["kind"]==2 else -1 if pa["kind"]==3 else (1 if lvl>a["close"][-1] else -1)   # price up -> toward resistance / a level above
        r=math.log(pb[0]["strength"]/pa["strength"]); vals.append((pa["kind"],r/(sg*dc/v), r))
    if vals: K.append((t,round(dc/v,4),[(k,round(x,3)) for k,x,_ in vals]))
for k in K: print(k)
print("--- status of each line and kappa sign vs ticker majority")
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    if a["patternsMaxRange"]!=b["patternsMaxRange"] or a["patternsMinRange"]!=b["patternsMinRange"]: continue
    ca=np.array(a["close"][-200:]); v=np.abs(np.diff(ca)).mean(); dc=b["close"][-1]-a["close"][-1]
    if abs(dc)<1e-9: continue
    out=[]
    for pa in a["patterns"]:
        if pa["kind"] not in (1,2,3): continue
        pb=[q for q in b["patterns"] if q["kind"]==pa["kind"] and (q["x1"],q["y1"],q["y2"])==(pa["x1"],pa["y1"],pa["y2"])]
        if not pb: continue
        M_,m_=a["patternsMaxRange"],a["patternsMinRange"]; lvl=M_-(pa["y1"]+0.5)*(M_-m_)/300
        if pa["kind"]==1: sg=1 if lvl>a["close"][-1] else -1
        else:
            O=original_lines(a); x0,y0,bb=O[id(pa)]; end=M_-(y0+bb*(600-x0))*(M_-m_)/300
            sg=1 if end>a["close"][-1] else -1     # side of the price relative to the line end
        r=math.log(pb[0]["strength"]/pa["strength"]); out.append((pa["kind"],pa["status"],round(r/(sg*dc/v),3)))
    print(t,out)
