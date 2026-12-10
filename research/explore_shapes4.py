import numpy as np, collections
from hz_common import windows, X, pxw
from touches import touch_clusters
rows=[]
for w in windows():
    P=w["patterns"]; sh=[p for p in P if 12<=p["kind"]<=15]
    Po,Pc,H,L=pxw(w["open"],w),pxw(w["close"],w),pxw(w["high"],w),pxw(w["low"],w)
    for p in P:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"] or p["bounces"]<2: continue
        lab=any(q["x1"]==p["x1"] and q["y1"]==p["y1"] for q in sh)
        top=p["kind"]==2; y=p["y1"]+0.5; body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); sg=1 if top else -1
        g=sg*(body-y); i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        near=np.flatnonzero(np.abs(g[i:])<=8)+i
        cl=[]; last=-99
        for b in near:
            if b-last>8: cl.append([b])
            else: cl[-1].append(b)
            last=b
        reps=[min(c,key=lambda b:abs(g[b])) for c in cl]
        last_t=reps[-1] if reps else i
        depth=max(g[reps[0]:reps[-1]+1]) if len(reps)>=2 else 0
        cross=int((g[i:]<-8).sum()); after=g[last_t:]
        rows.append(dict(lab=lab,kind=p["kind"],b=p["bounces"],st=p["status"],L=600-p["x1"],S=p["strength"],last=199-last_t,depth=depth,cross=cross,
             span=(reps[-1]-reps[0]) if len(reps)>=2 else 0, closegap=sg*(Pc[-1]-y), dext=sg*(body[i:].min()*sg if top else -body[i:].max()) , dextw=0, ext_after=sg*(y-(body[i:].min() if top else body[i:].max())), ext_win=sg*(y-(body.min() if top else body.max())), ext_hl=sg*(y-((H[i:].min()) if top else L[i:].max())), maxafter=after.max() if len(after) else 0, ylevel=y))

for kind in (2,3):
  R=[r for r in rows if r["kind"]==kind]
  print("kind",kind,"n",len(R),"labelled",sum(r["lab"] for r in R))
  for k in ("ext_after","ext_win","ext_hl","L","span","depth"):
    a=np.array([r[k] for r in R if r["lab"]],float); b=np.array([r[k] for r in R if not r["lab"]],float)
    print(f"  {k:9s} labelled {np.round(np.percentile(a,[0,10,50,90,100]),1)}   other {np.round(np.percentile(b,[0,10,50,90,100]),1)}")
print()
for T in (10,12,15,16,18,20,25,30):
  for Lmax in (400,420,450):
    for stmin in (-2,-1,0):
      tp=fp=fn=tn=0
      for r in rows:
        pr= r["ext_win"]<=T and r["L"]<=Lmax and r["st"]>=stmin
        if pr and r["lab"]: tp+=1
        elif pr: fp+=1
        elif r["lab"]: fn+=1
        else: tn+=1
      acc=(tp+tn)/len(rows)
      if acc>0.9: print(f"  ext_win<={T} L<={Lmax} status>={stmin}: tp {tp} fp {fp} fn {fn} tn {tn} acc {acc:.3f}")
