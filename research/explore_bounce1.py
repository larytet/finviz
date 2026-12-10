import collections, numpy as np, itertools
from hz_common import windows, X, pxw
from rules import original_lines, line_from, order
D=[]
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); pp=(w["patternsMaxRange"]-w["patternsMinRange"])/300
    H,L,C=np.array(w["high"]),np.array(w["low"]),np.array(w["close"])
    tr=np.maximum(H[1:],C[:-1])-np.minimum(L[1:],C[:-1]); atr=np.r_[tr[:14].mean(), tr].mean()/pp  # mean true range in px
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); ly=line_from(O[id(p)]); g=sg*(body-ly)
        price=w["patternsMaxRange"]-ly*pp
        D.append(dict(g=g[i:],b=p["bounces"],pxpct=price[i:]*0.01/pp,atr=atr,body=body[i:],top=top))
print(len(D))
def count(g,tol,gap,req=None):
    hit=np.flatnonzero(np.abs(g)<=tol); n=0; last=-999
    for b in hit:
        if b-last>gap: n+=1
        last=b
    return n
res=[]
for tol in (4,6,7,8,9,10,12): 
    for gap in (3,5,8,10,12): res.append((np.mean([count(d["g"],tol,gap)==d["b"] for d in D]),f"px tol {tol} gap {gap}"))
for pc in (0.5,0.75,1,1.25,1.5,2,2.5):
    for gap in (5,8,10): res.append((np.mean([count(np.abs(d["g"])/d["pxpct"],pc,gap)==d["b"] for d in D]),f"pct tol {pc}% gap {gap}"))
for am in (0.25,0.5,0.75,1,1.25,1.5):
    for gap in (5,8,10): res.append((np.mean([count(d["g"]/d["atr"],am,gap)==d["b"] for d in D]),f"atr tol {am} gap {gap}"))
for r in sorted(res,reverse=True)[:15]: print(f"  {r[0]:.3f} {r[1]}")
M=collections.Counter((min(count(d["g"],8,8),6),min(d["b"],6)) for d in D)
print("pred\\true", list(range(1,7)))
for pr in range(0,7): print(pr, [M[(pr,t)] for t in range(1,7)])
# per-cluster detail for over-counts: how deep is the shallowest cluster (min |g|), and how long
over=[d for d in D if count(d["g"],8,8)>d["b"]]; under=[d for d in D if count(d["g"],8,8)<d["b"]]
def clusters(g,tol=8,gap=8):
    hit=np.flatnonzero(np.abs(g)<=tol); cl=[]; last=-999
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return cl
print("over-count: extra clusters by min|g| (sorted asc, which cluster would drop?)")
q=collections.Counter()
for d in over:
    cl=clusters(d["g"]); k=len(cl)-d["b"]
    mins=sorted(min(abs(d["g"][c])) for c in cl); q["drop deepest-miss gives exact?"]+=1
    # position of cluster with largest min|g|
    worst=max(range(len(cl)),key=lambda t:min(abs(d["g"][cl[t]]))); q[f"worst cluster pos {'first' if worst==0 else 'last' if worst==len(cl)-1 else 'mid'}"]+=1
    q[f"len worst cluster {min(len(cl[worst]),3)}"]+=1
    q[f"is first cluster (anchor) counted? first cl starts 0: {cl[0][0]==0}"]+=1
print(q)
print("under-count: distances (sorted) of local minima of |g| not in clusters, first 15 cases")
for d in under[:15]:
    g=d["g"]; a=np.abs(g); lm=[k for k in range(1,len(g)-1) if a[k]<=a[k-1] and a[k]<=a[k+1] and a[k]>8]
    print(d["b"],count(g,8,8),"near misses:",sorted(np.round(a[lm],1))[:4], " sign of crossings:", int((g<-8).sum()))
