# User check 3: kind 1 grid (12.5 px vs half-gridline) and touch-based scores, all sets
import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
hitU=hit12=n=0; byN=collections.defaultdict(lambda:[0,0,0]); score_hits=collections.Counter(); ranks=collections.defaultdict(list); ncand=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]; o,h,l,c,v=(np.array(w[k][-200:],float) for k in ("open","high","low","close","volume"))
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); N=round((hr-lr)/U); ppp=300/(hr-lr)
    ms=np.arange(math.ceil(lr/(U/2)-1e-9), math.floor(hr/(U/2)+1e-9)+1)
    rows=np.floor((hr-ms*U/2)*ppp+1e-9).astype(int)
    onU=y in rows; on12=min(abs(y-12.5*m) for m in range(25))<=1
    n+=1; hitU+=onU; hit12+=on12; byN[N][0]+=1; byN[N][1]+=onU; byN[N][2]+=on12
    if not onU: continue
    lev=ms*U/2; top=np.maximum(o,c); bot=np.minimum(o,c); mid=(top+bot)/2
    near=lambda tol: (np.abs(top[None]-lev[:,None])<=tol*lev[:,None])|(np.abs(bot[None]-lev[:,None])<=tol*lev[:,None])|((bot[None]<=lev[:,None])&(top[None]>=lev[:,None]))
    t05=near(0.005); wt=np.arange(200)/199
    above=(np.abs(bot[None]-lev[:,None])<=0.005*lev[:,None])&(bot[None]>=lev[:,None]); below=(np.abs(top[None]-lev[:,None])<=0.005*lev[:,None])&(top[None]<=lev[:,None])
    sw=np.zeros(len(lev))
    for b in range(200):
        for val,tp in ((top[b],True),(bot[b],False)):
            s=-top if tp else bot
            if min(fp.extremity(s,b,True))>=15: sw[np.argmin(np.abs(lev-val))]+=1
    cross=np.array([np.sum(np.diff(np.sign(c-L))!=0) for L in lev])
    S={"touch0.5%":t05.sum(1),"recency":(t05*wt).sum(1),"volume":(t05*v).sum(1),"rolerev":np.minimum(above.sum(1),below.sum(1)),
       "rolerev_sum":above.sum(1)+below.sum(1)-np.abs(above.sum(1)-below.sum(1))*0.5,"swings15":sw+1e-3*(-np.abs(lev-c[-1])),"crossings":cross,"near_close":-np.abs(lev-c[-1])}
    ti=list(rows).index(y); ncand.append(len(lev))
    for name,s in S.items():
        s=np.asarray(s,float); r=1+np.sum(s>s[ti]); score_hits[name]+=r==1 and np.sum(s==s[ti])==1; ranks[name].append(r)
print(f"kind 1 windows {n}; on half-gridline row {hitU/n:.3f}; within 1 px of 12.5 px grid {hit12/n:.3f}")
for N in sorted(byN): a=byN[N]; print(f"  range = {N:2d} units (U/2 = {150/N:5.2f} px): n {a[0]:4d}  on U/2 {a[1]/a[0]:.2f}  on 12.5 grid {a[2]/a[0]:.2f}")
m=len(ranks["swings15"]); print("candidates per window median",np.median(ncand),"; windows on U/2:",m)
for name in S: print(f"  {name:14s} top-1 {score_hits[name]/m:.3f}  median rank {np.median(ranks[name])}")
