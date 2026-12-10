# Kind 1 from longer history: swing votes on the last N bars (N = 200..1000), b1000 files
import os, sys, glob, json, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples")
files=sorted(glob.glob(B+"/new_2026-12-10/daily_*_b1000.json"))
hits=collections.Counter(); n=0
for p in files:
    w=json.load(open(p)); k1=[q for q in w["patterns"] if q["kind"]==1]
    if not k1 or len(w["close"])<1000: continue
    n+=1; y=k1[0]["y1"]
    o,h,l,c=(np.array(w[k][-200:],float) for k in ("open","high","low","close"))
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); ppp=300/(hr-lr)
    for N in (200,300,500,1000):
        for order in (10,15,25):
            O,C=(np.array(w[k][-N:],float) for k in ("open","close"))
            tops,bots=np.maximum(O,C),np.minimum(O,C); votes=collections.Counter()
            for k in range(N):
                for val,tp in ((tops[k],True),(bots[k],False)):
                    if min(fp.extremity(-tops if tp else bots,k,True))>=order:
                        m=round(val/(U/2))
                        if lr<=m*U/2<=hr: votes[m]+=1
            if votes:
                m=max(votes,key=lambda m:(votes[m],-abs(m*U/2-c[-1])))
                hits[(N,order)]+=math.floor((hr-m*U/2)*ppp+1e-9)==y
print("windows",n)
for k in sorted(hits): print(k,hits[k],round(hits[k]/n,3))
