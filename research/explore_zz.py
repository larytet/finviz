import numpy as np, collections
from hz_common import windows, pxw
from pairs_common import identified_pairs
def zigzag(hi,lo,th):
    """hi/lo price series (body max/min). returns list of (bar,type) type +1 high, -1 low; threshold fraction th."""
    piv=[]; trend=0; ext_i=0; hi_i=0; lo_i=0
    for k in range(1,len(hi)):
        if trend>=0:
            if hi[k]>=hi[hi_i]: hi_i=k
            if lo[k]<=hi[hi_i]*(1-th) and (trend==1 or True):
                if trend==1 or trend==0: piv.append((hi_i,1)); trend=-1; lo_i=k; continue
        if trend<=0:
            if lo[k]<=lo[lo_i]: lo_i=k
            if hi[k]>=lo[lo_i]*(1+th):
                piv.append((lo_i,-1)); trend=1; hi_i=k
    if trend==1: piv.append((hi_i,1))
    elif trend==-1: piv.append((lo_i,-1))
    return piv
res=collections.defaultdict(collections.Counter)
for w in windows():
    O,C=np.array(w["open"]),np.array(w["close"]); hi,lo=np.maximum(O,C),np.minimum(O,C)
    P=identified_pairs(w)
    if not P: continue
    for th in (0.02,0.03,0.05,0.07,0.1):
        Z=zigzag(hi,lo,th)
        for d in P:
            t=1 if d["top"] else -1; S=[b for b,ty in Z if ty==t]
            r=res[th]; r["n"]+=1; r["i in zz"]+=d["i"] in S; r["j in zz"]+=d["j"] in S
            if d["i"] in S and d["j"] in S:
                r["both"]+=1; gapk=S.index(d["j"])-S.index(d["i"]); r[f"swings apart {min(gapk,5)}"]+=1
                r["j is last zz swing"]+=S.index(d["j"])==len(S)-1
for th,r in res.items(): n=r["n"]; print(th, {k:round(v/n,3) for k,v in sorted(r.items()) if k!="n"})
