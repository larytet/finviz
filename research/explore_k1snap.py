# Kind 1: major body swings snapped to the nearest half-gridline only within T px, else kept raw
import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
Ts=[None,6,8,9,9.5,10,10.5,11,12]
RAWTOL=[1,2,3]
hits=collections.Counter(); n=0; offgrid_d=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]; o,h,l,c=(np.array(w[k][-200:],float) for k in ("open","high","low","close"))
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); ppp=300/(hr-lr)
    tops,bots=np.maximum(o,c),np.minimum(o,c); sw=[]
    for k in range(200):
        for val,tp in ((tops[k],True),(bots[k],False)):
            if min(fp.extremity(-tops if tp else bots,k,True))>=15: sw.append(val)
    n+=1
    if not sw: continue
    for T in Ts:
        for rt in RAWTOL:
            if T is None and rt>1: continue
            keys=[]
            for val in sw:
                m=round(val/(U/2)); d=abs(val-m*U/2)*ppp
                if T is None or d<=T: keys.append(("g",math.floor((hr-m*U/2)*ppp+1e-9),m*U/2))
                else: keys.append(("r",math.floor((hr-val)*ppp+1e-9),val))
            votes=collections.Counter()
            for kk in keys:
                for k2 in keys:
                    if kk[0]=="g" and k2==kk: votes[kk]+=1
                    elif kk[0]=="r" and k2[0]=="r" and abs(k2[1]-kk[1])<=rt: votes[kk]+=1
            best=max(votes,key=lambda kk:(votes[kk],-abs(kk[2]-c[-1])))
            hits[(T,rt)]+=best[1]==y
print("kind 1 windows",n)
for k,v in sorted(hits.items(),key=lambda t:(t[0][0] or 0,t[0][1])): print(k,v,round(v/n,3))
