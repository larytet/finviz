import numpy as np, itertools
from hz_common import windows, pxw
from rules import X, gaps_for
from pairs_common import identified_pairs_px
L=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=d["body"]
        ly=np.floor(b[i])+(np.floor(b[j])-np.floor(b[i]))/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i]))
        S={"body":sg*(np.floor(b)-ly),"close":sg*(P["close"]-ly),"wick":sg*((P["high"] if top else P["low"])-ly),
           "mid":sg*((P["open"]+P["close"])/2-ly),"farbody":sg*((np.maximum(P["open"],P["close"]) if top else np.minimum(P["open"],P["close"]))-ly)}
        # band: body or wick crosses within tol: min distance from line to [wick, body] range
        lo=np.minimum(S["wick"],S["body"]); hi=np.maximum(S["wick"],S["body"])
        S["range"]=np.where((lo<=0)&(hi>=0),0,np.minimum(np.abs(lo),np.abs(hi)))
        L.append((p["bounces"],i,S))
print("lines",len(L))
res={}
for nm in ("body","close","wick","mid","farbody","range"):
    for T,M,skip in itertools.product((3,5,7,9,12),(5,8,12),(0,3)):
        res[(nm,T,M,skip)]=np.mean([len(gaps_for(x[2][nm][:200-skip] if skip else x[2][nm],x[1],T,M))==x[0] for x in L])
for nm in ("body","close","wick","mid","farbody","range"):
    b=max((v,k) for k,v in res.items() if k[0]==nm); print(nm,"best %.3f"%b[0],b[1])
