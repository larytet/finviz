import numpy as np, collections, itertools
from hz_common import windows, pxw
from rules import X, original_lines, line_from, gaps_for
from pairs_common import identified_pairs_px
L=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=d["body"]
        ly=np.floor(b[i])+(np.floor(b[j])-np.floor(b[i]))/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i]))
        g=sg*(np.floor(b)-ly)                              # >0: on the intact side (away), <0 beyond
        wk=sg*((P["low"] if not top else P["high"])-ly)    # wick gap (resistance: high; support: low)
        far=sg*((np.maximum(P["open"],P["close"]) if top else np.minimum(P["open"],P["close"]))-ly)  # far side of body
        L.append((p["bounces"],i,g,wk,far))
print("lines",len(L))
def hyst(g,far,i,T,E,skip,farmode):
    n=0; armed=True
    for k in range(i,200-skip):
        if armed and abs(g[k])<=T: n+=1; armed=False
        elif not armed:
            d = far[k] if farmode else g[k]
            if d>=E: armed=True
    return n
res={}
for T,E,skip,fm in itertools.product((4,5,6,7,8,9,10),(8,10,12,15,20,25,30,40),(0,2,3),(0,1)):
    res[(T,E,skip,fm)]=np.mean([hyst(x[2],x[4],x[1],T,E,skip,fm)==x[0] for x in L])
base=np.mean([len(gaps_for(x[2][:197],x[1],7,8))==x[0] for x in L])
print("baseline cluster tol7 merge8 skip3: %.3f"%base)
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:12]: print(k,"%.3f"%v)
