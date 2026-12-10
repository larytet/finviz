import numpy as np, collections
from hz_common import windows, X, pxw
from rules import order
def bar(x): 
    m=np.flatnonzero(np.floor(X)==x); return int(m[0]) if len(m) else -1
def cand(s,top,K,Kr):
    o=[order(s,k,top) for k in range(200)]; v=-s if top else s
    h=int(np.argmax(v))
    L=[k for k in range(0,h) if o[k][0]>=k and o[k][1]>=K]
    R=[k for k in range(h+1,200) if o[k][1]>=199-k and o[k][0]>=Kr]
    return h,(L[-1] if L else None),(R[0] if R else None),o
res=collections.Counter(); W=list(windows())
for K in (5,10,15,20):
    for Kr in (5,10,15,20,25):
        for w in W:
            O,C=pxw(w["open"],w),pxw(w["close"],w)
            for kind,top in ((16,True),(17,False)):
                rep=[p for p in w["patterns"] if p["kind"]==kind]
                if not rep: continue
                s=np.minimum(O,C) if top else np.maximum(O,C); h,l,r,_=cand(s,top,K,Kr); p=rep[0]
                res[(K,Kr,"all3")]+= (l,h,r)==(bar(p["x1"]),bar(p["x2"]),bar(p["x3"]))
                res[(K,Kr,"l")]+= l==bar(p["x1"]); res[(K,Kr,"r")]+= r==bar(p["x3"])
for k,v in sorted(res.items(),key=lambda t:(-t[1])):
    if k[2]=="all3": print(k,v,"/18  l",res[(k[0],k[1],"l")],"r",res[(k[0],k[1],"r")])
print()
for w in W:
    O,C=pxw(w["open"],w),pxw(w["close"],w)
    for kind,top in ((16,True),(17,False)):
        rep=[p for p in w["patterns"] if p["kind"]==kind]
        if not rep: continue
        s=np.minimum(O,C) if top else np.maximum(O,C); h,l,r,o=cand(s,top,20,20); p=rep[0]; v=-s if top else s
        act=(bar(p["x1"]),bar(p["x2"]),bar(p["x3"]))
        if (l,h,r)==act: continue
        Ls=[(k,o[k][1],round(v[k],1)) for k in range(0,h) if o[k][0]>=k and o[k][1]>=5]
        Rs=[(k,o[k][0],round(v[k],1)) for k in range(h+1,200) if o[k][1]>=199-k and o[k][0]>=5]
        print("actual",act,"ours",(l,h,r)," v act",[round(v[a],1) for a in act if a>=0])
        print("    left staircase (bar,right order,v):",Ls[-6:]); print("    right staircase (bar,left order,v):",Rs[:6])
