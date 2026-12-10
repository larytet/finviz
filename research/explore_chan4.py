import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw
FX=np.floor(X)
R=collections.Counter(); N=0
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10,11): continue
        r=key.get((q["x1"],q["y1"],q["x2"],q["y2"])); s=key.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not r or not s: continue
        N+=1
        ir=int(np.flatnonzero(FX==r["x1"])[0]); is_=int(np.flatnonzero(FX==s["x1"])[0])
        br=np.minimum(P["open"],P["close"]); bs=np.maximum(P["open"],P["close"])
        def ends(body,i):
            js=np.arange(i+2,200); y1=np.floor(body[i]); a=(np.floor(body[js])-y1)/(FX[js]-FX[i]); y2=np.floor(y1+a*(600-FX[i])+1e-9); return y1,y2
        y1r,y2r=ends(br,ir); y1s,y2s=ends(bs,is_)
        Lr=600-FX[ir]; Ls=600-FX[is_]
        Ar=((y2r-y1r)/Lr)[:,None]; As=((y2s-y1s)/Ls)[None,:]
        for avg,rnd,mid in itertools.product(("mean","angle"),("floor","round","trunc"),("seg","int")):
            m=(Ar+As)/2 if avg=="mean" else np.tan((np.arctan(Ar)+np.arctan(As))/2)
            f={"floor":lambda v:np.floor(v+1e-9),"round":np.round,"trunc":np.trunc}[rnd]
            mr=((y1r+y2r)/2)[:,None]; ms=((y1s+y2s)/2)[None,:]
            if mid=="int": mr=np.floor(mr); ms=np.floor(ms)
            r1=f(mr-m*Lr/2); r2=f(mr+m*Lr/2); s1=f(ms-m*Ls/2); s2=f(ms+m*Ls/2)
            ok=(r1==r["y1"])&(r2==r["y2"])&(s1==s["y1"])&(s2==s["y2"])
            R[(avg,rnd,mid)]+=ok.any()
print("N",N)
for k,v in sorted(R.items(),key=lambda kv:-kv[1]): print(k,v,"%.3f"%(v/N))
