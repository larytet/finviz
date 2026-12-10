import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw
FX=np.floor(X)
R=collections.Counter(); N=0
F={"floor":lambda v:np.floor(v+1e-9),"round":lambda v:np.floor(v+0.5),"raw":lambda v:v}
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10,11): continue
        r=key.get((q["x1"],q["y1"],q["x2"],q["y2"])); s=key.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not r or not s: continue
        N+=1
        ir=int(np.flatnonzero(FX==r["x1"])[0]); is_=int(np.flatnonzero(FX==s["x1"])[0])
        br=np.minimum(P["open"],P["close"]); bs=np.maximum(P["open"],P["close"])
        for pt,e2,fin,xs in itertools.product(("floor","raw"),("floor","round","raw"),("round","floor"),("floor","raw")):
            XX=FX if xs=="floor" else X
            def ends(body,i):
                js=np.arange(i+2,200); y1=F[pt](body[i]); a=(F[pt](body[js])-y1)/(XX[js]-XX[i]); y2=F[e2](y1+a*(600-XX[i])); return F[e2](y1)*0+ (np.floor(y1+1e-9) if e2!="raw" else y1), y2
            y1r,y2r=ends(br,ir); y1s,y2s=ends(bs,is_)
            Lr=600-FX[ir]; Ls=600-FX[is_]
            Ar=((y2r-y1r)/Lr); As=((y2s-y1s)/Ls)
            Ar=Ar[:,None] if np.ndim(Ar) else Ar; As=As[None,:]
            m=(Ar+As)/2; mr=((y1r+y2r)/2); mr=mr[:,None] if np.ndim(mr) else mr; ms=((y1s+y2s)/2)[None,:]
            f=F[fin]
            r1=f(mr-m*Lr/2); r2=f(mr+m*Lr/2); s1=f(ms-m*Ls/2); s2=f(ms+m*Ls/2)
            ok=(r1==r["y1"])&(r2==r["y2"])&(s1==s["y1"])&(s2==s["y2"])
            R[(pt,e2,fin,xs)]+=ok.any()
print("N",N)
for k,v in sorted(R.items(),key=lambda kv:-kv[1])[:10]: print(k,v,"%.3f"%(v/N))
