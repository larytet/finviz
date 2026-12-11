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
        for yraw,xraw,piv,rnd in itertools.product((0,1),(0,1),("seg","ij","i","j","600"),("floor","round")):
            Y=lambda v:v if yraw else np.floor(v); XX=X if xraw else FX
            def mk(body,i):
                js=np.arange(i+2,200); a=(Y(body[js])-Y(body[i]))/(XX[js]-XX[i]); return js,a
            jr,ar=mk(br,ir); js,as_=mk(bs,is_); A=ar[:,None]; B=as_[None,:]; m=(A+B)/2
            def drawn(i,body,jj,a,axis):
                xi=XX[i]; yi=Y(body[i])
                xj=XX[jj]; xj=xj[:,None] if axis==0 else xj[None,:]
                xm={"seg":(xi+600)/2,"ij":(xi+xj)/2,"i":xi,"j":xj,"600":600.0}[piv]
                ym=yi+a*(xm-xi); f=np.floor if rnd=="floor" else np.round
                return f(ym+m*(FX[i]-xm)+1e-9), f(ym+m*(600-xm)+1e-9)
            r1,r2=drawn(ir,br,jr,A,0); s1,s2=drawn(is_,bs,js,B,1)
            ok=(r1==r["y1"])&(r2==r["y2"])&(s1==s["y1"])&(s2==s["y2"])
            R[(yraw,xraw,piv,rnd)]+=ok.any()
print("N",N)
for k,v in sorted(R.items(),key=lambda kv:-kv[1])[:12]: print(k,v,"%.3f"%(v/N))
