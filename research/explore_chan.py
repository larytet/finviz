import numpy as np, collections
from hz_common import windows
from rules import X, pxw
FX=np.floor(X)
def lines_for(body,i,y1src):
    js=np.arange(i+2,200); a=(np.floor(body[js])-y1src)/(FX[js]-FX[i]); return js,a
R=collections.Counter(); N=0
VAR=["mid seg/mean","mid seg/mean angle","anchor pivot/mean","mid bars/mean","mid seg/mean, y raw"]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10,11): continue
        r=key.get((q["x1"],q["y1"],q["x2"],q["y2"])); s=key.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not r or not s: continue
        N+=1; hit=collections.Counter()
        ir=int(np.flatnonzero(FX==r["x1"])[0]); is_=int(np.flatnonzero(FX==s["x1"])[0])
        br=np.minimum(P["open"],P["close"]); bs=np.maximum(P["open"],P["close"])
        for var in VAR:
            ok=False
            yr0=np.floor(br[ir]) if "raw" not in var else br[ir]; ys0=np.floor(bs[is_]) if "raw" not in var else bs[is_]
            jr,ar=lines_for(br,ir,yr0); js_,as_=lines_for(bs,is_,ys0)
            if "raw" in var:
                ar=(br[jr]-yr0)/(X[jr]-X[ir]); as_=(bs[js_]-ys0)/(X[js_]-X[is_])
            A=ar[:,None]; B=as_[None,:]
            m=np.tan((np.arctan(A)+np.arctan(B))/2) if "angle" in var else (A+B)/2
            def drawn(i,y0,a,mm):
                xi=FX[i]
                if var.startswith("anchor"): xm=xi
                elif var.startswith("mid bars"): xm=(X[i]+600)/2
                else: xm=(xi+600)/2
                ym=y0+a*(xm-xi); return np.floor(ym+mm*(xi-xm)+1e-9), np.floor(ym+mm*(600-xm)+1e-9)
            r1,r2=drawn(ir,yr0,A,m); s1,s2=drawn(is_,ys0,B,m)
            okm=(r1==r["y1"])&(r2==r["y2"])&(s1==s["y1"])&(s2==s["y2"])
            ok1=((np.abs(r1-r["y1"])<=1)&(np.abs(r2-r["y2"])<=1)&(np.abs(s1-s["y1"])<=1)&(np.abs(s2-s["y2"])<=1))
            R[var+" exact"]+=okm.any(); R[var+" +-1"]+=ok1.any()
print("channel patterns",N)
for k,v in sorted(R.items()): print(f"{k:32s} {v:4d} {v/N:.3f}")
