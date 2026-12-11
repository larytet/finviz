import numpy as np, collections
from hz_common import windows
from rules import X, pxw
FX=np.floor(X)
D=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10,11): continue
        r=key.get((q["x1"],q["y1"],q["x2"],q["y2"])); s=key.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not r or not s: continue
        ir=int(np.flatnonzero(FX==r["x1"])[0]); is_=int(np.flatnonzero(FX==s["x1"])[0])
        br=np.minimum(P["open"],P["close"]); bs=np.maximum(P["open"],P["close"])
        jr=np.arange(ir+2,200); js=np.arange(is_+2,200)
        ar=((np.floor(br[jr])-np.floor(br[ir]))/(FX[jr]-FX[ir]))[:,None]; as_=((np.floor(bs[js])-np.floor(bs[is_]))/(FX[js]-FX[is_]))[None,:]
        m=(ar+as_)/2
        def cont(i,y0,a):
            xi=FX[i]; xm=(xi+600)/2; ym=y0+a*(xm-xi); return ym+m*(xi-xm), ym+m*(600-xm)
        r1,r2=cont(ir,np.floor(br[ir]),ar); s1,s2=cont(is_,np.floor(bs[is_]),as_)
        cost=np.abs(r1-r["y1"]-0.5)+np.abs(r2-r["y2"]-0.5)+np.abs(s1-s["y1"]-0.5)+np.abs(s2-s["y2"]-0.5)
        a,b=np.unravel_index(np.argmin(cost),cost.shape)
        D.append([r["y1"]-r1[a,b],r["y2"]-r2[a,b],s["y1"]-s1[a,b],s["y2"]-s2[a,b]])
D=np.array(D); print("n",len(D))
for k,nm in enumerate(["r y1","r y2","s y1","s y2"]):
    print(nm,"finviz - continuous percentiles 5/25/50/75/95",np.round(np.percentile(D[:,k],[5,25,50,75,95]),2))
print("r1 - r2 diff consistency: corr", np.corrcoef(D[:,0],D[:,1])[0,1], "y1 of r vs y1 of s corr", np.corrcoef(D[:,0],D[:,2])[0,1])
print("sum of r offsets (y1+y2)/2 vs s:", np.round(np.percentile((D[:,0]+D[:,1])/2,[5,50,95]),2), np.round(np.percentile((D[:,2]+D[:,3])/2,[5,50,95]),2))
