"""Which criterion separates channels (original, pre-averaging lines) from wedges/triangles? Separation = best single-threshold accuracy."""
import sys, glob, json, os, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
rows=[]
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close")}
        for q in w["patterns"]:
            if not 4<=q["kind"]<=11 or q["kind"]==11: continue
            ir=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); is_=int(np.flatnonzero(np.floor(X)==q["x3"])[0]); Lr,Ls=600-X[ir],600-X[is_]
            br=(q["y2"]-q["y1"])/(q["x2"]-q["x1"]); bs=(q["y4"]-q["y3"])/(q["x4"]-q["x3"]); ar=q["y1"]+0.5; as_=q["y3"]+0.5
            if q["kind"] in (9,10):
                best=None
                for pr in (P["open"][ir],P["close"][ir]):
                    for ps in (P["open"][is_],P["close"][is_]):
                        orr=pr-ar; os_=ps-as_; mis=abs(orr/Lr+os_/Ls)
                        if best is None or mis<best[0]: best=(mis,orr,os_,pr,ps)
                _,orr,os_,pr,ps=best; br,bs=br-2*orr/Lr, bs-2*os_/Ls; ar,as_=pr,ps
            xs=max(X[ir],X[is_]); yr=lambda x: ar+br*(x-X[ir]); ys=lambda x: as_+bs*(x-X[is_])
            w0=ys(xs)-yr(xs); w1=ys(600)-yr(600)
            ang=abs(np.degrees(np.arctan(br))-np.degrees(np.arctan(bs)))
            rows.append((q["kind"] in (9,10), abs(br-bs), ang, abs(br-bs)/(abs(br)+abs(bs)+1e-9), w1/w0 if w0>0 else np.nan, abs(br-bs)*(600-xs)/max(w0,1e-9)))
a=np.array(rows,float); y=a[:,0]==1
for k,name in enumerate(["abs slope diff","angle diff deg","relative slope diff","width ratio end/start","relative width change"],1):
    v=a[:,k]; ok=~np.isnan(v); best=0
    for t in np.unique(v[ok]):
        acc=max(np.mean((v[ok]<=t)==y[ok]), np.mean((v[ok]>=t)==y[ok])); best=max(best,acc)
    print(f"{name:22s} best threshold accuracy {best:.3f}   channels median {np.nanmedian(v[y]):.3f}  others median {np.nanmedian(v[~y]):.3f}")
