import numpy as np
from hz_common import windows, X, pxw
from rules import order
for w in windows():
    for p in w["patterns"]:
        if p["kind"] not in (16,17): continue
        O,C,H,L=(pxw(w[k],w) for k in ("open","close","high","low")); top=p["kind"]==16
        bt,bb=np.minimum(O,C),np.maximum(O,C)
        out=[]
        for xx,yy in ((p["x1"],p["y1"]),(p["x2"],p["y2"]),(p["x3"],p["y3"])):
            b=int(np.flatnonzero(np.floor(X)==xx)[0]) if (np.floor(X)==xx).any() else -1
            yv=yy+0.5
            src=[nm for nm,s in (("O",O),("C",C),("H",H),("L",L)) if abs(s[b]-yv)<=0.5]
            # orders on body top (for highs) and body bottom (for lows)
            oh=order(bt,b,True); ol=order(bb,b,False)
            out.append(f"bar {b:3d} y {yy:3d} src {''.join(src) or '-':4s} ordHigh {oh} ordLow {ol}")
        print(p["kind"], p["strength"], p["status"], " | ".join(out))
