import numpy as np, math
from hz_common import windows
from rules import nice_unit, half_grid_index
rows=[]
for w in windows():
    k1=[q for q in w["patterns"] if q["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; y=k1[0]["y1"]
    lev=half_grid_index(M-(y+0.5)*pp,U)
    on=math.floor((M-lev*U/2)/pp+1e-9)==y
    if on: continue
    units=(M-m)/U
    # price interval of this pixel row
    lo,hi=M-(y+1)*pp,M-y*pp
    fr=[]
    for den in (3,4,5,8,10,20):
        q=U/den; ks=[k for k in range(int(lo/q)-1,int(hi/q)+2) if lo-1e-9<=k*q<=hi+1e-9]; fr.append((den,bool(ks)))
    # nearest body price?
    rows.append((round(units,1),y,round(((M-(y+0.5)*pp)-m)/U,3),fr))
print("off-grid",len(rows))
import collections
print("range units",collections.Counter(r[0] for r in rows))
for den in (3,4,5,8,10,20): print("grid U/%d contains a level in the row: %d"%(den,sum(dict(r[3])[den] for r in rows)))
print([r[2] for r in rows][:40])
print("--- px offset of the kind 1 row from the nearest quarter-unit level, and from nearest half")
for w in windows():
    k1=[q for q in w["patterns"] if q["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; y=k1[0]["y1"]
    lev=half_grid_index(M-(y+0.5)*pp,U)
    if math.floor((M-lev*U/2)/pp+1e-9)==y: continue
    q=U/4; p=M-(y+0.5)*pp; kq=round(p/q); yq=(M-kq*q)/pp; kh=round(p/(U/2)); yh=(M-kh*U/2)/pp
    o=np.array(w["open"][-200:]);c=np.array(w["close"][-200:]); bt=np.maximum(o,c); bb=np.minimum(o,c)
    near=min(np.abs(np.r_[bt,bb]-p))/pp
    print("units %.0f y %d quarter-row %.1f (k%%4=%d) half-row %.1f  nearest body %.1f px"%((M-m)/U,y,yq,kq%4,yh,near))
