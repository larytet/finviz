import numpy as np, collections, os
from hz_common import windows, X, pxw
from rules import nice_unit, half_grid_index
R=collections.Counter(); per=collections.Counter()
for w in windows():
    P=w["patterns"]; sh=[p for p in P if 12<=p["kind"]<=15]
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; U=nice_unit(max(w["high"]),min(w["low"]))
    o,c=np.array(w["open"]),np.array(w["close"]); bt,bb=np.maximum(o,c),np.minimum(o,c)
    for p in P:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"] or p["bounces"]<2: continue
        lab=[q for q in sh if q["x1"]==p["x1"] and q["y1"]==p["y1"]]
        top=p["kind"]==2; lvl=M-(p["y1"]+0.5)*pp; ext=bt.max() if top else bb.min()
        Upx=U/2/pp
        exw=(ext-lvl if top else lvl-ext)/pp
        L=600-p["x1"]
        for nm,cond in (("ext_win<=16px",exw<=16),("ext rounds to same U/2 level",half_grid_index(ext,U)==half_grid_index(lvl,U)),
                        ("ext within U/2",exw<=Upx+1e-9),("ext within U/4",exw<=Upx/2+1e-9),("ext within 0.75 U/2",exw<=0.75*Upx)):
            pr=cond and L<=400
            R[(nm,"ok")]+=pr==bool(lab); R[(nm,"fp")]+=pr and not lab; R[(nm,"fn")]+=(not pr) and bool(lab)
        R["n"]+=1
        if lab: R["kind ok"]+= lab[0]["kind"]==(12 if top else 13)+(2 if p["bounces"]>=3 else 0)
        if lab: R["lab"]+=1
n=R["n"]; print("flat lines",n,"labelled",R["lab"],"shape kind from bounces ok",R["kind ok"])
for nm in ("ext_win<=16px","ext rounds to same U/2 level","ext within U/2","ext within U/4","ext within 0.75 U/2"):
    print(f"  {nm:32s} acc {R[(nm,'ok')]/n:.3f} fp {R[(nm,'fp')]} fn {R[(nm,'fn')]}")
print("errors:")
for w in windows():
    P=w["patterns"]; sh=[p for p in P if 12<=p["kind"]<=15]
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    o,c=np.array(w["open"]),np.array(w["close"]); bt,bb=np.maximum(o,c),np.minimum(o,c)
    for p in P:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"] or p["bounces"]<2: continue
        lab=[q for q in sh if q["x1"]==p["x1"] and q["y1"]==p["y1"]]
        top=p["kind"]==2; lvl=M-(p["y1"]+0.5)*pp; ext=bt.max() if top else bb.min(); exw=(ext-lvl if top else lvl-ext)/pp; L=600-p["x1"]
        pr=exw<=16 and L<=400
        if pr!=bool(lab):
            i=int(round(p["x1"]*199/600)); exa=(bt[i:].max()-lvl if top else lvl-bb[i:].min())/pp
            arg=int(np.argmax(bt) if top else np.argmin(bb))
            print(f"  {w.get('ticker','?')} kind {p['kind']} lab {bool(lab)} L {L} b {p['bounces']} st {p['status']} S {p['strength']:.0f} ext_win {exw:.1f}px ext_after {exa:.1f}px extreme bar {arg} start bar {i} others same kind {[ (q['x1'],q['y1'],q['y2']) for q in P if q['kind']==p['kind'] and q is not p]}")
