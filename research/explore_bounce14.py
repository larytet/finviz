import numpy as np, collections
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for, line_from
C=collections.Counter(); n=0
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); T={}
    L=[p for p in w["patterns"] if p["kind"] in (2,3)]
    for p in L:
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); T[id(p)]=(gaps_for(sg*(body-line_from(O[id(p)])),i),i)
    for p in L:
        opp=[q for q in L if q["kind"]!=p["kind"]]
        if not opp: continue
        n+=1; own,i=T[id(p)]
        C["baseline own clusters"]+=len(own)==p["bounces"]
        best=None
        for q in opp:
            ot,j=T[id(q)]
            seq=sorted([(b,0) for b in own]+[(b,1) for b in ot if b>=i])
            runs_own=sum(1 for k,t in enumerate(seq) if t[1]==0 and (k==0 or seq[k-1][1]==1))
            C[f"own runs separated by opposite touches (opp {'longest' if q is max(opp,key=lambda z:600-z['x1']) else 'other'})"]+=runs_own==p["bounces"]
print("lines with an opposite line:",n)
for k,v in C.items(): print(f"  {k:70s} {v/n:.3f}")
