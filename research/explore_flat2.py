import collections, numpy as np, sys
from hz_common import windows
from flat_cands import flat_candidates
from rules import same
R=collections.Counter()
for w in windows():
    for kind in (2,3):
        L=[p for p in w["patterns"] if p["kind"]==kind]
        if not L: continue
        best=max(L,key=lambda p:p["strength"])
        if best["y1"]!=best["y2"]: continue
        R["n"]+=1
        for minA in (2,3,5,10):
            for mc in (3,6,20,200):
                C=flat_candidates(w,kind,minA=minA,max_cross=mc)
                R[(minA,mc,"recall")]+=any(same(c["x1"],c["y2"],best) for c in C)
                R[(minA,mc,"level recall")]+=any(abs(c["y2"]-best["y2"])<=1 for c in C)
                if C:
                    for nm,f in (("most touches",lambda c:(c["n"],c["L"])),("most swings",lambda c:(c["nsw"],c["L"])),("longest",lambda c:c["L"])):
                        R[(minA,mc,nm)]+=same(max(C,key=f)["x1"],max(C,key=f)["y2"],best)
n=R["n"]; print("window-kinds whose strongest line is flat:", n)
for minA in (2,3,5,10):
    for mc in (3,6,20,200):
        print(f"  minA={minA:2d} max_cross={mc:3d}: recall {R[(minA,mc,'recall')]/n:.2f} (level {R[(minA,mc,'level recall')]/n:.2f}); top-1 most touches {R[(minA,mc,'most touches')]/n:.2f}, most swings {R[(minA,mc,'most swings')]/n:.2f}, longest {R[(minA,mc,'longest')]/n:.2f}")
