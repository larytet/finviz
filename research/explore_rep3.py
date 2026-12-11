import os, sys, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
C=collections.Counter()
for w in windows():
    mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    f2=any(4<=p["kind"]<=11 for p in w["patterns"]); m2=any(4<=p["kind"]<=11 for p in mine)
    two=sum(p["kind"] in (2,3) for p in mine)==2
    C[("ours" if m2 else "none"), ("finviz" if f2 else "no"), ("2 lines" if two else "<2 lines")]+=1
for k in sorted(C): print(k,C[k])
