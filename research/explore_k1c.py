import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
ys=[p["y1"] for w in W for p in w["patterns"] if p["kind"]==1]
hs=[p["y1"] for w in W for p in w["patterns"] if p["kind"] in (2,3) and p["y1"]==p["y2"]]
print("kind1 y mod 5:", collections.Counter(y%5 for y in ys)); print("kind1 y mod 3:", collections.Counter(y%3 for y in ys))
print("horizontal k2/3 y mod 5:", collections.Counter(y%5 for y in hs))
print("most common kind1 y:", collections.Counter(ys).most_common(12))
pr=[]
for w in W:
    for p in w["patterns"]:
        if p["kind"]==1:
            M,m=w["patternsMaxRange"],w["patternsMinRange"]; price=M-p["y1"]*(M-m)/300; step=(M-m)/10
            pr.append(round((price-m)/step,3))
print("kind1 level in grid steps (range/10) frac part:", collections.Counter(round(x%1,2) for x in pr).most_common(10))
