import collections, numpy as np
from hz_common import windows
K1=[]; HZ=[]
for w in windows():
    for p in w["patterns"]:
        if p["kind"]==1: K1.append(p["y1"])
        elif p["kind"] in (2,3) and p["y1"]==p["y2"]: HZ.append(p["y1"])
for name,v in (("kind 1",np.array(K1)),("flat kind 2/3",np.array(HZ))):
    print(f"{name}: n={len(v)}")
    for per in (2,3,4,5,6,7.5,10,15,30):
        share=np.mean(np.isclose(np.mod(v,per),0)|np.isclose(np.mod(v,per),per)); exp=1/per if per>=1 else 1
        print(f"   multiple of {per:4}: {share:.3f}  (chance {1/per:.3f})")
    print("   y mod 5 histogram:", sorted(collections.Counter(v%5).items()))
    print("   y mod 30 histogram (on mult of 5):", sorted(collections.Counter(v[v%5==0]%30).items()))
