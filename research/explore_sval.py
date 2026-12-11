import numpy as np, collections
from hz_common import windows
S=collections.defaultdict(list)
for w in windows():
    for p in w["patterns"]: S[p["kind"]].append(p["strength"])
for k in sorted(S):
    v=np.array(S[k],float)
    print(k,len(v),"int frac",np.mean(v==np.round(v)),"min",v.min(),"max",v.max(),"common",collections.Counter(v.tolist()).most_common(6))
v=np.array(S[2]+S[3]); v=v[v<2000]
print("low values",sorted(v)[:40])
