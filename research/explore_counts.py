import collections
from hz_common import windows
C=collections.Counter(); T=collections.Counter()
for w in windows():
    n=[sum(p["kind"]==k for p in w["patterns"]) for k in (1,2,3)]
    C[tuple(n)]+=1; T[len(w["patterns"])]+=1
for k,v in sorted(C.items()): print("kind1,res,sup",k,v)
print("total patterns per window",sorted(T.items()))
