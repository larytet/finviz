import numpy as np, collections
from hz_common import windows
S=[]
for w in windows():
    for p in w["patterns"]:
        if p["kind"] in (1,2,3) and p.get("strength"): S.append((p["kind"],float(p["strength"])))
print("n",len(S))
def best_den(s,Q):
    tol=max(abs(s)*1.2e-7,1e-6)
    for q in range(1,Q+1):
        if abs(s*q-round(s*q))<=tol*q: return q
    return None
rng=np.random.default_rng(0)
for Q in (16,64,256,1000):
    real=np.mean([best_den(s,Q) is not None for k,s in S])
    fake=np.mean([best_den(float(np.float32(s*(1+rng.uniform(-0.01,0.01)))),Q) is not None for k,s in S])
    print("Q",Q,"rational share real %.3f vs jittered %.3f"%(real,fake))
C=collections.Counter(best_den(s,1000) for k,s in S); print(C.most_common(20))
print([s for k,s in S[:40]])
