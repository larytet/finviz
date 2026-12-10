import numpy as np, collections
from hz_common import windows, X, pxw
from pairs_common import identified_pairs
def clusters(g,tol=8,gap=8):
    hit=np.flatnonzero(np.abs(g)<=tol); cl=[]; last=-999
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return cl
Q=collections.Counter(); ex=collections.defaultdict(list); good=collections.defaultdict(list)
for w in windows():
    for d in identified_pairs(w):
        p=d["p"]; i,j,s=d["i"],d["j"],d["body"]; sg=1 if d["top"] else -1
        a=(s[j]-d["ya"])/(X[j]-X[i]); ly=d["ya"]+a*(X-X[i]); g=sg*(s-ly)
        cl=clusters(g[i:]); cl=[[b+i for b in c] for c in cl]
        def info(c):
            mn=min(c,key=lambda b:abs(g[b])); return dict(pos="anchor" if i in c else "j" if j in c else ("between" if c[0]<j else "after"),
                minabs=abs(g[mn]),neg=g[c].min()<-0.5,len=len(c),end=c[-1]>=197)
        I=[info(c) for c in cl]
        if len(cl)==p["bounces"]+1:
            for t in I:
                if t["pos"] in ("between","after"): ex["extra-case "+t["pos"]].append(t)
        elif len(cl)==p["bounces"]:
            for t in I:
                if t["pos"] in ("between","after"): good["ok-case "+t["pos"]].append(t)
for D_ in (ex,good):
    for k,v in D_.items():
        print(k,len(v)," minabs med",np.median([t["minabs"] for t in v]).round(2)," neg",np.mean([t["neg"] for t in v]).round(2)," len1",np.mean([t["len"]==1 for t in v]).round(2)," at end",np.mean([t["end"] for t in v]).round(2),
              " minabs>4",np.mean([t["minabs"]>4 for t in v]).round(2))
