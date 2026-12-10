import numpy as np, collections, os
from hz_common import windows
from rules import pair_table, same
R=collections.Counter(); n=0
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if not Lk: continue
        tab=pair_table(w,kind)
        if not tab: continue
        n+=1; best=max(Lk,key=lambda p:p["strength"]); top=max(tab,key=lambda d:d["score"])
        byi=collections.defaultdict(list)
        for d in tab: byi[d["i"]].append(d)
        for delta in (0,0.5,1,1.5,2,3,5,99):
            for steps in (1,3):
                cur=top
                for _ in range(steps):
                    nxt=[d for d in byi.get(cur["j"],[]) if d["score"]>=top["score"]-delta]
                    if not nxt: break
                    cur=max(nxt,key=lambda d:d["score"])
                R[(delta,steps)]+=same(cur["x1"],cur["y2"],best)
print("window-kinds",n)
for k,v in sorted(R.items(),key=lambda t:-t[1])[:10]: print(f"  chain step if score >= best - {k[0]}, up to {k[1]} steps: {v/n:.3f}")
