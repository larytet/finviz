"""Level step = nice step computed for N intervals (same 1/2/5 rounding as nice_range), from the window high/low or from the canvas range?"""
import collections, numpy as np, math
from hz_common import windows
from rules import nice_unit
def nice(span, N):
    step=span/N; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
R=collections.Counter(); byk=collections.defaultdict(collections.Counter); n=0
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; k=round((M-m)/U)
    H,L=max(w["high"]),min(w["low"])
    for p in w["patterns"]:
        if not (p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"])): continue
        n+=1; price=M-(p["y1"]+0.5)*pp
        def on(d): return math.floor((M-round(price/d)*d)/pp+1e-9)==p["y1"]
        R["U/2"]+=on(U/2); byk[k]["U/2"]+=on(U/2); byk[k]["n"]+=1
        for N in (15,20,25,30,40):
            for src,span in (("hi-lo",H-L),("canvas",M-m)):
                ok=on(nice(span,N)); R[(src,N)]+=ok; byk[k][(src,N)]+=ok
print("levels", n, " U/2:", round(R["U/2"]/n,3))
for N in (15,20,25,30,40):
    for src in ("hi-lo","canvas"): print(f"  nice step for {N} intervals of {src:6s}: {R[(src,N)]/n:.3f}   by k: "+" ".join(f"{k}:{byk[k][(src,N)]/byk[k]['n']:.2f}" for k in sorted(byk)))
