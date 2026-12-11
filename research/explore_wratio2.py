import numpy as np, itertools, collections
from fractions import Fraction
from hz_common import windows
C=collections.Counter(); out=[]
for w in windows():
    P=[p for p in w["patterns"] if p["kind"]<=3]
    for a,b in itertools.combinations(P,2):
        r=a["strength"]/b["strength"]; f=Fraction(r).limit_denominator(50)
        flat=lambda p:p["y1"]==p["y2"]
        key=(a["kind"],b["kind"],flat(a),flat(b))
        C[(key,"all")]+=1
        if abs(float(f)/r-1)<1e-6:
            C[(key,"exact")]+=1; out.append((w["ticker"],a["kind"],a["y1"],a["y2"],a["x1"],a["bounces"],b["kind"],b["y1"],b["y2"],b["x1"],b["bounces"],str(f)))
for k in sorted({k for k,_ in C}): print(k, C[(k,"exact")],"/",C[(k,"all")])
for o in out[:60]: print(o)
