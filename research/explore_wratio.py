import numpy as np, itertools
from fractions import Fraction
from hz_common import windows
def ex(r,D):
    f=Fraction(r).limit_denominator(D); return abs(float(f)/r-1)
rng=np.random.default_rng(1)
for D in (50,200,1000):
    real=[];pairs=0
    for w in windows():
        P=[p for p in w["patterns"] if p["kind"]<=3]
        for a,b in itertools.combinations(P,2):
            real.append(ex(a["strength"]/b["strength"],D))
    real=np.array(real); ctrl=np.array([ex(np.exp(rng.normal(0,1.5)),D) for _ in range(len(real))])
    print(f"D {D}: pairs {len(real)}  share relerr<1e-6 real {np.mean(real<1e-6):.3f} ctrl {np.mean(ctrl<1e-6):.3f}   <1e-7 real {np.mean(real<1e-7):.3f} ctrl {np.mean(ctrl<1e-7):.3f}")
