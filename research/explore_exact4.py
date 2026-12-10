import numpy as np, math
from hz_common import windows
from rules import X, original_lines, line_from, pxw
from pairs_common import identified_pairs_px
R=[]
for w in windows():
    Ol=original_lines(w)
    for d in identified_pairs_px(w):
        q=d["p"]
        if q["bounces"]!=2 or d["n_j"]!=1: continue
        sg=1 if d["top"] else -1; ly=line_from(Ol[id(q)]); g=sg*(d["body"]-ly); i,j=d["i"],d["j"]
        e=max(g[i:j+1].max(),0); ea=max(g[j:].max(),0)
        cl=sg*(pxw([w["close"][-1]],w)[0]-ly[-1])
        R.append(dict(t=w["ticker"],k=q["kind"],S=q["strength"],i=i,j=j,e=e,ea=ea,sl=ly[-1]-ly[0],cl=cl,cb=int((g[i:]<-3).sum()),
                      g=np.round(g[i:],0)))
F=np.array([[r["i"],r["j"],r["e"]/5,r["ea"]/5,r["sl"]/5] for r in R],float)
out=[]
for a in range(len(R)):
    d=np.abs(F-F[a]).max(1); d[a]=1e9
    b=int(np.argmin(d))
    if d[b]<=2 and a<b: out.append((abs(math.log(R[a]["S"]/R[b]["S"])),a,b,d[b]))
out.sort(reverse=True)
print("near-identical pairs",len(out))
for lr,a,b,dd in out[:8]+out[-4:]:
    for r in (R[a],R[b]): print(f"  {r['t']:6s} k{r['k']} S {r['S']:9.2f} i {r['i']} j {r['j']} e {r['e']:.1f} ea {r['ea']:.1f} slope {r['sl']:.1f} close {r['cl']:.1f} cross {r['cb']}")
    print("   log ratio %.2f"%lr)
print("median |log ratio| of near-identical pairs %.3f"%np.median([o[0] for o in out]))
