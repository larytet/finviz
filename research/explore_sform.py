import math, numpy as np, itertools
import hz_common
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; R=[]; y=[]
    for w in windows():
        Ol=original_lines(w)
        P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            ly=line_from(Ol[id(q)]); g=sg*(b-ly); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
            if len(reps)<2: continue
            d=np.diff(X[np.array(reps)]); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])])
            R.append((len(reps),d,e,600-X[i],abs(Ol[id(q)][2]),g[i:],reps)); y.append(math.log(q["strength"]))
    return R,np.array(y)
A,ya=build(["1","2","3"]); B,yb=build(["4"])
def F(R,form):
    out=[]
    for n,d,e,L,sl,g,reps in R:
        base=[n,np.log(d).sum(),math.log(L),sl]
        if form=="log1p e": ex=[np.log1p(e).sum()]
        elif form.startswith("log(e+"): c=float(form[6:-1]); ex=[np.log(e+c).sum()]
        elif form=="sqrt e": ex=[np.sqrt(e).sum()]
        elif form=="log1p e + log1p e*d": ex=[np.log1p(e).sum(),np.log1p(e*d/100).sum()]
        elif form=="log(e*d)": ex=[np.log1p(e*d).sum()]
        elif form=="area": ex=[np.log1p(e).sum(), math.log1p(np.clip(g,0,None).sum())]
        elif form=="area only": ex=[math.log1p(np.clip(g,0,None).sum())]
        elif form=="per-gap area": 
            ar=[np.clip(g[a-reps[0]:c-reps[0]+1],0,None).sum() for a,c in zip(reps[:-1],reps[1:])]; ex=[np.log1p(ar).sum()]
        elif form=="log1p e + max/min": ex=[np.log1p(e).sum(),math.log1p(e.max()),math.log1p(e.min())]
        out.append(base+ex)
    return np.array(out)
for form in ("log1p e","log(e+0.3)","log(e+3)","log(e+10)","log(e+30)","sqrt e","log(e*d)","log1p e + log1p e*d","area","area only","per-gap area","log1p e + max/min"):
    m=LinearRegression().fit(F(A,form),ya); print(f"{form:22s} train {m.score(F(A,form),ya):.3f}  set4 {m.score(F(B,form),yb):.3f}")
