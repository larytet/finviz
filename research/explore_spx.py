import math, numpy as np
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from pairs_common import identified_pairs_px
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
R={"exact":[],"pixel":[]}; y=[]
for w in windows():
    Ol=original_lines(w)
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=d["body"]
        geo={"exact":(b,line_from(Ol[id(p)])),
             "pixel":(np.floor(b),np.floor(b[i])+(np.floor(b[j])-np.floor(b[i]))/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i])))}
        feats={}
        for k,(s,ly) in geo.items():
            g=sg*(s-ly); reps=gaps_for(g,i,tol=9)
            if len(reps)<2: break
            dd=np.diff(X[np.array(reps)]); e=[max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]
            feats[k]=[len(reps),np.log(dd).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(ly[-1]-ly[i])/(600-X[i])]
        if len(feats)<2: continue
        for k in R: R[k].append(feats[k])
        y.append(math.log(p["strength"]))
y=np.array(y)
for k,F in R.items(): print(k,len(y),"CV R2 %.3f"%cross_val_score(LinearRegression(),np.array(F),y,cv=5,scoring="r2").mean())
