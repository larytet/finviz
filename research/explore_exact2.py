import numpy as np, math
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from pairs_common import identified_pairs_px
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
H=[];Y=[];Y2=[];B=[]
bins=np.r_[-300,-50,-20,-10,-6,-3,-1,0,1,2,3,4,5,6,8,10,13,16,20,25,30,40,50,65,80,100,130,160,200,300]
for w in windows():
    Ol=original_lines(w)
    for d in identified_pairs_px(w):
        q=d["p"]; sg=1 if d["top"] else -1; g=sg*(d["body"]-line_from(Ol[id(q)])); i=d["i"]
        seg=g[i:]
        h=np.histogram(seg,bins=bins)[0]
        # position-weighted histogram (early/late halves)
        n=len(seg); h2=np.histogram(seg[n//2:],bins=bins)[0]
        L=600-X[i]
        H.append(np.r_[h,h2,math.log(L),abs(Ol[id(q)][2]),q["bounces"]]); Y.append(math.log(q["strength"])); B.append(q["bounces"])
H=np.array(H,float); Y=np.array(Y); B=np.array(B)
for nm,m in (("all",np.ones(len(Y),bool)),("bounces==2",B==2),("bounces==3",B==3)):
    print(nm,m.sum(),"ridge CV R2 on gap histograms: %.3f"%cross_val_score(RidgeCV(alphas=np.logspace(-2,3,12)),H[m],Y[m],cv=5,scoring="r2").mean())
