import numpy as np, collections
from hz_common import windows
from rules import order
from pairs_common import identified_pairs_px
C=collections.Counter(); n=0
for w in windows():
    for d in identified_pairs_px(w):
        b=d["body"]; top=d["top"]; i,j=d["i"],d["j"]; n+=1
        oj=order(b,j,top); oi=order(b,i,top)
        suf=oj[1]>=199-j; C["j suffix extreme"]+=suf
        C["j suffix extreme within 2px"]+= (b[j+1:]>=b[j]-2).all() if top else (b[j+1:]<=b[j]+2).all()
        # suffix extreme of the segment after i? i.e., j is extreme of (j..199) ; and i is extreme of (i..j)?
        seg=b[i:j+1]; C["i extreme of [i,j]"]+= (seg>=b[i]).all() if top else (seg<=b[i]).all()
        C["i prefix extreme (left order to start)"]+=oi[0]>=i
        C["i extreme of [i,199]"]+= (b[i:]>=b[i]).all() if top else (b[i:]<=b[i]).all()
        # candidate count: how many suffix extremes in last 60 bars
        se=[k for k in range(140,200) if order(b,k,top)[1]>=199-k]; C["n suffix extremes last60"]+=len(se)
        se3=[k for k in se if order(b,k,top)[0]>=3]; C["j = earliest suffix extreme (L>=3) in last 60"]+= (se3 and se3[0]==j)
        C["j = latest suffix extreme with L>=10"]+= any(k==j for k in [max([k for k in se if order(b,k,top)[0]>=10],default=-1)])
print("pairs",n); 
for k,v in C.items(): print(f"{k:45s} {v/n:.3f}")
