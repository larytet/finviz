import numpy as np, collections
from hz_common import windows
H1=collections.Counter(); H2e=collections.Counter(); H2l=collections.Counter(); JR=[]
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        b=lambda p:int(round(p["x1"]*199/600))
        if len(Lk)==1: H1[b(Lk[0])//10]+=1
        if len(Lk)==2:
            a,c=sorted(Lk,key=lambda p:p["x1"]); H2e[b(a)//10]+=1; H2l[b(c)//10]+=1
print("start bar decile  single  2-earlier  2-later")
for k in range(20): print(f"  {k*10:3d}-{k*10+9:3d}   {H1[k]:5d}   {H2e[k]:5d}   {H2l[k]:5d}")
