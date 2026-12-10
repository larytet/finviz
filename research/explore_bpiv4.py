import numpy as np
exec(open("explore_bpiv3.py").read().split("for kw in")[0])
c=0
for bt,i,g in L:
    n=count(g,i)
    if bt==3 and n==2 and c<14:
        c+=1
        near=[(k,round(float(g[k]),1),order(g,k,False)) for k in range(i,200) if -14<=g[k]<=11]
        print("i",i,"near:",near[:25])
