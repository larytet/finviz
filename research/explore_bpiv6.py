import numpy as np
exec(open("explore_bpiv3.py").read().split("for kw in")[0])
c=0
for bt,i,g in L:
    n=count(g,i)
    if bt==2 and n==3 and c<14:
        c+=1
        cand=[k for k in range(i,200) if -10<=g[k]<=7 and (order(g,k,False)[0]>=3 or k==i) and order(g,k,False)[1]>=3]
        print("i",i,"cands:",[(k,round(float(g[k]),1),order(g,k,False), round(float(g[max(i,k-15):k].max()) if k>i else 0,1)) for k in cand])
