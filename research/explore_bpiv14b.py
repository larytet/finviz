import numpy as np, collections
exec(open("explore_bpiv10.py").read().split("C=[(")[0])
def merge(g,c,M=10,E=20):
    bars=[]
    for k in c:
        if not bars or (k-bars[-1]>M and g[bars[-1]:k+1].max()-max(g[bars[-1]],g[k])>=E): bars.append(k)
    return bars
pos=collections.Counter()
for bt,i,j,g in L:
    b=merge(g,cands(g,i,j))
    if max(2,len(b))==bt+1:
        # which pivot is extra? report position class of each pivot beyond: last pivot age
        pos["extra: last pivot age<=5" if 199-b[-1]<=5 else "extra: last pivot age 6-20" if 199-b[-1]<=20 else "last pivot older"]+=1
        pos["j is last" if b[-1]==j else "pivot after j"]+=1
print(dict(pos))
for skip in (0,1,2,3,5,8):
    acc=np.mean([max(2,len(merge(g,[k for k in cands(g,i,j) if k==j or k<200-skip])))==bt for bt,i,j,g in L]); print("ignore last",skip,"bars (j kept): %.4f"%acc)
