import numpy as np, itertools, os, sys
exec(open("explore_bpiv7.py").read().split("res={}")[0])
from hz_common import windows
def cands(g,i,j,Ta=7,Tb=10,K=3,Ta2=9,K2=20):
    n=len(g); out=[]
    for k in range(i,n):
        if not -Tb<=g[k]<=max(Ta,Ta2): continue
        l,r=order(g,k)
        if k==i: l=n
        if k==j: r=n
        m=min(l,r)
        if (g[k]<=Ta and m>=K) or (g[k]<=Ta2 and m>=K2): out.append(k)
    return out
def merge(g,c,M=10,E=15,chain=True,ref="max"):
    bars=[]; last=None
    for k in c:
        if not bars: bars.append(k); last=k; continue
        seg=g[last:k+1]
        ex=seg.max()-(max(g[last],g[k]) if ref=="rel" else 0)
        if k-last>M and ex>=E: bars.append(k)
        if chain or bars[-1]==k: last=k
    return bars
C=[(bt,g,cands(g,i,j)) for bt,i,j,g in L]
def acc(**kw): return np.mean([max(2,len(merge(g,c,**kw)))==bt for bt,g,c in C])
print("clamp>=2 baseline %.4f"%acc())
for chain,ref in itertools.product((True,False),("max","rel")):
    best=max(((acc(M=M,E=E,chain=chain,ref=ref),M,E) for M in (6,8,10,12,15) for E in (8,10,12,15,18,20)))
    print("chain",chain,"ref",ref,"best %.4f M %d E %d"%best,flush=True)
