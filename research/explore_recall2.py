import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs
from rules import order, X
C=collections.Counter(); A=[]; J=[]
for w in windows():
    for d in identified_pairs(w):
        b=d["body"]; top=d["top"]; i,j=d["i"],d["j"]
        oi=order(b,i,top); oj=order(b,j,top)
        if min(oi)<10: A.append((oi[0],oi[1],i))
        if oj[0]<3 or (oj[1]<3 and j<197): 
            sg=1 if top else -1
            # is j within 3px of an actual local extreme nearby?
            J.append((oj[0],oj[1],199-j, d["p"]["bounces"]))
A=np.array(A); J=np.array(J)
print("anchor misses",len(A)); print(" left<10 & right>=10:",((A[:,0]<10)&(A[:,1]>=10)).sum()," right<10 & left>=10:",((A[:,1]<10)&(A[:,0]>=10)).sum()," both<10:",((A[:,0]<10)&(A[:,1]<10)).sum())
print(" left order when left<10 (i>=10):", collections.Counter(A[(A[:,0]<10)&(A[:,2]>=10),0].astype(int)).most_common(10))
print(" right order when right<10:", collections.Counter(A[A[:,1]<10,1].astype(int)).most_common(10))
print("j non-swing",len(J)); print(" oj_l==0:",(J[:,0]==0).sum()," oj_r==0:",(J[:,1]==0).sum())
