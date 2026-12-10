import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs_px
from rules import order
A=[];O=[]
for w in windows():
    for d in identified_pairs_px(w):
        A.append(199-d["j"]); O.append(min(order(np.floor(d["body"]),d["j"],d["top"])))
A=np.array(A); O=np.array(O)
print("n",len(A),"j age percentiles 50/90/95/99/max",np.percentile(A,[50,90,95,99,100]))
for t in (40,50,60,70,80): print("age >= %d: %.3f"%(t,np.mean(A>=t)))
print("j min order <3 share %.3f; of these age<3 (edge) %.3f"%(np.mean(O<3),np.mean(A[O<3]<3)))
print(collections.Counter(np.minimum(O,10)))
