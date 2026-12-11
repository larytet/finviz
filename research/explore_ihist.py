import numpy as np
from hz_common import windows
from rules import X
I=[];J=[]
from pairs_common import identified_pairs_px
for w in windows():
    for d in identified_pairs_px(w): I.append(d["i"]); J.append(d["j"])
I=np.array(I); J=np.array(J)
print("anchor bar histogram (20-bar bins):",np.histogram(I,bins=range(0,201,20))[0].tolist())
print("second point 199-j histogram (5-bar bins):",np.histogram(199-J,bins=range(0,101,5))[0].tolist())
print("j-i hist (20):",np.histogram(J-I,bins=range(0,201,20))[0].tolist())
print("199-j per bar 0..69:",np.bincount(199-J,minlength=70)[:70].tolist())
import collections
for s in ("1","2","3","4"):
    import hz_common; hz_common.SETS=[s]; JJ=[d["j"] for w in windows() for d in identified_pairs_px(w)]
    c=np.bincount(199-np.array(JJ),minlength=70)[:70]; print("set",s,"top bars",np.argsort(-c)[:6].tolist(),c[np.argsort(-c)[:6]].tolist())
