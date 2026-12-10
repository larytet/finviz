import numpy as np, collections
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
C=collections.Counter(); Q=[]
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        D=[d for d in P if d["top"]==top]
        Lk=[p for p in w["patterns"] if p["kind"]==(2 if top else 3)]
        if len(Lk)!=2 or len(D)!=2: continue
        a,b=sorted(D,key=lambda d:d["i"]); C["both identified"]+=1
        C["same j"]+=a["j"]==b["j"]; C["same i"]+=a["i"]==b["i"]
        C["later i >= earlier j"]+=b["i"]>=a["j"]; C["later line i between earlier i and j"]+=a["i"]<b["i"]<a["j"]
        C["earlier line j later than later line's j"]+=a["j"]>b["j"]
        s=a["body"]; o=[order(s,k,top) for k in range(200)]
        C["later line i is on earlier line? (|g|<=8)"]+= abs((s[b["i"]]-(a["ya"]+(s[a["j"]]-a["ya"])/(X[a["j"]]-X[a["i"]])*(X[b["i"]]-X[a["i"]]))))<=8
        Q.append((a["i"],a["j"],b["i"],b["j"],o[a["j"]],o[b["j"]],o[b["i"]]))
print(dict(C))
for q in Q[:25]: print("  early i%3d j%3d | late i%3d j%3d | ord ja %s jb %s ib %s"%q)
