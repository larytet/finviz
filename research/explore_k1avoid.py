import sys, numpy as np, collections
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
same=lambda a,b: abs(a["x1"]-b["x1"])<=6 and abs(a["y2"]-b["y2"])<=8
F=[];M=[];C=collections.Counter()
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    L=k1[0]["y1"]; mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]; m=[p for p in mine if p["kind"]==kind]
        if not f or not m: continue
        st=max(f,key=lambda p:p["strength"])
        if same(m[0],st): continue
        F.append((abs(st["y2"]-L),abs(st["y1"]-L),st["y1"]==st["y2"])); M.append((abs(m[0]["y2"]-L),abs(m[0]["y1"]-L),m[0]["y1"]==m[0]["y2"]))
F=np.array(F,float); M=np.array(M,float)
print("disagreements",len(F))
for k,nm in ((0,"|y2-k1|"),(1,"|y1-k1|")):
    print(nm,"Finviz median %.1f, <=8px %.3f | mine median %.1f, <=8px %.3f"%(np.median(F[:,k]),np.mean(F[:,k]<=8),np.median(M[:,k]),np.mean(M[:,k]<=8)))
print("flat at k1 (<=2px): Finviz %.3f mine %.3f"%(np.mean((F[:,2]==1)&(F[:,0]<=2)),np.mean((M[:,2]==1)&(M[:,0]<=2))))
