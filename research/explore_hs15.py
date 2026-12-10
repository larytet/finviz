import numpy as np, collections, sys
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw
C=collections.Counter(); n=0
for w in windows():
    for q in w["patterns"]:
        if q["kind"] not in (16,17): continue
        n+=1; top=q["kind"]==16; sg=1 if top else -1
        Po,Pc=pxw(w["open"],w),pxw(w["close"],w); b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); inner=np.maximum(Po,Pc) if top else np.minimum(Po,Pc)
        ls,hd,rs=[int(np.flatnonzero(np.floor(X)==q["x%d"%k])[0]) for k in (1,2,3)]
        c=Pc[-1]
        t1=ls+int(np.argmax(sg*inner[ls:hd+1])); t2=hd+int(np.argmax(sg*inner[hd:rs+1]))   # troughs (lowest inner body between)
        t1b=ls+int(np.argmax(sg*b[ls:hd+1])); t2b=hd+int(np.argmax(sg*b[hd:rs+1]))
        refs={"head":b[hd],"LS":b[ls],"RS":b[rs],"y1":q["y1"],"y2":q["y2"],"y3":q["y3"],"trough2 inner":inner[t2],"trough1 inner":inner[t1],
              "trough2 body":b[t2b],"neck max":(max if top else min)(inner[t1],inner[t2]),"neck line at end":inner[t1]+(inner[t2]-inner[t1])*(199-t1)/max(t2-t1,1)}
        for k,y in refs.items():
            for s in (1,-1):
                C[(k,s)]+=fp.status_from_distance(s*sg*(c-y))==q["status"]
print("n",n)
for k,v in sorted(C.items(),key=lambda kv:-kv[1])[:10]: print(k,v)
