import numpy as np
from hz_common import windows
from rules import X, pxw
rows=[]
for w in windows():
    for q in w["patterns"]:
        if q["kind"] not in (16,17): continue
        top=q["kind"]==16; Po,Pc=pxw(w["open"],w),pxw(w["close"],w); b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); sg=1 if top else -1
        ls,hd,rs=[int(np.flatnonzero(np.floor(X)==q["x%d"%k])[0]) for k in (1,2,3)]
        inner=np.maximum(Po,Pc) if top else np.minimum(Po,Pc)
        n1=(inner[ls:hd+1]).max()*sg; n2=(inner[hd:rs+1]).max()*sg
        rows.append((q["strength"],q["status"],abs(b[ls]-b[rs]),sg*(b[ls]-b[hd]),sg*(b[rs]-b[hd]),abs((hd-ls)-(rs-hd)),abs(n1-n2),sg*(Pc[-1]-b[rs]),rs-ls,w["ticker"]))
rows.sort()
print("grade status |LS-RS| LS-H RS-H timeasym neckdiff close-RS width")
for r in rows: print(r[0],r[1],*[round(x,1) for x in r[2:9]],r[9])
