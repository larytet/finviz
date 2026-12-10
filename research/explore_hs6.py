import numpy as np
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for, line_from
for w in windows():
    for q in w["patterns"]:
        if q["kind"] not in (16,17): continue
        lk=2 if q["kind"]==16 else 3
        L=[p for p in w["patterns"] if p["kind"]==lk and p["x1"]==q["x2"]]
        if not L: print(w.get("ticker"),"no line at head"); continue
        p=L[0]; yl=lambda x:p["y1"]+(p["y2"]-p["y1"])*(x-p["x1"])/(600-p["x1"])
        O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); sg=1 if lk==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); reps=gaps_for(sg*(body-line_from(O[id(p)])),i)
        r3=int(np.flatnonzero(np.floor(X)==q["x3"])[0]) if (np.floor(X)==q["x3"]).any() else -1
        print(f"{w.get('ticker','?'):6s} kind {q['kind']} head y {q['y2']} line y1 {p['y1']} | right shoulder bar {r3} y3 {q['y3']} line there {yl(q['x3']):.1f} diff {q['y3']-yl(q['x3']):+.1f} | line touches {reps} bounces {p['bounces']} | left shoulder bar {int(round(q['x1']*199/600))} y1 {q['y1']}")
