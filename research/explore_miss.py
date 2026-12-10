import numpy as np
from hz_common import windows
from rules import pair_table
from pairs_common import identified_pairs
k=0
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        T={(d["i"],d["j"]) for d in P if d["top"]==top}
        if not T: continue
        tab=pair_table(w,2 if top else 3); D={(d["i"],d["j"]):d for d in tab}
        tr=[D[t] for t in T if t in D]
        if not tr: continue
        b=max(tab,key=lambda d:d["score"])
        if (b["i"],b["j"]) in T: continue
        t=tr[0]; k+=1
        f=lambda d:f"i{d['i']:3d} j{d['j']:3d} sc {d['score']:5.2f} cb {d['cb']:2d} ca {d['ca']:2d} t {d['t']} oi {d['oi']} oj {d['oj']} flat {int(d['flat'])}"
        print(("R" if top else "S"), "truth:",f(t)); print("    ours: ",f(b))
        if k>=16: raise SystemExit
