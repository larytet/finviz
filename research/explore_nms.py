import numpy as np, collections
from hz_common import windows
from rules import pair_table, same
C=collections.Counter(); n2=0; n1=0
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if not Lk: continue
        T=sorted(pair_table(w,kind),key=lambda d:-d["score"])
        if not T: continue
        first=T[0]
        hit1=[p for p in Lk if same(first["x1"],first["y2"],p)]
        sims={
          "geom (x1 6px, y2 8px)": lambda d: abs(d["x1"]-first["x1"])<=6 and abs(d["y2"]-first["y2"])<=8,
          "same i or same j": lambda d: d["i"]==first["i"] or d["j"]==first["j"],
          "same i": lambda d: d["i"]==first["i"],
          "same j": lambda d: d["j"]==first["j"],
          "y2 within 20px": lambda d: abs(d["y2"]-first["y2"])<=20,
          "y2 within 40px": lambda d: abs(d["y2"]-first["y2"])<=40,
          "x1 within 60px": lambda d: abs(d["x1"]-first["x1"])<=60,
        }
        if len(Lk)==2 and hit1:
            n2+=1; other=[p for p in Lk if p is not hit1[0]][0]
            for nm,f in sims.items():
                sec=next((d for d in T[1:] if not f(d)),None)
                C[nm]+= sec is not None and same(sec["x1"],sec["y2"],other)
        if len(Lk)==1 and hit1:
            n1+=1
            for nm,f in sims.items():
                sec=next((d for d in T[1:] if not f(d)),None)
                C[nm+" | single: gap to second score"]+= 0 if sec is None else 0
print("two-line windows with first matched:",n2)
for k,v in sorted(C.items(),key=lambda t:-t[1]):
    if "single" not in k: print(f"  NMS by {k:28s} second = other shown line {v}/{n2} = {v/n2:.3f}")
