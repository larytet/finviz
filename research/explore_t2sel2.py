exec(open("explore_t2sel.py").read().split("import collections")[0])
from rules import pair_table
for t in ("AAL","FDX","MRK","PCG","XLY"):
    S=[J(f"{B}/daily_{t}.json"), cut(J(f"{B}/new_2026-12-10/daily_{t}_b1000.json")), J(f"{B}/new_2026-12-10b/daily_{t}_t2.json")]
    for s in S:
        if not s or len(s["close"])!=200: continue
        out=[]
        for kind in (2,3):
            T=sorted(pair_table(s,kind),key=lambda d:-d["score"])[:3]
            fin=[(p["x1"],p["y1"],p["y2"]) for p in s["patterns"] if p["kind"]==kind]
            out.append(f"k{kind} finviz {fin} ours " + " | ".join(f"x1 {d['x1']} y2 {d['y2']:.0f} i{d['i']} j{d['j']} sc {d['score']:.2f}" for d in T))
        print(t, s["close"][-1]); [print("   ",o) for o in out]
