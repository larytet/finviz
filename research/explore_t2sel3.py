exec(open("explore_t2sel.py").read().split("import collections")[0])
from pairs_common import identified_pairs
from rules import order, pxw
for t in ("FDX","MRK","XLY","AAL"):
    S=[J(f"{B}/daily_{t}.json"), cut(J(f"{B}/new_2026-12-10/daily_{t}_b1000.json")), J(f"{B}/new_2026-12-10b/daily_{t}_t2.json")]
    for s in S:
        if not s or len(s["close"])!=200: continue
        O,C=pxw(s["open"],s),pxw(s["close"],s)
        print(t, s["close"][-1], " bar199 body px top/bot %.1f/%.1f"%(min(O[-1],C[-1]),max(O[-1],C[-1])))
        for d in identified_pairs(s):
            p=d["p"]; print(f"    kind {p['kind']} x1 {p['x1']} y2 {p['y2']} i {d['i']} j {d['j']} order j {order(d['body'],d['j'],d['top'])} body[j] {d['body'][d['j']]:.1f}")
