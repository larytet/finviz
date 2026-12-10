exec(open("explore_t2.py").read().split("rows=[]; info=[]")[0])
import collections
C=collections.Counter(); ex=[]
for t in tick:
    S=[J(f"{B}/daily_{t}.json"), cut(J(f"{B}/new_2026-12-10/daily_{t}_b1000.json")), J(f"{B}/new_2026-12-10b/daily_{t}_t2.json")]
    S=[s for s in S if s and len(s["close"])==200]
    for a,b in itertools.combinations(S,2):
        if a["date"][-1]!=b["date"][-1] or any(abs(x-y)>1e-9 for x,y in zip(a["close"][:-1],b["close"][:-1])): continue
        if (a["patternsMaxRange"],a["patternsMinRange"])!=(b["patternsMaxRange"],b["patternsMinRange"]): C["range differs"]+=1; continue
        C["pairs"]+=1
        for kind in (1,2,3):
            A=sorted((p["x1"],p["y1"],p["y2"]) for p in a["patterns"] if p["kind"]==kind)
            Bb=sorted((p["x1"],p["y1"],p["y2"]) for p in b["patterns"] if p["kind"]==kind)
            C[f"kind {kind} same set"]+=A==Bb; C[f"kind {kind} total"]+=1
            if A!=Bb: ex.append((t,kind,A,Bb,round(a["close"][-1],3),round(b["close"][-1],3)))
        A=sorted((p["kind"],p["x1"],p["y1"],p["y2"]) for p in a["patterns"]); Bb=sorted((p["kind"],p["x1"],p["y1"],p["y2"]) for p in b["patterns"])
        C["all patterns same"]+=A==Bb
print(dict(C))
for e in ex: print(e)
