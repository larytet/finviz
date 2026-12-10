"""Kinds 4-11: are they made of an existing kind-2 and kind-3 line, and how does their strength relate?"""
import math, collections
from load import load_windows
W = load_windows()
print("windows", len(W), "with patterns", sum(1 for w in W if w["patterns"]))
cnt = collections.Counter(p["kind"] for w in W for p in w["patterns"])
print("kind counts", sorted(cnt.items()))
per = collections.Counter(tuple(sorted(collections.Counter(p["kind"] for p in w["patterns"] if p["kind"] in (1,2,3)).items())) for w in W)
print("per-window (kind1,2,3) counts:", per.most_common(12))
rows = []; nomatch = 0; tot = 0
for w in W:
    L = {(p["x1"],p["y1"],p["x2"],p["y2"]): p for p in w["patterns"] if p["kind"] in (2,3)}
    for p in w["patterns"]:
        if 4 <= p["kind"] <= 11:
            tot += 1
            a = L.get((p["x1"],p["y1"],p["x2"],p["y2"])); b = L.get((p["x3"],p["y3"],p["x4"],p["y4"]))
            if not a or not b: nomatch += 1; continue
            g = math.sqrt(a["strength"]*b["strength"])
            rows.append((p["kind"], p["strength"], g, a["kind"], b["kind"], p["status"], a["status"], b["status"], p["bounces"], a["bounces"], b["bounces"]))
print(f"two-line patterns {tot}, components not found among kind 2/3: {nomatch}")
ok = sum(abs(r[1]-r[2]) <= 1e-3*r[1] for r in rows); print(f"strength == sqrt(s_a*s_b) within 0.1%: {ok}/{len(rows)}")
print("component kinds (first,second):", collections.Counter((r[3],r[4]) for r in rows))
print("status = ? : equal first", sum(r[5]==r[6] for r in rows), "equal second", sum(r[5]==r[7] for r in rows), "min", sum(r[5]==min(r[6],r[7]) for r in rows), "max", sum(r[5]==max(r[6],r[7]) for r in rows))
print("bounces: sum", sum(r[8]==r[9]+r[10] for r in rows), "min", sum(r[8]==min(r[9],r[10]) for r in rows), "max", sum(r[8]==max(r[9],r[10]) for r in rows), "first", sum(r[8]==r[9] for r in rows))
for r in rows[:5]: print(r)
