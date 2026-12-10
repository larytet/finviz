"""Natural experiment: the same 20 tickers fetched early (b200) and later (b100..b1000, identical patterns).
1) Which server window/range reproduces the later patterns' frame? 2) For lines with identical geometry, what explains the strength ratio?"""
import json, glob, os, numpy as np, sys
sys.path.insert(0, os.path.expanduser("~/fvr/finviz-research"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples"); N=B+"/new_2026-12-10"
tick=sorted({os.path.basename(p).split("_")[1] for p in glob.glob(N+"/daily_*_b*.json")})
def J(p): d=json.load(open(p)); return None if "_error" in d else d
print("ticker | early range | late b1000-last200 nice_range | late b100 field | late b300 field")
for t in tick:
    e=J(f"{B}/daily_{t}.json"); l=J(f"{N}/daily_{t}_b1000.json"); l1=J(f"{N}/daily_{t}_b100.json"); l3=J(f"{N}/daily_{t}_b300.json")
    if not (e and l and l1 and l3): continue
    h,lo=l["high"][-200:],l["low"][-200:]
    nr=fp.nice_range(max(h),min(lo)); nr100=fp.nice_range(max(l["high"][-100:]),min(l["low"][-100:]))
    same_last = l["date"][-1]==e["date"][-1]
    dc = (l["close"][-1]-e["close"][-1])/e["close"][-1]*100 if same_last else float('nan')
    print(f"{t:5s} early {e['patternsMinRange']}-{e['patternsMaxRange']} | late200 {nr} | b100 field {l1['patternsMinRange']}-{l1['patternsMaxRange']} (nice100 {nr100}) | b300 field {l3['patternsMinRange']}-{l3['patternsMaxRange']} | same last date {same_last} last close change {dc:+.2f}%")
