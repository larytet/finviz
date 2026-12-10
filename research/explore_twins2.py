import json, glob, os, numpy as np, sys
sys.path.insert(0,".."); import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples")
def load(t):
    for p in [B+f"/daily_{t}.json"]+glob.glob(B+f"/*/daily_{t}.json"):
        if os.path.exists(p): return json.load(open(p))
pairs=[("SPY","IVV"),("SPY","VOO"),("VOO","IVV"),("VOO","VTI"),("GLD","BAR"),("GOOG","GOOGL"),("TLT","SCHQ"),("SOXL","SOXX"),("BBUS","IVV")]
for a,b in pairs:
    wa,wb=load(a),load(b)
    pa={k:fp.to_pixels(wa[k],wa["patternsMinRange"],wa["patternsMaxRange"]) for k in ("open","close")}
    pb={k:fp.to_pixels(wb[k],wb["patternsMinRange"],wb["patternsMaxRange"]) for k in ("open","close")}
    dpx=max(np.abs(pa[k]-pb[k]).max() for k in pa); dmed=np.median(np.abs(pa["close"]-pb["close"]))
    va,vb=np.mean(wa["volume"]),np.mean(wb["volume"])
    k1a=[(p["y1"],round(p["strength"])) for p in wa["patterns"] if p["kind"]==1]; k1b=[(p["y1"],round(p["strength"])) for p in wb["patterns"] if p["kind"]==1]
    ma=fp.detect(wa["open"],wa["high"],wa["low"],wa["close"]); mb=fp.detect(wb["open"],wb["high"],wb["low"],wb["close"])
    sm=lambda m:[(r["kind"],r["x1"],r["y2"]) for r in m if r["kind"] in (1,2,3)]
    print(f"{a}/{b}: ranges {wa['patternsMinRange']}-{wa['patternsMaxRange']} vs {wb['patternsMinRange']}-{wb['patternsMaxRange']}, max body px diff {dpx:.1f}, median close px diff {dmed:.2f}, mean volume {va:.3g} vs {vb:.3g}")
    print(f"    Finviz kind1 {k1a} vs {k1b}; detect {sm(ma)} vs {sm(mb)}")
