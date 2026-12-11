import os, sys, json, glob, re, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples")
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        hi,lo=max(w["high"]),min(w["low"]); a,b=fp.nice_range(hi,lo)
        if abs(a-w["patternsMinRange"])>1e-6 or abs(b-w["patternsMaxRange"])>1e-6:
            print(os.path.basename(p), "hi %.4f lo %.4f"%(hi,lo), "ours", (round(a,4),round(b,4)), "finviz", (w["patternsMinRange"],w["patternsMaxRange"]), "unit", fp.nice_unit(hi,lo), "span/10 %.5f"%((hi-lo)/10))
