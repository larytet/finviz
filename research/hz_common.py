import glob, json, os, re, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
X=np.arange(200)*600/199
def windows():
    for p in sorted(glob.glob(B+"/daily_*.json")+glob.glob(B+"/new_2026-12-10/daily_*.json")+glob.glob(B+"/new_2026-12-10b/daily_*.json")):
        if re.search(r"_(b\d+|t\d+)\.json$", p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
