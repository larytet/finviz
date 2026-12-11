import glob, json, os, re, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
X=np.arange(200)*600/199
SETS=os.environ.get("FV_SETS","1,2,3").split(",")
def windows():
    G={"1":B+"/daily_*.json","2":B+"/new_2026-12-10/daily_*.json","3":B+"/new_2026-12-10b/daily_*.json","4":B+"/new_2026-12-10c/daily_*.json","5":B+"/new_2026-12-10c_fresh/daily_*.json"}
    for p in sorted(sum((glob.glob(G[k]) for k in SETS),[])):
        if re.search(r"_(b\d+|t\d+)\.json$", p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v, w):
    """Exp 247: Finviz maps prices to pixels in float32."""
    f=np.float32; M,m=f(w["patternsMaxRange"]),f(w["patternsMinRange"])
    return ((M-np.asarray(v,dtype=f))*f(300)/(M-m)).astype(float)
