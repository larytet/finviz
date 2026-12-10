"""Combined selection: sloped pick (exp. 44 rule) vs best flat candidate; several decision rules; per sample set."""
import sys, collections, glob, json, os, re, numpy as np
from rules import select_line, same
from flat_cands import flat_candidates
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$", os.path.basename(p)): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
for d in sys.argv[1:]:
    R=collections.Counter(); n=0
    for w in load(d):
        for kind in (2,3):
            L=[p for p in w["patterns"] if p["kind"]==kind]
            if not L: continue
            n+=1; best=max(L,key=lambda p:p["strength"]); s=select_line(w,kind,snap=False); F=flat_candidates(w,kind,max_cross=20)
            f=max(F,key=lambda c:(c["n"],c["L"])) if F else None
            hs=s is not None and same(s[2],s[3],best); hf=f is not None and same(f["x1"],f["y2"],best)
            R["sloped only"]+=hs; R["oracle (either)"]+= hs or hf
            for nm,choose_flat in (("flat if more touches",lambda: f["n"]>s[0]),("flat if >= touches",lambda: f["n"]>=s[0]),
                                   ("flat if more touches and longer",lambda: f["n"]>s[0] and f["L"]>s[1]),("flat if >= touches and longer",lambda: f["n"]>=s[0] and f["L"]>=s[1])):
                if s is None: pick_f=f is not None
                elif f is None: pick_f=False
                else: pick_f=choose_flat()
                R[nm]+= hf if pick_f else hs
    print(f"== {os.path.basename(d.rstrip('/'))}: window-kinds {n}")
    for k,v in R.items(): print(f"   {k:34s} {v}/{n} = {v/n:.3f}")
