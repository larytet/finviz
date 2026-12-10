import json, numpy as np, glob, os
D=os.path.expanduser("~/fvr/finviz_samples")
for t in ("TQQQ","F","BAC","FDX"):
    p=glob.glob(f"{D}/*/daily_{t}_b1000.json")+glob.glob(f"{D}/daily_{t}_b1000.json")
    if not p: print(t,"no long"); continue
    w=json.load(open(p[0])); n=len(w["close"]); o=np.array(w["open"]); c=np.array(w["close"])
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    for q in w["patterns"]:
        if q["kind"] in (1,2,3) and q["y1"]==q["y2"]:
            lvl=M-q["y1"]*pp; top=q["kind"]==2
            pre_o,pre_c=o[:n-200],c[:n-200]; hi=np.maximum(pre_o,pre_c); lo=np.minimum(pre_o,pre_c)
            near=np.abs((hi if top else lo)-lvl)<=9*pp
            cross=(hi>lvl+3*pp) if top else (lo<lvl-3*pp)
            first_cross=np.flatnonzero(cross[::-1]); fc=first_cross[0] if len(first_cross) else None
            print(t,q["kind"],"S",q["strength"],"x1",q["x1"],"level %.2f"%lvl,"pre touches(<=9px)",near.sum(),"crossings",cross.sum(),"bars back to first crossing",fc)
