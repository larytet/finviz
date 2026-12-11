# Same-ticker repeats: Finviz self-agreement with pixel tolerance (user check 2)
import json, os, glob, sys
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
MODE=sys.argv[1]
B=os.path.expanduser("~/fvr/finviz_samples")
def same(a,b,tx,ty): return abs(a["x1"]-b["x1"])<=tx and abs(a["y2"]-b["y2"])<=ty and abs(a["y1"]-b["y1"])<=ty
for tol in ((0,0),(4,4),(6,8)):
    st=[0,0]; allm=[0,0]; det=[0,0]; k1=[0,0]; rows=[]
    for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
        if MODE=="t0t1": p2=B+"/new_2026-12-10/daily_"+os.path.basename(p2)[6:-8]+"_b1000.json"
        t=os.path.basename(p2)[6:].split("_")[0].replace(".json","")
        cands=[B+f"/daily_{t}.json"] if MODE in ("t0t2","t0t1") else [B+f"/new_2026-12-10/daily_{t}_b1000.json"]
        p1=[c for c in cands if os.path.exists(c)]
        if not p1: continue
        a=json.load(open(p1[0])); b=json.load(open(p2))
        if "_error" in a or "_error" in b: continue
        A={k:a[k][-200:] for k in ("open","high","low","close")}; Bq={k:b[k][-200:] for k in ("open","high","low","close")}
        da=fp.detect(A["open"],A["high"],A["low"],A["close"]); db=fp.detect(Bq["open"],Bq["high"],Bq["low"],Bq["close"])
        for kind in (2,3):
            fa=[p for p in a["patterns"] if p["kind"]==kind]; fb=[p for p in b["patterns"] if p["kind"]==kind]
            if fa and fb:
                sa=max(fa,key=lambda p:p["strength"]); sb=max(fb,key=lambda p:p["strength"])
                st[0]+=same(sa,sb,*tol); st[1]+=1
            for p in fa:
                allm[0]+=any(same(p,q,*tol) for q in fb); allm[1]+=1
            ma=[p for p in da if p["kind"]==kind]; mb=[p for p in db if p["kind"]==kind]
            if ma and mb: det[0]+=same(ma[0],mb[0],*tol); det[1]+=1
        f1=[p for p in a["patterns"] if p["kind"]==1]; g1=[p for p in b["patterns"] if p["kind"]==1]
        if f1 and g1: k1[0]+=abs(f1[0]["y1"]-g1[0]["y1"])<=tol[1]; k1[1]+=1
        if tol==(4,4): rows.append((t,os.path.basename(p1[0]),a["close"][-1],b["close"][-1],a["patternsMinRange"]==b["patternsMinRange"] and a["patternsMaxRange"]==b["patternsMaxRange"]))
    print("tol",tol,"Finviz strongest same",st,"Finviz lines kept",allm,"detect same",det,"kind1 same",k1)
    for r in rows: print("  ",r)
