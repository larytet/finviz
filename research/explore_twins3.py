import json, glob, os, numpy as np, sys
sys.path.insert(0,".."); import finviz_patterns as fp
LIM=float(sys.argv[1]); B=os.path.expanduser("~/fvr/finviz_samples"); files={}
for p in glob.glob(B+"/daily_*.json")+glob.glob(B+"/new_2026-12-10/daily_*.json")+glob.glob(B+"/new_2026-12-10b/daily_*.json")+glob.glob(B+"/new_2026-12-10c/daily_*.json"):
    base=os.path.basename(p)[6:-5]
    if "_b" in base or "_t" in base: continue
    w=json.load(open(p))
    if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
    files[w["ticker"]]=w
T=list(files); PX={}
for t in T:
    w=files[t]; PX[t]=np.r_[fp.to_pixels(w["open"],w["patternsMinRange"],w["patternsMaxRange"]),fp.to_pixels(w["close"],w["patternsMinRange"],w["patternsMaxRange"])]
A=np.array([PX[t] for t in T]); rows=[]
for a in range(len(T)):
    d=A-A[a]; d=d-np.median(d,axis=1,keepdims=True); md=np.abs(d).max(1); md[a]=1e9
    for b in np.flatnonzero(md<=LIM):
        if b>a: rows.append((md[b],T[a],T[b]))
print("near-identical chart pairs (max px diff after removing a constant shift <= 6):",len(rows))
same=lambda p,q,sh: abs(p["x1"]-q["x1"])<=6 and abs(p["y2"]-q["y2"]-sh)<=8
agree={"strongest":[0,0],"detect_strongest":[0,0],"kind1_level":[0,0],"n_lines":[0,0],"kinds4-11":[0,0]}
for md,a,b in sorted(rows):
    wa,wb=files[a],files[b]; sh=float(np.median(PX[a]-PX[b]))
    ma=fp.detect(wa["open"],wa["high"],wa["low"],wa["close"]); mb=fp.detect(wb["open"],wb["high"],wb["low"],wb["close"])
    for k in (2,3):
        fa=[p for p in wa["patterns"] if p["kind"]==k]; fb=[p for p in wb["patterns"] if p["kind"]==k]
        if fa and fb:
            sa=max(fa,key=lambda p:p["strength"]); sb=max(fb,key=lambda p:p["strength"])
            agree["strongest"][0]+=same(sa,sb,sh); agree["strongest"][1]+=1
            agree["n_lines"][0]+=len(fa)==len(fb); agree["n_lines"][1]+=1
            da=[p for p in ma if p["kind"]==k]; db=[p for p in mb if p["kind"]==k]
            if da and db: agree["detect_strongest"][0]+=same(da[0],db[0],sh); agree["detect_strongest"][1]+=1
    ka=[p for p in wa["patterns"] if p["kind"]==1]; kb=[p for p in wb["patterns"] if p["kind"]==1]
    if ka and kb: agree["kind1_level"][0]+=abs(ka[0]["y1"]-kb[0]["y1"]-sh)<=3; agree["kind1_level"][1]+=1
    pa=sorted(p["kind"] for p in wa["patterns"] if 4<=p["kind"]<=11); pb=sorted(p["kind"] for p in wb["patterns"] if 4<=p["kind"]<=11)
    agree["kinds4-11"][0]+=pa==pb; agree["kinds4-11"][1]+=1
for k,(h,n) in agree.items(): print(f"{k:18s} Finviz agrees with itself {h}/{n} = {h/max(n,1):.3f}" if k!="detect_strongest" else f"{k:18s} detect agrees with itself {h}/{n} = {h/max(n,1):.3f}")
print("pairs:",[(a,b,round(m,1)) for m,a,b in sorted(rows)[:25]])
