import json, glob, os, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
files={}
for p in glob.glob(B+"/daily_*.json")+glob.glob(B+"/new_2026-12-10/daily_*.json")+glob.glob(B+"/new_2026-12-10b/daily_*.json")+glob.glob(B+"/new_2026-12-10c/daily_*.json"):
    if "_b" in os.path.basename(p)[6:] or "_t" in os.path.basename(p)[6:]: continue
    w=json.load(open(p))
    if "_error" in w or len(w.get("close",[]))!=200: continue
    files[w["ticker"]]=w
# find twins: correlation of daily returns > 0.995
T=list(files); R={t:np.diff(np.log(files[t]["close"])) for t in T}
M=np.array([R[t] for t in T]); M=(M-M.mean(1,keepdims=True))/M.std(1,keepdims=True); C=M@M.T/M.shape[1]
pairs=[(C[a,b],T[a],T[b]) for a in range(len(T)) for b in range(a+1,len(T)) if C[a,b]>0.995]
pairs.sort(reverse=True); print("twin pairs (corr>0.995):",len(pairs))
def lines(w,k): return sorted([(p["x1"],p["y1"],p["y2"],round(p["strength"])) for p in w["patterns"] if p["kind"]==k])
same=0; tot=0
for c,a,b in pairs[:40]:
    wa,wb=files[a],files[b]
    for k in (1,2,3):
        la,lb=lines(wa,k),lines(wb,k)
        if not la and not lb: continue
        tot+=1; ok=[(x[0],x[2]) for x in la]==[(x[0],x[2]) for x in lb] or (len(la)==len(lb) and all(abs(x[0]-y[0])<=3 and abs(x[2]-y[2])<=3 for x,y in zip(la,lb)))
        same+=ok
        if not ok: print(f"  {a}/{b} corr {c:.4f} kind {k}: {la}  vs  {lb}")
print("same lines in twin pairs:",same,"/",tot)
