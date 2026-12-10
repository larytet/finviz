import json, glob, numpy as np, math
from hz_common import B, X
from rules import original_lines, line_from, gaps_for, pxw
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
R=[]
for p in sorted(glob.glob(B+"/new_2026-12-10/daily_*_b1000.json")):
    f=json.load(open(p))
    if "_error" in f or len(f["close"])<400: continue
    w=dict(f)
    for k in ("open","high","low","close","volume","date"): w[k]=f[k][-200:]
    off=len(f["close"])-200
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); Fo,Fc=pxw(f["open"],w),pxw(f["close"],w)
    XF=(np.arange(len(f["close"]))-off)*600/199
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); sg=1 if q["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,b=O[id(q)]; ly=y0+b*(X-x0); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=q["bounces"] or len(reps)<2: continue
        t=X[np.array(reps)]; segs=[max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
        pred=CP@np.r_[1,len(reps),np.log(np.diff(t)).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx]
        bf=np.minimum(Fo,Fc) if sg==1 else np.maximum(Fo,Fc); lyf=y0+b*(XF-x0); gf=sg*(bf-lyf)
        pre=gf[:off+i]
        for back in (50,100,200):
            seg=pre[-back:]
            R.append((back,math.log(q["strength"])-pred,int((np.abs(seg)<=8).sum()),int((seg<-8).sum()),len(reps),abs(b),np.log(Lx),int((np.abs(seg)<=8).sum()+(seg<-8).sum())))
R=np.array(R)
for back in (50,100,200):
    S=R[R[:,0]==back]; print(f"back {back}: n {len(S)}  corr resid vs pre-window touches {np.corrcoef(S[:,1],S[:,2])[0,1]:+.3f}  vs pre-window crossings {np.corrcoef(S[:,1],S[:,3])[0,1]:+.3f}")

for back in (50,100):
    S=R[R[:,0]==back]; Z=np.c_[np.ones(len(S)),S[:,5],S[:,6]]
    r=S[:,1]-Z@np.linalg.lstsq(Z,S[:,1],rcond=None)[0]
    for k,nm in ((2,"touches"),(3,"crossings"),(7,"touch+cross")):
        x=S[:,k]-Z@np.linalg.lstsq(Z,S[:,k],rcond=None)[0]; print(f"back {back} partial corr (ctrl |slope|, log L) resid vs {nm}: {np.corrcoef(r,x)[0,1]:+.3f}")
    print("   corr resid vs |slope|",np.corrcoef(S[:,1],S[:,5])[0,1].round(3)," vs log L",np.corrcoef(S[:,1],S[:,6])[0,1].round(3))
