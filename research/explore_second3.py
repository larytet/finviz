import sys, math, numpy as np, collections
sys.path.insert(0,"..")
import finviz_patterns as fp
from hz_common import windows
X=fp.X
def cands(body, top, price, unit, hr, ppp):
    sign=1 if top else -1; orders=[fp.extremity(body,k,top) for k in range(200)]
    A=[k for k in range(200) if min(orders[k])>=fp.ANCHOR_MIN_ORDER]
    J=[k for k in range(140,200) if min(orders[k])>=fp.SECOND_MIN_ORDER or (k>=200-fp.SECOND_MIN_ORDER and orders[k][0]>=fp.SECOND_MIN_ORDER)]
    w=fp.PAIR_WEIGHTS; out=[]
    for i in A:
        for j in J:
            if j-i<5: continue
            li,lj=round(price[i]/(unit/2)),round(price[j]/(unit/2))
            if li==lj: y0=(hr-li*unit/2)*ppp; sl,fl=0.0,True
            else: y0=body[i]; sl,fl=(body[j]-body[i])/(X[j]-X[i]),False
            line=y0+sl*(X-X[i]); gap=sign*(body-line)
            cb=int((gap[i+1:j]<-fp.CROSS_TOL_PX).sum()); ca=int((gap[j+1:]<-fp.CROSS_TOL_PX).sum()); t=len(fp.touch_clusters(gap,i))
            sc=(w[0]*math.log1p(cb)+w[1]*math.log1p(ca)+w[2]*t+w[3]*(600-X[i])/600+w[4]*math.log1p(min(orders[i]))+w[5]*math.log1p(orders[i][0])
                +w[6]*math.log1p(orders[j][1])+w[7]*(199-j)/60+w[8]*(j-i)/200)
            L=fp._Line(2 if top else 3,i,j,y0,sl,fl); S=fp._line_strength(gap,L,i)
            out.append(dict(sc=sc,i=i,j=j,x1=int(math.floor(X[i])),y2=line[-1],S=S))
    return sorted(out,key=lambda d:-d["sc"])
R=[]
for w in windows():
    o,h,l,c=(np.array(w[k],float) for k in ("open","high","low","close"))
    lr,hr=fp.nice_range(h.max(),l.min()); unit=fp.nice_unit(h.max(),l.min()); ppp=300/(hr-lr)
    O,Cc=fp.to_pixels(o,lr,hr),fp.to_pixels(c,lr,hr)
    for kind in (2,3):
        top=kind==2; body=np.minimum(O,Cc) if top else np.maximum(O,Cc); price=hr-body/ppp
        T=cands(body,top,price,unit,hr,ppp)
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not T: continue
        a=T[0]; rest=[t for t in T if t["i"]!=a["i"] and abs(t["y2"]-a["y2"])>8]
        b=rest[0] if rest else None
        same=lambda t,p: abs(t["x1"]-p["x1"])<=6 and abs(t["y2"]-p["y2"])<=8
        R.append(dict(n=len(f), a_ok=any(same(a,p) for p in f), b=b, b_ok=b is not None and any(same(b,p) for p in f),
                      bS=(b["S"] or 0) if b else 0, gap=(a["sc"]-b["sc"]) if b else 99, aS=a["S"] or 0))
R=[r for r in R]; two=np.array([r["n"]==2 for r in R])
print("windows-kinds",len(R),"with 2 lines",two.sum(), "second matched (if any b)",sum(r["b_ok"] for r in R), "among 2-line",sum(r["b_ok"] for r in R if r["n"]==2))
for T in (100,200,300,500,800,1500):
    for G in (99,3,2,1):
        pred=np.array([r["b"] is not None and r["bS"]>=T and r["gap"]<=G for r in R])
        tp=sum(1 for r,p in zip(R,pred) if p and r["n"]==2 and r["b_ok"])
        print(f"S>={T:5d} gap<={G:2d}: predicted {pred.sum():4d}  presence acc {np.mean(pred==two):.3f}  correct second lines {tp}")
print("ratio rule")
for q in (0.05,0.1,0.2,0.3,0.5):
    pred=np.array([r["b"] is not None and r["aS"]>0 and r["bS"]>=q*r["aS"] and r["bS"]>=100 for r in R])
    tp=sum(1 for r,p in zip(R,pred) if p and r["n"]==2 and r["b_ok"])
    print(f"bS>={q}*aS: predicted {pred.sum()} acc {np.mean(pred==two):.3f} correct {tp}")
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
Xm=np.array([[r["aS"],r["bS"],r["gap"] if r["gap"]<99 else 20, r["b"] is not None] for r in R]); print("GBM presence CV acc",cross_val_score(GradientBoostingClassifier(max_depth=2),Xm,two,cv=5).mean(),"base",1-two.mean())
