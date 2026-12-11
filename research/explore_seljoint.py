import numpy as np, pickle, math
D=pickle.load(open("/tmp/selpiv_phi.pkl","rb"))
P=[]
for d in D:
    if d is None or not len(d[0]): P.append(None); continue
    F=d[0]; ok=~np.isnan(F[:,10]); cb=np.expm1(F[:,0]); ca=np.expm1(F[:,1])
    P.append((F[:,10:17],ok,cb,ca,d[1],F[:,:10]))
def top1(theta,cbmax=3,camax=3,lin=None,wlin=0.0):
    hit=0
    for p in P:
        if p is None: continue
        phi,ok,cb,ca,y,base=p
        m=ok&(cb<=cbmax)&(ca<=camax)
        if not m.any(): continue
        sc=np.where(m,np.nan_to_num(phi@theta,nan=-1e9),-1e9)
        hit+=y[np.argmax(sc)]
    return hit/len(D)
th=np.array([-2.371,1.0,0.5,-1.314,-1.438,0.305,-0.082]); best=top1(th); print("start %.4f"%best,flush=True)
names=["n","sum log e/v","sum log d","log L","slope","log t","log v"]
for it in range(6):
    imp=False
    for k in range(len(th)):
        for step in (0.5,0.25,0.1,0.05):
            for sg in (1,-1):
                t2=th.copy(); t2[k]+=sg*step*max(abs(th[k]),0.3); a=top1(t2)
                if a>best: best,th,imp=a,t2,True
    print("iter",it,"%.4f"%best,dict(zip(names,np.round(th,3))),flush=True)
    if not imp: break
np.save("/tmp/theta_sel.npy",th)
