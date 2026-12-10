import numpy as np, pickle
exec(open("explore_seljoint.py").read().split("th=np.array")[0])
PHI,y=pickle.load(open("/tmp/e2e_phi.pkl","rb"))
def r2(t):
    z=PHI@t; A=np.c_[np.ones(len(y)),z]; c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; return 1-r.var()/y.var()
def obj(t): a=top1(t); b=r2(t); return a+b,a,b
names=["n","sum log e/v","sum log d","log L","slope","log t","log v"]
for start in (np.array([-2.371,1.0,0.5,-1.314,-1.438,0.305,-0.082]), np.load("/tmp/theta_sel.npy")):
    th=start.copy(); best=obj(th); print("start",np.round(best,4),flush=True)
    for it in range(6):
        imp=False
        for k in range(len(th)):
            for step in (0.5,0.25,0.1,0.05):
                for sg in (1,-1):
                    t2=th.copy(); t2[k]+=sg*step*max(abs(th[k]),0.3); o=obj(t2)
                    if o[0]>best[0]: best,th,imp=o,t2,True
        print(" iter",it,"sum %.4f top1 %.4f R2 %.4f"%best,dict(zip(names,np.round(th/abs(th[1]),3))),flush=True)
        if not imp: break
