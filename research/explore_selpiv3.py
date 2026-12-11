import numpy as np, pickle
D=pickle.load(open("/tmp/selpiv_phi.pkl","rb"))
thJ=np.array([-2.038,1.0,0.409,-0.289,-0.629,0.28,0.102]); thR=np.array([-2.371,1.0,0.5,-1.314,-1.438,0.305,-0.082])
def feats(d,th):
    F=d[0]; ls=F[:,10:17]@th; ls=np.where(np.isnan(ls),-5.0,ls+13.067*(th is thR)); return np.c_[F[:,:9],ls]
def acc(W,th):
    return np.mean([d is not None and len(d[0]) and d[1][np.argmax(feats(d,th)@W)] for d in D])
def search(W,th):
    best=acc(W,th)
    for it in range(5):
        imp=False
        for k in range(len(W)):
            for step in (0.5,0.2,0.1,0.05):
                for sg in (1,-1):
                    W2=W.copy(); W2[k]+=sg*step*max(abs(W[k]),0.3); a=acc(W2,th)
                    if a>best: best,W,imp=a,W2,True
        if not imp: break
    return best,W
W0=np.array([-1.982,-0.631,0.806,1.42,0.424,0.672,1.489,-4.32,3.166,0.405])
print("regression theta, current W: %.4f"%acc(W0,thR))
for nm,th in (("regression",thR),("joint",thJ)):
    b,W=search(W0.copy(),th); print(nm,"%.4f"%b,np.round(W,3).tolist(),flush=True)
