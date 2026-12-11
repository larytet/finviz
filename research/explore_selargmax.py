import numpy as np, pickle
D=pickle.load(open("/tmp/selx.pkl","rb")); N=len(D); D=[d for d in D if d is not None]
def top1(F,y,K1,K2,minj):
    cb=np.expm1(F[:,23]); ca=np.expm1(F[:,24]); ok=(cb<=K1)&(ca<=K2)&(F[:,9]>-5)&(F[:,7]<=minj)
    if not ok.any(): ok=np.ones(len(y),bool)
    s=np.where(ok,F[:,9],-1e9); return y[np.argmax(s)]
res=[]
for K1 in (0,1,2,3,5,8,99):
    for K2 in (0,1,2,3,5,99):
        for mj in (0.5,1.0,99):
            res.append((sum(top1(F,y,K1,K2,mj) for F,y in D)/N,K1,K2,mj))
for r in sorted(res,reverse=True)[:8]: print("%.4f cb<=%d ca<=%d (199-j)/60<=%.1f"%r)
