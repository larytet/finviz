exec(open("explore_selpiv.py").read().split("base=np.array")[0])
W=np.array([-1.982,-0.631,0.806,1.42,0.437,0.672,1.489,-4.32,3.166,0.405]); cols=list(range(9))+[10]
best=acc(W,cols); print("start %.4f"%best)
for it in range(8):
    improved=False
    for k in range(len(W)):
        for step in (0.3,0.15,0.07,0.03):
            for sg in (1,-1):
                W2=W.copy(); W2[k]+=sg*step*max(abs(W[k]),0.3); a=acc(W2,cols)
                if a>best: best,W,improved=a,W2,True
    print("iter",it,"%.4f"%best,np.round(W,3).tolist(),flush=True)
    if not improved: break
