import numpy as np, pickle
D=[d for d in pickle.load(open("/tmp/sel218.pkl","rb")) if d is not None]
W=np.array([-1.977,-0.62,0.359,1.062,0.424,0.741,1.489,-4.32,3.166,0.759])
names=["log1p cb","log1p ca","touches","L/600","log1p min oi","log1p oi left","log1p oj right","(199-j)/60","(j-i)/200","logS"]
diff=[]; 
for F,y in D:
    if not y.any(): continue
    sc=F@W; k=np.argmax(sc)
    if y[k]: continue
    t=np.flatnonzero(y)[np.argmax(sc[y])]
    diff.append(F[t]-F[k])
diff=np.array(diff); print("wrong picks with true candidate",len(diff))
for n,col in zip(names,diff.T):
    print(f"{n:16s} mean diff (true - ours) {col.mean():+.3f}  share true>ours {np.mean(col>0):.2f}  share equal {np.mean(col==0):.2f}")
