import numpy as np, pickle
D=pickle.load(open("/tmp/selcomp_j100.pkl","rb")); N=2511
D=[(F[F[:,7]*60<80],y[F[:,7]*60<80]) for F,y in (d for d in D if d is not None)]; D=[d for d in D if len(d[1])]
W0=np.array([-2.773,-0.763,0.415,1.168,0.445,0.741,1.563,-3.899,3.166,0.949])
def acc(W,b,b2=0):
    return sum(y[np.argmax(F[:,:10]@W+b*(F[:,14]==0)+b2*(F[:,14]==0)*F[:,2])] for F,y in D)/N
print("flat share of candidates %.3f"%np.mean(np.concatenate([F[:,14]==0 for F,y in D])))
for b in (-1,-0.5,0,0.25,0.5,0.75,1,1.5,2,3):
    print("flat bonus",b,"%.4f"%acc(W0,b))
