import numpy as np, itertools
exec(open("explore_bpiv10.py").read().split("C=[(")[0])
def merge3(g,c,M=10,E=20,replace=False):
    bars=[]
    for k in c:
        if not bars: bars.append(k); continue
        last=bars[-1]
        if k-last>M and g[last:k+1].max()-max(g[last],g[k])>=E: bars.append(k)
        elif replace and g[k]<g[last]: bars[-1]=k
    return bars
for rep in (False,True):
    print("replace",rep,"%.4f"%np.mean([max(2,len(merge3(g,cands(g,i,j),replace=rep)))==bt for bt,i,j,g in L]),flush=True)
res={}
for Ta,Tb,K,Ta2,K2 in itertools.product((5,6,7,8),(6,8,10,12,15),(2,3,4,5),(7,9,11),(15,20,30)):
    if Ta2<Ta: continue
    res[(Ta,Tb,K,Ta2,K2)]=np.mean([max(2,len(merge3(g,cands(g,i,j,Ta,Tb,K,Ta2,K2))))==bt for bt,i,j,g in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.4f"%v)
