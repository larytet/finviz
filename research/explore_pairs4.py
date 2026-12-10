import pickle, numpy as np, collections
rows=pickle.load(open("/tmp/pairrows.pkl","rb"))
G=collections.defaultdict(list)
for _,g,y,f in rows: G[g].append((y,f))
def run(name,filt,key):
    h=0;n=0
    for L in G.values():
        C=[(y,f) for y,f in L if filt(f)] or L
        n+=1; h+= max(C,key=lambda t:key(t[1]))[0]
    print(f"  {name:55s} {h}/{n} = {h/n:.3f}")
for k in (2,3,4,5,7,10):
    # j = latest swing with right order>=k (jr minimal among those), then fewest crossings between, then touch, then L
    run(f"j latest ojr>={k}; -cb,touch,L", lambda f,k=k: f["ojr"]>=k or f["jr"]<k and f["ojr"]>=f["jr"], lambda f:(-f["jr"],-f["cb"],f["touch"],f["L"]))
    run(f"j latest ojr>={k}; -(cb+ca),touch,L", lambda f,k=k: f["ojr"]>=k or f["jr"]<k and f["ojr"]>=f["jr"], lambda f:(-f["jr"],-f["cb"]-f["ca"],f["touch"],f["L"]))
    run(f"j latest ojr>={k}; -cb,L", lambda f,k=k: f["ojr"]>=k or f["jr"]<k and f["ojr"]>=f["jr"], lambda f:(-f["jr"],-f["cb"],f["L"]))
    run(f"j latest ojr>={k}; touch,-cb,L", lambda f,k=k: f["ojr"]>=k or f["jr"]<k and f["ojr"]>=f["jr"], lambda f:(-f["jr"],f["touch"],-f["cb"],f["L"]))
# linear score from logit, rounded weights
run("score: -1.8lcb-.6lca+.7t+1.6L+.5loi+.8loil+1.7lojr-5.2jr/60+3.1d/200", lambda f:True,
    lambda f:-1.8*np.log1p(f["cb"])-.6*np.log1p(f["ca"])+.7*f["touch"]+1.6*f["L"]/600+.5*np.log1p(f["oi"])+.8*np.log1p(f["oil"])+1.7*np.log1p(f["ojr"])-5.2*f["jr"]/60+3.1*f["dist"]/200)
