import collections
from hz_common import windows
C=collections.Counter()
for w in windows():
    pats=[q for q in w["patterns"] if 4<=q["kind"]<=11]
    used={(q["x1"],q["y1"],q["y2"]) for q in pats}|{(q["x3"],q["y3"],q["y4"]) for q in pats}
    hs={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"]>=12}
    for kind in (2,3):
        L=sorted([p for p in w["patterns"] if p["kind"]==kind],key=lambda p:-p["strength"])
        other=[p for p in w["patterns"] if p["kind"]==5-kind]
        if len(L)==2:
            for r,p in enumerate(L):
                C[("two",r,"in4-11")]+=(p["x1"],p["y1"],p["y2"]) in used; C[("two",r,"flat")]+=p["y1"]==p["y2"]; C[("two",r,"n")]+=1
            C["two_other_kind_present"]+=bool(other)
            C["two_flat_and_sloped"]+=(L[0]["y1"]==L[0]["y2"])!=(L[1]["y1"]==L[1]["y2"])
        elif len(L)==1:
            p=L[0]; C[("one","in4-11")]+=(p["x1"],p["y1"],p["y2"]) in used; C[("one","flat")]+=p["y1"]==p["y2"]; C[("one","n")]+=1
            C["one_other_kind_present"]+=bool(other)
for k,v in sorted(C.items(),key=str): print(k,v)
