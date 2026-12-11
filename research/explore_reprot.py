# Does the kinds 4-11 reporting rule improve if the pivots / touches are measured against the original vs rotated lines? and with exp-231 apex rule using our pairs
import os, sys, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
C=collections.Counter()
for w in windows():
    mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    f2=[p for p in w["patterns"] if 4<=p["kind"]<=11]; m2=[p for p in mine if 4<=p["kind"]<=11]
    fr=[p for p in w["patterns"] if p["kind"]==2]; fs=[p for p in w["patterns"] if p["kind"]==3]
    mr=[p for p in mine if p["kind"]==2]; ms=[p for p in mine if p["kind"]==3]
    same=lambda a,b: abs(a["x1"]-b["x1"])<=6 and abs(a["y2"]-b["y2"])<=8
    both_lines=bool(mr and ms and fr and fs and any(same(mr[0],q) for q in fr) and any(same(ms[0],q) for q in fs))
    key=("both lines match" if both_lines else "lines differ")
    C[key,"n"]+=1; C[key,"presence ok"]+= bool(f2)==bool(m2)
    if bool(f2)!=bool(m2): C[key,"finviz has" if f2 else "we have"]+=1
for k in sorted(C): print(k,C[k])
print("--- 'both lines match' but only Finviz has a kinds 4-11 pattern")
D=collections.Counter()
for w in windows():
    mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    f2=[p for p in w["patterns"] if 4<=p["kind"]<=11]; m2=[p for p in mine if 4<=p["kind"]<=11]
    fr=[p for p in w["patterns"] if p["kind"]==2]; fs=[p for p in w["patterns"] if p["kind"]==3]
    mr=[p for p in mine if p["kind"]==2]; ms=[p for p in mine if p["kind"]==3]
    same=lambda a,b: abs(a["x1"]-b["x1"])<=6 and abs(a["y2"]-b["y2"])<=8
    if not (mr and ms and fr and fs): continue
    qr=[q for q in fr if same(mr[0],q)]; qs=[q for q in fs if same(ms[0],q)]
    if not (qr and qs) or not f2 or m2: continue
    p=f2[0]; uses=(p["x1"],p["y1"])==(qr[0]["x1"],qr[0]["y1"]) and (p["x3"],p["y3"])==(qs[0]["x1"],qs[0]["y1"])
    D["pattern uses the matched lines" if uses else "pattern uses other lines"]+=1
    if uses:
        k=fp._classify(mr[0],ms[0]); D["our classify None" if k is None else "our classify ok -> reporting rule says no"]+=1
        D["exact both (+-1)"]+= abs(mr[0]["y2"]-qr[0]["y2"])<=1 and abs(ms[0]["y2"]-qs[0]["y2"])<=1 and mr[0]["x1"]==qr[0]["x1"] and ms[0]["x1"]==qs[0]["x1"]
print(dict(D))
