import collections, numpy as np
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
rows=[]
for w in windows():
    for d in identified_pairs(w):
        i,j,top,s=d["i"],d["j"],d["top"],d["body"]; oi=order(s,i,top)
        if min(oi)<10: rows.append((i,oi[0],oi[1],j,d["a_src"]))
print(len(rows))
print("i<10:",sum(r[0]<10 for r in rows),"left<10 & i>=10:",sum(r[1]<10 and r[0]>=10 for r in rows),"right<10:",sum(r[2]<10 for r in rows))
print("max(l,r)>=20:",sum(max(r[1],r[2])>=20 for r in rows), " both>=5:",sum(min(r[1],r[2])>=5 for r in rows))
for r in rows[:40]: print(r)
