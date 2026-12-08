# collects the measurements from heat_log.txt, anneal_log.txt, long_log.txt, conference_log.txt: for each chain, the value of
# (N-1)^2 - 2 k E_k[f] averaged over k >= 10^4, minus the lower bound for a_N, with 2 standard errors in parentheses
# usage: python3 residuals.py
import re,numpy as np,collections
bound={4:1.5,6:4,7:2,8:10.5,9:8,10:32/3,12:27.5,14:24,16:52.5,18:128/3}
def parse(line):
    N=int(re.search(r"N=\s*(\d+)",line).group(1)); v=[(float(a),float(b),float(c)) for a,b,c in re.findall(r"k=(\S+): (-?[\d.]+) \+- ([\d.]+)",line)]
    w=[x for x in v if x[0]>=1e4]; return N,np.mean([x[1] for x in w]),np.sqrt(sum(x[2]**2 for x in w))/len(w)
haar=collections.defaultdict(list); loc=collections.defaultdict(list)
for f in ("anneal_log.txt","long_log.txt"):
    for l in open(f):
        if "random start" in l:
            N,m,e=parse(l)
            if f=="anneal_log.txt" and N in (7,9,10): continue   # replaced by the long runs
            haar[N].append((m,e))
names={4:("F_2xF_2",),6:("F_6",),8:("F_2xF_2xF_2",),12:("Paley",),16:("F_2^4","F_16","F_4xF_4","F_2xF_8")}
for l in open("heat_log.txt"):
    if l.startswith("N="):
        N,m,e=parse(l); nm=re.match(r"N=\s*\d+\s+(\S+)",l).group(1)
        if N in names and nm in names[N]: loc[N].append((m,e))
for l in open("conference_log.txt"):
    N,m,e=parse(l)
    if N>6: loc[N].append((m,e))
for N in sorted(bound):
    print("N=%2d bound %6.2f   random starts:"%(N,bound[N])," ".join("%.2f(%.2f)"%(m-bound[N],e) for m,e in haar[N]) or "-","  started at the matrix giving the bound:"," ".join("%.2f(%.2f)"%(m-bound[N],e) for m,e in loc[N]) or "-")
