# unitary Weingarten (exact, small k) and the two-row Gaussian-conditioning formula for U_n
from fractions import Fraction as F
from itertools import permutations
from math import factorial
from wg import inv

def cycles(p):
    seen=set(); c=0
    for i in range(len(p)):
        if i in seen: continue
        c+=1; j=i
        while j not in seen: seen.add(j); j=p[j]
    return c

_c={}
def WgU(k,n):
    if (k,n) not in _c:
        P=list(permutations(range(k)))
        comp=lambda s,t: tuple(s[t[i]] for i in range(k))
        invp=lambda s: tuple(sorted(range(k),key=lambda i:s[i]))
        G=[[F(n)**cycles(comp(s,invp(t))) for t in P] for s in P]
        _c[(k,n)]=(P,inv(G))
    return _c[(k,n)]

def I_wgU(a,b,n):
    # integral of prod u_ij^{a_ij} conj(u_ij)^{b_ij}
    i1=[];j1=[];i2=[];j2=[]
    for i,row in enumerate(a):
        for j,e in enumerate(row): i1+=[i]*e; j1+=[j]*e
    for i,row in enumerate(b):
        for j,e in enumerate(row): i2+=[i]*e; j2+=[j]*e
    k=len(i1)
    if k!=len(i2): return F(0)
    P,W=WgU(k,n)
    L=[x for x,s in enumerate(P) if all(i1[r]==i2[s[r]] for r in range(k))]
    R=[y for y,t in enumerate(P) if all(j1[r]==j2[t[r]] for r in range(k))]
    return sum(W[x][y] for x in L for y in R)

def poch(x,k):
    r=F(1)
    for t in range(k): r*=x+t
    return r

def col_terms(a1,a2,b1,b2):
    # column with x1^a1 x2^a2 conj(x1)^b1 conj(x2)^b2 ; complex Wick: match x's with conj's
    # returns dict (n11,n12,n21,n22)->count, C_kl = E[x_k conj x_l]
    xs=[0]*a1+[1]*a2; ys=[0]*b1+[1]*b2
    out={}
    if len(xs)!=len(ys): return out
    for s in permutations(range(len(ys))):
        key=[0,0,0,0]
        for r in range(len(xs)): key[2*xs[r]+ys[s[r]]]+=1
        out[tuple(key)]=out.get(tuple(key),0)+1
    return out

def I_twoU(a,b,n):
    # a,b: 2 x q matrices of exponents for u and conj(u)
    q=len(a[0]); poly={(0,0,0,0):F(1)}
    for j in range(q):
        t=col_terms(a[0][j],a[1][j],b[0][j],b[1][j])
        if not t: return F(0)
        new={}
        for k1,c1 in poly.items():
            for k2,c2 in t.items():
                kk=tuple(x+y for x,y in zip(k1,k2)); new[kk]=new.get(kk,0)+c1*c2
        poly=new
    # C11=C22=1-x, C12=i h (1-x), C21=i hbar (1-x); phase average kills n12!=n21
    tot=F(0)
    for (n11,n12,n21,n22),c in poly.items():
        if n12!=n21: continue
        m=n12; d=n11+n22+2*m      # power of (1-x) before |h|^2 conversion
        # (i h)^m (i hbar)^m (1-x)^{2m} = (-1)^m |h|^{2m}(1-x)^{2m} = (-1)^m x^m (1-x)^m
        e1=n11+n22+m
        tot+=c*(-1)**m*factorial(m)*poch(F(n-1),e1)/poch(F(n),m+e1)
    A=sum(a[0]);B=sum(a[1])
    if A!=sum(b[0]) or B!=sum(b[1]): return F(0)
    return tot/(poch(F(n-1),A)*poch(F(n-1),B))

if __name__=="__main__":
    tests=[([[1,0],[0,1]],[[1,0],[0,1]]),([[1,1],[0,0]],[[1,1],[0,0]]),([[1,0],[0,1]],[[0,1],[1,0]]),
           ([[2,0],[0,1]],[[1,1],[0,1]]),([[2,1],[1,0]],[[1,2],[0,1]]),([[1,1,0],[0,1,1]],[[0,1,1],[1,1,0]]),
           ([[2,0],[0,2]],[[2,0],[0,2]]),([[1,1],[1,1]],[[1,1],[1,1]]),([[2,1,0],[0,0,1]],[[1,1,1],[0,1,0]]),
           ([[1,1],[1,1]],[[2,0],[0,2]])]
    bad=0
    for n in (4,5,6,9):
        for a,b in tests:
            x=I_wgU(a,b,n); y=I_twoU(a,b,n)
            if x!=y: bad+=1; print("FAIL",n,a,b,x,y)
    print(len(tests)*4,"tests,",bad,"failures"); print(I_twoU([[1,1],[1,1]],[[1,1],[1,1]],9))
