# exact computations at N = 7, for the 1-parameter family H(a) from [pet], in integer and rational arithmetic:
# H(a)_ij = w^E_ij a^T_ij, with w = exp(i pi/3), the blocks on the rows and columns {2,3} and {4,5} carrying a and 1/a.
# (1) at the 6 phases a = w^n the defect is 3, and any first order deformation extends to the second order
# (2) with a = (1+i sqrt(3) t)/(1-i sqrt(3) t), the rank of the 42 x 36 defect system is at most 34 for any t, and it
#     is 34 unless t(t^2-1)(9t^2-1) = 0; together with (1), the defect is 3 when a^6 = 1, and 2 otherwise
# usage: python3 seven.py
from fractions import Fraction as Fr
from itertools import combinations, combinations_with_replacement
E=[[0,0,0,0,0,0,0],[0,1,4,5,3,3,1],[0,4,1,3,5,3,1],[0,5,3,1,4,1,3],[0,3,5,4,1,1,3],[0,3,3,1,1,4,5],[0,1,1,3,3,5,4]]
T=[[int(i in (1,2) and j in (1,2))-int(i in (3,4) and j in (3,4)) for j in range(7)] for i in range(7)]
pairs=list(combinations(range(7),2)); unknowns=[(r,j) for r in range(1,7) for j in range(1,7)]
cos2=(2,1,-1,-2,-1,1); sin2=(0,1,1,0,-1,-1)     # 2 cos(n pi/3) and 2 sin(n pi/3)/sqrt(3)
def weights(t=None,power=0):
    # for each pair of rows, the 7 numbers 2 Re(h_j) and the 7 numbers 2 Im(h_j)/sqrt(3), where h_j = H_ij conj(H_lj);
    # with t given these are multiplied by 1+3t^2, and with power = n we take a = w^n
    out=[]
    for i,l in pairs:
        if t is None:
            n=[(E[i][j]-E[l][j]+power*(T[i][j]-T[l][j]))%6 for j in range(7)]; out.append(([cos2[x] for x in n],[sin2[x] for x in n]))
        else:
            re=[]; im=[]
            for j in range(7):
                n=(E[i][j]-E[l][j])%6; e=T[i][j]-T[l][j]; c,s=cos2[n],sin2[n]
                re.append(c*(1-3*t*t)-6*e*s*t if e else c*(1+3*t*t)); im.append(s*(1-3*t*t)+2*e*c*t if e else s*(1+3*t*t))
            out.append((re,im))
    return out
def matrix(data):
    return [[((r==i)-(r==l))*w[j] for r,j in unknowns] for (i,l),pair in zip(pairs,data) for w in pair]
def rank(M):      # fraction-free elimination over the integers
    M=[row[:] for row in M]; r=0; rows=len(M); cols=len(M[0]); prev=1; pivots=[]
    for c in range(cols):
        p=next((i for i in range(r,rows) if M[i][c]!=0),None)
        if p is None: continue
        M[r],M[p]=M[p],M[r]
        for i in range(r+1,rows):
            for j in range(c+1,cols): M[i][j]=(M[i][j]*M[r][c]-M[i][c]*M[r][j])//prev
            M[i][c]=0
        prev=M[r][c]; pivots.append(c); r+=1
        if r==rows: break
    return r,pivots
def det(M):       # Bareiss
    M=[row[:] for row in M]; n=len(M); prev=1; sign=1
    for k in range(n-1):
        p=next((i for i in range(k,n) if M[i][k]!=0),None)
        if p is None: return 0
        if p!=k: M[k],M[p]=M[p],M[k]; sign=-sign
        for i in range(k+1,n):
            for j in range(k+1,n): M[i][j]=(M[i][j]*M[k][k]-M[i][k]*M[k][j])//prev
        prev=M[k][k]
    return sign*M[n-1][n-1]
def kernel(M):    # rational basis of the kernel
    M=[[Fr(x) for x in row] for row in M]; rows=len(M); cols=len(M[0]); r=0; piv=[]
    for c in range(cols):
        p=next((i for i in range(r,rows) if M[i][c]!=0),None)
        if p is None: continue
        M[r],M[p]=M[p],M[r]; M[r]=[x/M[r][c] for x in M[r]]
        for i in range(rows):
            if i!=r and M[i][c]!=0: M[i]=[x-M[i][c]*y for x,y in zip(M[i],M[r])]
        piv.append(c); r+=1
    free=[c for c in range(cols) if c not in piv]; basis=[]
    for f in free:
        v=[Fr(0)]*cols; v[f]=Fr(1)
        for i,c in enumerate(piv): v[c]=-M[i][f]
        m=1
        for x in v: m=m*x.denominator//__import__('math').gcd(m,x.denominator)
        basis.append([int(x*m) for x in v])
    return basis
def embed(v):
    b=[[0]*7 for _ in range(7)]
    for (r,j),x in zip(unknowns,v): b[r][j]=x
    return b
def special():
    for n in range(6):
        data=weights(power=n); L=matrix(data); r,_=rank(L); ker=[embed(v) for v in kernel(L)]; aug=[row[:] for row in L]
        for X,Y in combinations_with_replacement(ker,2):   # right hand sides for 2 sqrt(3) times the second order correction
            k=0
            for (i,l),(c,s) in zip(pairs,data):
                h=[(X[i][j]-X[l][j])*(Y[i][j]-Y[l][j]) for j in range(7)]
                aug[k].append(3*sum(a*b for a,b in zip(s,h))); aug[k+1].append(-sum(a*b for a,b in zip(c,h))); k+=2
        print("a = w^%d: rank %d, defect %d, rank with the 6 second order right hand sides %d"%(n,r,36-r,rank(aug)[0]),flush=True)
def polmul(p,q):
    r=[Fr(0)]*(len(p)+len(q)-1)
    for i,a in enumerate(p):
        for j,b in enumerate(q): r[i+j]+=a*b
    return r
def trim(p):
    while p and p[-1]==0: p=p[:-1]
    return p
def polmod(p,q):
    p=p[:]
    while len(p)>=len(q):
        c=p[-1]/q[-1]
        for i in range(len(q)): p[len(p)-len(q)+i]-=c*q[i]
        p=trim(p)
        if not p: break
    return p
def polgcd(p,q):
    while q: p,q=q,polmod(p,q)
    return [x/p[-1] for x in p]
def interpolate(xs,ys):   # Newton interpolation, coefficients in increasing degree
    n=len(xs); c=[Fr(y) for y in ys]
    for k in range(1,n):
        for i in range(n-1,k-1,-1): c[i]=(c[i]-c[i-1])/(xs[i]-xs[i-k])
    p=[c[n-1]]
    for k in range(n-2,-1,-1): p=polmul(p,[Fr(-xs[k]),Fr(1)]); p[0]+=c[k]
    return trim(p)
def circle():
    ts=list(range(2,82)); ranks=[rank(matrix(weights(t)))[0] for t in ts]
    print("rank at t = 2,...,81: maximum %d, minimum %d; the 35 x 35 minors have degree at most 70, so the rank is at most 34 for any t"%(max(ranks),min(ranks)),flush=True)
    minors=[]
    for order in (1,-1):   # 2 nonzero 34 x 34 minors, chosen at t = 2
        rows=list(range(42))[::order]; cols=list(range(36))[::order]; S=matrix(weights(2))
        _,pc=rank([[S[i][j] for j in cols] for i in rows]); cc=[cols[j] for j in pc]
        _,pr=rank([[S[i][j] for i in rows] for j in cc]); rr=[rows[i] for i in pr]
        xs=list(range(-40,41)); ys=[]
        for t in xs:
            M=matrix(weights(t)); ys.append(det([[M[i][j] for j in cc] for i in rr]))
        minors.append(interpolate(xs,ys))
    g=polgcd(minors[0],minors[1])
    dg=[i*g[i] for i in range(1,len(g))]; sq=polgcd(g,dg) if len(g)>1 else [Fr(1)]
    q=g[:]; quo=[]                                 # squarefree part g / gcd(g,g')
    while len(q)>=len(sq):
        c=q[-1]/sq[-1]; quo.insert(0,c)
        for i in range(len(sq)): q[len(q)-len(sq)+i]-=c*sq[i]
        q=q[:-1]
    quo=[x/quo[-1] for x in quo]
    expected=[Fr(1)]
    for f in ([0,1],[-1,0,1],[Fr(-1,9),0,1],[Fr(1,3),0,1]): expected=polmul(expected,[Fr(x) for x in f])
    print("degrees of the 2 minors: %d, %d; squarefree part of their gcd equals t(t^2-1)(t^2-1/9)(t^2+1/3): %s"%(len(minors[0])-1,len(minors[1])-1,quo==expected),flush=True)
    print("so the defect is 2 unless t = 0, 1, -1, 1/3, -1/3 or infinity, that is, unless a^6 = 1, where it is 3")
if __name__=="__main__":
    special(); circle()
