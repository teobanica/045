# the 2x2 integrals over U_N, I_e(a,b,c,d) = int |u11|^{2a}|u12|^{2c}|u21|^{2b}|u22|^{2d}(u11 conj(u12) conj(u21) u22)^e du,
# as balanced 4F3 and very-well-poised 7F6 series (Theorems 3.2 and 3.3), checked in exact arithmetic against the
# two-row formula (unitary.py); also the constant eps_e, the Jacobi connection coefficients used in the proof,
# and the example of Theorem 3.4
from fractions import Fraction as F
from math import factorial
from unitary import I_twoU, poch
def I(a,b,c,d,e,N):
    return I_twoU([[a+e,c],[b,d+e]],[[a,c+e],[b+e,d]],N)
def eps(e,N): return F((-1)**e*factorial(e)**3)/(poch(F(N-1),e)*poch(F(N),2*e))
def F43(n1,n2,n3,n4,d1,d2,d3,K):
    return sum(poch(n1,k)*poch(n2,k)*poch(n3,k)*poch(n4,k)/(poch(d1,k)*poch(d2,k)*poch(d3,k)*poch(1,k)) for k in range(K+1))
def I_4F3(a,b,c,d,e,N):
    h=1+e; M=N-1+e; S=a+b+c+d
    P=poch(h,b)*poch(h,d)*poch(h,a+c)*poch(M+b,c)*poch(M+d,a)/(poch(M,a+c)*poch(M+h,S))
    return eps(e,N)*P*F43(-a,-c,M+b+d,M-h,M+b,M+d,1-h-a-c,min(a,c))
def W76(al,p,xs,K):  # very-well-poised 7F6(al; p, -x...), as a limit when al=0
    tot=F(0)
    for k in range(K+1):
        lead=(poch(al,k)*(al+2*k)/al) if al!=0 else (F(1) if k==0 else 2*poch(1,k))
        t=lead*poch(p,k)/(poch(1+al-p,k)*poch(1,k))
        for x in xs: t*=poch(-x,k)/poch(1+al+x,k)
        tot+=t
    return tot
def I_7F6(a,b,c,d,e,N):
    h=1+e; M=N-1+e; S=a+b+c+d; P=F(1)
    for x in (a,b,c,d): P*=poch(h,x)/poch(M,x)
    P*=poch(M,a+d)*poch(M,b+c)/poch(M+h,S)
    return eps(e,N)*P*W76(F(M-1),F(M-h),(a,b,c,d),min(a,b,c,d))
def F21(n,b,c):
    return [poch(-n,m)*poch(b,m)/(poch(c,m)*poch(1,m)) for m in range(n+1)]
def beta_E(co,h,B): return sum(x*poch(h,m)/poch(h+B,m) for m,x in enumerate(co))
def mul(p,q):
    r=[F(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q): r[i+j]+=x*y
    return r
def connection_check(a,b,c,d,e,N):
    h=F(1+e); M=N-1+e; B=M+b+d; K=h+B-1; ok=True
    Jab=F21(a,b+h,h); Jcd=F21(c,d+h,h)
    def A(a,b,j):
        A0=poch(B-b,a)/poch(h+B,a)
        return A0*(-1)**j*poch(-a,j)*poch(b+h,j)*poch(B,j)/(poch(h,j)*poch(B-b,j)*poch(h+B+a,j))
    norm=lambda j: poch(1,j)*poch(B,j)/(poch(h,j)*poch(K,j))*K/(K+2*j)
    for j in range(max(a,c)+1):
        R=F21(j,j+K,h)
        if j<=a: ok&= beta_E(mul(Jab,R),h,B)==A(a,b,j)
        if j<=c: ok&= beta_E(mul(Jcd,R),h,B)==A(c,d,j)
        ok&= beta_E(mul(R,R),h,B)==norm(j)
    return ok
if __name__=="__main__":
    cnt=bad=cbad=0
    for e in range(4):
        for N in (2,3,4,5,7,10):
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        for d in range(3):
                            x=I(a,b,c,d,e,N); cnt+=1
                            if x!=I_4F3(a,b,c,d,e,N) or x!=I_7F6(a,b,c,d,e,N): bad+=1
                            if N>2 and not connection_check(a,b,c,d,e,N): cbad+=1
    print(cnt,"cases: 4F3 and 7F6:",bad,"failures; connection coefficients:",cbad,"failures")
    print("example of Theorem 3.4:",all(I(1,1,1,1,0,N)==F(N*N+N+2,N*N*(N-1)*(N+1)*(N+2)*(N+3)) for N in range(2,12)))
