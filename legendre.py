# two rows over U_N, all exponents k on |u_ij|^2: exact values of I(k 1_2, k 1_2) via the Legendre formula
# (Proposition 4.1): (N-1)_{kN}^2 I = (k!)^{2N} E[((1-x)^k P_k(1-2x))^N], x = |u_11|^2 ~ Beta(1,N-1),
# and the normalized growth rates N^{2N} I(k+1)/I(k) -> 1.  usage: python3 legendre.py N K
from fractions import Fraction as F
from math import comb, factorial
import sys
def poch(x,k):
    r=F(1)
    for t in range(k): r*=x+t
    return r
def colfactor(k):  # coefficients in x of (1-x)^k P_k(1-2x) = sum_m C(k,m)^2 (-x)^m (1-x)^{2k-m}
    c=[F(0)]*(2*k+1)
    for m in range(k+1):
        for s in range(2*k-m+1): c[m+s]+=comb(k,m)**2*(-1)**m*comb(2*k-m,s)*(-1)**s
    return c
def mul(a,b):
    c=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b): c[i+j]+=x*y
    return c
def I(k,N):
    q=colfactor(k); p=[F(1)]
    for _ in range(N): p=mul(p,q)
    E=sum(c*factorial(j)/poch(F(N),j) for j,c in enumerate(p))
    return E*F(factorial(k)**(2*N))/poch(F(N-1),k*N)**2
if __name__=="__main__":
    N=int(sys.argv[1]); K=int(sys.argv[2]); prev=None
    for k in range(1,K+1):
        x=I(k,N)
        if prev: print("k=%3d  N^{2N} I(k)/I(k-1) = %.10f"%(k,float(x/prev)*N**(2*N)))
        prev=x
