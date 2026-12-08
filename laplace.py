# two rows over U_N: Laplace asymptotics of I(k 1_2, k 1_2) ~ C_N N^{-2Nk} k^{-(N-1)} (Theorem 5.4), with
# C_N = 2^{N-1} pi^N (N-1)! (N-2)! N^{3-2N} p_N(0), p_N(0) = (1/2pi) int_0^infty J_0(r)^N r dr the density at 0 of the
# planar random walk with N unit steps; compared with the exact values from legendre.py, extrapolated in 1/k.
# Also N=2 (exact formula, k^{-1/2}), N=4 (logarithmic growth of k^3 4^{8k} I, Theorem 5.5), and the
# normalized densities pi N p_N(0), which tend to 1 (Theorem 5.6).
import math, numpy as np
from fractions import Fraction as F
from scipy.special import j0
from scipy.integrate import quad
from legendre import I
def pN0(N,R=6000.0):
    edges=np.arange(0,R+1e-9,np.pi)
    s=sum(quad(lambda r: j0(r)**N*r,a,b,limit=200)[0] for a,b in zip(edges[:-1],edges[1:]))
    if N%2==0:   # tail, J_0(r)^N r ~ (2/(pi r))^{N/2} r <cos^N>
        s+=math.comb(N,N//2)/2**N*(2/math.pi)**(N/2)*R**(2-N/2)/(N/2-2)
    return s/(2*math.pi)
def CN(N):
    p=1/(math.pi**2*math.sqrt(3)) if N==3 else pN0(N)
    return 2**(N-1)*math.pi**N*math.factorial(N-1)*math.factorial(N-2)*N**(3-2*N)*p
def scaled(k,N): return float(I(k,N)*F(N)**(2*N*k))*k**(N-1)
def scaled_quad(k,N,M=400000):
    # the same quantity k^(N-1) N^(2Nk) I(k 1_2, k 1_2), for k big, by numerical quadrature in Proposition 4.1,
    # in the angle theta given by |t| = sin(theta/2), the Legendre polynomial being computed by its recurrence
    tmax=min(math.pi,14/math.sqrt(k*N)); th=(np.arange(M)+0.5)*tmax/M; c=np.cos(th); p0=np.ones(M); p1=c.copy()
    for n in range(1,k): p0,p1=p1,((2*n+1)*c*p1-n*p0)/(n+1)
    h=np.cos(th/2); E=np.sum((N-1)*h**(2*(N-2))*(h**(2*k)*p1)**N*np.sin(th/2)*h)*tmax/M
    return E*math.exp(2*N*math.lgamma(k+1)-2*(math.lgamma(k*N+N-1)-math.lgamma(N-1))+2*N*k*math.log(N)+(N-1)*math.log(k))
if __name__=="__main__":
    print("pi N p_N(0), N = 3, 5, ..., 20:  %.3f"%(3*math.pi/(math.pi**2*math.sqrt(3)))," ".join("%.3f"%(math.pi*N*pN0(N,R=3000.)) for N in range(5,21)),flush=True)
    print("N=3: p_3(0) = 1/(pi^2 sqrt3), C_3 = 8pi/(27 sqrt3) = %.8f"%(8*math.pi/(27*math.sqrt(3))))
    for N,ks in ((3,(80,160,320,640)),(5,(80,160,320)),(6,(80,160,320)),(7,(40,80,160)),(8,(40,80,160))):
        v=[scaled(k,N) for k in ks]
        print("N=%d  C_N = %.6f   k^{N-1} N^{2Nk} I at k=%s: %s   Richardson: %.6f"%(N,CN(N),ks,
              " ".join("%.6f"%x for x in v),2*v[-1]-v[-2]),flush=True)
    for k in (10,40,160):
        x=float(I(k,2)); ex=math.factorial(2*k)**2/math.factorial(4*k+1)
        print("N=2, k=%d: I = %.6e, ((2k)!)^2/(4k+1)! = %.6e, ratio to sqrt(2pi)/4 16^-k k^-1/2: %.6f"%(k,x,ex,x/(math.sqrt(2*math.pi)/4*16.0**-k*k**-0.5)))
    v=[scaled(k,4) for k in (80,160,320,640)]
    print("N=4: k^3 4^{8k} I at k=80,...,640:"," ".join("%.6f"%x for x in v),
          "  increments per doubling:"," ".join("%.4f"%(b-a) for a,b in zip(v,v[1:])),"  (9pi/256) log2 = %.4f"%(9*math.pi/256*math.log(2)))
    print("numerical quadrature of Proposition 4.1:")
    for N,k0 in ((3,640),(5,320),(6,320),(7,160),(8,160)):
        v=[scaled_quad(k,N) for k in (k0,2560,5120)]
        print("N=%d  k=%d: %.6f (exact: %.6f)   k=2560, 5120: %.6f %.6f   Richardson: %.6f"%(N,k0,v[0],scaled(k0,N),v[1],v[2],2*v[2]-v[1]),flush=True)
    v=[scaled_quad(k,4) for k in (640,1280,2560,5120)]
    print("N=4: k^3 4^{8k} I at k=640,...,5120:"," ".join("%.6f"%x for x in v),"  increments per doubling:"," ".join("%.6f"%(b-a) for a,b in zip(v,v[1:])))
