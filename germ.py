# N=4: the germ of f = -sum log(N |u_ij|^2) >= 0 on U_4 at the real Hadamard matrix F_2 x F_2, where the defect is 3.
# On a slice transverse to the torus orbit (dimension 9), the Hessian has rank 6 and kernel of dimension 3; after
# minimizing over the 6 nondegenerate directions we get a function g >= 0 of 3 variables z, starting in degree 4.
# The program computes the quartic form g_4(z) = lim g(tz)/t^4, finds its zero lines, and compares it with
# 8(x1^2 x2^2 + x2^2 x3^2 + x3^2 x1^2), in orthonormal coordinates along these lines.
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
N=4
H=np.kron(np.array([[1,1],[1,-1]]),np.array([[1,1],[1,-1]])).astype(complex); u0=H/2
def basis_u():  # orthonormal basis of the antihermitian matrices
    B=[]
    for i in range(N):
        E=np.zeros((N,N),complex); E[i,i]=1j; B.append(E)
        for j in range(i+1,N):
            E=np.zeros((N,N),complex); E[i,j]=1; E[j,i]=-1; B.append(E/np.sqrt(2))
            E=np.zeros((N,N),complex); E[i,j]=1j; E[j,i]=1j; B.append(E/np.sqrt(2))
    return B
B=basis_u()
vec=lambda A: np.array([np.sum(A*np.conj(E)).real for E in B])
mat=lambda v: sum(x*E for x,E in zip(v,B))
f=lambda v: -np.sum(np.log(N*np.abs(u0@expm(mat(v)))**2))
# orbit tangent space: A = u0^* (i e_jj) u0 and A = i e_jj
T=[]
for j in range(N):
    E=np.zeros((N,N),complex); E[j,j]=1j
    T.append(vec(u0.conj().T@E@u0)); T.append(vec(E))
T=np.array(T); U,s,Vh=np.linalg.svd(T); r=np.sum(s>1e-10); V=Vh[r:].T   # slice, 16 x 9
def hessian(fun,n,eps=1e-4):
    Hs=np.zeros((n,n))
    for i in range(n):
        for j in range(i,n):
            ei=np.zeros(n); ej=np.zeros(n); ei[i]=eps; ej[j]=eps
            Hs[i,j]=Hs[j,i]=(fun(ei+ej)-fun(ei-ej)-fun(-ei+ej)+fun(-ei-ej))/(4*eps*eps)
    return Hs
phi=lambda c: f(V@c)
ev,W=np.linalg.eigh(hessian(phi,V.shape[1]))
K=W[:,np.abs(ev)<1e-4]; Y=W[:,np.abs(ev)>=1e-4]
def g(z):
    c0=K@z
    r=minimize(lambda y: phi(c0+Y@y),np.zeros(Y.shape[1]),method='BFGS',options={'gtol':1e-15,'maxiter':1000})
    return r.fun
def g4(z,t=0.03):   # even part, with Richardson extrapolation removing the degree 6 term
    h=lambda t: (g(t*z)+g(-t*z))/2
    return (64*h(t)-h(2*t))/(48*t**4)
if __name__=="__main__":
    print("orbit dimension %d, slice dimension %d, Hessian eigenvalues on the slice:"%(r,V.shape[1]),np.round(ev,4))
    print("kernel dimension %d"%K.shape[1])
    rng=np.random.default_rng(0); n=K.shape[1]
    # fit the quartic form: 15 monomials in 3 variables
    import itertools
    mons=[m for m in itertools.product(range(5),repeat=n) if sum(m)==4]
    Z=rng.normal(size=(60,n)); Z/=np.linalg.norm(Z,axis=1)[:,None]
    vals=np.array([g4(z) for z in Z]); A=np.array([[np.prod(z**np.array(m)) for m in mons] for z in Z])
    coef,res,_,_=np.linalg.lstsq(A,vals,rcond=None)
    print("quartic fit residual %.1e, range of g_4 on the sphere sample [%.4f, %.4f]"%(np.max(abs(A@coef-vals)),vals.min(),vals.max()))
    q=lambda z: sum(c*np.prod(np.array(z)**np.array(m)) for c,m in zip(coef,mons))
    zeros=[]
    for _ in range(200):
        z0=rng.normal(size=n); z0/=np.linalg.norm(z0)
        rr=minimize(lambda w: q(w/np.linalg.norm(w)),z0,method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-14,'maxiter':4000})
        w=rr.x/np.linalg.norm(rr.x)
        if rr.fun<1e-4 and not any(min(np.linalg.norm(w-v),np.linalg.norm(w+v))<1e-2 for v in zeros): zeros.append(w)
    print("zero lines of g_4:",len(zeros)); 
    for w in zeros: print("   ",np.round(w,4)," g_4 = %.1e"%q(w))
    if len(zeros)==3:
        G=np.array(zeros); print("Gram matrix of the zero lines:\n",np.round(G@G.T,4))
        qx=lambda x: q(G.T@np.array(x))   # coordinates x along the 3 zero lines
        X=rng.normal(size=(200,3)); model=lambda x: 8*(x[0]**2*x[1]**2+x[1]**2*x[2]**2+x[2]**2*x[0]**2)
        print("max |g_4(x) - 8(x1^2 x2^2 + x2^2 x3^2 + x3^2 x1^2)| on 200 random points, relative: %.1e"
              %max(abs(qx(x)-model(x))/np.linalg.norm(x)**4 for x in X))
        print("so int exp(-k g_4) dz = k^{-3/4} int exp(-g_4) dz, and lambda_4 = 6/2 + 3/4 = 15/4")
