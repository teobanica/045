# up to which order do the first order deformations of a complex Hadamard matrix H extend?  For a random b in the
# space from Definition 6.1, we look for c_2, ..., c_n such that the matrix K_t with entries H_ij exp(i(t b + t^2 c_2
# + ... + t^n c_n)_ij) satisfies K_t K_t^* = N + O(t^{n+1}), by solving the equations for the Taylor coefficients of
# K_t K_t^* by least squares, and we print the residuals: about 0 when the deformation extends to the order n.
# The number m(H) from Definition 7.1 is then n+1, with n being the first order where the extension fails.
# usage: python3 orders.py
import numpy as np
from scipy.optimize import least_squares
from defect import fourier,kron,conference,paley12,family_seven
def series(p,n):          # Taylor coefficients of exp(i(t p_1 + ... + t^n p_n)), entrywise
    E=[np.ones_like(p[0],dtype=complex)]
    for m in range(1,n+1): E.append(sum(j*1j*p[j-1]*E[m-j] for j in range(1,m+1))/m)
    return E
def residual(H,b,n):
    N=H.shape[0]; iu=np.triu_indices(N,1)
    def res(x):
        K=[H*e for e in series([b]+[x[i*N*N:(i+1)*N*N].reshape(N,N) for i in range(n-1)],n)]
        G=[sum(K[a]@K[m-a].conj().T for a in range(m+1)) for m in range(2,n+1)]
        return np.concatenate([np.concatenate([g[iu].real,g[iu].imag]) for g in G]+[1e-6*x])
    r=least_squares(res,np.zeros((n-1)*N*N),method='trf',xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=60)
    return np.max(abs(r.fun[:-(n-1)*N*N]))
def direction(H,rng):     # random first order deformation
    N=H.shape[0]; rows=[]
    for i in range(N):
        for l in range(i+1,N):
            R=np.zeros((N,N),complex); R[i]=H[i]*np.conj(H[l]); R[l]=-R[i]; rows.append(R.ravel())
    A=np.array(rows); L=np.vstack([A.real,A.imag]); U,s,Vh=np.linalg.svd(L); ker=Vh[int(np.sum(s>1e-8)):]
    return (rng.normal(size=len(ker))@ker).reshape(N,N)
if __name__=="__main__":
    rng=np.random.default_rng(1); F=fourier; F2=F(2); F3=F(3)
    for name,H,nmax in (("F2xF2",kron(F2,F2),2),("F2xF2xF2",kron(F2,F2,F2),2),("Paley",paley12(),2),("F3xF3",kron(F3,F3),2),
                        ("P7(a=1)",family_seven(1.0),3),("C10+i",conference(9)+1j*np.eye(10),3),("C14+i",conference(13)+1j*np.eye(14),3),
                        ("F_6",F(6),5),("F_9",F(9),5),("F_10",F(10),5),("F_12",F(12),4),("F_14",F(14),5),("F_15",F(15),5)):
        H=np.array(H,complex); b=direction(H,rng); out=[]; m=None
        for n in range(2,nmax+1):
            r=residual(H,b,n); out.append("order %d: %.1e"%(n,r))
            if r>1e-5: m=n; break
        print("%-9s N=%2d  %s   m %s"%(name,H.shape[0],"  ".join(out),"= %d"%m if m else ">= %d"%(nmax+1)),flush=True)
