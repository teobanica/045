# defect scan: numerical complex Hadamard matrices of order N, found by minimizing sum_{i<k} |<H_i,H_k>|^2 over
# the dephased unimodular matrices, from random starting points, then polished by Newton (least squares);
# prints the histogram of the defects found.  usage: python3 scan.py N samples
import numpy as np, sys, collections
from scipy.optimize import least_squares
from defect import defect
def build(th,N):
    H=np.ones((N,N),complex); H[1:,1:]=np.exp(1j*th.reshape(N-1,N-1)); return H
def res(th,N):
    H=build(th,N); G=H@H.conj().T; iu=np.triu_indices(N,1)
    return np.concatenate([G[iu].real,G[iu].imag])
def sample(N,rng):
    th=rng.uniform(0,2*np.pi,(N-1)**2)
    for _ in range(6):
        r=least_squares(res,th,args=(N,),method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000); th=r.x
        if np.max(abs(r.fun))<1e-13: return build(th,N)
    return None
def snap(H,q=24,eps=1e-5):
    # near a singular point of the Hadamard variety the minimization converges slowly, and the numerical defect is
    # unreliable; if all phases are within eps of 24th roots of unity, replace H by the corresponding exact matrix
    ph=np.angle(H)*q/(2*np.pi); r=np.round(ph)
    if np.max(abs(ph-r))>eps*q/(2*np.pi): return H,False
    K=np.exp(2j*np.pi*r/q); N=H.shape[0]
    return (K,True) if np.allclose(K@K.conj().T,N*np.eye(N),atol=1e-9) else (H,False)
if __name__=="__main__":
    N=int(sys.argv[1]); M=int(sys.argv[2]); rng=np.random.default_rng(N)
    hist=collections.Counter(); real=collections.Counter(); cubic=collections.Counter(); found=0
    for t in range(M):
        H=sample(N,rng)
        if H is None: continue
        H,snapped=snap(H); d=defect(H,tol=1e-7 if not snapped else 1e-9); found+=1; hist[d]+=1
        if snapped and np.allclose(H.imag,0,atol=1e-9): real[d]+=1
        if snapped and np.allclose(H**3,1,atol=1e-9): cubic[d]+=1
    print("N=%d: %d complex Hadamard matrices found out of %d starts, defects:"%(N,found,M),dict(sorted(hist.items())),
          " among them real matrices:",dict(sorted(real.items()))," with cubic roots of unity:",dict(sorted(cubic.items())),flush=True)
