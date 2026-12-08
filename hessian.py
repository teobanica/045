# Hessian of F = sum log |u_ij|^2 on V_2(C^N), at the maximum points (rows x, y with |x_j|=|y_j|=1/sqrt N and
# sum x_j conj(y_j) = 0, i.e. closed polygons with N unit sides), computed by finite differences through the polar
# retraction, in an orthonormal basis of the tangent space: kernel of dimension 2N-2, eigenvalues -4N with
# multiplicity 2N-4, and -4 times the eigenvalues of D D^t, with D the differential of theta -> sum_j e^{i theta_j}
import numpy as np
from scipy.optimize import least_squares
def polar(A):
    U,s,Vh=np.linalg.svd(A,full_matrices=False); return U@Vh
def F(U): return np.sum(np.log(np.abs(U)**2))
def tangent_basis(T):
    p,N=T.shape; n=2*p*N; M=[]
    for a in range(n):
        v=np.zeros(n); v[a]=1; X=(v[:p*N]+1j*v[p*N:]).reshape(p,N); Hm=T@X.conj().T+X@T.conj().T
        M.append(np.concatenate([Hm.real.ravel(),Hm.imag.ravel()]))
    u,s,vh=np.linalg.svd(np.array(M).T); return vh[np.sum(s>1e-10):].T
def hess(T,eps=1e-4):
    p,N=T.shape; B=tangent_basis(T); d=B.shape[1]; H=np.zeros((d,d))
    def f(c):
        v=B@c; return F(polar(T+(v[:p*N]+1j*v[p*N:]).reshape(p,N)))
    for i in range(d):
        for j in range(i,d):
            ei=np.zeros(d); ej=np.zeros(d); ei[i]=eps; ej[j]=eps
            H[i,j]=H[j,i]=(f(ei+ej)-f(ei-ej)-f(-ei+ej)+f(-ei-ej))/(4*eps*eps)
    return np.linalg.eigvalsh(H)
if __name__=="__main__":
    for N in (3,4,5,6,7):
        rng=np.random.default_rng(N)
        res=lambda th: [np.sum(np.cos(np.r_[0,th])),np.sum(np.sin(np.r_[0,th]))]
        th=np.r_[0,least_squares(res,rng.uniform(0,6,N-1)).x]
        al=rng.uniform(0,6,N); T=np.array([np.exp(1j*al),np.exp(1j*(al-th))])/np.sqrt(N)
        ev=hess(T); D=np.array([-np.sin(th),np.cos(th)])
        nz=sorted(-ev[np.abs(ev)>1e-3]); pred=sorted([4*N]*(2*N-4)+list(4*np.linalg.eigvalsh(D@D.T)))
        print("N=%d: tangent dimension %d, kernel %d (expected %d), max deviation from predicted eigenvalues %.1e"
              %(N,len(ev),len(ev)-len(nz),2*N-2,np.max(np.abs(np.array(nz)-np.array(pred)))))
