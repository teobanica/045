# second order analysis at the real Hadamard matrices and at the conference matrices.
# (1) real H: on the defect space, the energy f = -sum log(N|u_ij|^2) starts with the quartic form
#     g_4(b) = (1/4N) sum_{i<l} ( sum_j H_ij H_lj (b_ij-b_lj)^2 )^2 ; exact form at N = 4, comparison with germ.py
# (2) zero cone of g_4 (first order deformations which extend at order 2): coranks of the Jacobian at random zeros
# (3) Metropolis for exp(-g_4) on the defect space: the chain stays bounded, so the integral of exp(-g_4) converges
# (4) conference matrices C: any first order deformation of C+i extends at order 2, by an explicit correction
# (5) for a general complex Hadamard matrix: do all the first order deformations extend to the second order?
# usage: python3 quartic.py
import numpy as np, collections
from scipy.optimize import least_squares
from defect import kron,fourier,paley12,conference,family_seven
def defect_space(H):  # real H: orthonormal basis of the solutions b, modulo b_ij = alpha_i + beta_j
    N=H.shape[0]; rows=[]
    for i in range(N):
        for l in range(i+1,N):
            R=np.zeros((N,N)); R[i]=H[i]*H[l]; R[l]=-H[i]*H[l]; rows.append(R.ravel())
    for i in range(N):
        R=np.zeros((N,N)); R[i]=1; rows.append(R.ravel())
        R=np.zeros((N,N)); R[:,i]=1; rows.append(R.ravel())
    U,s,Vh=np.linalg.svd(np.array(rows)); return Vh[np.sum(s>1e-9):]
def quads(H,b):
    N=H.shape[0]; b=b.reshape(N,N); iu=np.triu_indices(N,1); D=b[iu[0]]-b[iu[1]]; return np.sum(H[iu[0]]*H[iu[1]]*D*D,axis=1)
def g4(H,b): return np.sum(quads(H,b)**2)/(4*H.shape[0])
def four():   # N = 4, exact arithmetic: the 3 curves through K = F2 x F2, and g_4 on their tangent vectors
    from fractions import Fraction as Fr
    import itertools
    K=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]); B=[]
    for S in ((1,3),(1,2),(2,3)):      # rows and columns {2,4}, {2,3}, {3,4}
        b=np.zeros((4,4),int); b[np.ix_(S,S)]=1; B.append(b)
        assert all(np.allclose((K*np.exp(1j*t*b))@(K*np.exp(1j*t*b)).conj().T,4*np.eye(4)) for t in (0.3,1.7,2.9))
    def val(v):
        b=sum(Fr(c)*bb for c,bb in zip(v,B)); return sum(sum(K[i,j]*K[l,j]*(b[i,j]-b[l,j])**2 for j in range(4))**2 for i in range(4) for l in range(i+1,4))/16
    ok=all(val(p)==Fr(p[0]**2*p[1]**2+p[1]**2*p[2]**2+p[2]**2*p[0]**2,2) for p in itertools.product(range(-3,4),repeat=3))
    T=[]
    for i in range(4):
        R=np.zeros((4,4)); R[i]=1; T.append(R.ravel()); R=np.zeros((4,4)); R[:,i]=1; T.append(R.ravel())
    T=np.array(T); P=np.eye(16)-np.linalg.pinv(T)@T; V=np.array([P@b.ravel() for b in B])
    print("N=4: the 3 curves through K are Hadamard; g_4(x b1 + y b2 + z b3) = (x^2y^2+y^2z^2+z^2x^2)/2 on the 343 points of {-3..3}^3:",ok)
    print("     Gram matrix of b1, b2, b3 modulo the trivial solutions, in the metric of U_4:",np.round(V@V.T/4,6).tolist(),flush=True)
def compare():
    import germ
    rng=np.random.default_rng(0); H=germ.H.real; err=0
    for _ in range(12):
        z=rng.normal(size=3); z/=np.linalg.norm(z); xi=germ.u0@germ.mat(germ.V@germ.K@z); b=(xi/germ.u0).imag
        err=max(err,abs(g4(H,b.ravel())-germ.g4(z)))
    print("N=4: max difference between the closed formula and the numerical germ, on 12 random unit directions: %.1e"%err,flush=True)
def cone(name,H,M):
    H=np.real(H); N=H.shape[0]; E=defect_space(H); d=len(E); rng=np.random.default_rng(0); hist=collections.Counter(); iu=np.triu_indices(N,1)
    F=lambda z: np.concatenate([quads(H,z@E),[z@z-1]])
    def jac(z):
        b=(z@E).reshape(N,N); J=[]
        for i,l in zip(*iu):
            G=np.zeros((N,N)); G[i]=2*H[i]*H[l]*(b[i]-b[l]); G[l]=-G[i]; J.append(E@G.ravel())
        return np.array(J)
    for _ in range(M):
        z=rng.normal(size=d); z/=np.linalg.norm(z); r=least_squares(F,z,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=4000)
        if np.max(abs(r.fun))<1e-10: hist[d-int(np.sum(np.linalg.svd(jac(r.x),compute_uv=False)>1e-6))]+=1
    print("%-8s N=%2d defect %3d: zeros of g_4 found from %d random starts, by corank of the Jacobian:"%(name,N,d,M),dict(sorted(hist.items())),flush=True)
def reduced(name,H,steps):
    H=np.real(H); N=H.shape[0]; E=defect_space(H); d=len(E); rng=np.random.default_rng(0)
    z=rng.normal(size=d)*0.3; g=g4(H,z@E); eps=0.3/np.sqrt(d); acc=0; R=[]
    for t in range(steps):
        if t%3==0:   # rescaling move z -> sz
            s=np.exp(0.3*rng.normal()); g2=g*s**4
            if np.log(rng.random())<g-g2+d*np.log(s): z=z*s; g=g2
        else:
            z2=z+eps*rng.normal(size=d); g2=g4(H,z2@E)
            if np.log(rng.random())<g-g2: z=z2; g=g2; acc+=1
        if t<steps//5 and t%200==199: eps*=1.1 if acc/133>0.3 else 0.9; acc=0
        if t>=steps//5: R.append(np.sqrt(z@z))
    R=np.array(R); h=len(R)//2
    print("%-8s N=%2d defect %3d: Metropolis for exp(-g_4), |z| has mean %.2f in the first half, %.2f in the second half, maximum %.2f"%(name,N,d,R[:h].mean(),R[h:].mean(),R.max()),flush=True)
def extension(q):
    C=conference(q); N=q+1; rng=np.random.default_rng(q); w,V=np.linalg.eigh(C); P=V[:,w>0]; Q=V[:,w<0]
    M=P@rng.normal(size=(N//2,N//2))@Q.T; M=M-M.T; a=C*M      # M = C o a antisymmetric, anticommuting with C
    E=(-(M@M)-(C@(C*a*a)+(C*a*a)@C)/2)/N; np.fill_diagonal(E,0); s=-(N/2)*C*E
    def err(t,second):
        K=C*np.exp(1j*(t*a+(t*t*s if second else 0)))+1j*np.eye(N); return np.max(abs(K@K.conj().T-N*np.eye(N)))
    print("N=%2d: Gram error of C o exp(ita) + i, ratio between t = 0.02 and t = 0.01: %.2f; with the correction t^2 s: %.2f"%(N,err(.02,0)/err(.01,0),err(.02,1)/err(.01,1)),flush=True)
def second(name,H,tol=1e-8):
    # the equations for the second order correction c of a deformation tb + t^2 c are, for any pair of rows i < l,
    # sum_j h_j (c_ij - c_lj) = -(i/2) sum_j h_j (b_ij - b_lj)^2, with h_j = H_ij conj(H_lj); we test their solvability
    # on a basis of the first order deformations, in polarized form, and print the worst relative residual
    H=np.array(H,complex); N=H.shape[0]; pairs=[(i,l) for i in range(N) for l in range(i+1,N)]; rows=[]
    for i,l in pairs:
        R=np.zeros((N,N),complex); R[i]=H[i]*np.conj(H[l]); R[l]=-R[i]; rows.append(R.ravel())
    A=np.array(rows); L=np.vstack([A.real,A.imag]); U,s,Vh=np.linalg.svd(L); r=int(np.sum(s>tol)); ker=Vh[r:].reshape(-1,N,N); Ur=U[:,:r]; worst=0
    for u in range(len(ker)):
        for v in range(u,len(ker)):
            y=-0.5j*np.array([np.sum(H[i]*np.conj(H[l])*(ker[u][i]-ker[u][l])*(ker[v][i]-ker[v][l])) for i,l in pairs]); y=np.concatenate([y.real,y.imag])
            if np.linalg.norm(y)>1e-12: worst=max(worst,np.linalg.norm(y-Ur@(Ur.T@y))/np.linalg.norm(y))
    print("%-10s N=%2d defect %3d: second order, worst relative residual %.1e, %s"%(name,N,N*N-r-2*N+1,worst,"all the first order deformations extend" if worst<1e-7 else "obstructed"),flush=True)
if __name__=="__main__":
    F2=fourier(2); S4=kron(F2,F2); S8=kron(F2,F2,F2); S16=kron(F2,F2,F2,F2)
    four(); compare()
    cone("F2xF2",S4,200); cone("F2^3",S8,300)
    reduced("F2xF2",S4,400000); reduced("F2^3",S8,600000); reduced("Paley",paley12(),600000); reduced("F2^4",S16,600000)
    for q in (5,9,13,17): extension(q)
    for N in (4,6,8,9,10,12,14,15,16): second("F_%d"%N,fourier(N))
    F3=fourier(3); F4=fourier(4)
    for name,H in (("F2xF2",S4),("F2xF4",kron(F2,F4)),("F2^3",S8),("F3xF3",kron(F3,F3)),("F2xF2xF3",kron(F2,F2,F3)),("Paley",paley12())): second(name,H)
    for q in (5,9,13): second("C%d+i"%(q+1),conference(q)+1j*np.eye(q+1))
    for n in range(6): second("P7(w^%d)"%n,family_seven(np.exp(1j*np.pi*n/3)))
    for t in (0.3,1.7): second("P7(e^%.1fi)"%t,family_seven(np.exp(1j*t)))
