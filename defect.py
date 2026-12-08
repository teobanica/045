# the defect of a complex Hadamard matrix H: dimension of the space of real matrices b with
# sum_j H_ij conj(H_kj) (b_ij - b_kj) = 0 for all i<k, minus 2N-1; this space is the kernel of the Hessian of
# F = sum log |u_ij|^2 on U_N at u = H/sqrt N (Proposition 6.1). Values for Fourier matrices of finite abelian
# groups (formula sum_g N/ord(g) - 2N + 1), real Hadamard matrices (formula (N-1)(N-2)/2), the family F_4^q,
# the Fourier family, the Dita matrix and the Tao matrix at N=6.
import numpy as np, itertools, math
def defect(H,tol=1e-8):
    N=H.shape[0]; rows=[]
    for i in range(N):
        for k in range(i+1,N):
            c=H[i]*np.conj(H[k]); r=np.zeros((N,N),complex)
            r[i]=c; r[k]=-c
            rows.append(r.real.ravel()); rows.append(r.imag.ravel())
    s=np.linalg.svd(np.array(rows),compute_uv=False)
    rank=int(np.sum(s>tol*s[0]))
    return N*N-rank-(2*N-1)
def fourier(N):
    w=np.exp(2j*np.pi/N); return np.array([[w**(i*j) for j in range(N)] for i in range(N)])
def kron(*Ms):
    R=np.array([[1.0+0j]])
    for M in Ms: R=np.kron(R,M)
    return R
def group_formula(orders):  # G = product of cyclic groups of the given orders
    N=math.prod(orders); tot=0
    for g in itertools.product(*[range(n) for n in orders]):
        o=1
        for x,n in zip(g,orders): o=math.lcm(o,n//math.gcd(x,n))
        tot+=N//o
    return tot-2*N+1
def fourier_family(a,b):  # F_6^(2)(a,b)
    F=fourier(6); R=np.zeros((6,6))
    R[1,1]=a;R[1,2]=b;R[1,4]=a;R[1,5]=b;R[3,1]=a;R[3,2]=b;R[3,4]=a;R[3,5]=b;R[5,1]=a;R[5,2]=b;R[5,4]=a;R[5,5]=b
    return F*np.exp(1j*R)
def dita():  # the matrix D_6
    i=1j
    return np.array([[1,1,1,1,1,1],[1,-1,i,-i,-i,i],[1,i,-1,i,-i,-i],[1,-i,i,-1,i,-i],[1,-i,-i,i,-1,i],[1,i,-i,-i,i,-1]],complex)
def tao():
    w=np.exp(2j*np.pi/3); W=w*w
    return np.array([[1,1,1,1,1,1],[1,1,w,w,W,W],[1,w,1,W,W,w],[1,w,W,1,w,W],[1,W,W,w,1,w],[1,W,w,W,w,1]])
def paley12():  # real Hadamard matrix of order 12, Paley type I
    q=11; chi=lambda x: 0 if x%q==0 else (1 if pow(x,(q-1)//2,q)==1 else -1)
    Q=np.array([[chi(i-j) for j in range(q)] for i in range(q)])
    S=np.zeros((12,12)); S[0,1:]=1; S[1:,0]=-1; S[1:,1:]=Q
    return S+np.eye(12)
def family_seven(a):  # the 1-parameter family of order 7 from [pet], with a on the unit circle
    w=np.exp(2j*np.pi/6); b=np.conj(a)
    return np.array([[1,1,1,1,1,1,1],[1,a*w,a*w**4,w**5,w**3,w**3,w],[1,a*w**4,a*w,w**3,w**5,w**3,w],[1,w**5,w**3,b*w,b*w**4,w,w**3],
                     [1,w**3,w**5,b*w**4,b*w,w,w**3],[1,w**3,w**3,w,w,w**4,w**5],[1,w,w,w**3,w**3,w**5,w**4]])
def conference(q):  # symmetric conference matrix C of order q+1 (Paley), q = 1 mod 4 prime, or q = 9
    if q==9:      # the field with 9 elements, F_3[x]/(x^2+1)
        els=[(a,b) for a in range(3) for b in range(3)]; mul=lambda p,r: ((p[0]*r[0]-p[1]*r[1])%3,(p[0]*r[1]+p[1]*r[0])%3)
        sq={mul(e,e) for e in els if e!=(0,0)}; chi=lambda e: 0 if e==(0,0) else (1 if e in sq else -1)
        Q=np.array([[chi(((a[0]-b[0])%3,(a[1]-b[1])%3)) for b in els] for a in els])
    else: Q=np.array([[0 if i==j else (1 if pow((i-j)%q,(q-1)//2,q)==1 else -1) for j in range(q)] for i in range(q)])
    C=np.zeros((q+1,q+1)); C[0,1:]=1; C[1:,0]=1; C[1:,1:]=Q; return C
def is_hadamard(H): return np.allclose(H@H.conj().T,H.shape[0]*np.eye(H.shape[0]),atol=1e-9) and np.allclose(abs(H),1)
if __name__=="__main__":
    print("Fourier matrices F_N: defect, formula sum gcd(k,N) - 2N + 1")
    for N in range(2,17):
        print("  N=%2d  %3d  %3d"%(N,defect(fourier(N)),sum(math.gcd(k,N) for k in range(N))-2*N+1))
    F2=fourier(2); F3=fourier(3)
    for name,H,orders in [("F2xF2",kron(F2,F2),(2,2)),("F2xF2xF2",kron(F2,F2,F2),(2,2,2)),("F2^4",kron(F2,F2,F2,F2),(2,2,2,2)),
                          ("F3xF3",kron(F3,F3),(3,3)),("F2xF4",kron(F2,fourier(4)),(2,4)),("F2xF2xF3",kron(F2,F2,F3),(2,2,3))]:
        N=H.shape[0]; print("%-9s N=%2d defect %3d, group formula %3d"%(name,N,defect(H),group_formula(orders)))
    H12=paley12(); assert is_hadamard(H12)
    print("real Hadamard N=12 (Paley): defect %d, formula (N-1)(N-2)/2 = %d"%(defect(H12),11*10//2))
    print("real Hadamard N=8, 16 (Sylvester): defects %d, %d, formula %d, %d"%(defect(kron(F2,F2,F2)),defect(kron(F2,F2,F2,F2)),21,105))
    fq=lambda q: np.array([[1,1,1,1],[1,q,-1,-q],[1,-1,1,-1],[1,-q,-1,q]])
    print("F_4^q: defects at q = e^{it}, t = 0.3, 1.1, 2.0:",[defect(fq(np.exp(1j*t))) for t in (0.3,1.1,2.0)],
          " at the real points q = 1, -1:",[defect(fq(1)),defect(fq(-1))])
    rng=np.random.default_rng(0)
    print("N=6: Fourier family at random (a,b):",[defect(fourier_family(*rng.uniform(0,6,2))) for _ in range(5)],
          " transposed:",[defect(fourier_family(*rng.uniform(0,6,2)).T) for _ in range(3)])
    assert is_hadamard(dita()) and is_hadamard(tao())
    print("N=6: Dita matrix D_6:",defect(dita()),"  Tao matrix:",defect(tao()))
    ts=(0.3,1.1,2.0,2.5); ws=[np.exp(1j*np.pi*n/3) for n in range(6)]; assert all(is_hadamard(family_seven(a)) for a in ws+[np.exp(1j*t) for t in ts])
    print("N=7: 1-parameter family at a = e^{it}, t = 0.3, 1.1, 2.0, 2.5:",[defect(family_seven(np.exp(1j*t))) for t in ts],
          " at the 6 phases a^6 = 1:",[defect(family_seven(a)) for a in ws],"  (exact computation: seven.py)")
    for q in (5,9,13,17,29):
        C=conference(q); N=q+1; H=C+1j*np.eye(N); assert np.allclose(C,C.T) and np.allclose(C@C,q*np.eye(N)) and is_hadamard(H)
        print("conference matrix C of order N=%2d: defect of C+i is %3d, formula (N-2)^2/4 = %3d"%(N,defect(H),(N-2)**2//4))
    # Dita deformations of F_3 x F_5, with entries (F_3)_ij (F_5)_ab Q_ib: after dephasing, a torus of dimension 8
    rng=np.random.default_rng(5); out=[]
    for trial in range(5):
        Q=np.exp(2j*np.pi*rng.random((3,5))); H=np.einsum('ij,ab,ib->iajb',fourier(3),fourier(5),Q).reshape(15,15)
        assert is_hadamard(H); out.append(defect(H))
    print("N=15: Dita deformations of F_3 x F_5 at random parameters:",out,"  F_15:",defect(fourier(15)))
