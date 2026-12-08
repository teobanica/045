# U_N, three rows: numerical check of the multiplier formula (Theorem 1.4) at p=3, by cubature over the 3 complex multipliers
import numpy as np
from itertools import permutations
from unitary import I_wgU

def perm_moment(xs,ys,C):
    if len(xs)!=len(ys): return 0
    tot=0
    for s in permutations(range(len(ys))):
        t=1
        for r in range(len(xs)): t=t*C[xs[r]][ys[s[r]]]
        tot=tot+t
    return tot

def poch(x,k):
    r=1
    for t in range(k): r*=x+t
    return r

def I_threeU(a,b,n,NR=22,NP=10):
    x,w=np.polynomial.legendre.leggauss(NR)
    th=(x+1)*np.pi/4; wt=w*np.pi/4            # theta in (0,pi/2), r=tan theta
    r=np.tan(th); wr=wt/np.cos(th)**2*r       # r dr
    ph=np.arange(NP)*2*np.pi/NP; wp=np.full(NP,2*np.pi/NP)
    num=0; den=0
    for i0 in range(NR):
      R=np.stack(np.meshgrid(r[i0:i0+1],r,r,ph,ph,ph,indexing='ij'),0)
      W=np.einsum('a,b,c,d,e,f->abcdef',wr[i0:i0+1],wr,wr,wp,wp,wp)
      h12=R[0]*np.exp(1j*R[3]); h13=R[1]*np.exp(1j*R[4]); h23=R[2]*np.exp(1j*R[5])
      M=np.zeros(h12.shape+(3,3),complex)
      M[...,0,0]=M[...,1,1]=M[...,2,2]=1
      M[...,0,1]=-1j*h12; M[...,1,0]=-1j*np.conj(h12)
      M[...,0,2]=-1j*h13; M[...,2,0]=-1j*np.conj(h13)
      M[...,1,2]=-1j*h23; M[...,2,1]=-1j*np.conj(h23)
      det=np.linalg.det(M); C=np.linalg.inv(M)
      base=det**(-n)*W
      CL=[[C[...,i,j] for j in range(3)] for i in range(3)]
      f=np.ones_like(base)
      for j in range(len(a[0])):
          xs=[i for i in range(3) for _ in range(a[i][j])]; ys=[i for i in range(3) for _ in range(b[i][j])]
          f=f*perm_moment(xs,ys,CL)
      num+=(base*f).sum(); den+=base.sum()
    val=num/den
    norm=1
    for i in range(3): norm*=poch(n-2,sum(a[i]))
    return val/norm

if __name__=='__main__':
  tests=[([[1,0,0],[0,1,0],[0,0,1]],[[1,0,0],[0,1,0],[0,0,1]]),
         ([[1,0,0],[0,1,0],[0,0,1]],[[0,1,0],[0,0,1],[1,0,0]]),
         ([[1,1,0],[0,0,1],[0,0,0]],[[1,0,1],[0,1,0],[0,0,0]]),
         ([[1,0,1],[1,0,0],[0,1,0]],[[1,1,0],[0,0,1],[1,0,0]]),
         ([[2,0,0],[0,1,0],[0,0,1]],[[1,1,0],[0,0,1],[1,0,0]])]
  for a,b in tests:
    print(float(I_wgU(a,b,8)),I_threeU(a,b,8).real)
