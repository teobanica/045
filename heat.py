# driver for heat.c: local measurements of the exponent lambda = lim k E_k[f] of the integrals I_N(k), by Metropolis
# sampling started at a given complex Hadamard matrix, and of the corresponding local value d = (N-1)^2 - 2 lambda,
# to be compared with the defect d(H) (smooth case: d = dimension) and with d(H)/2 (Theorem 6.5 (2)).
# prints, for k = 10^3, ..., 10^6, the values (N-1)^2 - 2 k E_k[f], with 2 standard errors
# usage: cc -O3 -o heat heat.c -lm && python3 heat.py        (chains started at known matrices)
#        python3 heat.py anneal 6 7 8                         (random starts, slow cooling)
#        python3 heat.py long 7 9 10                          (random starts, slow cooling, then long runs)
#        python3 heat.py conference                           (chains started at the conference matrices, N = 6, 10, 14, 18)
# after each chain, the program says where it ended: distance of the phases of the dephased final state to the roots
# of unity of order 2, 3, 4 (in radians), and defect of the nearest complex Hadamard matrix
import numpy as np, subprocess, sys, os, tempfile
from defect import fourier, kron, defect, paley12, tao, conference
def write(H,name):
    N=H.shape[0]; u=H/np.sqrt(N)
    open(name,'w').write("%d\n"%N+"\n".join("%.17g %.17g"%(z.real,z.imag) for z in u.ravel())+"\n")
def measure(H,ks=(1e3,1e4,1e5,1e6),sweeps=None,seed=1):
    N=H.shape[0]; d=tempfile.mkdtemp(); st=os.path.join(d,'st.txt'); en=os.path.join(d,'en.txt'); write(H,st); out=[]
    sweeps=sweeps or 40000
    for k in ks:   # the chain is continued from one value of k to the next
        r=subprocess.run(['./heat',st,str(k),str(sweeps),str(seed),en],capture_output=True,text=True).stdout.split()
        lam,err=float(r[2]),float(r[3]); out.append((k,lam,err,(N-1)**2-2*lam,2*err)); os.replace(en,st)
    global last; a=np.loadtxt(st,skiprows=1); last=(a[:,0]+1j*a[:,1]).reshape(N,N)*np.sqrt(N)
    return out
def where(U):
    # where did the chain end? dephase the final state, measure the distance of its phases to the 2nd, 3rd, 4th roots
    # of unity (in radians), then project on the Hadamard matrices by least squares, and compute the defect there
    from scan import res,build
    from scipy.optimize import least_squares
    N=U.shape[0]; H=U/abs(U); H=H/H[0,:][None,:]; H=H/H[:,:1]; th=np.angle(H[1:,1:]).ravel()
    dist=[np.max(abs(np.angle(np.exp(1j*q*th))))/q for q in (2,3,4)]
    r=least_squares(res,th,args=(N,),method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=20000)
    ok=np.max(abs(r.fun))<1e-10
    return dist,(defect(build(r.x,N),tol=1e-7) if ok else None),np.max(abs(r.x-th))
F=fourier; F2=F(2); F3=F(3); F4=F(4)
candidates=[("F_2",F2),("F_3",F3),("F_4",F4),("F_2xF_2",kron(F2,F2)),("F_5",F(5)),("F_6",F(6)),("Tao",tao()),("F_7",F(7)),
  ("F_8",F(8)),("F_2xF_4",kron(F2,F4)),("F_2xF_2xF_2",kron(F2,F2,F2)),("F_9",F(9)),("F_3xF_3",kron(F3,F3)),("F_10",F(10)),("F_11",F(11)),
  ("F_12",F(12)),("F_2xF_2xF_3",kron(F2,F2,F3)),("Paley",paley12()),("F_13",F(13)),("F_14",F(14)),("F_15",F(15)),
  ("F_16",F(16)),("F_4xF_4",kron(F4,F4)),("F_2xF_8",kron(F2,F(8))),("F_2^4",kron(F2,F2,F2,F2))]
def haar(N,rng):
    Z=(rng.normal(size=(N,N))+1j*rng.normal(size=(N,N)))/np.sqrt(2); Q,R=np.linalg.qr(Z)
    return Q*(np.diag(R)/abs(np.diag(R)))*np.sqrt(N)
def anneal(N,seed,sweeps=20000):  # random start, slow cooling
    rng=np.random.default_rng(1000*N+seed)
    return measure(haar(N,rng),ks=(10,30,100,300,1e3,3e3,1e4,3e4,1e5),sweeps=sweeps,seed=seed)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="anneal":
        for N in [int(x) for x in sys.argv[2:]]:
            for seed in (1,2,3):
                res=anneal(N,seed)
                print("N=%2d random start %d  "%(N,seed)+"  ".join("k=%.0e: %.2f +- %.2f"%(r[0],r[3],r[4]) for r in res[4:]),flush=True)
                dist,dH,move=where(last)
                print("      end state: distance to 2nd, 3rd, 4th roots of unity %.3f %.3f %.3f, nearest Hadamard matrix at %.3f, of defect %s"%(*dist,move,dH),flush=True)
        sys.exit()
    if len(sys.argv)>1 and sys.argv[1]=="conference":   # chains started at C+i, with C symmetric conference matrix
        for q in (5,9,13,17):
            N=q+1; H=conference(q)+1j*np.eye(N); dH=defect(H)
            for seed in (1,2):
                res=measure(H,ks=(1e3,1e4,1e5),sweeps=60000 if N<18 else 40000,seed=seed)
                print("N=%2d C+i, defect %3d, start %d  "%(N,dH,seed)+"  ".join("k=%.0e: %.2f +- %.2f"%(r[0],r[3],r[4]) for r in res)+"   (N-2)^2/6 = %.2f"%((N-2)**2/6),flush=True)
        sys.exit()
    if len(sys.argv)>1 and sys.argv[1]=="long":
        for N in [int(x) for x in sys.argv[2:]]:
            for seed in (1,2,3,4):
                anneal(N,seed); res=measure(last,ks=(1e4,1e5),sweeps=400000 if N<8 else 200000,seed=seed+10)
                print("N=%2d random start %d  "%(N,seed)+"  ".join("k=%.0e: %.2f +- %.2f"%(r[0],r[3],r[4]) for r in res),flush=True)
                dist,dH,move=where(last)
                print("      end state: distance to 2nd, 3rd, 4th roots of unity %.3f %.3f %.3f, nearest Hadamard matrix at %.3f, of defect %s"%(*dist,move,dH),flush=True)
        sys.exit()
    sel=sys.argv[1:]
    for name,H in candidates:
        if sel and name not in sel: continue
        N=H.shape[0]; dH=defect(H)
        res=measure(H)
        print("N=%2d %-12s defect %3d  "%(N,name,dH)+"  ".join("k=%.0e: %.2f +- %.2f"%(r[0],r[3],r[4]) for r in res),flush=True)
        dist,dH,move=where(last)
        print("      end state: distance to 2nd, 3rd, 4th roots of unity %.3f %.3f %.3f, nearest Hadamard matrix at %.3f, of defect %s"%(*dist,move,dH),flush=True)
