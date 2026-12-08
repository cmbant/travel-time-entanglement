#!/usr/bin/env python3
"""Exploratory (numerical evidence only, class N): orbit decomposition of K-cut entanglement (a research note, thm:oc-decouple; formerly a research note,
Theorem oc-decouple, Corollary oc-mi).

Double well a_n = 1, b_n = 160((2t-1)^2 - 1/4)^2 + asym (2t-1), t = n/L, Fermi level mu = 0.6 (non-resonant: dist(mu, spec Y) printed).
Orbit chains Y^(1), Y^(2): the chain cut at the barrier midpoint m = L/2.  For regions A with cuts on both orbits and in the barrier:
  [1] S_A (von Neumann) against S(C^(1)_{A_1}) + S(C^(2)_{A_2}), A_j = A restricted to orbit j and made constant on its forbidden flanks
      (the barrier cut dropped);
  [2] the same for Tr C_A(1-C_A) and the Renyi-2 entropy;
  [3] mutual information between a region on orbit 1 and one on orbit 2 (expected ~ e^{-cL});
  [5] lower barriers (h = 50, 60, 80; mu the mid-gap nearest 0.6): the residual decays exponentially in L, more slowly for a lower barrier
      (at h = 50 the barrier cut at 0.45 is only ~0.02 from a turning point);
  [4] negative control: a resonant Fermi level (mu at an eigenvalue of the right well, so the gap is tiny) breaks [1] when the cut splits the doublet.
"""
import numpy as np, scipy.linalg as sl
def spec(C):
    l=np.linalg.eigvalsh(C); return np.clip(l,0,1)
def S1(l): l=l[(l>1e-15)&(l<1-1e-15)]; return -np.sum(l*np.log(l)+(1-l)*np.log(1-l))
def S2(l): return -np.sum(np.log(l**2+(1-l)**2))
def var(l): return np.sum(l*(1-l))
FUN=dict(S1=S1,S2=S2,var=var)
def chain(L,asym,h=160):
    n=np.arange(1,L+1); t=n/L; a=np.ones(L-1); b=h*((2*t-1)**2-.25)**2+asym*(2*t-1); return t,a,b
def proj(a,b,mu):
    E,V=sl.eigh_tridiagonal(b,a); k=int(np.searchsorted(E,mu)); return V[:,:k]@V[:,:k].T, E
def region(L,segs):
    A=np.zeros(L,bool)
    for lo,hi in segs: A[int(round(lo*L)):int(round(hi*L))]=True
    return A
def orbits(t,b,mu):
    D=4-(mu-b)**2; idx=np.where(np.diff((D>0).astype(int)))[0]; return t[idx]
def run(L,asym,mu,segs,verbose=True,h=160):
    t,a,b=chain(L,asym,h); P,E=proj(a,b,mu); A=region(L,segs)
    m=L//2; a2=a.copy(); a2[m-1]=0; P2,_=proj(a2,b,mu)
    tp=orbits(t,b,mu)   # [t1-,t1+,t2-,t2+]
    out={}
    lA=spec(P[np.ix_(A,A)]); pieces=[]
    for (lo,hi),(tm,tq) in (((0,m),(tp[0],tp[1])),((m,L),(tp[2],tp[3]))):
        Aj=A.copy(); Aj[:lo]=False; Aj[hi:]=False
        on=(t>=tm)&(t<=tq); inner=np.where(on)[0]
        Aj[lo:inner[0]]=A[inner[0]]; Aj[inner[-1]+1:hi]=A[inner[-1]]   # constant on flanks
        Pj=P2[lo:hi,lo:hi]; Ajl=Aj[lo:hi]; pieces.append(spec(Pj[np.ix_(Ajl,Ajl)]))
    for k,f in FUN.items(): out[k]=f(lA)-sum(f(p) for p in pieces)
    if verbose: print(f"  L={L} asym={asym} mu={mu} dist(mu,spec)={np.min(np.abs(E-mu)):.1e} orbits={np.round(tp,3)} segs={segs}: "
                      +"  ".join(f"d{k}={v:+.1e}" for k,v in out.items()),flush=True)
    return out
def mi(L,asym,mu,X,Y):
    t,a,b=chain(L,asym); P,E=proj(a,b,mu); Xs=region(L,X); Ys=region(L,Y); U=Xs|Ys
    f=lambda S: S1(spec(P[np.ix_(S,S)])); return f(Xs)+f(Ys)-f(U)
if __name__=='__main__':
    print("[1]-[2] decomposition residuals S_A - sum_j S(C^(j)_{A_j}) (and Renyi-2, variance); cuts: 2 on orbit 1, 1 in the barrier, 1 on orbit 2")
    worst=0
    for L in (300,600,1200):
        for asym in (0.37,1.3):
            for segs in ([(0.22,0.29),(0.45,0.73)],[(0.0,0.24),(0.29,0.42),(0.70,1.0)],[(0.23,0.40),(0.55,0.72)]):
                o=run(L,asym,0.6,segs); worst=max(worst,max(abs(v) for v in o.values()))
    print(f"  max residual = {worst:.1e}")
    print("[3] mutual information between X on orbit 1 and Y on orbit 2 (and a control with both on orbit 1)")
    for L in (300,600,1200):
        print(f"  L={L}: I(X:Y) across orbits = {mi(L,0.37,0.6,[(0.22,0.29)],[(0.70,0.74)]):+.1e}   same orbit control = {mi(L,0.37,0.6,[(0.215,0.245)],[(0.27,0.30)]):.3f}")
    print("[4] negative control: resonance.  Lower barrier (h = 50, L = 100), symmetric wells: the levels near 0.6 are tunnelling doublets"
          " (splitting ~1e-5); mu between the two members of a doublet, A = the left half (one barrier cut).  The decomposition predicts S_A = 0;"
          " the hybridised doublet split by the cut gives S_A ~ log 2.")
    L=100; t,a,b=chain(L,0.0,50); E,V=sl.eigh_tridiagonal(b,a)
    k=int(np.argmin(np.abs(E-0.6))); j=k-1 if E[k]-E[k-1]<E[k+1]-E[k] else k
    mu_res=0.5*(E[j]+E[j+1]); print(f"  doublet {E[j]:.6f}, {E[j+1]:.6f} (splitting {E[j+1]-E[j]:.1e}); log 2 = {np.log(2):.4f}")
    o=run(L,0.0,mu_res,[(0.0,0.5)],h=50)
    print(f"  resonant residual dS1 = {o['S1']:+.4f} (non-resonant residuals above: <= {worst:.0e})")
    print("[5] lower barriers: residuals against L (mu = mid-gap nearest 0.6, asym = 0.37)")
    for h in (50,60,80):
        for L in (100,200,400,800):
            t,a,b=chain(L,0.37,h); E=np.linalg.eigvalsh(np.diag(b)+np.diag(a,1)+np.diag(a,-1)); k=int(np.searchsorted(E,0.6))
            print(f"  h={h}",end=""); run(L,0.37,0.5*(E[k-1]+E[k]),[(0.22,0.29),(0.45,0.73)],h=h)
