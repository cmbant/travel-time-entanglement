#!/usr/bin/env python3
"""Exploratory (numerical evidence only): orbit locality in a double well (outlook (i) of the W1 paper).

Chain a_n = 1, b_n = 160((2t-1)^2 - 1/4)^2 + asym (2t-1), t = n/L: two wells near t = 1/4, 3/4; Fermi level 0.6; cut at 0.22 L in
the left well. T = gH + Hg with g the orbit profile of the LEFT well (cos of its orbit travel time, cosh beyond its left turning
point, -cosh beyond its right one, held constant past the barrier midpoint t = 1/2), and H = Y - mu', with mu' the midpoint of the
left well's own Fermi pair (left-localised eigenvectors). Prints L^2 ||[T,P]||, the matching of the logits of C with
2 pi spec(A-hat), and the variance residual against the orbit formula.  CENTER = 'global' reproduces the failure with mu' the
global mid-gap: then L^2 ||[T,P]|| is large and erratic in the asymmetric wells.
"""
import numpy as np, scipy.linalg as sl, sys
from scipy.optimize import brentq
from scipy.special import loggamma
CENTER = sys.argv[1] if len(sys.argv) > 1 else 'left'
GU,GW=np.polynomial.legendre.leggauss(60); RU,RW=np.polynomial.legendre.leggauss(30); RU,RW=.5*(RU+1),.5*RW
def make(asym=0.0):
    A=lambda t:1+0*t; dA=lambda t:0*t
    B=lambda t: 40*((2*t-1)**2-0.25)**2*4 + asym*(2*t-1)      # wells near t=0.25, 0.75
    dB=lambda t: 40*2*((2*t-1)**2-0.25)*2*(2*t-1)*2*4 + 2*asym
    return A,dA,B,dB
class Orbit:
    """left-well orbit profile; beyond barrier midpoint tb held constant"""
    def __init__(s,A,dA,B,dB,mu):
        s.D=lambda t:4*A(t)**2-(mu-B(t))**2; s.dD=lambda t:8*A(t)*dA(t)+2*(mu-B(t))*dB(t)
        g=np.linspace(0,0.5,4001); pos=np.where(s.D(g)>0)[0]
        s.tm=brentq(s.D,g[pos[0]-1],g[pos[0]],xtol=1e-15); s.tp=brentq(s.D,g[pos[-1]],g[pos[-1]+1],xtol=1e-15)
        s.mid=.5*(s.tm+s.tp); s.T=s.sl(s.mid)+s.sr(s.mid); s.w=np.pi/s.T; s.tb=0.5
    def _E(s,ts,y): return np.sum(RW*s.dD(ts+np.multiply.outer(y-ts,RU)),axis=-1)
    def _t(s,ts,sg,U):
        u=.5*U*(GU+1); return .5*U*np.sum(GW*2/np.sqrt(np.abs(s._E(ts,ts+sg*u*u))))
    def sl(s,t): return s._t(s.tm,1,np.sqrt(t-s.tm))
    def sr(s,t): return s._t(s.tp,-1,np.sqrt(s.tp-t))
    def G(s,t):
        if t<s.tm: return np.cosh(s.w*s._t(s.tm,-1,np.sqrt(s.tm-t)))
        if t<=s.tp: return np.cos(s.w*(s.sl(t) if t<=s.mid else s.T-s.sr(t)))
        tt=min(t,s.tb); return -np.cosh(s.w*s._t(s.tp,1,np.sqrt(tt-s.tp)))
    def tau(s,t): return 0 if t<=s.tm else (1 if t>=s.tp else (s.sl(t) if t<=s.mid else s.T-s.sr(t))/s.T)
def run(L,mu0,asym,x0=0.22,verbose=True):
    A,dA,B,dB=make(asym); n=np.arange(1,L+1); a=A(n[:-1]/L); b=B(n/L)
    E,V=sl.eigh_tridiagonal(b,a); nF=int(np.searchsorted(E,mu0))
    left=np.sum(V[:L//2]**2,axis=0)>0.5
    occL=np.where(left[:nF])[0][-1]; empL=nF+np.where(left[nF:])[0][0]
    muF=.5*(E[occL]+E[empL]) if CENTER=='left' else .5*(E[nF-1]+E[nF])
    pr=Orbit(A,dA,B,dB,muF); c=np.array([pr.G(t) for t in n/L]); n0=int(x0*L); g=c-.5*(c[n0-1]+c[n0])
    H=np.diag(b-muF)+np.diag(a,1)+np.diag(a,-1); T=np.diag(g)@H+H@np.diag(g)
    Tt=V.T@T@V; comm=np.linalg.norm(Tt[nF:,:nF],2)
    # weight of eigenvectors near muF in left half, to see which well they live in
    near=np.argsort(np.abs(E-muF))[:6]; wl=[np.sum(V[:L//2,k]**2) for k in near]
    abar=np.sqrt(np.r_[a[0],a]*np.r_[a,a[-1]]); th=np.arccos((muF-b[n0-1])/(2*abar[n0-1]))
    Om=2*np.sin(th)*(g[n0-2]+g[n0-1])*a[n0-2]; xa=np.linalg.eigvalsh(T[:n0,:n0]/Om)
    Cm=V[:n0,:nF]@V[:n0,:nF].T; lam=np.linalg.eigvalsh(Cm); lam=lam[(lam>1e-13)&(lam<1-1e-13)]
    e=np.sort(np.log((1-lam)/lam))/(2*np.pi); xw=np.sort(xa[np.abs(xa)<1.2]); ew=e[np.abs(e)<1.2]
    mism=max(np.min(np.abs(ew-x)) for x in xw) if len(ew) else np.nan
    tl,tr=pr.tau(n0/L),pr.tau((n0+1)/L); LF=4*np.sin(th)*np.sin(np.pi*.5*(tl+tr))/(np.pi*(tr-tl))
    var=np.sum(lam*(1-lam)); vres=var-(np.log(LF)+1+np.euler_gamma)/(2*np.pi**2)
    half=np.sum(np.abs(lam-.5)<0.2)
    if verbose: print(f"L={L} mu={mu0} asym={asym}: L^2||[T,P]||={L*L*comm:.3f}  #x={len(xw)} #e={len(ew)} max|x-e/2pi|={mism:.1e}  var res={vres:+.1e}  n(lam~1/2)={half}  gapE/w={(E[nF]-E[nF-1])/(pr.w/L):.3f} leftgap/w={(E[empL]-E[occL])/(pr.w/L):.3f} left-weights near muF={np.round(wl,3)}",flush=True)
    return dict(comm=L*L*comm, mism=mism, vres=vres)
if __name__=='__main__':
    for asym in (0.37,0.0,1.3):
        for L in (400,800,1600,3200):
            run(L,0.6,asym)
