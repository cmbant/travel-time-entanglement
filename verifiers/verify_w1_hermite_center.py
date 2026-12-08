"""Harmonic trap near and at the centre (W1 paper, a research note: Lemma lem:Hturn, Lemma lem:PR(b), Theorem thm:hermite for |xi|<=xi_0).

[1] xi = 0: parity structure, Tr C = N/2 exactly, C_nn = 1/2.
[2] Var and S_1 against (log LF + 1 + gamma_E)/(2 pi^2) and log(LF)/6 + E_1 at LF = 8N(1-xi^2)^{3/2}, for xi = 0 and xi sqrt(N) in {1, 3}
    (the three regimes of lem:Hturn), with the LF/2 control.
[3] The far-end ratio lambda_D(x) of lem:Hturn against log((1+q')/(1-q')), q' = sqrt(delta_0/(1-xi^2)), for xi sqrt(N) in {0, 0.3, 1, 3, 10, 30}.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigvalsh

G = float(np.euler_gamma); E1 = 0.2475089541
FAIL = []
def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok: FAIL.append(msg)
def herm_vals(N, x0):
    """phi_n(x0), n=0..N+1 (scaled recurrence, no overflow)."""
    a=lambda n: np.sqrt((n+1)/2)
    prev=0.0; cur=np.pi**-0.25; sc=-x0*x0/2
    out=np.zeros(N+2); out[0]=cur*np.exp(sc)
    for n in range(0,N+1):
        nxt=(x0*cur-(a(n-1) if n>0 else 0)*prev)/a(n)
        prev,cur=cur,nxt
        if abs(cur)>1e100:
            cur*=1e-100; prev*=1e-100; sc+=100*np.log(10)
        out[n+1]=cur*np.exp(sc)
    return out

def yvec(N,x0):
    y=herm_vals(N,x0); n=np.arange(N)
    a=np.sqrt((n+1)/2.0)
    ym1=np.concatenate([[0],y[:N-1]])
    am1=np.concatenate([[0],a[:N-1]])
    yp=am1*ym1-a*y[1:N+1]
    return y[:N],yp

def corr0(N):
    """exact C at xi=0 (x0=0): C_nn=1/2, C_nm=0 for n+m even, CD formula else."""
    y,yp=yvec(N,0.0)
    n=np.arange(N); d=np.subtract.outer(n,n).astype(float); np.fill_diagonal(d,1)
    C=(np.outer(y,yp)-np.outer(yp,y))/(2*d)
    C[(np.add.outer(n,n)%2)==0]=0.0
    np.fill_diagonal(C,0.5)
    return C

def phis(N,x):
    x=np.asarray(x,float)
    P=np.zeros((N,len(x))); ls=np.zeros(len(x))
    pm=np.ones(len(x))*np.pi**-0.25; pc=np.sqrt(2)*x*pm; base=-x*x/2
    P[0]=pm*np.exp(base)
    if N>1: P[1]=pc*np.exp(base)
    for n in range(2,N):
        pn=np.sqrt(2/n)*x*pc-np.sqrt((n-1)/n)*pm
        pm,pc=pc,pn
        big=np.abs(pc)>1e100
        if big.any():
            f=np.where(big,1e-100,1.0); pm,pc=pm*f,pc*f
            ls=ls+np.where(big,100*np.log(10),0.0)
        P[n]=pc*np.exp(base+ls)
    return P

def corr(N,x0):
    """general xi: off-diagonal by CD, diagonal by quadrature."""
    y,yp=yvec(N,x0)
    n=np.arange(N); d=np.subtract.outer(n,n).astype(float); np.fill_diagonal(d,1)
    C=(np.outer(y,yp)-np.outer(yp,y))/(2*d)
    lo=-np.sqrt(2*N)-14
    t,w=leggauss(2*N+300)
    xs=(t+1)/2*(x0-lo)+lo; ws=w*(x0-lo)/2
    P=phis(N,xs)
    np.fill_diagonal(C,(P*P)@ws)
    return C

def stats(lam):
    lam=np.clip(lam,0,1)
    v=np.sum(lam*(1-lam))
    with np.errstate(divide='ignore',invalid='ignore'):
        s=-(np.where(lam>0,lam*np.log(lam),0)+np.where(lam<1,(1-lam)*np.log(1-lam),0))
    return v,np.nansum(s)

def lamD(N, xi, x, d0=0.2):
    phi = np.arccos(xi); j = np.arange(N)
    a = (j + 1) * np.sqrt((N - 1 - j) / N) / (2 * np.sin(phi)); b = -(j + 0.5) / np.tan(phi)
    f = np.zeros(N + 1); f[N - 1] = 1.0
    for jj in range(N - 1, 0, -1):
        f[jj - 1] = ((x - b[jj]) * f[jj] - a[jj] * f[jj + 1]) / a[jj - 1]
        if abs(f[jj - 1]) > 1e150: f *= 1e-150
    Jp = N - int(np.ceil(N * (xi ** 2 + d0)))
    c = (x - b[Jp]) / (2 * np.sqrt(a[Jp] * a[Jp - 1])); s = np.sqrt(1 - c * c)
    flux = a[Jp] * (f[Jp] ** 2 + f[Jp + 1] ** 2 - 2 * c * f[Jp] * f[Jp + 1]) / s
    q = np.sqrt(d0 / (1 - xi ** 2))
    return np.sum(f[Jp + 1:N] ** 2) / flux - np.log((1 + q) / (1 - q))

print("[1] xi = 0: exact parity structure")
for N in (400, 401):
    C = corr0(N); Cq = corr(N, 0.0)
    check(abs(np.trace(C) - N / 2) < 1e-12 and np.max(np.abs(Cq - C)) < 1e-8,
          f"N={N}: Tr C = N/2, C_nn = 1/2, C_nm = 0 for n+m even (max dev from quadrature {np.max(np.abs(Cq - C)):.1e})")

print("[2] constants at LF = 8N(1-xi^2)^{3/2}: columns N, xi sqrt(N), Var-pred, S1-pred, control(LF/2)")
rows = []
for N, s in [(400, 0), (401, 0), (1000, 0), (2000, 0), (2001, 0), (400, 1), (800, 1), (400, 3), (800, 3)]:
    xi = s / np.sqrt(N)
    lam = eigvalsh(corr0(N) if s == 0 else corr(N, xi * np.sqrt(2 * N)))
    v, S1 = stats(lam); LF = 8 * N * (1 - xi ** 2) ** 1.5
    dv = v - (np.log(LF) + 1 + G) / (2 * np.pi ** 2); ds = S1 - (np.log(LF) / 6 + E1)
    ctl = v - (np.log(LF / 2) + 1 + G) / (2 * np.pi ** 2)
    rows.append((N, dv, ds, ctl))
    print(f"    N={N:5d} xi*sqrt(N)={s}:  {dv:+.2e}  {ds:+.2e}  {ctl:+.3f}")
check(all(abs(dv) <= 2.0 / N and abs(ds) <= 2.0 / N for N, dv, ds, _ in rows), "Var and S_1 within 2/N of the prediction on every row")
check(all(ctl > 0.03 for *_, ctl in rows), "LF/2 control off by > 0.03 on every row")

print("[3] far end: lambda_D(x) - log((1+q')/(1-q')), delta_0 = 0.2, x in {0, 5}")
worst = {}
for N in (500, 2000, 8000):
    for s in (0, 0.3, 1, 3, 10, 30):
        if s / np.sqrt(N) >= 0.45: continue
        e = max(abs(lamD(N, s / np.sqrt(N), x)) for x in (0, 5))
        worst[(N, s)] = e
        print(f"    N={N:5d} xi*sqrt(N)={s:4}: {e:.1e}")
check(all(e < 2.5e-2 for e in worst.values()), "|lambda_D - formula| < 2.5e-2 at N=500 in every regime")
check(all(worst[(8000, s)] < 2e-3 for s in (0, 0.3, 1, 3, 10, 30)), "|lambda_D - formula| < 2e-3 at N=8000, uniformly in xi sqrt(N) <= 30")
print("\nALL PASS" if not FAIL else "\nSOME FAIL")
raise SystemExit(1 if FAIL else 0)
