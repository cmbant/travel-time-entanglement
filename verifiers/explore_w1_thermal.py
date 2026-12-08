#!/usr/bin/env python3
"""Numerical evidence (class N) for the thermal regime 1 << beta << L of an inhomogeneous open chain, quoted in
a research note (open problem on temperature). Not a proof; nothing in the paper rests on it.

Conjectured form (beta = inverse temperature, v_c = 2 abar sin(phi_c) the Fermi velocity at the cut, phi_c the Fermi angle there):
   Var_beta = sum_{m in A} s_0(beta;m) + s_0(beta;1)/2 + [log(beta v_c 2 sin phi_c/(2 pi)) + 1 + gamma_E]/(2 pi^2) + o(1),
   S^(n)_beta = sum_{m in A} s_n(beta;m) + s_n(beta;1)/2 + (1+1/n)/12 log(beta v_c 2 sin phi_c/(2 pi)) + E_n + o(1),
s_n(beta;m) the local-density thermal entropy (n=0: number variance) of the homogeneous chain with the coefficients at site m,
the half term the Dirichlet-node correction to the midpoint rule.
Negative controls: [N1] homogeneous chain at the cut parameters with the site length n0; [N2] the cut term without log(beta).
Chains S, G, W of the paper's smooth-chain checks (A = the first n0 sites, one Dirichlet end in A), N = 2000.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import time
import numpy as np
from scipy.special import expit, digamma
from scipy.linalg import eigh
from scipy.integrate import quad
T0 = time.time()
GAMMA = float(np.euler_gamma)

def chain(L, kind):
    """a[i]=link (i+1,i+2); returns a,b,mu,n0.  'S','G' are the paper's smooth chains; 'H' homogeneous; 'R' = L^-2 noise."""
    n = np.arange(1, L + 1); s = n / L
    if kind == 'H':
        a, b, mu, c0 = np.ones(L), np.zeros(L), 0.3, 0.5
    elif kind == 'S':
        a, b, mu, c0 = 1 + 0.3 * np.sin(2 * np.pi * s) ** 2, 0.3 * np.cos(s), 0.2, 0.5
    elif kind == 'G':
        a, b, mu, c0 = 1 + 0.2 * s + 0.1 * np.sin(3 * s), 0.4 * np.cos(2 * s) + 0.1 * s, 0.2, 0.37
    elif kind == 'W':  # strongly inhomogeneous but smooth (velocity varies by a factor ~3)
        a, b, mu, c0 = 0.6 + 0.8 * s, 0.8 * (s - 0.5) ** 2 * 4 - 0.3, 0.1, 0.4
    else:
        raise ValueError(kind)
    return a[:-1], b, mu, int(c0 * L)

def trap(L, V0=4.0, mu=0.0):
    n = np.arange(1, L + 1)
    return np.ones(L - 1), V0 * (2 * n / L - 1.0) ** 2, mu

def eig(a, b):
    N = len(b)
    Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
    E, V = eigh(Y)
    return Y, E, V

def tt(a, b, E, mu, n0, linear=False):
    """travel-time data of def:tt for an open chain with two Dirichlet ends (no turning point)."""
    N = len(b)
    kF = int(np.sum(E <= mu)); muF = 0.5 * (E[kF - 1] + E[kF])
    ab = np.empty(N); ab[0], ab[-1] = a[0], a[-1]; ab[1:-1] = np.sqrt(a[1:] * a[:-1])
    th = np.arccos((muF - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    wl = np.concatenate([[w[0]], w, [w[-1]]])
    varpi = 0.5 * (wl[1:] + wl[:-1])
    Tot = varpi.sum()
    tau = np.cumsum(varpi)[:-1] / Tot
    c = np.cos(np.pi * tau)
    g = c - 0.5 * (c[n0 - 1] + c[n0])
    if linear:
        g = (n0 + 0.5 - np.arange(1, N + 1)).astype(float)
        g = g / np.abs(g).max()
    tc = 0.5 * (tau[n0 - 1] + tau[n0]); dl = tau[n0] - tau[n0 - 1]
    F = 4 / np.pi * np.sin(th[n0 - 1]) * np.sin(np.pi * tc) / (N * dl)
    return dict(kF=kF, muF=muF, th=th, w=w, varpi=varpi, tau=tau, g=g, Ttot=Tot, omega=np.pi / Tot,
                tc=tc, dl=dl, F=F, N=N, n0=n0, tA=np.cumsum(varpi)[n0 - 1] + 0.5 * 0)

def Tmat(Y, g, muF):
    H = Y - muF * np.eye(len(g))
    return g[:, None] * H + H * g[None, :]

def fermi(E, muF, beta):
    return expit(-beta * (E - muF))

def spec_norm(M):
    return float(np.linalg.norm(M, 2))

def binary_entropy_sum(lam, n=1.0):
    lam = np.clip(lam, 0, 1)
    if n == 1.0:
        t = lam[(lam > 1e-300) & (lam < 1 - 1e-16)]
        return float(-np.sum(t * np.log(t) + (1 - t) * np.log1p(-t)))
    return float(np.sum(np.log(lam ** n + (1 - lam) ** n)) / (1 - n))

def corr_block(V, f, n0):
    """C_beta = W P_beta W restricted to the block of the first n0 sites: V[:n0] diag(f) V[:n0]^T."""
    U = V[:n0]
    return (U * f) @ U.T

def nu(e): return expit(-e)

def hn(t, n):
    t = np.clip(t, 1e-300, 1)
    if n == 1:
        u = 1 - t
        return -(t * np.log(t) + np.where(u > 0, u * np.log(np.where(u > 0, u, 1)), 0))
    return np.log(t ** n + (1 - t) ** n) / (1 - n)

def const_E(n):
    """E_n = -(1/pi) int h_n(nu(2 pi s)) Re psi(1/2+is) ds  (so that S_n = (1+1/n)/12 * l + E_n); n real."""
    def integrand(s):
        t = nu(2 * np.pi * s)
        return hn(np.array(t), n) * np.real(digamma(0.5 + 1j * s))
    v, _ = quad(integrand, -40, 40, limit=400, points=[0])
    return -v / np.pi

def S_pred(n, ell):
    return (1 + 1 / n) / 12 * ell + const_E(n)

def V_pred(ell):
    return (ell + 1 + np.euler_gamma) / (2 * np.pi ** 2)


th_grid = (np.arange(4000) + 0.5) * np.pi / 4000   # half band by symmetry

def local_dens(abar, b, muF, beta, n):
    """per-site LDA density of  F(1-F) (n=0 -> variance), Renyi/vN entropy h_n(F)."""
    out = np.empty(len(b))
    for i in range(len(b)):
        eps = b[i] - muF + 2 * abar[i] * np.cos(th_grid)
        F = expit(-beta * eps)
        if n == 0:
            out[i] = np.mean(F * (1 - F))
        else:
            out[i] = np.mean(hn(F, n))
    return out

def run(kind, N, betas):
    if True:
        a, b, mu, n0 = chain(N, kind)
        Y, E, V = eig(a, b)
        d = tt(a, b, E, mu, n0)
        muF, om = d['muF'], d['omega']
        ab = np.empty(N); ab[0], ab[-1] = a[0], a[-1]; ab[1:-1] = np.sqrt(a[1:] * a[:-1])
        phi = d['th'][n0 - 1]; vc = 2 * ab[n0 - 1] * np.sin(phi)
        tA = d['tc'] * d['Ttot']
    print(f'chain {kind} N={N} n0={n0} omega={om:.4e} T_orb={d["Ttot"]:.1f} t_A={tA:.1f} v_c={vc:.3f} phi_c={phi:.3f} LF(T=0)={d['F']*N:.2f}')
    E1 = const_E(1); E2 = const_E(2)
    print(' beta   x=b*om |  Var: lat   pred   resid   [N1 resid, N2 resid] | S1: lat pred resid [N1,N2] | S2: lat pred resid')
    for beta in betas:
        f = fermi(E, muF, beta)
        lb = np.clip(np.linalg.eigvalsh(corr_block(V, f, n0)), 0, 1)
        lat = {0: np.sum(lb * (1 - lb)), 1: binary_entropy_sum(lb, 1), 2: binary_entropy_sum(lb, 2)}
        cutlog = np.log(beta * vc * 2 * np.sin(phi) / (2 * np.pi))
        res = []
        for q in (0, 1, 2):
            dens = local_dens(ab[:n0], b[:n0], muF, beta, q)
            ext = dens.sum() + 0.5 * local_dens(ab[:1], b[:1], muF, beta, q)[0]   # half site at the Dirichlet node
            if q == 0:
                bnd = (cutlog + 1 + GAMMA) / (2 * np.pi ** 2)
            else:
                bnd = (1 + 1 / q) / 12 * cutlog + (E1 if q == 1 else E2)
            pred = ext + bnd
            # negative controls
            dens_c = local_dens(ab[n0 - 1:n0], b[n0 - 1:n0], muF, beta, q)[0]
            naive_ext = dens_c * n0                      # homogeneous chain at the cut parameters, site length n0
            n1 = naive_ext + bnd
            n2 = ext + (0.0 if q == 0 else 0.0) + (((1 + GAMMA) / (2 * np.pi ** 2)) if q == 0 else ((E1 if q == 1 else E2)))  # no log(beta) term
            res.append((lat[q], pred, lat[q] - pred, lat[q] - n1, lat[q] - n2))
        print(f'{beta:6.1f} {beta*om:7.3f} | ' + ' | '.join(f'{r[0]:9.4f} {r[1]:9.4f} {r[2]:+8.4f} [{r[3]:+8.3f},{r[4]:+8.3f}]' for r in res), flush=True)


for kind in ('S', 'G', 'W'):
    run(kind, 2000, [8, 16, 32, 64, 128, 256])
print(f"done ({time.time() - T0:.0f} s)")
