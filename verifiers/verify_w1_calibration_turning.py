#!/usr/bin/env python3
"""Verifier for notes/calibration_turning.tex: the travel-time block of a chain with a simple TURNING end on the block side (and the half-chain
case with the turning end on the far side), calibration |<u,Cu> - nu(2 pi x)| = O(L^-1) (numerical evidence for the reduction theorem thm:tcRed; the steps that
are proved are Lemmas tcT1-tcT3, the hypotheses (G_B), (K_t), (K_t'), (Lambda) are the open inputs).  Chains as in verify_w1_calibration.py (a_n=A(n/L), b_n=B(n/L),
N=L, mu_F mid-gap, cut n0 = cut*L, corner coordinate j = n0-n, orbit [z_l, z_r] with D = 4A^2-(mu_F-B)^2):
  ho    A=1, B=4(2s-1)^2, mu=0 (lattice harmonic trap; turning ends at both sides, the cut at 0.42, the block sees the LEFT turning end),
  ntrap A=1+0.25 sin 2 pi s, B=3(2s-1)^2+0.8(2s-1)^3, mu=-0.5, cut 0.45 (two turning ends, asymmetric),
  halfL A=1+0.2(1-s), B=4(1-s)^2, mu=0.2, cut 0.6 (turning end on the block side only, Dirichlet end on the other),
  half  A=1+0.2 s, B=4 s^2, mu=0.2, cut 0.4 (Dirichlet end on the block side, turning end on the far side),
  gen   A=1+0.3 sin(2s+0.4)+0.2 s, B=0.3 cos(s+0.7), mu=0.2, cut 0.5 (two Dirichlet ends, control).
  [1] calibration L max_{|x_r|<=2.5}|<u_r,Cu_r>-nu(2 pi x_r)| flat in L = 200..1600 on all five chains (the rate L^-1 at turning ends).
  [2] Maslov locking (lem:tcT2): Psi_k = alpha_n + beta_k, q_k = Psi_k - x log(t_k/Lambda) - eps_k within L^-1 of l pi on K<k<=J'; NEGATIVE control: Dirichlet
      end phase pi/2 in place of beta_L = pi/4-theta_t/2 gives an O(1) misfit.
  [3] orbit kernel K_orb with the Maslov phase (K_t): L*sep*|P - K_orb| flat on rows j<12, columns in the elliptic zone; NEGATIVE control: Dirichlet phase pi/2 grows ~ L.
  [4] half-chain (K_t'): same on the chain 'half' (block Dirichlet, turning end on the far side), cut-side rows j<12, columns left of the cut.
  [5] layer: the part of the sum C u over the turning layer cancels the elliptic far part (lem:tcT4): sqrt(L)|F^ell| and sqrt(L)|F^lay| both flat, L|F^ell+F^lay|/a flat;
      NEGATIVE control: truncating the sum at J' (dropping the layer) leaves an error ~ L^-1/2 (sqrt(L)*error flat, L*error grows).
  [6] gapped glue (lem:tcT3): L|L_frak + G_gap| flat (the lattice sum over the elliptic zone equals minus the gap integral up to O(1/L)).
  [7] exponents (exact rational arithmetic; the calibration line 1-7c/2 at turning ends is thm:tcRed, the sharp phase 1-2c is thm:sharpturn, both proved given (G)): with the calibration line 1-7c/2 and the paper's phase 1/3-4c, k=1: b = 1/9 (n > 9), equal to the current b_* = (4/9)min(1/4, kappa_V) = 1/9 of prop:renyiosc, so the calibration rate alone does not improve b_*; with the sharp phase 1-2c, c* = 2/(4k+7) and b_k = 4k/(4k+7), k = 1..4.
Exits nonzero on failure.  Runs in under 120 s.
"""
import sys
from fractions import Fraction as Fr
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import loggamma
from scipy.integrate import simpson

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def flat(v, tol=1.6): return max(v) / min(v) < tol


def bdd(v, B, g=1.6): return max(v) < B and v[-1] <= g * v[0]


nu = lambda e: 1 / (1 + np.exp(e))
PROFS = {
    'ho': (lambda t: np.ones_like(t), lambda t: 4 * (2 * t - 1) ** 2, 0.0, 0.42),
    'ntrap': (lambda t: 1 + 0.25 * np.sin(2 * np.pi * t), lambda t: 3 * (2 * t - 1) ** 2 + 0.8 * (2 * t - 1) ** 3, -0.5, 0.45),
    'half': (lambda t: 1 + 0.2 * t, lambda t: 4 * t ** 2, 0.2, 0.4),
    'halfL': (lambda t: 1 + 0.2 * (1 - t), lambda t: 4 * (1 - t) ** 2, 0.2, 0.6),
    'gen': (lambda t: 1 + 0.3 * np.sin(2 * t + 0.4) + 0.2 * t, lambda t: 0.3 * np.cos(t + 0.7), 0.2, 0.5)}


class Chain:
    def __init__(self, L, prof, M=200001):
        A, B, mu0, cut0 = PROFS[prof]; self.A, self.B, self.N, self.L = A, B, L, L; N = L
        n = np.arange(1, N + 1); self.a = A((n[:-1] + 0.5) / N); self.b = B(n / N)
        ev, V = eigh_tridiagonal(self.b, self.a); nF = int(np.searchsorted(ev, mu0))
        self.muF = muF = 0.5 * (ev[nF - 1] + ev[nF]); self.P = V[:, :nF] @ V[:, :nF].T; self.n0 = n0 = int(round(cut0 * N))
        D = lambda t: 4 * A(np.asarray(t, float)) ** 2 - (muF - B(np.asarray(t, float))) ** 2; self.D = D
        ts = np.linspace(0, (N + 1) / N, 100001); dd = D(ts)
        zs = [brentq(lambda t: float(D(t)), ts[i], ts[i + 1], xtol=1e-15) for i in range(len(ts) - 1) if dd[i] * dd[i + 1] < 0]
        self.left_turn, self.right_turn = dd[0] < 0, dd[-1] < 0
        zl = self.zl = zs[0] if self.left_turn else 0.0; zr = self.zr = zs[-1] if self.right_turn else (N + 1) / N
        ph = np.linspace(0, np.pi, M); t = zl + (zr - zl) * (1 - np.cos(ph)) / 2; dt = (zr - zl) / 2 * np.sin(ph)
        with np.errstate(divide='ignore', invalid='ignore'): fw = dt / np.sqrt(np.abs(D(t)))
        fw[0] = 3 * fw[1] - 3 * fw[2] + fw[3] if self.left_turn else 0.0
        fw[-1] = 3 * fw[-2] - 3 * fw[-3] + fw[-4] if self.right_turn else 0.0
        h = ph[1] - ph[0]; cw = np.concatenate([[0], np.cumsum((fw[1:] + fw[:-1]) / 2 * h)])
        self.Sspl = CubicSpline(ph, N * cw); self.T = N * cw[-1]; self.w0 = np.pi * N / self.T
        self.phi_of_t = lambda tt: np.arccos(np.clip(1 - 2 * (tt - zl) / (zr - zl), -1, 1))
        if self.left_turn:   # forbidden side: G = cosh(w0 int_t^{zl} dt/sqrt(-D)) (substitution t = zl - s^2)
            s = np.linspace(0, np.sqrt(zl - 0.5 / N), 20001)
            with np.errstate(divide='ignore', invalid='ignore'): f = 2 * s / np.sqrt(-D(zl - s * s))
            f[0] = 3 * f[1] - 3 * f[2] + f[3]; self.Fspl = CubicSpline(s, np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * (s[1] - s[0]))]))
        nn = np.arange(0, N + 2); self.Gn = self.G(nn / N); self.g = self.Gn - 0.5 * (self.Gn[n0] + self.Gn[n0 + 1]); g = self.g
        af = np.concatenate([[self.a[0]], self.a, [self.a[-1]]]); self.af = af
        ab = np.sqrt(af[1:N + 1] * af[0:N]); self.abar = np.concatenate([[ab[0]], ab])
        self.th = np.arccos(np.clip((muF - self.b) / (2 * ab), -1, 1)); self.thn = np.concatenate([[self.th[0]], self.th])
        self.phi = self.thn[n0]; self.Om = Om = 2 * np.sin(self.phi) * (g[n0 - 1] + g[n0]) * af[n0 - 1]; self.J = n0 - 1
        ns = n0 - np.arange(self.J + 1)
        self.aA = (g[ns[:-1] - 1] + g[ns[:-1]]) * af[ns[:-1] - 1] / Om; self.bA = 2 * g[ns] * (self.b[ns - 1] - muF) / Om
        self.tc = 0.5 * (self.tau(n0 / N) + self.tau((n0 + 1) / N)); self.dc = self.tau((n0 + 1) / N) - self.tau(n0 / N)
        self.Lam = 2 * np.sin(np.pi * self.tc) / (np.pi * self.dc); self.C = self.P[:n0, :n0][::-1, ::-1]
        self.xs, self.U = eigh_tridiagonal(self.bA, self.aA)

    def tau(self, t): return self.Sspl(self.phi_of_t(np.clip(np.asarray(t, float), self.zl, self.zr))) / self.T

    def G(self, t):
        t = np.asarray(t, float); out = np.cos(np.pi * self.tau(t))
        if self.left_turn and (t < self.zl).any():
            out = np.where(t < self.zl, np.cosh(self.w0 * self.Fspl(np.sqrt(np.maximum(self.zl - t, 0)))), out)
        return out

    def tf(self, tau): return self.Lam * np.sin(np.pi * (self.tc - tau) / 2) / np.sin(np.pi * (self.tc + tau) / 2)


_cache = {}


def chain(prof, L):
    if (prof, L) not in _cache:
        if len(_cache) > 12: _cache.clear()
        _cache[(prof, L)] = Chain(L, prof)
    return _cache[(prof, L)]


aMP = lambda j, phi: (j + 1.0) / (2 * np.sin(phi))
bMP = lambda j, phi: -(j + 0.5) / np.tan(phi)


def prufer(a_f, b_f, u, x, ks):
    aj, am, bj = a_f(ks), a_f(ks - 1), b_f(ks); th = np.arccos((x - bj) / (2 * np.sqrt(aj * am))); r = np.sqrt(aj / am)
    P0, P1 = np.sqrt(aj) * u[ks + 1], np.sqrt(aj) * u[ks]; Z0, Z1 = P1 / r, P0 / np.sin(th) - P1 / r / np.tan(th)
    R = np.hypot(Z0, Z1); return th, np.unwrap(np.arctan2(Z1, Z0)), R, R * np.sqrt(r * np.sin(th))


def solve(a_f, b_f, x, K, u0):
    v = np.zeros(K + 2); v[0] = u0
    for j in range(K + 1): v[j + 1] = ((x - b_f(j)) * v[j] - (a_f(j - 1) * v[j - 1] if j > 0 else 0.0)) / a_f(j)
    return v


def chain_phase(ch, beta_L=None, nlay_frac=0.05):
    """alpha_n = beta_L - Phi_n (n >= n_*), Phi_n = theta_t n + L int_{z_l}^{n/L}(thbar-theta_t) in the layer (t = z_l+s^2), then partial sums of vartheta_r."""
    N, zl = ch.N, ch.zl; A, B = ch.A, ch.B
    thbar = lambda t: np.arccos(np.clip((ch.muF - B(np.array(t))) / (2 * A(np.array(t))), -1, 1))
    thetat = float(np.round(thbar(zl + 1e-9) / np.pi) * np.pi); bL = np.pi / 4 - thetat / 2 if beta_L is None else beta_L
    nm = int(np.floor(N * (zl + nlay_frac))); Phi = np.full(N + 2, np.nan); nlay = np.arange(int(np.ceil(zl * N)), nm + 1)
    sg = np.linspace(0, np.sqrt(nlay[-1] / N - zl), 20001); fg = np.array([2 * s * (float(thbar(zl + s * s)) - thetat) for s in sg])
    cs = CubicSpline(sg, np.concatenate([[0], np.cumsum((fg[1:] + fg[:-1]) / 2 * (sg[1] - sg[0]))]))
    Phi[nlay] = thetat * nlay + N * cs(np.sqrt(np.maximum(nlay / N - zl, 0)))
    Phi[nm + 1:N + 1] = Phi[nm] + np.cumsum(0.5 * (ch.thn[nm:N] + ch.thn[nm + 1:N + 1]))
    return bL - Phi


def evec_t(ch, xt, C1=4, dJ=0.06):
    J, phi, n0, aA, bA = ch.J, ch.phi, ch.n0, ch.aA, ch.bA
    r = np.argmin(abs(ch.xs - xt)); x = ch.xs[r]; u = np.concatenate([ch.U[:, r] * np.sign(ch.U[0, r]), [0.0]])
    n1 = int(np.ceil(C1 * (1 + abs(x)))); N0 = 2 * n1; K = 2 * N0; Jp = n0 - int(np.ceil(ch.N * (ch.zl + dJ))); ks = np.arange(n1, Jp + 1)
    v = solve(lambda j: aMP(j, phi), lambda j: bMP(j, phi), x, Jp + 2, u[0])
    thA, alA, RA, RtA = prufer(lambda j: aA[j], lambda j: bA[j], u, x, ks)
    thM, alM, RM, RtM = prufer(lambda j: aMP(j, phi), lambda j: bMP(j, phi), v, x, ks)
    da = alA - alM; da -= 2 * np.pi * np.round(da[0] / (2 * np.pi)); dth = thA - thM
    cs = np.cumsum(dth); vt = -(cs - cs[0]) + 0.5 * (dth - dth[0]); beta = alM + vt
    m = ks + 0.5; eps = alM + m * phi - x * np.log(m) - (np.pi / 4 + x * np.log(2 * np.sin(phi)) - loggamma(0.5 + 1j * x).imag)
    return dict(x=x, u=u, v=v, n1=n1, N0=N0, K=K, ks=ks, Jp=Jp, beta=beta, eps=(eps + np.pi) % (2 * np.pi) - np.pi, fa=np.hypot(u[n1 + 1], u[n1]) * np.sqrt(aA[n1]),
                RtM=RtM, da=da, vt=vt)


def kern(ch, alpha, rows, cols, lay_to=0.05):
    N = ch.N; tau = ch.tau(np.arange(N + 2) / N); c = np.full(N + 2, np.nan)
    c[1:N + 1] = 1 / (2 * ch.abar[1:N + 1] * np.sin(ch.th)) / ch.T; tt = np.arange(N + 2) / N; lay = (tt > ch.zl + 1e-12) & (tt < ch.zl + lay_to)
    with np.errstate(all='ignore'): c[lay] = 1 / np.sqrt(ch.D(tt[lay])) / ch.T
    m, n = rows[:, None], cols[None, :]
    return 0.5 * np.sqrt(c[m] * c[n]) * (-np.sin(alpha[n] - alpha[m]) / np.sin(np.pi * (tau[m] - tau[n]) / 2) + np.sin(alpha[n] + alpha[m]) / np.sin(np.pi * (tau[m] + tau[n]) / 2))


def gapint(a, b, x, tj):
    ls = np.linspace(np.log(a), np.log(b), 4001); return simpson(np.exp(0.5 * ls + 1j * x * ls) / (np.exp(ls) - tj), x=ls)


def glue(ch, e, jrow):
    L, n0, N, x, K, Jp = ch.L, ch.n0, ch.N, e['x'], e['K'], e['Jp']; tau = ch.tau(np.arange(N + 2) / N); tt = np.arange(N + 2) / N
    c = np.full(N + 2, np.nan); c[1:N + 1] = 1 / (2 * ch.abar[1:N + 1] * np.sin(ch.th)) / ch.T; lay = (tt > ch.zl + 1e-12) & (tt < ch.zl + 0.05)
    with np.errstate(all='ignore'): c[lay] = 1 / np.sqrt(ch.D(tt[lay])) / ch.T
    n = n0 - np.arange(K + 1, Jp + 1); tc, Lam = ch.tc, ch.Lam
    tp = lambda s: Lam * np.pi * np.sin(np.pi * tc) / (2 * np.sin(np.pi * (tc + s) / 2) ** 2)
    tj = ch.tf(tau[n0 - jrow]); G = lambda t: t ** (1j * x) / (t - tj) / np.sqrt(t); tk = ch.tf(tau[n]); tkm = Lam ** 2 / tk
    S1 = np.sum(c[n] * tp(tau[n]) * G(tk)) + np.sum(c[n] * tp(-tau[n]) * G(tkm))
    mj = jrow + 0.5; Mmax = 4_000_000; kk = np.arange(K + 1, Mmax + 1) + 0.5
    S0 = np.sum(kk ** (1j * x) / (kk - mj) / np.sqrt(kk)) + (Mmax + 1.0) ** (-0.5 + 1j * x) / (0.5 - 1j * x)
    return S1 - S0, gapint(tk[-1], Lam ** 2 / tk[-1], x, tj)


LS = [200, 400, 800, 1600]
print('[1] calibration L*max_{|x_r|<=2.5}|<u_r,Cu_r>-nu(2 pi x_r)|, L = %s' % LS)
for prof in ('ho', 'ntrap', 'halfL', 'half', 'gen'):
    v = []
    for L in LS:
        ch = chain(prof, L); sel = np.where(np.abs(ch.xs) <= 2.5)[0]
        lam = np.array([ch.U[:, r] @ ch.C @ ch.U[:, r] for r in sel]); v.append(L * np.abs(lam - nu(2 * np.pi * ch.xs[sel])).max())
    check(bdd(v, 6.0) and flat(v, 2.5), '%s (turning ends L/R: %s/%s): L*max error = %s, bounded and not growing: the rate L^-1' % (prof, ch.left_turn, ch.right_turn, np.round(v, 2)))

print('[2] Maslov locking (block side turning end), x_r nearest 0.3: L max|q-l pi| (K<k<=J\'), and the Dirichlet-phase negative control max|q-l pi|')
for prof in ('ho', 'ntrap', 'halfL'):
    v, w = [], []
    for L in LS:
        ch = chain(prof, L); e = evec_t(ch, 0.3); n0 = ch.n0; nk = n0 - e['ks']; tk = ch.tf(ch.tau(nk / L)); sel = e['ks'] >= e['K']; o = []
        for bb in (None, np.pi / 2):
            q = chain_phase(ch, beta_L=bb)[nk] + e['beta'] - e['x'] * np.log(tk / ch.Lam) - e['eps']
            q = q[sel]; o.append(np.abs(q - np.round(np.median(q) / np.pi) * np.pi).max())
        v.append(L * o[0]); w.append(o[1])
    check(bdd(v, 40.0) and min(w) > 0.5, '%s: Maslov L*max|q-l pi| = %s bounded; Dirichlet phase pi/2: max|q-l pi| = %s is O(1) (locking broken)' % (prof, np.round(v, 2), np.round(w, 2)))

print('[3] orbit kernel with the Maslov phase: L*sep*|P-K_orb|, rows j<12, columns from 0.06 past the turning point to the cut')
for prof in ('ho', 'ntrap', 'halfL'):
    v, w = [], []
    for L in LS[:3]:
        ch = chain(prof, L); n0, N = ch.n0, ch.N; rows = n0 - np.arange(12)
        cols = np.arange(int(np.ceil(N * (ch.zl + 0.06))), n0 - 30); sep = (rows[:, None] - cols[None, :]).astype(float); Pm = ch.P[np.ix_(rows - 1, cols - 1)]
        v.append(np.abs((Pm - kern(ch, chain_phase(ch), rows, cols)) * L * sep).max()); w.append(np.abs((Pm - kern(ch, chain_phase(ch, beta_L=np.pi / 2), rows, cols)) * L * sep).max())
    check(bdd(v, 2.0) and w[-1] > 1.5 * w[0] and w[-1] > 3 * v[-1], '%s: L*sep*|P-K_orb| = %s bounded (K_t); Dirichlet-phase control %s grows with L' % (prof, np.round(v, 3), np.round(w, 2)))

print('[4] half-chain (K_t\'): block end Dirichlet, turning end on the far side, orbit kernel on the full left-of-cut range with the Dirichlet phase at the block end')
v = []
for L in LS[:3]:
    ch = chain('half', L); N, n0, zr = ch.N, ch.n0, ch.zr; th = ch.thn; w = 1 / (2 * ch.abar[1:N + 1] * np.sin(ch.th)); wf = np.concatenate([[w[0]], w])
    S = np.concatenate([[0.0], np.cumsum(0.5 * (wf[:-1] + wf[1:]))]); nc = int(np.floor(N * (zr - 0.05))); tc_ = nc / N
    gg = lambda s: 2 * s / np.sqrt(float(ch.D(zr - s * s))) if s > 1e-7 else 2 / np.sqrt(float(ch.D(zr - 1e-14)) / 1e-14)
    ss = np.linspace(0, np.sqrt(zr - tc_), 4001); Tt = S[nc] + N * simpson([gg(s) for s in ss], x=ss)
    tau, c = S / Tt, wf / Tt; Phi = np.cumsum(th[1:]) - 0.5 * (th[1:] - th[1]); alpha = np.concatenate([[np.nan], np.pi / 2 - Phi])
    rows = n0 - np.arange(12); cols = np.arange(8, n0 - 20); m, n = rows[:, None], cols[None, :]
    Kk = 0.5 * np.sqrt(c[m] * c[n]) * (-np.sin(alpha[n] - alpha[m]) / np.sin(np.pi * (tau[m] - tau[n]) / 2) + np.sin(alpha[n] + alpha[m]) / np.sin(np.pi * (tau[m] + tau[n]) / 2))
    v.append(np.abs((ch.P[np.ix_(rows - 1, cols - 1)] - Kk) * L * (rows[:, None] - cols[None, :])).max())
check(bdd(v, 1.0), 'half: L*sep*|P-K_orb| = %s bounded (half-chain kernel input (K_t\'))' % np.round(v, 3))

print('[5] layer cancellation and the layer-dropped negative control (ho and ntrap, x_r nearest 0.4)')
for prof in ('ho', 'ntrap'):
    se, sl, ra, rp, tr, trL = [], [], [], [], [], []
    for L in LS[:3]:
        ch = chain(prof, L); e = evec_t(ch, 0.4); x, u, v_, Jp, K, N0, n0, phi = e['x'], e['u'], e['v'], e['Jp'], e['K'], e['N0'], ch.n0, ch.phi
        cinf = np.pi / 4 + x * np.log(2 * np.sin(phi)) - loggamma(0.5 + 1j * x).imag; tJ = ch.tf(ch.tau((n0 - Jp) / L)); Zinf = e['RtM'][-1]; nu_ = nu(2 * np.pi * x)
        q = np.arange(K + 1); k = np.arange(K + 1, Jp + 1); kl = np.arange(Jp + 1, n0); fe, fl, fs = [], [], []
        for jj in range(0, N0 + 1, max(1, N0 // 4)):
            Parc = np.where(q == jj, 1 - phi / np.pi, -np.sin((q - jj) * phi) / (np.pi * np.where(q == jj, 1, q - jj)))
            Fe = ch.C[jj, k] @ u[k] - nu_ * v_[jj] + Parc @ v_[q]; Fl = ch.C[jj, kl] @ u[kl]
            pred = np.imag(np.exp(1j * (cinf - (jj + 0.5) * phi)) * Zinf * gapint(tJ, ch.Lam ** 2 / tJ, x, ch.tf(ch.tau((n0 - jj) / L)))) / (np.sqrt(2) * np.pi)
            fe.append(abs(Fe)); fl.append(abs(Fl)); fs.append((abs(Fe - pred), abs(Fe + Fl)))
        se.append(np.sqrt(L) * max(fe)); sl.append(np.sqrt(L) * max(fl)); fs = np.array(fs); ra.append(L * fs[:, 1].max() / e['fa']); rp.append(L * fs[:, 0].max() / e['fa'])
        rows = np.arange(N0 + 1); den = u[rows] @ u[rows]; lam_f = (u[rows] @ (ch.C[rows] @ u[:n0])) / den; lam_t = (u[rows] @ (ch.C[rows][:, :Jp + 1] @ u[:Jp + 1])) / den
        tr.append(np.sqrt(L) * abs(lam_t - nu_)); trL.append(L * abs(lam_f - nu_))
    check(bdd(se, 5.0) and bdd(sl, 5.0) and bdd(ra, 12.0) and bdd(rp, 12.0), '%s: sqrt(L)|F^ell| = %s, sqrt(L)|F^lay| = %s (both L^-1/2), L|F^ell+F^lay|/a = %s and L|F^ell-pred|/a = %s bounded: the layer cancels the elliptic far part, which is the gap-integral prediction' % (prof, np.round(se, 2), np.round(sl, 2), np.round(ra, 2), np.round(rp, 2)))
    check(bdd(trL, 6.0) and min(tr) > 0.05 and flat(tr, 2.0), '%s: negative control, dropping the layer: sqrt(L)|lam_trunc-nu| = %s flat (error L^-1/2), with the layer L|lam-nu| = %s bounded' % (prof, np.round(tr, 3), np.round(trL, 3)))

print('[6] gapped glue: L|L_frak + G_gap| (lattice sum over the elliptic zone vs minus the gap integral), ho and ntrap, x_r nearest 0.4')
for prof in ('ho', 'ntrap'):
    v = []
    for L in LS[:3]:
        ch = chain(prof, L); e = evec_t(ch, 0.4); v.append(max(L * abs(sum(glue(ch, e, jr))) for jr in (0, e['N0'] // 2, e['N0'])))
    check(bdd(v, 25.0), '%s: L|L_frak + G_gap| = %s bounded (lem:tcT3)' % (prof, np.round(v, 2)))

print('[7] exponents (exact rational arithmetic; the lines 1-7c/2 (thm:tcRed) and 1-2c (thm:sharpturn) are proved at turning ends, given (G)): sup over c in (0,1/2) of min(1-7c/2, 2kc, phase, 1-c)')


def optimum(lines, cmax=Fr(1, 2)):
    cands = {cmax} | {(a1 - a2) / (b2 - b1) for (a1, b1) in lines for (a2, b2) in lines if b1 != b2}; best = None
    for c in cands:
        if 0 < c < cmax:
            val = min(a + b * c for a, b in lines)
            if best is None or val > best[0]: best = (val, c)
    return best


b0, c0 = optimum([(Fr(1), Fr(-7, 2)), (Fr(0), Fr(2)), (Fr(1, 3), Fr(-4)), (Fr(1), Fr(-1))])
check((b0, c0) == (Fr(1, 9), Fr(1, 18)) and b0 == Fr(4, 9) * Fr(1, 4), 'calibration L^-1 with the PAPER phase 1/3-4c, k=1: b = %s at c* = %s (Renyi n > %s), EQUAL to the current b_* = (4/9)(1/4) = %s of prop:renyiosc: the calibration rate alone gives no gain' % (b0, c0, 1 / b0, Fr(1, 9)))
check(all(Fr(1) - Fr(7, 2) * c > Fr(1, 3) - 4 * c for c in (Fr(i, 1000) for i in range(1, 500))), 'with the paper phase the calibration line 1-7c/2 never binds on (0,1/2): the binding lines are 2kc and the phase')
for k in (1, 2, 3, 4):
    bs, cs = optimum([(Fr(1), Fr(-7, 2)), (Fr(0), Fr(2 * k)), (Fr(1), Fr(-2)), (Fr(1), Fr(-1))])
    check(bs == Fr(4 * k, 4 * k + 7) and cs == Fr(2, 4 * k + 7) < Fr(1, 2), 'k=%d with the SHARP phase 1-2c (thm:sharpturn): b = %s = 4k/(4k+7), c* = %s = 2/(4k+7) (Renyi n > %s)' % (k, bs, cs, 1 / bs))

print('RESULT: ' + ('ALL PASS' if not FAIL else 'FAIL (%d): %s' % (len(FAIL), '; '.join(FAIL))))
sys.exit(1 if FAIL else 0)
