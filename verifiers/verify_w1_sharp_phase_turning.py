#!/usr/bin/env python3
"""Verifier for notes/sharp_phase_turning.tex: the sharp Sturm phase of the travel-time block of a chain with a simple TURNING end on
the block side (numerical evidence for thm:sharpturn, which is class H under (G_T); exact checks for the proved identities lem:turnslope, lem:tdecomp).
Chains as in verify_w1_calibration_turning.py (a_n = A(n/L), b_n = B(n/L), N = L, mu_F mid-gap, cut n0, corner coordinate j = n0-n):
  ho (lattice harmonic trap, cut 0.42), ntrap (asymmetric trap), halfL (turning end on the block side only), half (Dirichlet block side, turning end on the far
  side), gen (two Dirichlet ends, control).  J' = n0 - ceil(L (z_l + 0.1)) is the end of the elliptic range (z_l = 0 at a Dirichlet end).
  [1] Sturm phase Theta = alpha^u_{J'} - beta (continuous in x on |x|<=3; beta = angle of Z^f_{J'}, f the Dirichlet-end solution f_{J+1}=0):
      Theta is increasing, its pi-levels are the eigenvalues of A-hat (to 1e-6), and L*max|Theta(x)-Theta(0)-[x log(LF)-argGamma(1/2+ix)+argGamma(1/2)]|
      <= (1+M)^2 log L, flat up to log L, L = 200..1600; slope error L*a_1 bounded after the gamma_cut correction (eq:slopeTT), and the correction is visible.
      NEGATIVE control: dropping the far-end slope lambda* (treating the turning end as Dirichlet) leaves an O(1) error.
  [2] far-end phase beta (thm:farphase): beta(x)-beta(0) = Phi^T_m(x Omega_T) - Phi^T_m(0) + O(1/L) (Langer phase of the block chain T, built from the
      block coefficients) and beta'(0) = -lambda*, lambda* = log(Lambda/t_{J'}); NEGATIVE control: the opposite sign of Phi^T.
  [3] mass form: lambda_D(x) = sum_{i>J'} f_i^2/N_{J'} = lambda* + O(1/L) at x = 0, +-1, +-3 (the content of (M) for T).
  [4] exact identities: int_0^{tau_m} pi sin(pi tau_c)/(cos pi tau - cos pi tau_c) dtau = log(Lambda/t_m) (closed form); Omega_T S^T_m(0) = lambda* + O(1/L)
      (lem:turnslope), S^T_m the Langer travel integral of the block symbol.
  [5] exponent arithmetic (exact rationals, conditional on the stated lines; says nothing about the chains).
Exits nonzero on failure.  Runs in well under 120 s."""
import sys
from fractions import Fraction as Fr
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import loggamma
from scipy.integrate import simpson, quad

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok: FAIL.append(msg)


PROFS = {
    'ho': (lambda t: np.ones_like(t), lambda t: 4 * (2 * t - 1) ** 2, 0.0, 0.42),
    'ntrap': (lambda t: 1 + 0.25 * np.sin(2 * np.pi * t), lambda t: 3 * (2 * t - 1) ** 2 + 0.8 * (2 * t - 1) ** 3, -0.5, 0.45),
    'half': (lambda t: 1 + 0.2 * t, lambda t: 4 * t ** 2, 0.2, 0.4),
    'halfL': (lambda t: 1 + 0.2 * (1 - t), lambda t: 4 * (1 - t) ** 2, 0.2, 0.6),
    'gen': (lambda t: 1 + 0.3 * np.sin(2 * t + 0.4) + 0.2 * t, lambda t: 0.3 * np.cos(t + 0.7), 0.2, 0.5)}


class Chain:
    """Chain of the calibration_turning verifier, reduced to what the block needs (no projector)."""
    def __init__(self, L, prof, M=200001):
        A, B, mu0, cut0 = PROFS[prof]; self.A, self.B, self.N, self.L = A, B, L, L; N = L
        n = np.arange(1, N + 1); a = A((n[:-1] + 0.5) / N); b = B(n / N)
        ev = eigh_tridiagonal(b, a, eigvals_only=True); nF = int(np.searchsorted(ev, mu0))
        self.muF = muF = 0.5 * (ev[nF - 1] + ev[nF]); self.n0 = n0 = int(round(cut0 * N))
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
        if self.left_turn:
            s = np.linspace(0, np.sqrt(zl - 0.5 / N), 20001)
            with np.errstate(divide='ignore', invalid='ignore'): f = 2 * s / np.sqrt(-D(zl - s * s))
            f[0] = 3 * f[1] - 3 * f[2] + f[3]; self.Fspl = CubicSpline(s, np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * (s[1] - s[0]))]))
        nn = np.arange(0, N + 2); self.Gn = self.G(nn / N); self.g = g = self.Gn - 0.5 * (self.Gn[n0] + self.Gn[n0 + 1])
        af = np.concatenate([[a[0]], a, [a[-1]]]); ab = np.sqrt(af[1:N + 1] * af[0:N]); abar = np.concatenate([[ab[0]], ab])
        th = np.arccos(np.clip((muF - b) / (2 * ab), -1, 1)); thn = np.concatenate([[th[0]], th])
        self.phi = thn[n0]; self.Om = Om = 2 * np.sin(self.phi) * (g[n0 - 1] + g[n0]) * af[n0 - 1]; self.J = n0 - 1
        ns = n0 - np.arange(self.J + 1)
        self.aA = (g[ns[:-1] - 1] + g[ns[:-1]]) * af[ns[:-1] - 1] / Om; self.bA = 2 * g[ns] * (b[ns - 1] - muF) / Om
        self.tc = 0.5 * (self.tau(n0 / N) + self.tau((n0 + 1) / N)); self.dc = self.tau((n0 + 1) / N) - self.tau(n0 / N)
        self.Lam = 2 * np.sin(np.pi * self.tc) / (np.pi * self.dc); self.ccut = 0.5 * (self.G(n0 / N) + self.G((n0 + 1) / N))
        self.gam = Om * self.T / (2 * np.pi * np.sin(np.pi * self.tc))   # gamma_cut

    def tau(self, t): return self.Sspl(self.phi_of_t(np.clip(np.asarray(t, float), self.zl, self.zr))) / self.T

    def G(self, t):
        t = np.asarray(t, float); out = np.cos(np.pi * self.tau(t))
        if self.left_turn and (t < self.zl).any():
            out = np.where(t < self.zl, np.cosh(self.w0 * self.Fspl(np.sqrt(np.maximum(self.zl - t, 0)))), out)
        return out

    def tf(self, tau): return self.Lam * np.sin(np.pi * (self.tc - tau) / 2) / np.sin(np.pi * (self.tc + tau) / 2)

    def Jp(self, d1=0.1): return self.n0 - int(np.ceil(self.L * (self.zl + d1)))


_cache = {}


def chain(prof, L):
    if (prof, L) not in _cache:
        if len(_cache) > 8: _cache.clear()
        _cache[(prof, L)] = Chain(L, prof)
    return _cache[(prof, L)]


def zang(ch, x, Jp, which):
    """Pruefer angle of Z = S^{-1}Psi at Jp for the corner solution u (u_{-1}=0) or the Dirichlet-end solution f (f_{J+1}=0), vectorised over x; also N, sum_{i>Jp} f_i^2."""
    aA, bA, J = ch.aA, ch.bA, ch.J; x = np.asarray(x, float); mass = np.zeros_like(x)
    if which == 'u':
        um, u = np.zeros_like(x), np.ones_like(x)
        for j in range(0, Jp + 1):
            un = ((x - bA[j]) * u - (aA[j - 1] if j > 0 else 0.0) * um) / aA[j]; um, u = u, un
            if j % 64 == 0: s = np.abs(u) + np.abs(um); u, um = u / s, um / s
        v0, v1 = u, um
    else:
        fp, f = np.zeros_like(x), np.ones_like(x); mass = f * f
        for j in range(J, Jp, -1):
            fn = ((x - bA[j]) * f - (aA[j] if j < J else 0.0) * fp) / aA[j - 1]; fp, f = f, fn
            mass = mass + f * f
            if j % 64 == 0: s = np.abs(f) + np.abs(fp); f, fp, mass = f / s, fp / s, mass / s ** 2
        v0, v1 = fp, f; mass = mass - f * f   # sum over i > Jp (exclude f_{Jp})
        # note: f here is f_{Jp+1}? loop ends with f = f_{Jp}: fp = f_{Jp+1}
    aj, am, bj = aA[Jp], aA[Jp - 1], bA[Jp]; th = np.arccos((x - bj) / (2 * np.sqrt(aj * am))); r = np.sqrt(aj / am)
    P0, P1 = np.sqrt(aj) * v0, np.sqrt(aj) * v1; Z0, Z1 = P1 / r, P0 / np.sin(th) - P1 / r / np.tan(th)
    N = (r * P0 ** 2 + P1 ** 2 / r - 2 * P0 * P1 * np.cos(th)) / np.sin(th)
    return np.unwrap(np.arctan2(Z1, Z0)), N, mass


def theta_run(ch, M, dx=0.02):
    Jp = ch.Jp(); xs = np.arange(-M, M + dx / 2, dx); i0 = np.argmin(abs(xs))
    au, _, _ = zang(ch, xs, Jp, 'u'); af, _, _ = zang(ch, xs, Jp, 'f'); Th = au - af; Th -= Th[i0]
    LF = 2 * np.sin(ch.phi) * ch.Lam; ag = loggamma(0.5 + 1j * xs).imag; ag -= ag[i0]
    return xs, Th, xs * np.log(LF) - ag, af - af[i0], Jp, LF


def lam_star(ch, Jp): return np.log(ch.Lam / ch.tf(ch.tau((ch.n0 - Jp) / ch.L)))


def langer(ch, E, tJ):
    """Phi^T_m(E) - theta_t*m-free part: L int_{t_p}^{tJ}(thetabar^T_E - theta_t) dt and S^T = L int (Dbar^T_E)^{-1/2}, site-centred symbol of the block chain T."""
    mu, L = ch.muF, ch.L
    sym = lambda t: (4 * (ch.G(t) - ch.ccut) * ch.A(t - 0.5 / L), 2 * (ch.G(t) - ch.ccut) * (ch.B(t) - mu))
    Dt = lambda t: sym(t)[0] ** 2 - (E - sym(t)[1]) ** 2
    tp = brentq(lambda t: float(Dt(t)), ch.zl - 0.02, ch.zl + 0.02, xtol=1e-14)
    s = np.linspace(1e-9, np.sqrt(tJ - tp), 6001); t = tp + s ** 2; a2, b = sym(t); th = np.arccos(np.clip((E - b) / a2, -1, 1))
    tt = np.pi * (th[1] > np.pi / 2); Dv = a2 ** 2 - (E - b) ** 2
    s1 = np.linspace(0.01, np.sqrt(tJ - tp), 6001); a1, b1 = sym(tp + s1 ** 2); f1 = 2 * s1 / np.sqrt(a1 ** 2 - (E - b1) ** 2)   # f(s) = f0 + f1 s^2 near 0
    q = (f1[1] - f1[0]) / (s1[1] ** 2 - s1[0] ** 2); q0 = f1[0] - q * s1[0] ** 2
    return L * simpson(2 * s * (th - tt), x=s), L * (simpson(f1, x=s1) + q0 * 0.01 + q * 0.01 ** 3 / 3)


LS = [200, 400, 800, 1600]
M = 3.0
print('[1] sharp Sturm phase at turning ends, |x|<=%g, L = %s' % (M, LS))
for prof in ('ho', 'ntrap', 'halfL', 'half', 'gen'):
    raw, cor, a1, rem, neg, lev, inc = [], [], [], [], [], [], True
    for L in LS:
        ch = chain(prof, L); xs, Th, pred, daf, Jp, LF = theta_run(ch, M); inc &= bool(np.all(np.diff(Th) > 0))
        res = Th - pred - xs * (ch.gam - 1) * np.log(LF); A = np.vstack([xs, xs ** 2, xs ** 3, xs ** 4]).T; co = np.linalg.lstsq(A, res, rcond=None)[0]
        raw.append(L * np.abs(Th - pred).max()); cor.append(L * np.abs(res).max()); a1.append(L * abs(co[0])); rem.append(L * np.abs(res - A @ co).max())
        if ch.left_turn:   # negative control: no far-end slope (Dirichlet-type end)
            neg.append(np.abs(Th - pred + xs * lam_star(ch, Jp)).max())
        ev = eigh_tridiagonal(ch.bA, ch.aA, eigvals_only=True); ev = ev[np.abs(ev) < 2.5]
        a, _, _ = zang(ch, ev, Jp, 'u'); b, _, _ = zang(ch, ev, Jp, 'f'); d = (a - b) / np.pi; lev.append(np.abs(d - np.round(d)).max())
    bound = (1 + M) ** 2 * np.log(np.array(LS))
    check(inc and max(lev) < 1e-6, '%s: Theta increasing on the grid, pi-levels at the eigenvalues (max dist %.1e)' % (prof, max(lev)))
    check(np.all(np.array(cor) <= bound) and cor[-1] <= 2.5 * cor[0] + 5, '%s (turning L/R %s/%s): L max|res| = %s (gamma_cut-corrected slope), raw %s; bound (1+M)^2 log L = %s' % (prof, ch.left_turn, ch.right_turn, np.round(cor, 1), np.round(raw, 1), np.round(bound, 0)))
    check(max(a1) < 4.0 and max(rem) < 8.0, '%s: L*|coefficient of x| = %s bounded (slope = log LF + (gamma_cut-1) log L + O(1/L)); oscillatory remainder L*max = %s flat' % (prof, np.round(a1, 2), np.round(rem, 2)))
    if neg: check(min(neg) > 0.3, '%s: NEGATIVE control, far-end slope dropped: max error %s is O(1)' % (prof, np.round(neg, 2)))

print('[2] far-end phase beta: Langer phase of the block chain T; slope -lambda*')
for prof in ('ho', 'ntrap', 'halfL'):
    r1, r2, r3, r4 = [], [], [], []
    for L in LS:
        ch = chain(prof, L); Jp = ch.Jp(); xs = np.arange(-M, M + 0.01, 0.1); _, _, _, daf, _, _ = theta_run(ch, M, dx=0.02)
        daf = daf[::5]; xs5 = np.arange(-M, M + 0.001, 0.1)[:len(daf)]; tJ = (ch.n0 - Jp) / L; P0 = langer(ch, 0.0, tJ)[0]
        ph = np.array([langer(ch, x * ch.Om, tJ)[0] for x in xs5]) - P0; res = daf - ph
        A = np.vstack([xs5, xs5 ** 2]).T; co = np.linalg.lstsq(A, daf, rcond=None)[0]
        r1.append(L * np.abs(res).max()); r2.append(L * abs(co[0] + lam_star(ch, Jp))); r3.append(np.abs(daf + ph).max()); r4.append(co[1])
    check(max(r1) < 12 and max(r2) < 8 and min(r3) > 0.5, '%s: L max|beta-beta(0)-(Phi^T(E)-Phi^T(0))| = %s, L|beta\'(0)+lambda*| = %s bounded; NEGATIVE control (wrong sign of Phi^T): %s is O(1); fitted x^2 coefficient %s is O(1/L)' % (prof, np.round(r1, 2), np.round(r2, 2), np.round(r3, 2), np.round(r4, 4)))

print('[3] mass form: lambda_D(x) = sum_{i>J\'} f_i^2 / N_{J\'} vs lambda* = log(Lambda/t_{J\'})')
for prof in ('ho', 'ntrap', 'halfL'):
    v = []
    for L in LS:
        ch = chain(prof, L); Jp = ch.Jp(); xv = np.array([0.0, 1.0, -1.0, 3.0, -3.0]); _, N, mass = zang(ch, xv, Jp, 'f')
        v.append(L * np.abs(mass / N - lam_star(ch, Jp)).max())
    check(max(v) < 20, '%s: L max_x|lambda_D(x)-lambda*| = %s bounded (the O(1) mass error of (M) is O(1/L) here)' % (prof, np.round(v, 2)))

print('[4] exact identities')
for prof in ('ho', 'ntrap', 'halfL', 'half'):
    ch = chain(prof, 800); tc = ch.tc; tm = ch.tau((ch.n0 - ch.Jp()) / ch.L)
    I = quad(lambda s: np.pi * np.sin(np.pi * tc) / (np.cos(np.pi * s) - np.cos(np.pi * tc)), 0, tm, epsabs=1e-13)[0]
    check(abs(I - np.log(ch.Lam / ch.tf(tm))) < 1e-9, '%s: int_0^tau_m pi sin(pi tau_c)/(cos pi tau - cos pi tau_c) = log(Lambda/t_m) (%.12f vs %.12f)' % (prof, I, np.log(ch.Lam / ch.tf(tm))))
v = {}
for prof in ('ho', 'ntrap', 'halfL'):
    w = []
    for L in LS:
        ch = chain(prof, L); Jp = ch.Jp(); w.append(L * abs(ch.Om * langer(ch, 0.0, (ch.n0 - Jp) / L)[1] - lam_star(ch, Jp)))
    check(max(w) < 8, '%s: L|Omega_T S^T_m(0) - lambda*| = %s bounded (lem:turnslope)' % (prof, np.round(w, 2)))


def optimum(lines, cmax=Fr(1, 2)):
    cands = {cmax} | {(a1 - a2) / (b2 - b1) for (a1, b1) in lines for (a2, b2) in lines if b1 != b2}; best = None
    for c in cands:
        if 0 < c < cmax:
            val = min(a + b * c for a, b in lines)
            if best is None or val > best[0]: best = (val, c)
    return best


print('[5] exponent arithmetic (exact rationals; the lines are those of the cited results, nothing here concerns the chains)')
paper_cal = [(Fr(1, 4), Fr(-5, 2)), (Fr(0), Fr(2))]   # a_0 - c_* with a_0 < m_V - 3c/2 (m_V = 1/4), and the first far weight 2c
check(optimum(paper_cal + [(Fr(1, 3), Fr(-4))]) == (Fr(1, 9), Fr(1, 18)) and optimum(paper_cal + [(Fr(1), Fr(-2))]) == (Fr(1, 9), Fr(1, 18)),
      'paper calibration + first far weight: b = 1/9 at c = 1/18 with the paper phase 1/3-4c AND with the sharp phase 1-2c: the sharp phase alone gives no gain')
for k in (1, 2, 3):
    bs, cs = optimum([(Fr(1), Fr(-7, 2)), (Fr(0), Fr(2 * k)), (Fr(1), Fr(-2)), (Fr(1), Fr(-1))])
    check(bs == Fr(4 * k, 4 * k + 7) and cs == Fr(2, 4 * k + 7), 'calibration L^-1 + sharp phase + far weight k=%d: b = %s at c = %s' % (k, bs, cs))
print('RESULT: ' + ('ALL PASS' if not FAIL else 'FAIL (%d): %s' % (len(FAIL), '; '.join(FAIL))))
sys.exit(1 if FAIL else 0)
