#!/usr/bin/env python3
"""Checks for the orbit-class appendix (a research note).

Four chains in the global class (def:globalclass; C^4 coefficients, one layer), N = L sites, a_n = A(n/L), b_n = B(n/L):
  harm: A = 1, B = 4(2t-1)^2, Fermi level 0 (the lattice harmonic trap of Fig. 4);
  nonq: A = 1 + 0.25 sin(2 pi t), B = 3(2t-1)^2 + 0.8(2t-1)^3, Fermi level -0.5 (non-quadratic, varying hopping);
  halfD, halfT: half traps (a Dirichlet end in the allowed region and one turning point), with the Dirichlet end in block A
  (cut 0.42) and with the turning point in block A (cut 0.6).
The profile g is sampled from the continuum orbit profile G of lem:trapprofile (cos of the orbit travel time,
continued by +-cosh of the forbidden travel time), centred at the cut n0. Here the cosh continuation runs to the chain ends;
def:tt holds the profile constant on the far zones beyond t_- - delta_0, which changes [T,P] by an exponentially small amount
(checked in verify_w1_krawtchouk.py, C).

  [1] lem:trapprofile: G is C^1 across both turning points at omega0 = pi/T_orb, and is not at 1.1 omega0.
  [2] lem:fsdiv: L^3 max|R_nm| over n, m outside the 8 end sites stays bounded (R = Q - {H, B1}, B1 of lem:fsdiv Step 2);
      L^2 max|R| on the rows at a Dirichlet end stays bounded.
  [3] lem:ttwkb(i): L(E_{k+1}-E_k) near the Fermi level is bounded above and below, and the two-step gaps
      E_{nF+2}-E_{nF}, E_{nF+1}-E_{nF-1} exceed 1.5 omega.  End sites: ||P e_n|| or ||(1-P) e_n|| (n <= 8) is tiny.
  [4] prop:ttcomm: L^2 ||[T,P]|| stays bounded.
  [5] thm:ttphase: the eigenvalues x_r of A-hat with |x_r| < 1.5 satisfy Theta_mod(x_r) = const mod pi, with the orbit F.
  [6] thm:cbglobal: Tr C(1-C) against (log(LF) + 1 + gamma_E)/(2 pi^2) with the orbit F.
  [7] lem:farturn: the far-end mass ratio lambda_D of the block at x = 0 against the orbit integral over [t_-, t_- + 0.1]
      (chains whose block A ends at a turning point).
  [8] cor:orbits: in a non-resonant double well, the correlation matrix of the cut equals that of the orbit of the cut
      (the chain cut at the barrier midpoint) up to rounding.
Numerical evidence for the stated asymptotics (the proofs are in the paper); exits nonzero if a check fails.
"""
import sys
import numpy as np
import scipy.linalg as sl
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import loggamma

# (A, A', B, B', Fermi level, cut position n0/L)
ONE, ZERO = (lambda t: 1.0 + 0 * t), (lambda t: 0 * t)
TRAPS = {
    'harm': (ONE, ZERO, lambda t: 4 * (2 * t - 1) ** 2, lambda t: 16 * (2 * t - 1), 0.0, 0.42),
    'nonq': (lambda t: 1 + 0.25 * np.sin(2 * np.pi * t), lambda t: 0.5 * np.pi * np.cos(2 * np.pi * t),
             lambda t: 3 * (2 * t - 1) ** 2 + 0.8 * (2 * t - 1) ** 3, lambda t: 12 * (2 * t - 1) + 4.8 * (2 * t - 1) ** 2, -0.5, 0.42),
    # half traps: a Dirichlet end in the allowed region and one turning point
    'halfD': (ONE, ZERO, lambda t: 6 * t ** 2, lambda t: 12 * t, 0.5, 0.42),               # Dirichlet end in block A
    'halfT': (lambda t: 1 + 0.2 * t, lambda t: 0.2 + 0 * t, lambda t: 6 * (1 - t) ** 2, lambda t: -12 * (1 - t), 0.5, 0.6),  # turning point in block A
}
DELTA = 0.1  # far-end stretch of lem:farturn
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def tiny(x, floor=1e-12):
    # rounding-level quantities are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


GU, GW = np.polynomial.legendre.leggauss(60)      # nodes on [-1, 1]
RU, RW = np.polynomial.legendre.leggauss(30)
RU, RW = 0.5 * (RU + 1), 0.5 * RW                 # nodes on [0, 1]


class Profile:
    """Orbit profile G(t) at Fermi level mu.  With D = 4A^2 - (mu - B)^2 = (y - t_*) E_*(y) at a turning point t_*,
    E_*(y) = int_0^1 D'(t_* + r (y - t_*)) dr, every travel time is int_0^U 2 du / sqrt(+-E_*(t_* +- u^2)): no singularity
    (the factorisation of the proof of lem:trapprofile), so fixed Gauss-Legendre rules are accurate to rounding."""

    def __init__(self, A, dA, B, dB, mu, omega_scale=1.0, ell=1.0):
        self.D = lambda t: 4 * A(t) ** 2 - (mu - B(t)) ** 2
        self.dD = lambda t: 8 * A(t) * dA(t) + 2 * (mu - B(t)) * dB(t)
        grid = np.linspace(0, ell, 2001)
        pos = np.where(self.D(grid) > 0)[0]
        # an orbit end is a Dirichlet node (t = 0 or t = ell = (L+1)/L) if the chain end is allowed, else a turning point
        self.dirL, self.dirR = pos[0] == 0, pos[-1] == len(grid) - 1
        self.tm = 0.0 if self.dirL else brentq(self.D, grid[pos[0] - 1], grid[pos[0]], xtol=1e-15, rtol=1e-15)
        self.tp = ell if self.dirR else brentq(self.D, grid[pos[-1]], grid[pos[-1] + 1], xtol=1e-15, rtol=1e-15)
        self.mid = 0.5 * (self.tm + self.tp)
        self.T = self.s_left(self.mid) + self.s_right(self.mid)
        self.w0 = omega_scale * np.pi / self.T

    def _E(self, ts, y):
        return np.sum(RW * self.dD(ts + np.multiply.outer(y - ts, RU)), axis=-1)

    def _time(self, ts, sign, U):
        """int_0^U 2 du / sqrt(|E_ts(ts + sign u^2)|)."""
        u = 0.5 * U * (GU + 1)
        return 0.5 * U * np.sum(GW * 2 / np.sqrt(np.abs(self._E(ts, ts + sign * u * u))))

    def _plain(self, t0, t1):  # int_t0^t1 dt / sqrt(D), D >= c on the interval (a Dirichlet end)
        u = t0 + 0.5 * (t1 - t0) * (GU + 1)
        return 0.5 * (t1 - t0) * np.sum(GW / np.sqrt(self.D(u)))

    def s_left(self, t):
        return self._plain(0.0, t) if self.dirL else self._time(self.tm, +1, np.sqrt(t - self.tm))

    def s_right(self, t):
        return self._plain(t, self.tp) if self.dirR else self._time(self.tp, -1, np.sqrt(self.tp - t))

    def f_left(self, t):
        return self._time(self.tm, -1, np.sqrt(self.tm - t))

    def f_right(self, t):
        return self._time(self.tp, +1, np.sqrt(t - self.tp))

    def s(self, t):  # orbit travel time from t_-, clamped
        if t <= self.tm:
            return 0.0
        if t >= self.tp:
            return self.T
        return self.s_left(t) if t <= self.mid else self.T - self.s_right(t)

    def G(self, t):
        """cosh(w f) before t_-, cos(w s) on the orbit, cos(wT) cosh(w f) beyond t_+ (the exponent-0 continuation;
        at w T = pi it is -cosh, and for other w the allowed-side solution also carries the exponent-1/2 part)."""
        w = self.w0
        if t < self.tm:
            return np.cosh(w * self.f_left(t))
        if t <= self.tp:
            return np.cos(w * self.s(t))
        return np.cos(w * self.T) * np.cosh(w * self.f_right(t))


def jacobi(kind, L):
    A, _, B, _, mu, _ = TRAPS[kind]
    n = np.arange(1, L + 1)
    a = A(n[:-1] / L)          # a_n links n, n+1, n = 1..L-1
    b = B(n / L)
    return a, b, mu


def run(kind, L, verbose=True):
    A, dA, B, dB, mu0, X0 = TRAPS[kind]
    a, b, _ = jacobi(kind, L)
    E, V = sl.eigh_tridiagonal(b, a)
    nF = int(np.searchsorted(E, mu0))
    muF = 0.5 * (E[nF - 1] + E[nF])
    pr = Profile(A, dA, B, dB, muF, ell=(L + 1) / L)
    sites = np.arange(1, L + 1) / L
    c = np.array([pr.G(t) for t in sites])
    n0 = int(X0 * L)                     # cut between sites n0 and n0+1 (1-based)
    g = c - 0.5 * (c[n0 - 1] + c[n0])
    H = np.diag(b - muF) + np.diag(a, 1) + np.diag(a, -1)
    omega = pr.w0 / L
    out = {}

    # [2] division defect
    adg = H @ (H @ np.diag(g) - np.diag(g) @ H) - (H @ np.diag(g) - np.diag(g) @ H) @ H
    Q = adg - omega ** 2 * np.diag(c)
    Bn = b - muF
    p = np.diff(g)                       # p_n = g_{n+1} - g_n, n = 1..L-1  (index n-1)
    gx = np.r_[pr.G(0.0), c, pr.G((L + 1) / L)] - 0.5 * (c[n0 - 1] + c[n0])   # with the node values g_0, g_{L+1}
    d2e = np.diff(gx, 2)                 # Delta^2 g_n, n = 0..L-1
    kap = 0.25 * (d2e[:-1] + d2e[1:])    # kappa_n = (D2g_{n-1} + D2g_n)/4, n = 1..L-1
    gam = a * kap
    r = -p * np.diff(Bn) - kap * (Bn[:-1] + Bn[1:])
    beta = np.empty(L)
    beta[1:-1] = 0.25 * (r[:-1] + r[1:])
    beta[0], beta[-1] = 0.5 * r[0], 0.5 * r[-1]
    B1 = np.diag(beta) + np.diag(gam, 1) + np.diag(gam, -1)
    R = Q - (H @ B1 + B1 @ H)
    inner = slice(8, L - 8)
    out['R3'] = L ** 3 * np.max(np.abs(R[inner, inner]))
    ends = [sl_ for sl_, d in ((slice(0, 8), pr.dirL), (slice(L - 8, L), pr.dirR)) if d]
    out['Rdir'] = max([L ** 2 * np.max(np.abs(R[e, :])) for e in ends], default=0.0)   # Dirichlet-end rows: O(L^-2)
    out['B1'] = L ** 2 * np.linalg.norm(B1, 2)

    # [3] levels
    win = np.abs(E - muF) < 0.3
    gaps = np.diff(E[win]) * L
    out['gapmin'], out['gapmax'] = gaps.min(), gaps.max()
    out['two_step'] = min(E[nF + 1] - E[nF - 1], E[nF] - E[nF - 2]) / omega
    Pe = np.linalg.norm(V[:8, :nF], axis=1).max()
    Qe = np.linalg.norm(V[:8, nF:], axis=1).max()
    Pe2 = np.linalg.norm(V[-8:, :nF], axis=1).max()
    Qe2 = np.linalg.norm(V[-8:, nF:], axis=1).max()
    out['end'] = max(0.0 if pr.dirL else min(Pe, Qe), 0.0 if pr.dirR else min(Pe2, Qe2))   # turning (forbidden) ends only

    # [4] commutator
    Tt = V.T @ (np.diag(g) @ H + H @ np.diag(g)) @ V
    out['comm'] = L ** 2 * np.linalg.norm(Tt[nF:, :nF], 2)

    # [5] phase law on the block A = sites 1..n0
    T = np.diag(g) @ H + H @ np.diag(g)
    abar = np.sqrt(np.r_[a[0], a] * np.r_[a, a[-1]])
    th = np.arccos((muF - b[n0 - 1]) / (2 * abar[n0 - 1]))
    Om = 2 * np.sin(th) * (g[n0 - 2] + g[n0 - 1]) * a[n0 - 2]
    xa = np.linalg.eigvalsh(T[:n0, :n0] / Om)
    tau = lambda t: pr.s(t) / pr.T
    tl, tr = tau(n0 / L), tau((n0 + 1) / L)
    LF = 4 * np.sin(th) * np.sin(np.pi * 0.5 * (tl + tr)) / (np.pi * (tr - tl))
    xw = xa[np.abs(xa) < 1.5]
    ph = (xw * np.log(LF) - np.imag(loggamma(0.5 + 1j * xw))) / np.pi
    fr = ph - np.round(ph - ph[len(ph) // 2] + 0.0) - 0  # residues relative to a common offset
    fr = (ph - ph[len(ph) // 2] + 0.5) % 1.0 - 0.5
    out['phase'] = np.max(np.abs(fr))
    out['nwin'] = len(xw)

    # [7] far-end slope lambda_D (lem:farturn), when block A ends at a turning point: Dirichlet solution of A-hat at x = 0
    # from n = 0 up to m = ceil(L(t_- + delta)), against the orbit integral
    out['lamD'], out['lamI'] = np.nan, np.nan
    Ah = T[:n0, :n0] / Om
    m = int(np.ceil(L * (pr.tm + DELTA)))
    f = np.zeros(m + 2)
    f[1] = 1.0                                       # f[n] = f_n (1-based), f_0 = 0
    for k in range(1, m + 1):
        f[k + 1] = -(Ah[k - 1, k - 1] * f[k] + (Ah[k - 1, k - 2] * f[k - 1] if k > 1 else 0)) / Ah[k - 1, k]
        if abs(f[k + 1]) > 1e100:                    # the solution grows through the forbidden region; lambda_D is a ratio
            f[:k + 2] /= abs(f[k + 1])
    am, am1, bm = Ah[m - 1, m], Ah[m - 2, m - 1], Ah[m - 1, m - 1]
    cth = -bm / (2 * np.sqrt(am * am1))
    sth = np.sqrt(1 - cth ** 2)
    Nf = am * (f[m] ** 2 + f[m + 1] ** 2 - 2 * cth * f[m] * f[m + 1]) / sth
    lamD = np.sum(f[1:m + 1] ** 2) / Nf
    tc = 0.5 * (tl + tr)
    lamI = quad(lambda u: np.pi * np.sin(np.pi * tc) / (np.cos(np.pi * u) - np.cos(np.pi * tc)), 0, tau(pr.tm + DELTA))[0]
    if not pr.dirL:
        out['lamD'], out['lamI'] = lamD - lamI, lamI

    # [6] variance
    Cm = V[:n0, :nF] @ V[:n0, :nF].T
    lam = np.linalg.eigvalsh(Cm)
    var = np.sum(lam * (1 - lam))
    out['var_res'] = var - (np.log(LF) + 1 + np.euler_gamma) / (2 * np.pi ** 2)
    out['LF/L'] = LF / L
    if verbose:
        print(f"  {kind} L={L}: L^3 max|R_int|={out['R3']:.3f}  L^2||B1||={out['B1']:.3f}  L*gap in [{out['gapmin']:.3f},{out['gapmax']:.3f}]"
              f"  two-step/omega={out['two_step']:.4f}  end={tiny(out['end'], 1e-14)}  L^2||[T,P]||={out['comm']:.4f}"
              f"  phase residual={out['phase']:.2e} ({out['nwin']} levels)  F={out['LF/L']:.4f}  var residual={out['var_res']:+.2e}"
              f"  lambda_D - integral={out['lamD']:+.2e} (integral {out['lamI']:.4f})  L^2 max|R| Dirichlet-end rows={out['Rdir']:.3f}",
              flush=True)
    return out


def profile_smoothness():
    A, dA, B, dB, mu, _ = TRAPS['nonq']
    for scale, expect_smooth in ((1.0, True), (1.1, False)):
        pr = Profile(A, dA, B, dB, mu, scale)
        jumps = []
        for tt in (pr.tm, pr.tp):
            hs = 1e-4
            # one-sided first differences across the turning point at two scales; their gap is a derivative jump
            l = (pr.G(tt) - pr.G(tt - hs)) / hs
            rr = (pr.G(tt + hs) - pr.G(tt)) / hs
            jumps.append(abs(l - rr))
        smooth = max(jumps) < 1e-2
        check(smooth == expect_smooth,
              f"[1] omega = {scale} pi/T_orb: derivative jumps at t_-, t_+ = {jumps[0]:.2e}, {jumps[1]:.2e} "
              f"({'C^1' if smooth else 'not C^1'})")


def several_orbits():
    """[8] cor:orbits: double well b = 160((2t-1)^2 - 1/4)^2 + asym(2t-1), Fermi level 0.6, cut at 0.22 L in the left well.
    With Y_1 the chain cut at the barrier midpoint m = L/2, ||C_L - C_1|| (C_1 of Y_1) is exponentially small when the Fermi
    level is non-resonant (distance from spec Y and spec Y_1 + spec Y_2 at least of order 1/L here)."""
    for asym in (0.37, 1.3):
        res = []
        for L in (200, 400, 800):
            n = np.arange(1, L + 1)
            a, b = np.ones(L - 1), 160 * ((2 * n / L - 1) ** 2 - 0.25) ** 2 + asym * (2 * n / L - 1)
            E, V = sl.eigh_tridiagonal(b, a)
            nF = int(np.searchsorted(E, 0.6))
            mus = 0.5 * (E[nF - 1] + E[nF])
            n0, m = int(0.22 * L), L // 2
            E1, V1 = sl.eigh_tridiagonal(b[:m], a[:m - 1])
            E2 = sl.eigh_tridiagonal(b[m:], a[m:], eigvals_only=True)
            gap = min(np.abs(E - mus).min(), np.abs(E1 - mus).min(), np.abs(E2 - mus).min())
            k1 = int(np.sum(E1 <= mus))
            C = V[:n0, :nF] @ V[:n0, :nF].T
            C1 = V1[:n0, :k1] @ V1[:n0, :k1].T
            res.append((L * gap, np.linalg.norm(C - C1, 2)))
        check(max(r[1] for r in res) < 1e-10 and min(r[0] for r in res) > 1,
              f"[8] double well asym={asym}: L*gap = {[float(round(r[0], 2)) for r in res]}, ||C_L - C_1|| = {[tiny(r[1]) for r in res]}")


def main():
    profile_smoothness()
    several_orbits()
    for kind in TRAPS:
        res = [run(kind, L) for L in (500, 1000, 2000)]
        check(max(r['R3'] for r in res) < 200 and res[-1]['R3'] < 1.1 * res[0]['R3'] + 0.1,
              f"[2] {kind}: L^3 max|R_int| bounded: {[float(round(r['R3'], 3)) for r in res]}")
        check(max(r['B1'] for r in res) < 50, f"[2] {kind}: L^2 ||B1|| bounded: {[float(round(r['B1'], 3)) for r in res]}")
        check(min(r['gapmin'] for r in res) > 0.1 and max(r['gapmax'] for r in res) < 50,
              f"[3] {kind}: L(E_k+1 - E_k) near mu in [{min(r['gapmin'] for r in res):.3f}, {max(r['gapmax'] for r in res):.3f}]")
        check(min(r['two_step'] for r in res) > 1.5,
              f"[3] {kind}: two-step gaps / omega = {[float(round(r['two_step'], 4)) for r in res]} > 1.5")
        check(res[-1]['end'] < 1e-12 and res[-1]['end'] <= res[0]['end'],
              f"[3] {kind}: end-site cross weight (exponentially small) = {[tiny(r['end'], 1e-14) for r in res]}")
        check(max(r['comm'] for r in res) < 5 and res[-1]['comm'] < 1.2 * res[0]['comm'] + 0.05,
              f"[4] {kind}: L^2 ||[T,P]|| = {[float(round(r['comm'], 4)) for r in res]}")
        check(res[-1]['phase'] < 0.02 and res[-1]['phase'] <= res[0]['phase'] + 1e-3,
              f"[5] {kind}: orbit phase law residual (units of pi) = {[f'{r['phase']:.1e}' for r in res]}")
        if not np.isnan(res[-1]['lamD']):
            check(abs(res[-1]['lamD']) < 0.02 and abs(res[-1]['lamD']) <= abs(res[0]['lamD']),
                  f"[7] {kind}: lambda_D minus the orbit integral = {[f'{r['lamD']:+.1e}' for r in res]}")
        if res[-1]['Rdir'] > 0:
            check(max(r['Rdir'] for r in res) < 50, f"[2] {kind}: L^2 max|R| on the Dirichlet-end rows = {[float(round(r['Rdir'], 3)) for r in res]}")
        check(abs(res[-1]['var_res']) < 5e-3, f"[6] {kind}: variance residual = {[f'{r['var_res']:+.1e}' for r in res]}")
    print('ALL PASS' if not FAIL else f'{len(FAIL)} FAILED')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
