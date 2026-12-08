#!/usr/bin/env python3
"""Numerical evidence for the corner-kernel lemma lem:ttkc (a research note), NOT a proof.

Lemma: in the global class, ||chi_M (C - P_arc) chi_M|| <= C M (M + log L)/L for 1 <= M <= delta L, where C = Id(H<=0) on the
block of the M+1 sites n0-M..n0 and P_arc is eq:arc with angle phi = theta_{n0} (2 abar_{n0} cos phi = mu_F - b_{n0}).
Chains (N = L sites, a_n = A(n/L), b_n = B(n/L)):
  bulk : a = 1 + 0.3 sin^2(2 pi n/L), b = 0.3 cos(n/L), mu = 0.2, cut L/2      (Dirichlet ends)
  harm : a = 1, b = 4 (2t-1)^2, mu = 0, cut 0.42 L                              (turning ends; verify_w1_traps.py 'harm')
  halfT: a = 1 + 0.2 t, b = 6 (1-t)^2, mu = 0.5, cut 0.6 L                      (one turning end, 'halfT')
  [1] kernel scaling: L||.||/(M(M+log L)) <= 0.5 and L||.||/M^2 <= 2.5 for M in {1,2,3,L^.2,L^.4,L^.5,L/20}, L = 200..3200;
      on 'harm' the M-exponent is ~2 (no saturation at M/L: a Schur test on entries cannot help) and L||.|| at fixed M is flat in L.
  [2] proof Steps 4-5 (site-local Weyl functions): the exact telescoping identity
      prod_{r=n}^{m-1} x_r/x_r^+ = (1-w_{n-1})/(1-w_{m-1}) prod (1 - D_r/(1-w_{r-1})) holds to rounding; |omega| L y and |D_r| L bounded;
      |G - G_WKB| L <= 0.5 (1/y + M) for y >= 4 log L / L (no factor M on 1/(Ly)).
  [3] proof Step 8: I_nm = (1/pi) int h Im(G_WKB - G^0)(E+i0) dE has L|I_nm|/M <= 1.5 (the one integration by parts).
  [4] negative regressions: a wrong angle phi + 3 L^{-1/2}, a threshold 0.01 M^2/L, and the cut-frozen G^0 in place of G_WKB are all detected.
Exits nonzero if a check fails.  Runs in about a minute.
"""
import sys
import numpy as np
import scipy.linalg as sl

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def chain(L, kind):
    n = np.arange(1, L + 1)
    t = np.arange(1, L) / L
    if kind == 'bulk':
        return 1 + 0.3 * np.sin(2 * np.pi * t) ** 2, 0.3 * np.cos(n / L), 0.2, L // 2
    if kind == 'harm':
        return np.ones(L - 1), 4 * (2 * n / L - 1) ** 2, 0.0, int(0.42 * L)
    return 1 + 0.2 * t, 6 * (1 - n / L) ** 2, 0.5, int(0.6 * L)      # halfT


def setup(L, kind):
    a, b, mu, n0 = chain(L, kind)
    E, V = sl.eigh_tridiagonal(b, a)
    nF = int(np.sum(E < mu))
    muF = 0.5 * (E[nF - 1] + E[nF])
    return a, b, mu, n0, muF, V[:, :nF]


def kernel_norm(S, M, dphi=0.0):
    a, b, mu, n0, muF, Vo = S
    abar = np.sqrt(a[n0 - 1] * a[n0 - 2])                      # sqrt(a_{n0} a_{n0-1}), a_n links n, n+1
    phi = np.arccos((muF - b[n0 - 1]) / (2 * abar)) + dphi
    B = Vo[np.arange(n0, n0 - M - 1, -1) - 1, :]               # rows j = 0..M  <->  n = n0 - j
    j = np.arange(M + 1)
    D = j[:, None] - j[None, :]
    with np.errstate(all='ignore'):
        Pa = np.where(D == 0, 1 - phi / np.pi, -np.sin(phi * D) / (np.pi * D))
    return np.linalg.norm(B @ B.T - Pa, 2)


def wroot(c):                                                   # w + 1/w = c, |w| < 1
    s = np.sqrt(c * c - 4 + 0j)
    w1, w2 = (c + s) / 2, (c - s) / 2
    return w1 if abs(w1) < abs(w2) else w2


class Local:
    """Exact and site-local objects at z = E + iy on the block of M+1 sites ending at n0."""

    def __init__(self, S, M, E, y):
        self.a, self.b, _, self.n0, self.muF, _ = S
        self.M, z = M, E + 1j * y
        a, b, muF, n0, L = self.a, self.b, self.muF, self.n0, len(self.b)
        A, B = (lambda n: a[n - 1]), (lambda n: b[n - 1])
        ab = np.zeros((3, L), complex)
        ab[0, 1:], ab[1, :], ab[2, :-1] = a, b - muF - z, a
        self.sites = np.arange(n0 - M, n0 + 1)
        rhs = np.zeros((L, M + 1), complex)
        rhs[self.sites - 1, np.arange(M + 1)] = 1
        self.G = sl.solve_banded((1, 1), ab, rhs)               # G[:, k] = G(., sites[k])
        self.mt = {r: wroot((B(r) - muF - z) / A(r - 1)) / A(r - 1) for r in range(n0 - M - 1, n0 + 2)}
        self.mp = {r: wroot((B(r) - muF - z) / A(r)) / A(r) for r in range(n0 - M, n0 + 2)}
        self.A, self.B, self.z = A, B, z
        # exact left Weyl functions by the Riccati recursion from site 1
        mexact, m = {}, 0.0
        for r in range(1, n0 + 1):
            m = 1 / (B(r) - muF - z - (A(r - 1) ** 2 * m if r > 1 else 0))
            mexact[r] = m
        self.mex = mexact

    def gwkb(self, n, m):
        A, B, muF, z = self.A, self.B, self.muF, self.z
        g = 1 / (B(m) - muF - z - A(m - 1) ** 2 * self.mt[m - 1] - A(m) ** 2 * self.mp[m + 1])
        for r in range(n, m):
            g *= -A(r) * self.mt[r]
        return g

    def gfrozen(self, n, m):                                    # cut-frozen G^0: coefficients (abar_{n0}, b_{n0}) everywhere
        A, B, muF, z, n0 = self.A, self.B, self.muF, self.z, self.n0
        abar = np.sqrt(A(n0) * A(n0 - 1))
        w = wroot((B(n0) - muF - z) / abar)
        return (-w) ** (m - n) / (B(n0) - muF - z - 2 * abar * w)

    def errors(self):
        e_w = e_0 = 0.0
        for k, m in enumerate(self.sites):
            for n in range(self.n0 - self.M, m + 1):
                g = self.G[n - 1, k]
                e_w = max(e_w, abs(g - self.gwkb(n, m)))
                e_0 = max(e_0, abs(g - self.gfrozen(n, m)))
        return e_w, e_0

    def telescoping(self):
        """max |LHS - RHS| of the exact identity, max |omega| L y, max |Delta_r| L over the sites r-1, r of the block."""
        A, B, muF, z, n0, M = self.A, self.B, self.muF, self.z, self.n0, self.M

        def om(r, m):
            w = wroot((B(r) - muF - z) / A(r - 1))
            mp_, mm_ = w / A(r - 1), 1 / (w * A(r - 1))
            return (m - mp_) / (m - mm_)
        w_ex = {r: om(r, self.mex[r]) for r in range(n0 - M - 1, n0 + 1)}
        Dl = {r: om(r, self.mex[r - 1]) - om(r - 1, self.mex[r - 1]) for r in range(n0 - M, n0 + 1)}
        err = 0.0
        for n in range(n0 - M, n0 + 1, 7):
            for m in range(n + 1, n0 + 1, 5):
                lhs = np.prod([(-A(r) * self.mex[r]) / (-A(r) * self.mt[r]) for r in range(n, m)])
                rhs = (1 - w_ex[n - 1]) / (1 - w_ex[m - 1]) * np.prod([1 - Dl[r] / (1 - w_ex[r - 1]) for r in range(n, m)])
                err = max(err, abs(lhs - rhs))
        L, y = len(self.b), self.z.imag
        return err, max(abs(v) for v in w_ex.values()) * L * y, max(abs(v) for v in Dl.values()) * L


def inm(S, M, d1=0.3, nE=6000):
    a, b, mu, n0, muF, _ = S
    L = len(b)
    A, B = (lambda n: a[n - 1]), (lambda n: b[n - 1])
    E = np.linspace(-d1, 0, nE + 1)[1:-1]
    dE = d1 / nE
    eta = 8 * np.log(L) / L

    def sstep(t):
        t = np.clip(t, 0, 1)
        f = lambda s: np.where(s > 0, np.exp(-1 / np.maximum(s, 1e-300)), 0.0)
        return f(t) / (f(t) + f(1 - t))
    h = sstep((E + d1) / (0.5 * d1)) * sstep((-E - eta) / eta)
    wr = lambda c: np.exp(1j * np.arccos(np.clip(c / 2, -1, 1)))
    mp = lambda r: wr((B(r) - muF - E) / A(r)) / A(r)
    mt = lambda r: wr((B(r) - muF - E) / A(r - 1)) / A(r - 1)
    abar, w0 = np.sqrt(A(n0) * A(n0 - 1)), wr((B(n0) - muF - E) / np.sqrt(A(n0) * A(n0 - 1)))
    Gd0 = 1 / ((B(n0) - muF - E) - 2 * abar * w0)
    best = 0.0
    xs = {r: -A(r) * mt(r) for r in range(n0 - M - 1, n0 + 1)}
    for m in range(n0 - M, n0 + 1):
        g = 1 / ((B(m) - muF - E) - A(m - 1) ** 2 * mt(m - 1) - A(m) ** 2 * mp(m + 1))
        for n in range(m, n0 - M - 1, -1):
            if n < m:
                g = g * xs[n]
            best = max(best, abs(np.sum(h * np.imag(g - Gd0 * (-w0) ** (m - n))) * dE / np.pi))
    return best


def main():
    LS = [200, 400, 800, 1600, 3200]
    res = {}
    for kind in ('bulk', 'harm', 'halfT'):
        for L in LS:
            S = setup(L, kind)
            for M in sorted({1, 2, 3, round(L ** 0.2), round(L ** 0.4), round(L ** 0.5), L // 20}):
                res[kind, L, M] = kernel_norm(S, M) * L
    for kind in ('bulk', 'harm', 'halfT'):
        rows = [(L, M, v) for (k, L, M), v in res.items() if k == kind]
        r1 = max(v / (M * (M + np.log(L))) for L, M, v in rows)
        r2 = max(v / M ** 2 for L, M, v in rows)
        check(r1 <= 0.5 and r2 <= 2.5,
              f"[1] {kind}: max L||.||/(M(M+log L)) = {r1:.3f} (<=0.5), max L||.||/M^2 = {r2:.3f} (<=2.5)")
        flat = max(max(res[kind, L, M] for L in LS[1:]) / min(res[kind, L, M] for L in LS[1:]) for M in (1, 2, 4) if all((kind, L, M) in res for L in LS[1:]))
        check(flat <= 2.5, f"[1] {kind}: L||.|| at fixed M in (1,2,4) is flat in L = 400..3200 (max/min = {flat:.2f} <= 2.5)")
    L = 3200
    Ms = [M for M in (8, 25, 57, 160) if ('harm', L, M) in res]
    slope = np.polyfit(np.log(Ms), np.log([res['harm', L, M] for M in Ms]), 1)[0]
    qmin = min(res['harm', L, M] / M ** 2 for M in [2] + Ms)
    check(1.5 <= slope <= 2.1 and qmin >= 0.05,
          f"[1] harm L=3200: d log||.|| / d log M = {slope:.2f} in [1.5, 2.1], min L||.||/M^2 = {qmin:.3f} >= 0.05 (M^2 attained, no saturation at M/L)")

    # [2] site-local Weyl functions and G_WKB
    worst, wo, wd, wi, wf = 0.0, 0.0, 0.0, 0.0, 0.0
    for kind in ('bulk', 'harm'):
        for L, M in ((800, 10), (800, 40), (1600, 80)):
            S = setup(L, kind)
            for yL in (4 * np.log(L), 20 * np.log(L), 0.05 * L, 0.3 * L):
                loc = Local(S, M, -0.02, yL / L)
                ew, e0 = loc.errors()
                worst = max(worst, ew * L / (L / yL + M))
                tid, om_, dl = loc.telescoping()
                wi, wo, wd = max(wi, tid), max(wo, om_), max(wd, dl)
                if kind == 'harm' and (L, M) == (1600, 80) and abs(yL - 0.05 * L) < 1e-9:
                    wf = e0 / ew
    check(wi < 1e-9, f"[2] telescoping identity of Step 5 holds to rounding (max error {wi:.1e})")
    check(wo <= 3.0 and wd <= 4.0, f"[2] max |omega| L y = {wo:.2f} (<=3), max |Delta_r| L = {wd:.2f} (<=4)")
    check(worst <= 0.5, f"[2] max |G - G_WKB| L /(1/y + M) = {worst:.3f} (<=0.5), y >= 4 log L/L, M <= L/20")

    # [3] one integration by parts: |I_nm| <= C M/L
    worst3 = max(inm(setup(800, k), M) * 800 / M for k in ('bulk', 'harm') for M in (5, 20, 40))
    check(worst3 <= 1.5, f"[3] max L|I_nm|/M = {worst3:.3f} (<=1.5), L = 800, M = 5, 20, 40")

    # [4] negative regressions
    S = setup(3200, 'harm')
    r_bad = kernel_norm(S, 8, dphi=3 * 3200 ** -0.5) * 3200 / (8 * (8 + np.log(3200)))
    check(not (r_bad <= 0.5), f"[4] NEG wrong angle phi + 3 L^-1/2: L||.||/(M(M+log L)) = {r_bad:.2f} exceeds 0.5 (detected)")
    q_trap = res['harm', 3200, 160] / 160 ** 2
    check(not (q_trap <= 0.01), f"[4] NEG threshold 0.01 M^2/L on harm L=3200 M=160 (ratio {q_trap:.3f}) fails (detected)")
    check(wf >= 3.0, f"[4] NEG cut-frozen G^0 instead of G_WKB (harm, L=1600, M=80, y=0.05): error is {wf:.1f}x the site-local one (>=3, detected)")
    print('ALL PASS' if not FAIL else f'{len(FAIL)} FAILED')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
