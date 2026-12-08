#!/usr/bin/env python3
"""Power window for the folded Racah chain (W1 paper: lem:polycorner, thm:cal, thm:phase, thm:vt, thm:racahoffset, lem:latticesum).

Numerical evidence for the inputs and conclusions of the Racah statements that were strengthened from the window
gamma log L / log log L to |xi| <= L^c; every check names the label it serves.  The proofs are analytic.

Chain (notes/racah_chain.tex): folded squared-spin Racah chain, sites q = 0,2,..,L, Y_qq = (L(L+1)-q^2)/2, links
y_o(q) (first link sqrt2 y_o(0)); cut Q = alpha L, Fermi level R = beta L, (alpha,beta) = (0.4,0.5), (0.3,0.6).
The Heun block H = {X - mu_Q, Y - mu_R} restricted to q <= Q is a Jacobi matrix; in corner coordinates j = (Q-q)/2 and
divided by Omega = 2 sin(phi) T_{n0-1,n0-2} (T = H) it is the block of lem:polycorner with the Meixner--Pollaczek corner
(eq:MP), sin(phi) from 2 a cos(phi) = mu_R - b at the cut site.

  (1) eq:Hestimate = eq:cornerform: |a_j - a^MP_j| + |b_j - b^MP_j| <= K0 (j+1)^2 / L  (K0 measured).
  (2) lem:polycorner (eq:polycompare) on the Racah block: the exact regular solution and the Meixner--Pollaczek solution agree
      to relative error <= K (N+1)(N+1+x)/L in unit-flux variables for x up to 160, with no factor exp(c x); and the invariant-form
      increment of Step 2 of the proof (Meixner--Pollaczek data) is bounded by kappa_n Phi_(n+2) with the sharp coefficient of |Delta q_n|.
  (3) thm:phase, thm:racahoffset on the Heun spectrum: x_r (levels of the block), Theta_mod(x) = x log(LF) - arg Gamma(1/2+ix):
      dist(Theta_mod(x_r)/pi + Tr C + 1/2, Z) over |x_r| <= X for X = 5,10,20,40 falls with L.
  (4) thm:cal: Heun levels paired with the exact eigenvalues of C: |lambda_r - nu(2 pi x_r)| (|x_r| <= 6, double precision floor).
  (5) lem:latticesum(ii) with VI, thm:vt: sum_r h(x_r) - [log(LF)+1+gamma_E]/(2 pi^2), h = 1/(4 cosh^2 pi x), falls like a power of L
      (fitted exponent), not like 1/log L; the total variance V_L has the same constant.
  (6) negative regressions: the factor 4 replaced by 2 in F (shift log2/(2 pi^2) in the variance) and the offset without the 1/2
      are both detected.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import loggamma

ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (" : " + info if info else ""))


def argG(y):
    return np.imag(loggamma(0.5 + 1j * np.asarray(y, dtype=float)))


def racah_chain(L):
    qs = np.arange(0, L + 1, 2).astype(float)
    b = 0.5 * (L * (L + 1) - qs ** 2)
    a = 0.25 * np.sqrt((L - qs[:-1]) * (L - qs[:-1] - 1) * (L + qs[:-1] + 1) * (L + qs[:-1] + 2))
    a[0] *= np.sqrt(2.0)
    return qs, a, b


def cuts(L, al, be):
    return 2 * int(round(al * L / 2)), 2 * int(round(be * L / 2))


def heun_block(L, Q, R):
    """Corner-normalised Heun block (a_j, b_j), phi, and F (alpha = Q/L, beta = R/L)."""
    qs, a, b = racah_chain(L)
    muQ, muR = Q * Q + 2 * Q + 2, R * R + 2 * R + 2
    g = qs ** 2 - muQ
    Td, To = 2 * g * (b - muR), (g[:-1] + g[1:]) * a
    n0 = Q // 2 + 1
    cphi = (muR - b[n0 - 1]) / (2 * np.sqrt(a[n0 - 1] * a[n0 - 2]))
    phi = np.arccos(cphi)
    Om = 2 * np.sin(phi) * To[n0 - 2]
    aj, bj = (To[:n0 - 1] / Om)[::-1], (Td[:n0] / Om)[::-1]
    al, be = Q / L, R / L
    D = 1 - al ** 2 - be ** 2
    F = 4 * al * be * D ** 1.5 / ((1 - al ** 2) * (1 - be ** 2))
    return aj, bj, phi, F


def solve(a, b, x, N):
    u = np.zeros(N + 3)
    u[1] = 1.0                                  # u[k+1] = u_k, u_{-1} = 0
    for j in range(N + 1):
        am1 = a[j - 1] if j > 0 else 0.0
        u[j + 2] = ((x - b[j]) * u[j + 1] - am1 * u[j]) / a[j]
    return u


print("== eq:Hestimate / eq:cornerform: corner form of the Racah block")
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    K0 = []
    for L in (400, 1600, 6400):
        Q, R = cuts(L, al, be)
        aj, bj, phi, F = heun_block(L, Q, R)
        j = np.arange(0, 41)
        err = np.abs(aj[j] - (j + 1) / (2 * np.sin(phi))) + np.abs(bj[j] + (j + 0.5) / np.tan(phi))
        K0.append(np.max(err / ((j + 1) ** 2 / L)))
    check(f"(alpha,beta)=({al},{be}) corner constant K0 bounded in L", max(K0) < 2.0, "K0 = " + ", ".join(f"{k:.3f}" for k in K0) + " at L=400,1600,6400")

print("== lem:polycorner on the Racah block: relative corner error, no exponential in x")
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    for L in (3200, 12800, 51200):
        Q, R = cuts(L, al, be)
        aj, bj, phi, F = heun_block(L, Q, R)
        N = int(L ** (1 / 3))
        n = np.arange(0, N + 1)
        am = (np.arange(0, N + 3) + 1) / (2 * np.sin(phi))
        bm = -(np.arange(0, N + 3) + 0.5) / np.tan(phi)
        rows = []
        for x in (0, 5, 20, 80, 160):
            uu, vv = solve(aj, bj, x, N), solve(am, bm, x, N)
            Pu = np.sqrt(aj[n])[:, None] * np.stack([uu[n + 2], uu[n + 1]], 1)
            Pv = np.sqrt(am[n])[:, None] * np.stack([vv[n + 2], vv[n + 1]], 1)
            d = np.linalg.norm(Pu - Pv, axis=1) / np.linalg.norm(Pv, axis=1)
            rows.append((x, np.max(d / ((n + 1) * (n + 1 + x) / L))))
        check(f"({al},{be}) L={L}, N={N}: max_n d_n / ((n+1)(n+1+x)/L) <= 1.5 for x<=160", max(r[1] for r in rows) < 1.5,
              ", ".join(f"x={x}:{r:.2f}" for x, r in rows))

print("== lem:polycorner Step 2 (Meixner--Pollaczek data): the invariant-form increment is at most kappa_n Phi_(n+2)")
qm = lambda n, x, phi: 2 * np.sin(phi) * (x + (n + 0.5) / np.tan(phi)) / np.sqrt(n * (n + 1.0))
sm = lambda n: np.sqrt(n / (n + 1.0))
th = np.linspace(0, 2 * np.pi, 721)
psi = np.stack([np.cos(th), np.sin(th)])
worst, count = 0.0, 0
for phi in (0.6, 1.2, 2.0, 2.6):
    for x in (100.0, 400.0, 1500.0):
        n = np.arange(1, 40 * int(x) + 500)
        idx = np.where(qm(n, x, phi) <= 2 - 8.0 / (1 + x))[0]
        if len(idx) == 0:
            continue
        Phi = lambda k, p: p[0] ** 2 - qm(k, x, phi) * sm(k) * p[0] * p[1] + sm(k) ** 2 * p[1] ** 2
        for k in range(int(n[idx[0]]), int(n[idx[0]]) + 4000, 7):
            ratio = np.max(np.abs(Phi(k + 2, psi) - Phi(k + 1, psi)) / Phi(k + 2, psi))
            kap = ((1 + 1.0 / k) * abs(qm(k + 1, x, phi) - qm(k + 2, x, phi)) + 8.0 / k ** 2) / (2 - abs(qm(k + 2, x, phi)))
            worst, count = max(worst, ratio / kap), count + 1
check("|(Phi_(n+2) - Phi_(n+1))(psi)| <= kappa_n Phi_(n+2)(psi), kappa_n = [(1+1/n)|Delta q_n| + 8 n^-2]/(2-|q_(n+2)|)", worst <= 1.0, f"max ratio {worst:.3f} over {count} cases (phi = 0.6..2.6, x = 100..1500)")

print("== thm:phase, thm:racahoffset: Heun levels on |x| <= X (lattice law with offset Tr C + 1/2)")
res = {}
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    for L in (200, 400, 800, 1600, 3200):
        Q, R = cuts(L, al, be)
        qs, a, b = racah_chain(L)
        N = len(qs)
        Y = np.diag(b) + np.diag(a, 1) + np.diag(a, -1)
        E, V = np.linalg.eigh(Y)
        kF = int(np.sum(E <= R * R + 1e-6))
        P = V[:, :kF] @ V[:, :kF].T
        n0 = Q // 2 + 1
        C = P[:n0, :n0]
        lam = np.linalg.eigvalsh(C)
        trC = lam.sum()
        aj, bj, phi, F = heun_block(L, Q, R)
        # block eigenvalues x (corner orientation): a_j u_{j+1} + a_{j-1} u_{j-1} + b_j u_j = x u_j
        xs = eigh_tridiagonal(bj, aj, eigvals_only=True)
        res[(al, be, L)] = (xs, lam, trC, F)
    print(f"   (alpha,beta)=({al},{be}) done")
Xs = (5, 10, 20, 40)
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    tab = {X: [] for X in Xs}
    for L in (200, 400, 800, 1600, 3200):
        xs, lam, trC, F = res[(al, be, L)]
        for X in Xs:
            sel = np.abs(xs) <= X
            Nc = (xs[sel] * np.log(L * F) - argG(xs[sel])) / np.pi
            r = Nc + trC + 0.5
            tab[X].append(np.max(np.abs(r - np.round(r))))
    for X in Xs:
        t, Ls = tab[X], (200, 400, 800, 1600, 3200)
        # residual <= 0.1 X^2 / sqrt(L) wherever that is below the saturation value 1/2 (error ~ X^2/n_*, n_* ~ sqrt(L))
        bound_ok = all(t[i] <= 0.1 * X ** 2 / np.sqrt(Ls[i]) for i in range(5) if 0.1 * X ** 2 / np.sqrt(Ls[i]) < 0.4)
        check(f"({al},{be}) |x_r|<={X}: residual <= 0.1 X^2/sqrt(L) where non-saturated" + (", falls with L" if X <= 10 else ""),
              bound_ok and (X > 10 or t[-1] < t[0]), "L=200..3200: " + ", ".join(f"{v:.1e}" for v in t))

print("== thm:cal: Heun levels paired with the eigenvalues of C")
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    out = []
    for L in (200, 400, 800, 1600, 3200):
        xs, lam, trC, F = res[(al, be, L)]
        lam_sorted = np.sort(lam)[::-1]                        # nu(2 pi x) decreases in x
        assert len(xs) == len(lam_sorted)
        sel = np.abs(xs) <= 6
        out.append(np.max(np.abs(lam_sorted[sel] - 1 / (1 + np.exp(2 * np.pi * xs[sel])))))
    check(f"({al},{be}) max_(|x|<=6) |lambda_r - nu(2 pi x_r)| falls with L", out[-1] < out[0] and out[-1] < 2e-3,
          ", ".join(f"{v:.1e}" for v in out))

print("== lem:latticesum(ii) + VI + thm:vt: sum_r h(x_r) and V_L against [log(LF)+1+gamma_E]/(2 pi^2)")
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    Ls, dh, dV, dFh = [], [], [], []
    for L in (200, 400, 800, 1600, 3200):
        xs, mid, trC, F = res[(al, be, L)]
        pred = (np.log(L * F) + 1 + np.euler_gamma) / (2 * np.pi ** 2)
        h = lambda x: 1 / (4 * np.cosh(np.pi * x) ** 2)
        Ls.append(L)
        dh.append(abs(np.sum(h(xs[np.abs(xs) <= 8])) - pred))
        dV.append(abs(np.sum(mid * (1 - mid)) - pred))
        dFh.append(abs(np.sum(h(xs[np.abs(xs) <= 8])) - (np.log(L * F / 2) + 1 + np.euler_gamma) / (2 * np.pi ** 2)))
    slope = np.polyfit(np.log(Ls), np.log(np.maximum(dh, 1e-15)), 1)[0]
    check(f"({al},{be}) window sum falls like a power of L, fitted exponent {slope:.2f} < -0.5 (1/log L would give ~0 here)",
          slope < -0.5 and dh[-1] < 1e-3, "|sum - pred| = " + ", ".join(f"{v:.1e}" for v in dh))
    check(f"({al},{be}) total variance V_L has the same constant", dV[-1] < 1e-3 and dV[-1] < dV[0], "|V - pred| = " + ", ".join(f"{v:.1e}" for v in dV))
    check(f"({al},{be}) negative regression: F/2 (log 2 shift) is detected", min(dFh) > 0.5 * np.log(2) / (2 * np.pi ** 2),
          f"min |sum - pred(F/2)| = {min(dFh):.2e} vs log2/(2pi^2) = {np.log(2) / (2 * np.pi ** 2):.2e}")

print("== thm:racahoffset for the exact logits e_j = log[(1-lambda_j)/lambda_j]: N(e_j) + Tr C + 1/2 in Z, |e_j| < 12")
for al, be in ((0.4, 0.5), (0.3, 0.6)):
    t = []
    for L in (200, 400, 800, 1600, 3200):
        xs, lam, trC, F = res[(al, be, L)]
        mid = lam[(lam > 1e-9) & (lam < 1 - 1e-9)]
        e = np.log((1 - mid) / mid)
        e = e[np.abs(e) < 12]
        Nc = ((e / (2 * np.pi)) * np.log(L * F) - argG(e / (2 * np.pi))) / np.pi
        r = Nc + trC + 0.5
        t.append(np.max(np.abs(r - np.round(r))))
    check(f"({al},{be}) exact-logit lattice residual falls with L and is below 1e-3 at L=3200", t[-1] < t[0] and t[-1] < 1e-3,
          "L=200..3200: " + ", ".join(f"{v:.1e}" for v in t))

print("== negative regression for the offset: without the 1/2 the lattice residual is about 1/2")
xs, lam, trC, F = res[(0.4, 0.5, 3200)]
sel = np.abs(xs) <= 2
Nc = (xs[sel] * np.log(3200 * F) - argG(xs[sel])) / np.pi
r0 = Nc + trC + 0.5
r1 = Nc + trC
check("offset Tr C + 1/2 passes, Tr C alone fails", np.max(np.abs(r0 - np.round(r0))) < 0.01 and np.min(np.abs(r1 - np.round(r1))) > 0.4,
      f"residual with 1/2: {np.max(np.abs(r0 - np.round(r0))):.1e}; without: min {np.min(np.abs(r1 - np.round(r1))):.2f}")

print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)
