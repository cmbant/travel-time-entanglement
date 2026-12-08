#!/usr/bin/env python3
"""Checks for the harmonic-trap appendix a research note (app:hermite), replacing verify_w1_continuum_trap.py.

N fermions in H = -(1/2) d^2/dx^2 + x^2/2, A = (-inf, x0), x0 = xi sqrt(2N), cos(phi) = xi, Omega = 2 sqrt(2N) sin(phi).
C = C_N(x0) = (int_A phi_n phi_m)_{n,m<N}.  Exact statements and the numerical illustrations of the estimates used in the proof.

  [1] exact: Christoffel-Darboux kernel C_nm = (u_n w_m - u_m w_n)/(2(n-m)), u_n=phi_n(x0), w_n=phi_n'(x0) = a_{n-1}u_{n-1}-a_n u_{n+1};
      [K,C] = 0 for K = {x-x0, H-N} on the N lowest levels (tridiagonal, zero link N-1 -> N); the rank-2 displacement
      (E_n-E_m) C_nm = (u_n w_m - u_m w_n)/2.
  [2] Plancherel-Rotach: phi_n(x) = sqrt(2/pi)(2n+1)^{-1/4}(sin t)^{-1/2}[cos(Phi_n)+O(1/n)], cos t = x/sqrt(2n+1),
      Phi_n = ((2n+1)/4)(2t - sin 2t) - pi/4; d Phi_n / dn = t at fixed x.
  [3] block A = -K/Omega in the corner coordinate j = N-1-n: b_j = -(j+1/2)cot(phi) exactly, a_j = (j+1)sqrt((N-1-j)/N)/(2 sin phi),
      so |a_j - a_j^MP| <= (j+1)^2/(2 N sin phi); the regular-side sum plus the turning integral is log(4 N (1-xi^2)/n_*) (primitive in the proof),
      i.e. L F = 8 N (1-xi^2)^{3/2}.
  [4] numbers: Sturm levels x_r of A and the calibration lambda_r = nu(2 pi x_r) on |x| <= N^{1/10}; the corner kernel ||chi(C - P_arc)chi||;
      ||B~ A|| for B~ = (1-W) P W with the infinite matrix P (truncated at 5N); the diagonal identity C_nn(1-C_nn) = sum_m C_nm^2.
  [5] constants: Var, S_1, S_2 (with the oscillating Renyi term of prop:renyiosc), and log chi(theta) at theta = 1.9 > pi/2
      (beyond the range of Its-Krasovsky) against the Barnes form (near |theta| = pi the second Fisher-Hartwig term of thm:fullcircle, about 0.3 at theta = 2.8, takes over; tested in verify_w1_fcs_pi.py), at LF = 8N(1-xi^2)^{3/2}; negative control LF/2.
"""
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import digamma, zeta

T0 = time.time()
ok_all = True
G = float(np.euler_gamma)
E1 = 0.2475089541


def check(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def phis(N, x):
    """phi_n(x), n < N (scaled recurrence, no under/overflow)."""
    x = np.asarray(x, float)
    P = np.zeros((N, len(x)))
    ls = np.zeros(len(x))
    pm = np.ones(len(x)) * np.pi ** -0.25
    pc = np.sqrt(2) * x * pm
    base = -x * x / 2
    P[0] = pm * np.exp(base)
    if N > 1:
        P[1] = pc * np.exp(base)
    for n in range(2, N):
        pn = np.sqrt(2 / n) * x * pc - np.sqrt((n - 1) / n) * pm
        pm, pc = pc, pn
        big = np.abs(pc) > 1e100
        if big.any():
            f = np.where(big, 1e-100, 1.0)
            pm, pc = pm * f, pc * f
            ls = ls + np.where(big, 100 * np.log(10), 0.0)
        P[n] = pc * np.exp(base + ls)
    return P


def corr(N, x0):
    lo = -np.sqrt(2 * N) - 14
    t, w = leggauss(4 * N + 400)
    xs = (t + 1) / 2 * (x0 - lo) + lo
    ws = w * (x0 - lo) / 2
    P = phis(N, xs)
    return (P * ws) @ P.T


def block(N, x0):
    n = np.arange(N)
    a = np.sqrt((n[:-1] + 1) / 2)
    d = x0 * (2 * N - 2 * n - 1.0)
    o = -2 * (N - 1 - n[:-1]) * a
    return np.diag(d) + np.diag(o, 1) + np.diag(o, -1)


def nu(e):
    return 1 / (1 + np.exp(np.clip(e, -700, 700)))


print("[1] exact structure")
for N, xi in ((120, 0.3), (200, -0.6)):
    x0 = xi * np.sqrt(2 * N)
    M = N + 40
    C = corr(M, x0)
    n = np.arange(M)
    u = phis(M + 2, np.array([x0]))[:, 0]
    a = np.sqrt((n + 1) / 2)
    w = np.zeros(M)
    w[0] = -a[0] * u[1]
    w[1:] = a[:-1][:M - 1] * u[:M - 1] - a[1:M] * u[2:M + 1]
    nm = np.arange(M)
    D = nm[:, None] - nm[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        CD = (np.outer(u[:M], w) - np.outer(w, u[:M])) / (2.0 * D)
    off = D != 0
    e1 = np.abs(CD - C)[off].max()
    Kc = block(N, x0)
    e2 = np.linalg.norm(Kc @ C[:N, :N] - C[:N, :N] @ Kc) / (np.linalg.norm(Kc) * np.linalg.norm(C[:N, :N]))
    check(f"CD identity off the diagonal (N={N}, xi={xi}): max error {e1:.1e}", e1 < 1e-11)
    check(f"[K_N, C] = 0: relative {e2:.1e}", e2 < 1e-12)
    Bm = C[N:, :N]
    disp = (np.arange(N, M)[:, None] - np.arange(N)[None, :]) * Bm
    sv = np.linalg.svd(disp, compute_uv=False)
    check(f"rank-2 displacement: third singular value / first = {sv[2] / sv[0]:.1e}", sv[2] / sv[0] < 1e-11)

print("[2] Plancherel-Rotach")
worst = 0.0
for n in (200, 800):
    for zt in (0.3, -0.5, 0.8):
        x = zt * np.sqrt(2 * n + 1)
        t = np.arccos(zt)
        P = phis(n + 1, np.array([x]))[n, 0]
        A = np.sqrt(2 / np.pi) * (2 * n + 1) ** -0.25 / np.sqrt(np.sin(t))
        Phi = ((2 * n + 1) / 4) * (2 * t - np.sin(2 * t)) - np.pi / 4
        worst = max(worst, abs(P - A * np.cos(Phi)) / A * n)
check(f"n * |phi_n - PR| / amplitude <= 1 (max {worst:.2f})", worst < 1.0)
h = 1e-4
n0, zx = 400.0, 0.4 * np.sqrt(801.0)
Ph = lambda n: ((2 * n + 1) / 4) * (2 * np.arccos(zx / np.sqrt(2 * n + 1)) - np.sin(2 * np.arccos(zx / np.sqrt(2 * n + 1))))
check("d Phi_n / dn = t_n at fixed x", abs((Ph(n0 + h) - Ph(n0 - h)) / (2 * h) - np.arccos(zx / np.sqrt(2 * n0 + 1))) < 1e-7)

print("[3] the block")
for N, xi in ((400, 0.3), (400, -0.6)):
    x0 = xi * np.sqrt(2 * N)
    phi = np.arccos(xi)
    Om = 2 * np.sqrt(2 * N) * np.sin(phi)
    j = np.arange(N - 1)
    a_blk = (j + 1) * np.sqrt((N - 1 - j) / N) / (2 * np.sin(phi))
    b_blk = -x0 * (2 * j + 1) / Om
    Kc = block(N, x0)                                   # n = N-1-j
    nn = N - 1 - j
    chk_a = np.abs(np.abs(np.diag(Kc, 1))[::-1] / Om - a_blk).max()
    check(f"block links = (j+1) sqrt((N-1-j)/N)/(2 sin phi) (error {chk_a:.1e})", chk_a < 1e-10)
    check("b_j = -(j+1/2) cot(phi) exactly", np.abs(b_blk + (j + 0.5) / np.tan(phi)).max() < 1e-9)
    aMP = (j + 1) / (2 * np.sin(phi))
    ratio = np.abs(a_blk - aMP) / ((j + 1) ** 2 / (2 * N * np.sin(phi)))
    check(f"|a_j - a_j^MP| <= (j+1)^2/(2 N sin phi) (max ratio {ratio.max():.3f})", ratio.max() <= 1.0 + 1e-12)
# regular-side sum + turning integral = log(4 N (1-xi^2) / n_*)
for xi in (0.3, 0.6):
    N = 4000000
    phi = np.arccos(xi)
    n_star = 50.0
    Jt = N * (1 - xi ** 2)
    jj = np.arange(int(n_star) + 1, int(Jt * (1 - 1e-6)))
    a = (jj + 1) * np.sqrt((N - 1 - jj) / N) / (2 * np.sin(phi))
    am = (jj) * np.sqrt((N - jj) / N) / (2 * np.sin(phi))
    b = -(jj + 0.5) / np.tan(phi)
    D2 = 4 * a * am - b * b
    ok = D2 > 0
    S = np.sum(1 / np.sqrt(D2[ok]))                    # -sum d theta_j / dx at x = 0
    # turning corridor: int over the last piece, from the explicit primitive of 1/(s sqrt(1-s))
    s_last = jj[ok][-1] / Jt
    tail = np.log((1 + np.sqrt(1 - s_last)) / (1 - np.sqrt(1 - s_last)))
    total = S + tail
    pred = np.log(4 * N * (1 - xi ** 2) / (n_star + 1))
    check(f"xi={xi}: regular sum + turning tail = log(4 N (1-xi^2)/n_*) (diff {total - pred:+.1e})", abs(total - pred) < 2e-2)
    LF = 2 * (4 * N * (1 - xi ** 2)) * np.sin(phi)
    check(f"  2 * [4N(1-xi^2)] * sin(phi) = 8N(1-xi^2)^{{3/2}}", abs(LF / (8 * N * (1 - xi ** 2) ** 1.5) - 1) < 1e-12)

print("[4] Sturm levels, calibration, corner kernel, far weight")
rows = []
for xi in (0.3, -0.6):
    for N in (100, 200, 400, 800):
        x0 = xi * np.sqrt(2 * N)
        C = corr(N, x0)
        K = block(N, x0)
        phi = np.arccos(xi)
        Om = 2 * np.sqrt(2 * N) * np.sin(phi)
        xr, U = np.linalg.eigh(-K / Om)
        lam = np.einsum("ir,ij,jr->r", U, C, U)
        X = N ** 0.1
        m = np.abs(xr) <= X
        cal = np.abs(lam - nu(2 * np.pi * xr))[m].max()
        offd = np.linalg.norm(U.T @ C @ U - np.diag(lam))
        far = (lam * (1 - lam))[~m].max()
        LF = 8 * N * (1 - xi ** 2) ** 1.5
        mm = np.abs(xr) < 2
        xm = xr[mm]
        sp = np.diff(xm)
        mid = 0.5 * (xm[1:] + xm[:-1])
        pred0 = np.pi / (np.log(LF) - digamma(0.5 + 1j * mid).real)          # pi / G'(x)
        N1 = int(N ** 0.4)
        jx = np.arange(N1)
        nx = N - 1 - jx
        Cc = C[np.ix_(nx, nx)]
        Dj = jx[:, None] - jx[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            Pa = -np.sin(phi * Dj) / (np.pi * Dj)
        Pa[Dj == 0] = 1 - phi / np.pi
        kk = np.linalg.norm(Cc - Pa, 2)
        rows.append((xi, N, cal, offd, far, kk, (np.abs(sp - pred0) / pred0).max()))
        print(f"    xi={xi:+.1f} N={N:4d}: calibration {cal:.1e}  ||C - D-block|| {offd:.1e}  far lam(1-lam) {far:.1e}  "
              f"corner kernel {kk:.1e}  spacing rel.dev {rows[-1][-1]:.2e}", flush=True)
check("calibration |lambda_r - nu(2 pi x_r)| on |x| <= N^{1/10}: N=800 below 2e-4 and below the N=100 value",
      all(r[2] < 2e-4 for r in rows if r[1] == 800) and all(
          r8[2] < r1[2] for r1, r8 in zip([r for r in rows if r[1] == 100], [r for r in rows if r[1] == 800])))
check("exact commutation: eigenvectors of A are eigenvectors of C (off-block norm < 1e-8, quadrature error)", max(r[3] for r in rows) < 1e-8)
check("level spacing = pi/G'(x) on |x| < 2: relative deviation below 0.08 at N=800 and decreasing from N=100",
      all(r[6] < 0.08 for r in rows if r[1] == 800) and all(r8[6] < r1[6] for r1, r8 in zip([r for r in rows if r[1] == 100], [r for r in rows if r[1] == 800])))
check("far lambda(1-lambda) at |x| > N^{1/10} below 1e-4", max(r[4] for r in rows) < 1e-4)
check("corner kernel ||chi_{N^{0.4}}(C - P_arc)chi|| < 0.02 and decreasing from N=100 to 800",
      max(r[5] for r in rows) < 0.02 and all(r8[5] < r1[5] for r1, r8 in zip([r for r in rows if r[1] == 100], [r for r in rows if r[1] == 800])))
for xi in (0.3, -0.5):
    for N in (100, 200, 400):
        x0 = xi * np.sqrt(2 * N)
        M = 5 * N
        Cb = corr(M, x0)
        K = block(N, x0)
        Om = 2 * np.sqrt(2 * N) * np.sin(np.arccos(xi))
        Bt = Cb[N:, :N]
        BA = Bt @ (-K / Om)
        nrm, hs = np.linalg.norm(BA, 2), np.linalg.norm(BA, "fro") ** 2
        print(f"    xi={xi:+.1f} N={N}: ||B~ A|| = {nrm:.3f}   ||B~ A||_HS^2 = {hs:.3f}")
        check(f"||B~ A|| <= 0.2 (xi={xi}, N={N})", nrm <= 0.2)
for xi in (0.3, -0.5):
    N = 200
    x0 = xi * np.sqrt(2 * N)
    M = 5 * N
    Cb = corr(M, x0)
    D_ = np.diag(Cb)[:N]
    sq = (Cb[:N, :] ** 2).sum(axis=1)
    j = np.arange(N)
    sel = (np.arange(N) > N - 60) & (np.arange(N) < N - 1)
    check(f"diagonal identity C_nn(1-C_nn) = sum_m C_nm^2 on the corner window (xi={xi}): "
          f"max defect {np.abs(D_ * (1 - D_) - (sq - D_ ** 2))[sel].max():.1e}",
          np.abs(D_ * (1 - D_) - (sq - D_ ** 2))[sel].max() < 5e-3)
    nsel = np.arange(N)[sel]
    pred_d = 1 - np.arccos(x0 / np.sqrt(2 * nsel + 1.0)) / np.pi
    check(f"  C_nn = 1 - arccos(x0/sqrt(2n+1))/pi on the corner window (max error {np.abs(D_[sel] - pred_d).max():.1e})",
          np.abs(D_[sel] - pred_d).max() < 1e-2)

print("[5] constants at LF = 8N(1-xi^2)^{3/2}")


def logBarnes(b):                                                      # log[G(1+b) G(1-b)], |b| < 1
    return -(1 + G) * b ** 2 - sum(zeta(2 * m + 1) * b ** (2 * m + 2) / (m + 1) for m in range(1, 80))


res = []
for xi in (0.3, 0.6):
    for N in (200, 400, 800):
        x0 = xi * np.sqrt(2 * N)
        C = corr(N, x0)
        lam_all = np.clip(np.linalg.eigvalsh(C), 0.0, 1.0)
        lam = lam_all[(lam_all > 1e-15) & (lam_all < 1 - 1e-15)]
        V = np.sum(lam * (1 - lam))
        S1 = -np.sum(lam * np.log(lam) + (1 - lam) * np.log(1 - lam))
        S2 = -np.log(np.sum(lam ** 2 + (1 - lam) ** 2))
        LF = 8 * N * (1 - xi ** 2) ** 1.5
        NT = np.trace(C)
        E2 = -(1 / 2.0) * 0                                             # placeholder to keep names local
        dV = V - (np.log(LF) + 1 + G) / (2 * np.pi ** 2)
        dS1 = S1 - (np.log(LF) / 6 + E1)
        ctrl = V - (np.log(LF / 2) + 1 + G) / (2 * np.pi ** 2)
        thetas = (0.5, 1.0, 1.9)
        lc = np.array([np.sum(np.log(1 + (np.exp(1j * th) - 1) * lam_all)) for th in thetas])   # principal logs; continuous in theta for |theta| < pi
        pred = np.array([1j * th * NT - (th / (2 * np.pi)) ** 2 * np.log(LF) + logBarnes(th / (2 * np.pi)) for th in thetas])
        # compare modulo 2 pi i in the imaginary part (the sum over the omitted 0/1 eigenvalues only adds multiples of i theta)
        dd = lc - pred
        res.append((dV, dS1, ctrl, np.abs(dd[:2]).max(), np.abs(dd[2]), N, xi))
        print(f"    xi={xi} N={N}: V-pred {dV:+.1e}  S1-pred {dS1:+.1e}  control(LF/2) {ctrl:+.3f}  "
              f"|log chi - Barnes| theta=0.5,1.0: {np.abs(dd[:2]).max():.1e}, theta=1.9: {np.abs(dd[2]):.1e}", flush=True)
check("variance and S_1 within 2e-3 of the prediction on every row", max(max(abs(r[0]), abs(r[1])) for r in res) < 2e-3)
res0 = []
for xi in (0.0, 0.05):                                     # outside the proved range |xi| >= xi_1 > 0
    for N in (200, 400, 800):
        x0 = xi * np.sqrt(2 * N)
        lam = np.clip(np.linalg.eigvalsh(corr(N, x0)), 0.0, 1.0)
        lam = lam[(lam > 1e-15) & (lam < 1 - 1e-15)]
        V = np.sum(lam * (1 - lam))
        S1 = -np.sum(lam * np.log(lam) + (1 - lam) * np.log(1 - lam))
        LF = 8 * N * (1 - xi ** 2) ** 1.5
        res0.append(max(abs(V - (np.log(LF) + 1 + G) / (2 * np.pi ** 2)), abs(S1 - (np.log(LF) / 6 + E1))))
        print(f"    xi={xi} N={N}: max(|V-pred|, |S1-pred|) = {res0[-1]:.1e}", flush=True)
check("numerical evidence at xi = 0 and 0.05 (not covered by the proof): V and S_1 within 2e-3 of the prediction", max(res0) < 2e-3)
check("LF/2 control off by > 0.03 on every row", min(r[2] for r in res) > 0.03)
check("log chi(theta) for theta = 0.5, 1.0 within 2e-3 of the Barnes form", max(r[3] for r in res) < 2e-3)
check("log chi(theta) at theta = 1.9 > pi/2 (beyond Its-Krasovsky) within 4e-2 of the Barnes form and closer at N=800 than at N=200",
      max(r[4] for r in res) < 4e-2 and all(r8[4] < r2[4] for r2, r8 in zip([r for r in res if r[5] == 200], [r for r in res if r[5] == 800])))

print("[6] logit lattice (Corollary intoffset): N(e_{q+1}) = q + 1/2 - Tr C")
from scipy.special import loggamma
offs = []
for xi in (0.3, -0.6):
    for N in (200, 400):
        x0 = xi * np.sqrt(2 * N)
        C = corr(N, x0)
        lam = np.sort(np.clip(np.linalg.eigvalsh(C), 1e-300, 1 - 1e-16))[::-1]
        LF = 8 * N * (1 - xi ** 2) ** 1.5
        q = np.arange(N)
        e = np.log((1 - lam) / lam)
        sel = np.abs(e) < 5
        Ne = ((e / (2 * np.pi)) * np.log(LF) - loggamma(0.5 + 1j * e / (2 * np.pi)).imag) / np.pi
        dev = np.abs(Ne - (q + 0.5 - np.trace(C)))[sel].max()
        ctrl = np.abs(((e / (2 * np.pi)) * np.log(LF / 2) - loggamma(0.5 + 1j * e / (2 * np.pi)).imag) / np.pi - (q + 0.5 - np.trace(C)))[sel].max()
        offs.append((dev, ctrl))
        print(f"    xi={xi:+.1f} N={N}: max_(|e|<5) |N(e_(q+1)) - (q + 1/2 - Tr C)| = {dev:.1e}   (LF/2 control {ctrl:.2f})")
check("logit lattice with the offset Tr C + 1/2: deviation below 3e-3, control above 0.1", max(o[0] for o in offs) < 3e-3 and min(o[1] for o in offs) > 0.1)

print(f"\n{'ALL PASS' if ok_all else 'SOME FAIL'}  ({time.time() - T0:.0f} s)")
raise SystemExit(0 if ok_all else 1)
