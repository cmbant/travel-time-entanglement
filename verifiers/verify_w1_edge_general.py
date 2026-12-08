#!/usr/bin/env python3
"""Checks for the simple-turn Airy limit, thm:edge (a research note, Appendix app:airy).

The theorem: for a chain of the global class (without the cut condition) with a simple turning end, the operator
K = (1-W) P_sigma (1-W) of the particles (sigma = +1, band-bottom turn) or holes (sigma = -1, band-top turn) beyond a cut
n0 at u_L = (n0 + 1/2 - n_*)/ell_e edge lengths from the turn satisfies ||K_{L,u_L} - K_{u_L}||_1 <= C(eps_t + V + L^{-1/3}),
so Tr K - N_Ai(u_L), S_1(K) - Tr H_1(K_{u_L}) and Tr K(1-K) - Tr K_u(1-K_u) tend to zero. Edge scales (eq:edgescales):
B_sigma = b - 2 sigma sqrt(a_n a_{n-1}) is the site-centred band edge, n_* its crossing of the midgap mu_F,
ell_e = (a / |slope of B_sigma per site|)^{1/3} at n_*.

Three chains, N = 500, 1000, 2000, 4000 sites, cuts at u = -1, 0, 1:
  trap: a_n = 1, b_n = 4(2n/N-1)^2, mu = 0, right end (band bottom, sigma = +1; Fig. trap);
  kraw: Krawtchouk (prop:bisp(i)), p = 0.3, filling 0.4, right end (sigma = +1, A' != 0, hopping vanishing at the chain end);
  hahn: Hahn alpha = beta = 0 (prop:bisp(ii)), mu = 0.5, LEFT end (band top, sigma = -1; handled by mirroring the chain).
  [1] Tr K, S_1(K) and Tr K(1-K) against the Airy values at the actual u_L; the largest error over u decreases with N
      (log-log slope < -0.4) and is below 3e-3 at N = 4000.
  [2] Negative control: the wrong edge length 1.25 ell_e gives a trace error that does not decay (> 0.01 at every N).
  [3] lem:airydecay and the Renyi entropies alpha < 1 (thm:edge): on the trap at u ~ 0 the eigenvalues of K and of K_u decay
      geometrically (consecutive ratios <= 1e-2 for the first six, uniformly in N), and |S_{1/2} - Tr H_{1/2}(K_{u_L})| decays.
The Airy values come from Gauss-Legendre Nystrom quadrature on (u, u+16), checked against the closed form of N_Ai(u)
(eq:Aimean). Numerical evidence for the stated limits, not a certificate of the rate.
"""
# log: verify_w1_edge_general.txt
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh_tridiagonal, eigvalsh
from scipy.special import airy

SIZES = (500, 1000, 2000, 4000)
U_TARGETS = (-1.0, 0.0, 1.0)
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def h1(lam):
    lam = np.asarray(lam, dtype=float)
    t = lam[(lam > 1e-15) & (lam < 1 - 1e-15)]
    return float(np.sum(-t * np.log(t) - (1 - t) * np.log(1 - t)))


def n_airy(u):
    ai, aip, _, _ = airy(u)
    return (2 * u * u * ai * ai - 2 * u * aip * aip - ai * aip) / 3


def airy_kernel_spectrum(u, nq=160):
    """Eigenvalues of K_u on L^2(u, inf) by Nystrom quadrature on (u, u+16)."""
    z, w = leggauss(nq)
    top = u + 16.0
    s = u + 0.5 * (z + 1) * (top - u)
    w = 0.5 * w * (top - u)
    ai, aip, _, _ = airy(s)
    d = s[:, None] - s[None, :]
    np.fill_diagonal(d, 1.0)
    k = (ai[:, None] * aip[None, :] - aip[:, None] * ai[None, :]) / d
    np.fill_diagonal(k, aip ** 2 - s * ai ** 2)
    sw = np.sqrt(w)
    ev = eigvalsh(sw[:, None] * k * sw[None, :])
    assert abs(ev.sum() - n_airy(u)) < 1e-10, (u, ev.sum(), n_airy(u))
    return np.clip(ev, 0.0, 1.0)


def edge_errors(a, b, mu, sigma, ell_factor=1.0):
    """Right-end edge of the chain (a links, b diagonal). Returns ell_e and, per target u,
    (u_L, err Tr, err S_1, err var, err Tr with the wrong ell)."""
    E, V = eigh_tridiagonal(b, a)
    nF = int(np.sum(E <= mu))
    muF = 0.5 * (E[nF - 1] + E[nF])
    abar = np.sqrt(np.r_[a[0], a] * np.r_[a, a[-1]])      # sqrt(a_n a_{n-1})
    f = b - 2 * sigma * abar - muF                         # site-centred band edge minus mu_F
    cross = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    i = cross[-1]                                          # the right turning end
    frac = f[i] / (f[i] - f[i + 1])
    nstar = i + frac
    slope = abs(f[i + 1] - f[i])
    amp = abar[i] + frac * (abar[i + 1] - abar[i])
    ell = (amp / slope) ** (1 / 3)
    vs = V[:, :nF] if sigma == 1 else V[:, nF:]           # P_sigma
    rows = []
    for u in U_TARGETS:
        n0 = int(round(nstar + u * ell - 0.5))
        uL = (n0 + 0.5 - nstar) / ell
        lam = np.linalg.svd(vs[n0 + 1:, :], compute_uv=False) ** 2   # spectrum of K
        ev = airy_kernel_spectrum(uL)
        u_wrong = (n0 + 0.5 - nstar) / (1.25 * ell)
        rows.append((uL, abs(lam.sum() - ev.sum()), abs(h1(lam) - h1(ev)),
                     abs(np.sum(lam * (1 - lam)) - np.sum(ev * (1 - ev))),
                     abs(lam.sum() - n_airy(u_wrong))))
    return ell, nstar, rows


def trap(N):
    n = np.arange(1, N + 1, dtype=float)
    return np.ones(N - 1), 4 * (2 * n / N - 1) ** 2, 0.0, 1


def kraw(N, p=0.3):
    q = 1 - p
    n = np.arange(0, N + 1, dtype=float)
    a = np.sqrt(p * q * (n[:-1] + 1) * (N - n[:-1])) / N
    b = (p * (N - n) + q * n) / N
    E = eigh_tridiagonal(b, a, eigvals_only=True)
    k = int(0.4 * (N + 1))
    return a, b, 0.5 * (E[k - 1] + E[k]), 1


def hahn_left(N):
    x = np.arange(0, N + 1, dtype=float)
    Bx = (x + 1) * (N - x)
    Dx = x * (N + 1 - x)
    a = np.sqrt(Bx[:-1] * (x[:-1] + 1) * (N - x[:-1])) / N ** 2   # sqrt(B(n) D(n+1))
    b = (Bx + Dx) / N ** 2
    return a[::-1].copy(), b[::-1].copy(), 0.5, -1       # mirrored: the left end becomes the right end


def h_alpha(lam, al):
    lam = np.clip(np.asarray(lam, dtype=float), 0.0, 1.0)
    return float(np.sum(np.log(lam ** al + (1 - lam) ** al)) / (1 - al))


def trap_spectrum(N, u=0.0):
    a, b, mu, sigma = trap(N)
    E, V = eigh_tridiagonal(b, a)
    nF = int(np.sum(E <= mu))
    muF = 0.5 * (E[nF - 1] + E[nF])
    abar = np.sqrt(np.r_[a[0], a] * np.r_[a, a[-1]])
    f = b - 2 * sigma * abar - muF
    i = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0][-1]
    frac = f[i] / (f[i] - f[i + 1])
    nstar = i + frac
    ell = ((abar[i] + frac * (abar[i + 1] - abar[i])) / abs(f[i + 1] - f[i])) ** (1 / 3)
    n0 = int(round(nstar + u * ell - 0.5))
    lam = np.linalg.svd(V[:, :nF][n0 + 1:, :], compute_uv=False) ** 2
    return np.sort(lam)[::-1], (n0 + 0.5 - nstar) / ell


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def main():
    t0 = time.time()
    for name, make in (('trap', trap), ('kraw', kraw), ('hahn', hahn_left)):
        etr, es, ev, ewrong = [], [], [], []
        for N in SIZES:
            a, b, mu, sigma = make(N)
            ell, nstar, rows = edge_errors(a, b, mu, sigma)
            etr.append(max(r[1] for r in rows))
            es.append(max(r[2] for r in rows))
            ev.append(max(r[3] for r in rows))
            ewrong.append(min(r[4] for r in rows if r[0] < -0.5))
            print(f'  {name} N={N}: n_*={nstar:.2f} ell_e={ell:.3f} sigma={sigma:+d}  '
                  + '  '.join(f'u_L={r[0]:+.3f}: dTr={r[1]:.1e} dS={r[2]:.1e} dVar={r[3]:.1e}' for r in rows)
                  + f'  wrong-ell dTr={ewrong[-1]:.1e}')
        st, ss, sv = slope(SIZES, etr), slope(SIZES, es), slope(SIZES, ev)
        check(st < -0.4 and ss < -0.4 and sv < -0.4,
              f'[1] {name}: max errors decay, log-log slopes Tr {st:.2f}, S_1 {ss:.2f}, var {sv:.2f}')
        check(etr[-1] < 3e-3 and es[-1] < 3e-3 and ev[-1] < 3e-3,
              f'[1] {name}: at N={SIZES[-1]} max |Tr K - N_Ai| = {etr[-1]:.1e}, |S_1 - Tr H_1(K_u)| = {es[-1]:.1e}, '
              f'|var - Tr K_u(1-K_u)| = {ev[-1]:.1e}')
        check(min(ewrong) > 1e-2 and ewrong[-1] > 0.5 * ewrong[0],
              f'[2] {name}: wrong edge length 1.25 ell_e, trace error at u=-1 = '
              + ', '.join(f'{e:.3f}' for e in ewrong) + ' (no decay)')
    rmax, e_half = [], []
    for N in SIZES:
        lam, uL = trap_spectrum(N)
        ev = np.sort(airy_kernel_spectrum(uL))[::-1]
        rmax.append(max(lam[j + 1] / lam[j] for j in range(6)))
        e_half.append(abs(h_alpha(lam, 0.5) - h_alpha(ev, 0.5)))
        print(f'  trap N={N} u_L={uL:+.3f}: lambda_1..7 = ' + ' '.join(f'{x:.1e}' for x in lam[:7])
              + f'  max ratio {rmax[-1]:.1e}  |S_1/2 - Tr H_1/2(K_u)| = {e_half[-1]:.1e}')
    ev0 = np.sort(airy_kernel_spectrum(0.0))[::-1]
    r_airy = max(ev0[j + 1] / ev0[j] for j in range(4))
    check(max(rmax) < 1e-2 and r_airy < 1e-2,
          f'[3] geometric decay: max lambda_(j+1)/lambda_j (j<=6) = {max(rmax):.1e} over N, K_0: {r_airy:.1e} (j<=4)')
    se = slope(SIZES, e_half)
    check(se < -0.3 and e_half[-1] < 5e-3, f'[3] S_1/2 error decays, slope {se:.2f}, {e_half[-1]:.1e} at N={SIZES[-1]}')
    print(f'runtime {time.time() - t0:.0f} s')
    print('ALL PASS' if not FAIL else f'{len(FAIL)} FAILED')
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
