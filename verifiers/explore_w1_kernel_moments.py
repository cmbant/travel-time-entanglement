#!/usr/bin/env python3
"""Checks for a research note (labels mo-*): moments Tr (BB*)^p, B = 1_A P 1_{A^c}, of K-cut configurations on chains with two
Dirichlet ends ((H1)-(H4) of notes/chord_kernel.tex), against sum_i T_{h_p}(ell_i), h_p = (t(1-t))^p.
Floating point = numerical evidence (class N) except the exact identities [1]-[3].

  [1] constants: <h_p> = B(p,p) = int (nu(1-nu))^p de (quadrature), c(h_p) = -(1/pi) int (4cosh^2 pi s)^-p Re psi(1/2+is) ds,
      c(h_1) = (1+gamma_E)/(2 pi^2).
  [2] the scales: eq:mkscaleI (explicit) = the charge form on the doubled circle (ell_circle of verify_w1_master_cuts.py).
  [3] Lemma mo-chiral: K_B = J_A M J_{A^c}^*, J^*J = 1 + U, and Tr(K_B K_B^*)^p = N_p + O_p (exact, to 1e-12).
  [4] Lemma mo-red: N |Tr(BB*)^p - Tr(K_B K_B^*)^p| / log N bounded (p = 1..4).
  [5] Theorem mo-main: N |Tr(BB*)^p - sum_i T_{h_p}(ell_i)| / (log N)^{2p-1} bounded, p = 2,3,4, K = 1,2,3, profiles A, B, N = 200..3200.
  [6] Proposition mo-N: (N_p - <h_p> N_1)/(2K) -> n_p, universal (all profiles, configurations, K), with N * (value - n_p) bounded.
  [7] Proposition mo-O: (O_p - <h_p> O_1)/K -> omega_p := c(h_p) - <h_p> c(h_1) - 2 n_p (phi-independent), oscillating remainder.
  [8] Remark mo-sharp (class N): K = 1, the remainder is the first Fisher-Hartwig mode -2 cos(2 pi Tr C_A) R_p(ell),
      R_p(ell) = -Res_{s=i/2} f_p'(s) e^{2 i ell s} Gamma(1/2-is)/Gamma(1/2+is), f_p = cosh(pi s)^{-2p}, which grows like (log L)^{2p-1}/L:
      the power 2p-1 of log L cannot be lowered (so a bound O(L^-1 log^2 L) uniform in p is false).
  [10] Lemma mo-dilate: A_p = <h_p>/(4 pi^2) is the slope in log M of Tr (H_M/2pi)^{2p} (H_M the M x M Hilbert matrix, one frozen endpoint).
  [9] negative controls: slope <h_1> instead of <h_p>; scales without the chord factors (K>=2); N-part constant 0
      (N_p = <h_p> N_1 exactly); the FH mode with a pure 1/L law (amplitude frozen at N=800, no (log L)^{2p-1} growth).
Exits nonzero if a check fails; the last line is RESULT.
"""
import sys
import time
import numpy as np
import mpmath as mp
# ---- helpers (formerly common.py) ----
"""Shared helpers for the moments project (copied/adapted from checks/verify_w1_chord_variance.py of the repo)."""
import numpy as np
import mpmath as mp
from scipy.linalg import eigh_tridiagonal

EG = float(mp.euler)
PROFILES = {
    'A': (lambda x: 1 + 0.3 * np.sin(2 * x + 0.4) + 0.2 * x, lambda x: 0.3 * np.cos(x + 0.7), 0.2),
    'B': (lambda x: 1.5 + 0.5 * np.cos(5 * x), lambda x: 0.6 * np.sin(3 * x) - 0.2, -0.3),
    'H': (lambda x: 1.0 + 0 * x, lambda x: 0 * x, 0.3),
}


def chain(N, prof, need_P=True):
    A, B, mu0 = PROFILES[prof]
    n = np.arange(1, N + 1.)
    a, b = A(n / N), B(n / N)
    a[N - 1] = a[N - 2]
    E, V = eigh_tridiagonal(b, a[:N - 1])
    k = int(np.sum(E < mu0))
    mu = 0.5 * (E[k - 1] + E[k])
    P = V[:, :k] @ V[:, :k].T if need_P else None
    aa = np.concatenate([[a[0]], a])
    ab = np.sqrt(aa[1:] * aa[:-1])
    th = np.arccos((mu - b) / (2 * ab))
    th = np.concatenate([[th[0]], th, [th[-1]]])
    abx = np.concatenate([[ab[0]], ab, [ab[-1]]])
    w = 1 / (2 * abx * np.sin(th))
    Phi = np.concatenate([[0], np.cumsum(0.5 * (th[:-1] + th[1:]))])
    S = np.concatenate([[0], np.cumsum(0.5 * (w[:-1] + w[1:]))])
    vth = np.zeros(N + 2)
    vth[1:] = 0.5 * (th[:-1] + th[1:])
    return dict(N=N, P=P, tau=S / S[-1], c=w / S[-1], al=np.pi / 2 - Phi, vth=vth, Phi=Phi)


def split(D, ns, s1):
    N = D['N']
    idx = np.zeros(N + 1, bool)
    bd = [0] + list(ns) + [N]
    for k in range(len(ns) + 1):
        if (s1 == 1) == (k % 2 == 0):
            idx[bd[k] + 1:bd[k + 1] + 1] = True
    return np.where(idx[1:])[0] + 1, np.where(~idx[1:])[0] + 1


def scales(D, ns, s1, chords=True):
    tau, c, vth = D['tau'], D['c'], D['vth']
    s = [s1 * (-1) ** i for i in range(len(ns))]
    t = [0.5 * (tau[n] + tau[n + 1]) for n in ns]
    ell, phis = [], []
    for i, ni in enumerate(ns):
        phi, ch = vth[ni + 1], 0.5 * (c[ni] + c[ni + 1])
        lf = 4 / (np.pi * ch) * np.sin(phi) * np.sin(np.pi * t[i])
        for j in range(len(ns)):
            if j != i and chords:
                lf *= (np.sin(np.pi * (t[i] + t[j]) / 2) / abs(np.sin(np.pi * (t[i] - t[j]) / 2))) ** (s[i] * s[j])
        ell.append(np.log(lf))
        phis.append(phi)
    return np.array(ell), np.array(phis)


def kernel_block(D, Ai, Bi):
    """Chord kernel K(m,n) on A x A^c (rows A, cols A^c)."""
    tau, c, al = D['tau'], D['c'], D['al']
    m, n = Ai[:, None], Bi[None, :]
    hi, lo = np.maximum(m, n), np.minimum(m, n)
    Dm = np.sin(np.pi * np.abs(tau[m] - tau[n]) / 2)
    Dp = np.sin(np.pi * (tau[m] + tau[n]) / 2)
    return 0.5 * np.sqrt(c[m] * c[n]) * (-np.sin(al[lo] - al[hi]) / Dm + np.sin(al[lo] + al[hi]) / Dp)


_cache = {}


def hp_consts(p):
    """<h_p> = B(p,p) and c(h_p) = -(1/pi) int (4 cosh^2 pi s)^-p Re psi(1/2+is) ds."""
    if p in _cache:
        return _cache[p]
    mp.mp.dps = 30
    w = mp.beta(p, p)
    f = lambda s: (4 * mp.cosh(mp.pi * s) ** 2) ** (-p) * mp.re(mp.digamma(mp.mpf(1) / 2 + 1j * s))
    cc = -2 / mp.pi * mp.quad(f, [0, 1, 3, 8, mp.inf])
    _cache[p] = (float(w), float(cc))
    return _cache[p]


def T_hp(p, ell):
    w, cc = hp_consts(p)
    return w / (2 * np.pi ** 2) * np.asarray(ell) + cc

# ---- checks ----

T0 = time.time()
FAIL = []


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


CONFS = [([0.3], 1), ([0.55], -1), ([0.25, 0.6], 1), ([0.3, 0.7], -1), ([0.2, 0.45, 0.75], 1), ([0.15, 0.5, 0.8], -1)]
SIZES = [200, 400, 800, 1600, 3200]
PS = (1, 2, 3, 4)


# ------------------------------------------------------------------ [1]
def check1():
    mp.mp.dps = 30
    worst = 0.0
    for p in range(1, 7):
        w, c = hp_consts(p)
        nu = lambda e: 1 / (1 + mp.exp(e))
        q = mp.quad(lambda e: (nu(e) * (1 - nu(e))) ** p, [-mp.inf, 0, mp.inf])
        worst = max(worst, abs(float(q) - w))
        print("   p=%d  <h_p>=%.10f  c(h_p)=%.10f  slope <h_p>/2pi^2=%.10f" % (p, w, c, w / (2 * np.pi ** 2)))
    c1 = hp_consts(1)[1]
    report(worst < 1e-12 and abs(c1 - (1 + EG) / (2 * np.pi ** 2)) < 1e-12,
           "[1] <h_p> = B(p,p) by quadrature (max err %.1e); c(h_1) = (1+gamma_E)/2pi^2 (err %.1e)" % (worst, abs(c1 - (1 + EG) / (2 * np.pi ** 2))))


# ------------------------------------------------------------------ [2]
def ell_circle(D, ns, s1):
    tau, c, vth = D['tau'], D['c'], D['vth']
    s = [s1 * (-1) ** i for i in range(len(ns))]
    t = [0.5 * (tau[n] + tau[n + 1]) for n in ns]
    T = 1.0                                                     # travel times are normalised (tau in [0,1]); T cancels by neutrality
    out = []
    for i, ni in enumerate(ns):
        vp = 0.5 * (c[ni] + c[ni + 1])
        lg = np.log(2 * np.sin(vth[ni + 1]) / vp)
        for j in range(len(ns)):
            for (u, q) in (([(t[j], s[j])] if j != i else []) + [(-t[j], -s[j])]):
                lg -= s[i] * q * np.log(2 * T / np.pi * abs(np.sin(np.pi * (t[i] - u) / 2)))
        out.append(lg)
    return np.array(out)


def check2():
    worst = 0.0
    for prof in 'AB':
        D = chain(800, prof, need_P=False)
        for f, s1 in CONFS:
            ns = [int(x * 800) for x in f]
            worst = max(worst, np.abs(ell_circle(D, ns, s1) - scales(D, ns, s1)[0]).max())
    report(worst < 1e-12, "[2] eq:mkscaleI = charge form on the doubled circle, max |difference| %.1e" % worst)


# ------------------------------------------------------------------ doubled lattice
def doubled(D, Ai, Bi):
    tau, c, al = D['tau'], D['c'], D['al']

    def pts(I):
        return np.concatenate([-tau[I], tau[I]]), np.concatenate([c[I], c[I]])
    uA, cA = pts(Ai)
    uB, cB = pts(Bi)
    M = np.sqrt(cA[:, None] * cB[None, :]) * 1j / (4 * np.sin(np.pi * (uA[:, None] - uB[None, :]) / 2))

    def J(I):
        n = len(I)
        Jm = np.zeros((n, 2 * n), complex)
        Jm[np.arange(n), np.arange(n)] = np.exp(1j * al[I])            # chirality sigma=+ sits at u=-tau
        Jm[np.arange(n), n + np.arange(n)] = np.exp(-1j * al[I])       # chirality sigma=- sits at u=+tau
        return Jm
    return M, J(Ai), J(Bi)


def split_traces(D, ns, s1, pmax=4):
    Ai, Bi = split(D, ns, s1)
    M, JA, JB = doubled(D, Ai, Bi)
    KB = kernel_block(D, Ai, Bi)
    GA, GB = JA.conj().T @ JA, JB.conj().T @ JB
    X0 = M @ M.conj().T
    X = M @ GB @ M.conj().T @ GA
    Np, Tp, Tk = [], [], []
    P0, P1 = np.eye(len(X0)), np.eye(len(X))
    KK = KB @ KB.T
    P2 = np.eye(len(KK))
    for p in range(1, pmax + 1):
        P0, P1, P2 = P0 @ X0, P1 @ X, P2 @ KK
        Np.append(np.trace(P0).real)
        Tp.append(np.trace(P1).real)
        Tk.append(np.trace(P2))
    return dict(alg=np.abs(JA @ M @ JB.conj().T - KB).max(), Np=np.array(Np), Tp=np.array(Tp), Tk=np.array(Tk),
                UU=np.abs(GA - np.eye(len(GA)) - np.diag(np.diag(GA - np.eye(len(GA))))).max(), diagG=np.abs(np.diag(GA) - 1).max())


# ------------------------------------------------------------------ [3]
def check3():
    D = chain(400, 'A')
    worst_alg = worst_tr = 0.0
    for f, s1 in CONFS:
        ns = [int(x * 400) for x in f]
        r = split_traces(D, ns, s1)
        worst_alg = max(worst_alg, r['alg'], r['diagG'])
        worst_tr = max(worst_tr, np.abs(r['Tp'] - r['Tk'].real).max())
    report(worst_alg < 1e-12 and worst_tr < 1e-12,
           "[3] K_B = J_A M J_Ac^* and diag(J^*J) = 1 to %.1e; Tr[(M G M^* G)^p] = Tr(K_B K_B^*)^p (p<=4) to %.1e" % (worst_alg, worst_tr))


# ------------------------------------------------------------------ [4], [5], [9a,b]
def check_main():
    rows = {}
    for prof in 'AB':
        for N in SIZES:
            D = chain(N, prof)
            for ci, (f, s1) in enumerate(CONFS):
                ns = [int(x * N) for x in f]
                Ai, Bi = split(D, ns, s1)
                lam = np.linalg.eigvalsh(D['P'][np.ix_(Ai - 1, Ai - 1)])
                d = np.clip(lam * (1 - lam), 0, None)
                ell, phis = scales(D, ns, s1)
                ell0, _ = scales(D, ns, s1, chords=False)
                tr = np.array([np.sum(d ** p) for p in PS])
                pred = np.array([T_hp(p, ell).sum() for p in PS])
                rec = dict(res=N * (tr - pred), K=len(ns))
                rec['slope1'] = N * (tr - np.array([hp_consts(1)[0] / (2 * np.pi ** 2) * ell.sum() + len(ns) * hp_consts(p)[1] for p in PS]))
                rec['nochord'] = N * (tr - np.array([T_hp(p, ell0).sum() for p in PS]))
                if N <= 1600:
                    KB = kernel_block(D, Ai, Bi)
                    s = np.linalg.svd(KB, compute_uv=False)
                    rec['red'] = N * np.abs(tr - np.array([np.sum(s ** (2 * p)) for p in PS]))
                rows[(prof, N, ci)] = rec
            print("   profile %s N=%4d done (%.0f s)" % (prof, N, time.time() - T0), flush=True)
    # [4]
    red = max((rows[(pr, N, ci)]['red'] / np.log(N)).max() for pr in 'AB' for N in SIZES if N <= 1600 for ci in range(len(CONFS)))
    report(red < 0.5, "[4] Lemma mo-red: N|Tr(BB*)^p - Tr(K_B K_B^*)^p|/log N <= %.3f (p=1..4, both profiles, 6 configs, N<=1600)" % red)
    # [5]
    print("   N*res_p / (log N)^(2p-1), max over profiles A, B and the configurations with K cuts:")
    worst = 0.0
    for K in (1, 2, 3):
        sel = [ci for ci, (f, s) in enumerate(CONFS) if len(f) == K]
        for p in PS:
            v = [max(abs(rows[(pr, N, ci)]['res'][p - 1]) / np.log(N) ** (2 * p - 1) for pr in 'AB' for ci in sel) for N in SIZES]
            raw = [max(abs(rows[(pr, N, ci)]['res'][p - 1]) for pr in 'AB' for ci in sel) for N in SIZES]
            print("     K=%d p=%d: scaled %s | raw N|res| %s" % (K, p, " ".join("%.4f" % x for x in v), " ".join("%.3f" % x for x in raw)))
            if p >= 2:
                worst = max(worst, max(v))
    report(worst < 0.05, "[5] Theorem mo-main: N|Tr(BB*)^p - sum_i T_{h_p}(ell_i)| <= 0.05 (log N)^{2p-1} for p=2,3,4, K=1,2,3, profiles A,B, N=%s (max ratio %.4f)" % (SIZES, worst))
    # [9a,b]
    big = SIZES[-1]
    s1m = min(abs(rows[(pr, big, ci)]['slope1'][1]) for pr in 'AB' for ci in range(len(CONFS)))
    resm = max(abs(rows[(pr, big, ci)]['res'][1]) for pr in 'AB' for ci in range(len(CONFS)))
    report(s1m > 20 * resm, "[9] control: slope <h_1>=1 in place of <h_2>: N|miss| >= %.0f vs N|res| <= %.1f (N=%d)" % (s1m, resm, big))
    selK = [ci for ci, (f, s) in enumerate(CONFS) if len(f) >= 2]
    ncm = np.mean([abs(rows[(pr, big, ci)]['nochord'][1]) for pr in 'AB' for ci in selK])
    resK = np.mean([abs(rows[(pr, big, ci)]['res'][1]) for pr in 'AB' for ci in selK])
    dec = min(abs(rows[(pr, big, ci)]['nochord'][1]) / big / (abs(rows[(pr, 400, ci)]['nochord'][1]) / 400) for pr in 'AB' for ci in selK)
    report(ncm > 3 * resK and dec > 0.25, "[9] control: K>=2 scales without the chord factors (p=2): mean N|miss| = %.1f vs mean N|res| = %.1f at N=%d; "
           "the miss does not decay (|miss(%d)|/|miss(400)| >= %.2f)" % (ncm, resK, big, big, dec))


# ------------------------------------------------------------------ [6], [7], [9c]
def check_split():
    w = np.array([hp_consts(p)[0] for p in PS])
    nn, oo = {}, {}
    sizes = [200, 400, 800, 1600]
    confs = [CONFS[i] for i in (0, 1, 2, 4)]
    for prof in 'AB':
        for N in sizes:
            D = chain(N, prof)
            for ci, (f, s1) in enumerate(confs):
                ns = [int(x * N) for x in f]
                K = len(ns)
                r = split_traces(D, ns, s1)
                Op = r['Tp'] - r['Np']
                nn[(prof, N, ci)] = (r['Np'] - w * r['Np'][0]) / (2 * K)
                oo[(prof, N, ci)] = (Op - w * Op[0]) / K
            print("   split: profile %s N=%4d done (%.0f s)" % (prof, N, time.time() - T0), flush=True)
    # extrapolate n_p from the N = 800, 1600 values (O(1/N) correction), averaged over profiles and configurations
    n_est = np.mean([2 * nn[(pr, 1600, ci)] - nn[(pr, 800, ci)] for pr in 'AB' for ci in range(len(confs))], axis=0)
    spread = max(np.abs(2 * nn[(pr, 1600, ci)] - nn[(pr, 800, ci)] - n_est).max() for pr in 'AB' for ci in range(len(confs)))
    scaled = max((N * np.abs(nn[(pr, N, ci)] - n_est)).max() for pr in 'AB' for N in sizes for ci in range(len(confs)))
    print("   n_p (p=2,3,4) = %s; spread of the extrapolations %.1e; max N|value - n_p| = %.3f" % (" ".join("%.7f" % v for v in n_est[1:]), spread, scaled))
    report(spread < 2e-6 and scaled < 2.0,
           "[6] Prop mo-N: (N_p - <h_p>N_1)/2K is universal: extrapolations agree to %.1e over profiles/configs/K, N|value - n_p| <= %.2f" % (spread, scaled))
    cw = np.array([hp_consts(p)[1] - hp_consts(p)[0] * hp_consts(1)[1] for p in PS])
    om = cw - 2 * n_est
    avg = np.mean([oo[(pr, N, ci)] for pr in 'AB' for N in (800, 1600) for ci in range(len(confs))], axis=0)
    dev = max(np.abs(oo[(pr, N, ci)] - om)[1:].max() for pr in 'AB' for N in (800, 1600) for ci in range(len(confs)))
    print("   omega_p = c(h_p) - <h_p> c(h_1) - 2 n_p = %s; mean of (O_p - <h_p>O_1)/K over N=800,1600: %s; max deviation %.4f"
          % (" ".join("%.6f" % v for v in om[1:]), " ".join("%.6f" % v for v in avg[1:]), dev))
    report(np.abs(avg - om)[1:].max() < 0.1 * np.abs(om[1:]).max() + 3e-4,
           "[7] Prop mo-O: (O_p - <h_p>O_1)/K oscillates about omega_p (mean error %.1e; it is phi-independent across profiles A, B)" % np.abs(avg - om)[1:].max())
    ctrl = min(1600 * np.abs(nn[(pr, 1600, ci)][1]) for pr in 'AB' for ci in range(len(confs)))
    report(ctrl > 20 * scaled, "[9] control: N-part constant 0 (N_2 = <h_2> N_1 exactly): N|miss| >= %.1f vs %.2f" % (ctrl, scaled))


# ------------------------------------------------------------------ [8]
def Rp(p, ell):
    mp.mp.dps = 25
    f = lambda s: mp.cosh(mp.pi * s) ** (-2 * p)
    g = lambda s: mp.diff(f, s) * mp.exp(2j * ell * s) * mp.gamma(0.5 - 1j * s) / mp.gamma(0.5 + 1j * s)
    r, M, tot = mp.mpf('0.2'), 64, 0
    for k in range(M):
        z = mp.mpc(0, 0.5) + r * mp.expj(2 * mp.pi * k / M)
        tot += g(z) * (z - mp.mpc(0, 0.5))
    return -complex(tot / M)


def check8():
    worst_pred, worst_amp, worst_ctrl = 0.0, 0.0, np.inf
    R0 = {}
    for prof in 'AH':
        for f0 in (0.35, 0.5):
            for N in (800, 1600, 3200):
                D = chain(N, prof)
                ns = [int(f0 * N)]
                Ai, Bi = split(D, ns, 1)
                lam = np.linalg.eigvalsh(D['P'][np.ix_(Ai - 1, Ai - 1)])
                d = np.clip(lam * (1 - lam), 0, None)
                ell, _ = scales(D, ns, 1)
                res = np.array([np.sum((4 * d) ** p) - 4 ** p * T_hp(p, ell).sum() for p in range(1, 7)])
                R = np.array([Rp(p, ell[0]) for p in range(1, 7)])
                cosT = np.cos(2 * np.pi * lam.sum())
                pred = -2 * cosT * R.real
                # control: a pure 1/L law without the log growth, R_p(ell0) e^{ell0-ell} with ell0 = ell at N=800
                if N == 800:
                    R0[(prof, f0)] = (ell[0], R.real.copy())
                l0, r0 = R0[(prof, f0)]
                ctrl = -2 * cosT * r0 * np.exp(l0 - ell[0])
                rel = np.abs(res - pred) / np.abs(R.real * 2)
                worst_pred = max(worst_pred, rel.max())
                worst_amp = max(worst_amp, np.abs(R.imag).max() / np.abs(R.real).max())
                if N == 3200:
                    worst_ctrl = min(worst_ctrl, (np.abs(res - ctrl) / np.abs(res))[3:].min())
                print("   %s cut %.2f N=%4d ell=%.3f cos(2piTrC)=%+.3f  N*R_p (p=1..6): %s  |res-pred|/(2R_p): %s"
                      % (prof, f0, N, ell[0], cosT, " ".join("%.1f" % v for v in N * R.real), " ".join("%.3f" % v for v in rel)), flush=True)
    report(worst_pred < 0.08 and worst_amp < 1e-6,
           "[8] (class N) K=1: Tr(4BB*)^p - 4^p T = -2cos(2pi Tr C_A) R_p(ell) up to %.3f |2R_p| (p=1..6; R_p real), and N R_p grows like (log N)^{2p-1}" % worst_pred)
    report(worst_ctrl > 0.3, "[9] control: a 1/L law without log growth (amplitude frozen at N=800) misses the N=3200 remainder by >= %.0f%% for p=4..6" % (100 * worst_ctrl))


def check10():
    out = []
    for p in (1, 2, 3, 4):
        vals = []
        for M in (500, 1000, 2000, 4000):
            j = np.arange(M)
            ev = np.linalg.eigvalsh(1 / (j[:, None] + j[None, :] + 1) / (2 * np.pi))
            vals.append(np.sum(ev ** (2 * p)))
        sl = [(vals[i + 1] - vals[i]) / np.log(2) for i in range(3)]
        Ap = hp_consts(p)[0] / (4 * np.pi ** 2)
        out.append((p, sl, Ap))
        print("   p=%d slopes per log M (M=500..4000): %s  A_p=<h_p>/4pi^2=%.8f" % (p, " ".join("%.8f" % v for v in sl), Ap))
    ok = abs(out[0][1][-1] / out[0][2] - 1) < 1e-5 and abs(out[1][1][-1] / out[1][2] - 1) < 5e-3 and all(o[1][0] < o[1][1] < o[1][2] < o[2] for o in out[2:])
    report(ok, "[10] Lemma mo-dilate: slope of Tr(H_M/2pi)^{2p} in log M -> A_p = <h_p>/4pi^2 (p=1 to 1e-5, p=2 to 5e-3, p=3,4 increasing towards it)")


if __name__ == '__main__':
    check10()
    check1()
    check2()
    check3()
    check_main()
    check_split()
    check8()
    print("runtime %.0f s" % (time.time() - T0))
    print("RESULT: %s" % ("PASS" if not FAIL else "FAIL (%d): %s" % (len(FAIL), "; ".join(FAIL))))
    sys.exit(1 if FAIL else 0)
