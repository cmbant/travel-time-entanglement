#!/usr/bin/env python3
"""Checks for notes/chord_kernel.tex, subsection "The ring" (Theorem thm:fkr-kernel) and its uses in notes/master_cuts.tex
(Proposition prop:fkr-cov, Theorem thm:fkr-var).  Floating point throughout: everything here is numerical evidence or an exact-identity
test in double precision; the theorems are proved in the notes, the checks guard the signs, phase conventions and the closed-shell
hypothesis.

Ring: periodic Jacobi matrix Y on Z/N, (Y u)_n = a_n u_{n+1} + a_{n-1} u_{n-1} + b_n u_n, a_n = A((n+1/2)/N), b_n = B(n/N) (sites 0..N-1;
site index i is the site n = i+1 of the note).  P = 1(Y <= mu_F), mu_F the midpoint of the gap above the n_F-th level, n_F closed
(N - n_F odd, closed-shell definition of notes/ring_two_cuts.tex), nearest to the level count at mu0.  Profile A: a = 1+0.2cos2pi x,
b = 0.3 sin2pi x, mu0 = 0.2; profile B: a = 1.2+0.3cos(4pi x+0.4), b = 0.25cos(2pi x+1)+0.1 sin6pi x, mu0 = -0.3.

  [1] Theorem thm:fkr-kernel: max over ALL pairs x != y of L d_cyc |P - K_arc| is bounded and flat, N = 200..1600, both profiles
      (K_arc = -sqrt(c_x c_y) sin(Xi_x - Xi_y)/sin pi(tau_x - tau_y), MINUS sign).
  [2] Negative controls (profile A, N = 400, 800, 1600): the + sign, mu_F at a quarter of the closed gap, and an open filling (n_F +- 1)
      all fail by a factor ~ N.
  [3] Homogeneous ring (a = 1, b = 0): P(x,y) = ((-1)^d/N) sin(pi n_F d/N)/sin(pi d/N) exactly, and K_arc equals it.
  [4] Lemma lem:fkr-mono and eq:fkr-Gexact at small N: the monodromy entries in the LG basis (bounds of the lemma), det M = 1,
      min|1 - lambda^{+-1}| >= 1 on the Fermi half-line, the exact formula G = (T1+..+T4)/(W D) against inv(Y - z), and G - G^main
      against the envelope of lem:fkr-G.
  [5] Proposition prop:fkr-cov: N |  ||1_X P 1_Y||^2 - (1/2pi^2) log[...] | is small for two arc pairs (K = 4).
  [6] Theorem thm:fkr-var: K = 2, 4, 6 variance residuals against the scales eq:mkscaleII, and the control without the cross factors.
Exits nonzero if a check fails; the last line is RESULT.
"""
import sys
import numpy as np

FAIL = []
EG = 0.5772156649015329


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    sys.stdout.flush()
    if not ok:
        FAIL.append(msg)


PROF = {
    'A': (lambda x: 1 + 0.2 * np.cos(2 * np.pi * x), lambda x: 0.3 * np.sin(2 * np.pi * x), 0.2),
    'B': (lambda x: 1.2 + 0.3 * np.cos(4 * np.pi * x + 0.4), lambda x: 0.25 * np.cos(2 * np.pi * x + 1) + 0.1 * np.sin(6 * np.pi * x), -0.3),
}
_CACHE = {}


def ring(N, prof):
    """a[i] links sites i, i+1 (mod N); returns a, b, E, V."""
    key = (N, prof)
    if key not in _CACHE:
        A, B, _ = PROF[prof]
        s = np.arange(N) / N
        a, b = A(s + 0.5 / N), B(s)
        Y = np.diag(b) + np.diag(a[:-1], 1) + np.diag(a[:-1], -1)
        Y[0, -1] = Y[-1, 0] = a[-1]
        E, V = np.linalg.eigh(Y)
        _CACHE[key] = (a, b, Y, E, V)
    return _CACHE[key]


def closed_filling(N, E, mu0):
    """n_F with N - n_F odd (closed shell) nearest to the level count at mu0."""
    k0 = int(np.sum(E <= mu0))
    return min((k for k in range(k0 - 3, k0 + 4) if (N - k) % 2 == 1), key=lambda k: abs(k - k0))


def lg(a, b, mu):
    """Liouville-Green data at real mu: theta_n, w_n, c_n, tau_n, Xi_n, Phi (arrays over sites; tau[i] = tau_{i+1})."""
    ab = np.sqrt(a * np.roll(a, 1))
    th = np.arccos((mu - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    vp = 0.5 * (np.roll(w, 1) + w)
    S = vp.sum()
    return dict(th=th, w=w, vp=vp, S=S, tau=np.cumsum(vp) / S, Xi=np.cumsum(th) - 0.5 * th, c=w / S, Phi=th.sum(), ab=ab)


def setup(N, prof, kshift=0, frac=0.5):
    a, b, Y, E, V = ring(N, prof)
    k = closed_filling(N, E, PROF[prof][2]) + kshift
    mu = E[k - 1] + frac * (E[k] - E[k - 1])
    return a, b, Y, E, V, k, mu, V[:, :k] @ V[:, :k].T


def tiny(x, floor=1e-12):
    # rounding-level residuals are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


def kernel_err(N, P, q, sign=-1):
    """max over all pairs x>y of N d_cyc |P - sign*sqrt(cc) sin(dXi)/sin(pi dtau)|."""
    i, j = np.tril_indices(N, -1)
    dx = i - j
    d = np.minimum(dx, N - dx)
    with np.errstate(all='ignore'):
        K = sign * np.sqrt(q['c'][i] * q['c'][j]) * np.sin(q['Xi'][i] - q['Xi'][j]) / np.sin(np.pi * (q['tau'][i] - q['tau'][j]))
    return np.max(N * d * np.abs(P[i, j] - K))


# ---------------------------------------------------------------- [1]
def check1():
    for prof, sizes in (('A', (200, 400, 800, 1600)), ('B', (200, 400, 800, 1600))):
        errs = []
        for N in sizes:
            a, b, Y, E, V, k, mu, P = setup(N, prof)
            q = lg(a, b, mu)
            e = kernel_err(N, P, q)
            marg = 1 - np.max(np.abs(mu - b) / (2 * q['ab']))
            g = E[k] - E[k - 1]
            print("   profile %s N=%4d n_F=%4d Phi/pi=%.4f gap*N=%.3f no-turning margin eta0=%.2f  max L d|P-K_arc| = %.3f"
                  % (prof, N, k, q['Phi'] / np.pi, g * N, marg, e))
            errs.append(e)
            report(marg > 0.3 and min((q['Phi'] / np.pi - 1) % 2, 2 - (q['Phi'] / np.pi - 1) % 2) < 0.01, "[1] profile %s N=%d: (R2) margin>0.3 and Phi/pi odd integer to 0.01" % (prof, N))
        report(max(errs) < 1.0 and max(errs) / min(errs) < 2.5,
               "[1] profile %s: L d|P - K_arc| over all pairs, N=200..1600: max %.3f < 1, flat (%.3f ... %.3f)" % (prof, max(errs), errs[0], errs[-1]))


# ---------------------------------------------------------------- [2]
def check2():
    rows = []
    for N in (400, 800, 1600):
        a, b, Y, E, V, k, mu, P = setup(N, 'A')
        q = lg(a, b, mu)
        good = kernel_err(N, P, q)
        plus = kernel_err(N, P, q, sign=+1)
        _, _, _, _, _, _, muq, Pq = setup(N, 'A', frac=0.25)
        quarter = kernel_err(N, Pq, lg(a, b, muq))
        opn = []
        for sh in (+1, -1):
            _, _, _, _, _, k2, mu2, P2 = setup(N, 'A', kshift=sh)
            opn.append(kernel_err(N, P2, lg(a, b, mu2)))
        # an open shell is degenerate: P (and its error) depends on an arbitrary eigenbasis, so only the threshold test is printed
        opn_txt = ', '.join('> 0.3' if o / N > 0.3 else '%.2f' % (o / N) for o in opn)
        print("   N=%4d  closed mid-gap %.3f | sign + %.1f | quarter-gap mu_F %.1f | open n_F+1, n_F-1 error/N %s" % (N, good, plus, quarter, opn_txt))
        rows.append((N, good, plus, quarter, min(opn)))
    report(all(r[2] / r[0] > 0.3 for r in rows), "[2] control: the + sign fails, error/N > 0.3 at every N (%s)" % ", ".join("%.0f" % r[2] for r in rows))
    report(all(r[3] / r[0] > 0.2 for r in rows), "[2] control: mu_F at a quarter of the closed gap fails, error/N > 0.2 (%s)" % ", ".join("%.0f" % r[3] for r in rows))
    report(all(r[4] / r[0] > 0.3 for r in rows), "[2] control: open filling (n_F +- 1) fails, error/N > 0.3 at every N (%s)" % ", ".join(str(r[0]) for r in rows))


# ---------------------------------------------------------------- [3]
def check3():
    worst, wk = 0.0, 0.0
    for N, nF in ((200, 51), (201, 50), (400, 133), (300, 100)):
        if (N - nF) % 2 == 0:
            nF += 1
        Y = np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
        Y[0, -1] = Y[-1, 0] = 1.0
        E, V = np.linalg.eigh(Y)
        P = V[:, :nF] @ V[:, :nF].T
        mu = 0.5 * (E[nF - 1] + E[nF])
        i, j = np.tril_indices(N, -1)
        d = (i - j).astype(float)
        formula = (-1.0) ** d / N * np.sin(np.pi * nF * d / N) / np.sin(np.pi * d / N)
        def Karc(m):
            q = lg(np.ones(N), np.zeros(N), m)
            return -np.sqrt(q['c'][i] * q['c'][j]) * np.sin(q['Xi'][i] - q['Xi'][j]) / np.sin(np.pi * (q['tau'][i] - q['tau'][j]))
        e1 = np.max(np.abs(P[i, j] - formula))
        e2 = np.max(np.abs(Karc(-2 * np.cos(np.pi * nF / N)) - formula))     # Phi = pi n_F exactly: the identity
        e3 = np.max(N * np.minimum(d, N - d) * np.abs(Karc(mu) - P[i, j]))   # mu_F the midpoint of the gap: theorem
        print("   homogeneous N=%d n_F=%d: |P - formula| %s, |K_arc(Phi = pi n_F) - formula| %s, L d|K_arc(mu_F) - P| %.3f" % (N, nF, tiny(e1, 1e-13), tiny(e2, 1e-11), e3))
        worst = max(worst, e1, e2)
        wk = max(wk, e3)
    report(worst < 1e-11 and wk < 2.5, "[3] homogeneous ring: P = ((-1)^d/N) sin(pi n_F d/N)/sin(pi d/N) exactly (%s), K_arc at Phi = pi n_F equals it, and L d|K_arc(mu_F) - P| <= %.3f < 2.5 (bounded, constant not flat in n_F/N)" % (tiny(worst, 1e-11), wk))


# ---------------------------------------------------------------- [4]
def monodromy(a, b, mu, t):
    """LG solutions u_pm, monodromy M in the LG basis, W, lambda, G^main data, for z = mu + i t (arrays indexed 0..N+1)."""
    N = len(a)
    z = mu + 1j * t
    ab = np.sqrt(a * np.roll(a, 1))
    th = np.arccos((z - b) / (2 * ab).astype(complex))
    w = 1 / (2 * ab * np.sin(th))
    A = np.concatenate([[a[N - 1]], a, [a[0]]])                  # A[j] = a_j, a_0 = a_N
    B = np.concatenate([[b[N - 1]], b, [b[0]]])
    TH = np.concatenate([[th[N - 1]], th, [th[0]]])
    Wt = np.concatenate([[w[N - 1]], w, [w[0]]])
    Phi = np.concatenate([[0], np.cumsum(0.5 * (TH[:-1] + TH[1:]))])
    fp, fm = np.sqrt(Wt) * np.exp(1j * Phi), np.sqrt(Wt) * np.exp(-1j * Phi)
    up, um = np.zeros(N + 2, complex), np.zeros(N + 2, complex)
    up[0], up[1], um[N], um[N + 1] = fp[0], fp[1], fm[N], fm[N + 1]
    for j in range(1, N + 1):
        up[j + 1] = ((z - B[j]) * up[j] - A[j - 1] * up[j - 1]) / A[j]
    for j in range(N, 0, -1):
        um[j - 1] = ((z - B[j]) * um[j] - A[j] * um[j + 1]) / A[j - 1]
    U0 = np.array([[up[0], um[0]], [up[1], um[1]]])
    UN = np.array([[up[N], um[N]], [up[N + 1], um[N + 1]]])
    M = np.linalg.solve(U0, UN)
    W = A[0] * (up[0] * um[1] - up[1] * um[0])
    return dict(M=M, W=W, lam=np.exp(1j * Phi[N]), up=up, um=um, Wt=Wt, Phi=Phi, fp=fp, fm=fm)


def check4():
    for N in (100, 200, 400):
        a, b, Y, E, V, k, mu, P = setup(N, 'A')
        mx = np.zeros(6)
        mn = 9.0
        for t in np.concatenate([[0], np.logspace(-4, np.log10(0.7 * 300 / N), 40)]):
            r = monodromy(a, b, mu, t)
            M, lam = r['M'], r['lam']
            mx = np.maximum(mx, [N * abs(M[0, 0] / lam - 1), N * abs(M[1, 1] * lam - 1), N * abs(M[0, 1] * lam), N * abs(M[1, 0] / lam),
                                 abs(np.linalg.det(M) - 1), N * abs(r['W'] + 1j) / 1.0])
            mn = min(mn, abs(1 - lam), abs(1 - 1 / lam))
        print("   N=%d: L|M++/lam-1| %.3f  L|M--lam-1| %.3f  L|M+- lam| %.4f  L|M-+/lam| %.4f  |det M-1| %s  L|W+i| %.3f  min|1-lam^+-1| %.3f"
              % (N, mx[0], mx[1], mx[2], mx[3], tiny(mx[4]), mx[5], mn))
        report(max(mx[:4]) < 2.0 and mx[4] < 1e-9 and mx[5] < 5.0 and mn > 0.99,
               "[4] N=%d: monodromy entries of lem:fkr-mono are O(1/L), det M = 1, W = -i(1+O(1/L)), min|1-lam^+-1| >= 1" % N)
    # exact Green function formula and the comparison with G^main, N = 100
    N = 100
    a, b, Y, E, V, k, mu, P = setup(N, 'A')
    worst, rmax = 0.0, 0.0
    for t in (0.0, 0.002, 0.01, 0.05, 0.2):
        r = monodromy(a, b, mu, t)
        M, W, lam, up, um = r['M'], r['W'], r['lam'], r['up'], r['um']
        D = np.linalg.det(np.eye(2) - M)
        Ginv = np.linalg.inv(Y - (mu + 1j * t) * np.eye(N))
        for (n, m) in ((10, 40), (30, 70), (5, 95), (45, 55), (20, 21)):
            T = (-(M[0, 0] - 1) * up[n] * um[m] + (M[1, 1] - 1) * um[n] * up[m] + M[0, 1] * up[n] * up[m] - M[1, 0] * um[n] * um[m]) / (W * D)
            worst = max(worst, abs(T - Ginv[n - 1, m - 1]))
            g = np.sqrt(r['Wt'][n] * r['Wt'][m])
            X = r['Phi'][m] - r['Phi'][n]
            Gm = 1j * g * (np.exp(-1j * X) + np.exp(-1j * (r['Phi'][N] - X))) / (1 - 1 / lam)
            env = abs(g) * (abs(np.exp(-1j * X)) + abs(np.exp(-1j * (r['Phi'][N] - X))))
            if 30 <= n + m <= 150 and env > 1e-8:
                rmax = max(rmax, N * abs(Ginv[n - 1, m - 1] - Gm) / env)
    report(worst < 1e-9, "[4] eq:fkr-Gexact reproduces inv(Y - z) at N=100: max |difference| %s" % tiny(worst, 1e-11))
    print("   N=100: max L |G - G^main| / (|g| sum |e^{-i Psi}|) = %.3f" % rmax)
    report(rmax < 2.0, "[4] lem:fkr-G: L|G - G^main|/envelope = %.3f < 2 (pairs with N/2 <= n+m <= 3N/2)" % rmax)


# ---------------------------------------------------------------- [5], [6]
def scales(N, q, ns, cross=True):
    K = len(ns)
    tc = [0.5 * (q['tau'][n] + q['tau'][n + 1]) for n in ns]
    s = [-(-1) ** i for i in range(K)]                     # s_i = (-1)^i for 1-indexed i
    LF = []
    for i, n in enumerate(ns):
        v = 2 * q['S'] / (np.pi * q['vp'][n + 1]) * np.sin(q['th'][n])
        for j in range(K):
            if j != i and cross:
                v *= abs(np.sin(np.pi * (tc[i] - tc[j]))) ** (-s[i] * s[j])
        LF.append(v)
    return np.array(LF), tc


def variance(N, cuts, cross=True):
    a, b, Y, E, V, k, mu, P = setup(N, 'A')
    q = lg(a, b, mu)
    ns = [int(round(c * N)) for c in cuts]
    A = np.concatenate([np.arange(ns[m] + 1, ns[m + 1] + 1) for m in range(0, len(ns), 2)])
    lam = np.clip(np.linalg.eigvalsh(P[np.ix_(A, A)]), 0, 1)
    LF, _ = scales(N, q, ns, cross)
    return np.sum(lam * (1 - lam)) - np.sum((np.log(LF) + 1 + EG) / (2 * np.pi ** 2))


def check5():
    for cuts in ((0.10, 0.30, 0.50, 0.80), (0.0, 0.25, 0.30, 0.55)):
        vals = []
        for N in (200, 400, 800, 1600):
            a, b, Y, E, V, k, mu, P = setup(N, 'A')
            q = lg(a, b, mu)
            ns = [int(round(c * N)) for c in cuts]
            X, Yy = np.arange(ns[0] + 1, ns[1] + 1), np.arange(ns[2] + 1, ns[3] + 1)
            cross = np.sum(P[np.ix_(X, Yy)] ** 2)
            a1, b1, a2, b2 = scales(N, q, ns)[1]
            form = np.log(np.sin(np.pi * (a2 - a1)) * np.sin(np.pi * (b2 - b1)) / (np.sin(np.pi * (a2 - b1)) * np.sin(np.pi * (b2 - a1)))) / (2 * np.pi ** 2)
            vals.append(N * abs(cross - form))
        print("   cuts %s: N|cross - formula| at N=200..1600: %s" % (cuts, ", ".join("%.4f" % v for v in vals)))
        report(max(vals) < 0.05, "[5] prop:fkr-cov, cuts %s: N|cross - formula| <= %.4f < 0.05" % (cuts, max(vals)))


def check6():
    for cuts in ((0.2, 0.55), (0.10, 0.30, 0.50, 0.80), (0.05, 0.2, 0.4, 0.7, 0.8, 0.95)):
        res = [variance(N, cuts) for N in (200, 400, 800, 1600)]
        print("   K=%d cuts %s: variance residual at N=200..1600: %s" % (len(cuts), cuts, ", ".join("%+.2e" % r for r in res)))
        report(abs(res[0]) < 1e-3 and max(abs(r) for r in res[2:]) < 5e-5,
               "[6] thm:fkr-var, K=%d: |residual| < 1e-3 at N=200 and < 5e-5 for N >= 800 (max %.1e at N=1600 %.1e)" % (len(cuts), max(abs(r) for r in res[2:]), abs(res[-1])))
    ctl = variance(1600, (0.10, 0.30, 0.50, 0.80), cross=False)
    print("   control K=4, N=1600, scales without the cross factors: residual %+.3f" % ctl)
    report(abs(ctl) > 0.1, "[6] control: dropping the cross factors of eq:mkscaleII misses by %.3f > 0.1" % abs(ctl))


if __name__ == "__main__":
    for f in (check1, check2, check3, check4, check5, check6):
        f()
    print("RESULT: " + ("FAIL (%d)" % len(FAIL) if FAIL else "PASS"))
    sys.exit(1 if FAIL else 0)
