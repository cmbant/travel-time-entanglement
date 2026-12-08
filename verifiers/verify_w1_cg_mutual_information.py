#!/usr/bin/env python3
"""Checks for notes/gluing.tex, Corollary cor:cg-mi: mutual information of separated unions of segments.

Statement guarded: for a separated pair (X, Y) of unions of segments of a chain with two Dirichlet ends, with the cut travel times s_n = tau_{n+1/2}
(left ends of segments: sign eps = -1, right ends: eps = +1, chain ends s = 0, 1 contribute nothing),
    ||Z_c||_2^2 = int_{X~} int_{Y~} |Pi(u,u')|^2 = Q := (1/2 pi^2) sum_{p in dX, q in dY} eps_p eps_q log| sin(pi(s_p - s_q)/2) / sin(pi(s_p + s_q)/2) |,
    Tr h(C_X) + Tr h(C_Y) - Tr h(C_{XuY}) = 2 <h> Q + o(1),   <H_n> = (pi^2/6)(1 + 1/n),
so I_n(X:Y) = ((1 + 1/n)/6) Lambda + o(1), Lambda = 2 pi^2 Q; for two segments Lambda = log R, R = eta(a,b;c,d) / eta(a,b;-c,-d) with the chord cross ratio
eta(p,q;r,t) = [p,r][q,t]/([p,t][q,r]), [u,u'] = |sin(pi(u-u')/2)| (doubled-circle points u = +-s).
The corollary is proved in the note from Theorem cgh; the checks are: [1]-[3] exact identities of the closed form (class: exact up to quadrature),
[4] the lattice ||Z||_2^2 against the closed form (error O(1/N)), [5] the comparison with the master-theorem scales, [6] numerical evidence (class N) for
I_n on the homogeneous open chain a = 1/2, b = 0, n_F = N/2, [7] negative controls.
"""
import time
import numpy as np
from numpy.polynomial.legendre import leggauss

T0 = time.time()
ok_all = True


def check(msg, cond):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def sl(x):
    return abs(np.sin(np.pi * x / 2))


def ends(N, segs):
    """cut data (s, eps) of segments [a, b) (0-indexed sites a..b-1, i.e. sites a+1..b): links at a and b, cell edges tau_{n+1/2} = (n+1/2)/(N+1);
    a chain end (a = 0 or b = N) is at s = 0 resp. 1 and its two doubled copies cancel, so it is skipped."""
    out = []
    for a, b in segs:
        if a > 0:
            out.append(((a + 0.5) / (N + 1), -1))
        if b < N:
            out.append(((b + 0.5) / (N + 1), +1))
    return out


def Q_closed(E1, E2):
    return sum(e * f * np.log(sl(s - t) / sl(s + t)) for s, e in E1 for t, f in E2) / (2 * np.pi ** 2)


def Q_noimage(E1, E2):
    return sum(e * f * np.log(sl(s - t)) for s, e in E1 for t, f in E2) / (2 * np.pi ** 2)


def arcs_doubled(N, segs):
    """X~ = union of [s_a, s_b] and [-s_b, -s_a] with s = 0 / 1 at chain ends (prefix [-s_b, s_b], suffix [s_a, 2 - s_a])."""
    out = []
    for a, b in segs:
        sa = 0.0 if a == 0 else (a + 0.5) / (N + 1)
        sb = 1.0 if b == N else (b + 0.5) / (N + 1)
        out += [(sa, sb), (-sb, -sa)]
    return out


def Zc2_quad(N, X, Y, m=120):
    x, w = leggauss(m)
    tot = 0.0
    for c0, c1 in arcs_doubled(N, X):
        u, wu = (c1 - c0) / 2 * x + (c0 + c1) / 2, (c1 - c0) / 2 * w
        for d0, d1 in arcs_doubled(N, Y):
            v, wv = (d1 - d0) / 2 * x + (d0 + d1) / 2, (d1 - d0) / 2 * w
            tot += np.einsum("i,j,ij->", wu, wv, 1 / (16 * np.sin(np.pi * (u[:, None] - v[None, :]) / 2) ** 2))
    return tot


def idx(segs):
    return np.concatenate([np.arange(a, b) for a, b in segs])


def pairs(N):
    f = lambda t: int(round(t * N))
    return {
        "prefix-suffix": ([(0, f(.25))], [(f(.65), N)]),
        "bulk-bulk": ([(f(.10), f(.25))], [(f(.45), f(.70))]),
        "X two segments, Y between": ([(0, f(.10)), (f(.50), f(.70))], [(f(.25), f(.40))]),
        "X bulk, Y two segments": ([(f(.30), f(.45))], [(f(.05), f(.15)), (f(.60), f(.90))]),
        "interleaved 2+2": ([(f(.05), f(.15)), (f(.45), f(.55))], [(f(.25), f(.35)), (f(.70), f(.95))]),
    }


# ---- [1] closed form against quadrature on the doubled circle (several unions of segments) --------------------------------------------
N0 = 1000
for name, (X, Y) in pairs(N0).items():
    q1, q2 = Q_closed(ends(N0, X), ends(N0, Y)), Zc2_quad(N0, X, Y)
    check("[1] %-26s closed form %.10f = quadrature %.10f (diff %.1e)" % (name, q1, q2, abs(q1 - q2)), abs(q1 - q2) < 1e-9 * max(1.0, abs(q2)))

# ---- [2] prefix-suffix = the form of lemma mkint / proposition mkcov; two-segment cross-ratio form -------------------------------------
a, b = 0.2, 0.6
Qps = Q_closed([(a, +1)], [(b, -1)])
ref = np.log(np.sin(np.pi * (a + b) / 2) / np.sin(np.pi * (b - a) / 2)) / (2 * np.pi ** 2)
check("[2] prefix-suffix: Q = (1/2 pi^2) log[sin(pi(a+b)/2)/sin(pi(b-a)/2)] (lemma mkint): %.12f vs %.12f" % (Qps, ref), abs(Qps - ref) < 1e-13)
a, b, c, d = 0.12, 0.31, 0.47, 0.83
eta = lambda p, q, r, t: sl(p - r) * sl(q - t) / (sl(p - t) * sl(q - r))
R = eta(a, b, c, d) / eta(a, b, -c, -d)
Lam = 2 * np.pi ** 2 * Q_closed([(a, -1), (b, +1)], [(c, -1), (d, +1)])
check("[2] two segments: 2 pi^2 Q = log[eta(a,b;c,d)/eta(a,b;-c,-d)]: %.12f vs %.12f; R = %.6f > 1" % (Lam, np.log(R), R), abs(Lam - np.log(R)) < 1e-12 and R > 1)

# ---- [3] agreement with the master-theorem scales: Lambda = -(1/2)(sum l^{XuY} - sum l^X - sum l^Y) --------------------------------------
def sum_ell(E):
    """sum over cuts of log l_i^conf (definition mkscale (I), chord lengths; the factor 2T/pi cancels by charge neutrality), cuts E = [(s, charge)]."""
    tot = 0.0
    for i, (s, ci) in enumerate(E):
        tot += -ci * sum(cj * np.log(sl(s - t)) for j, (t, cj) in enumerate(E) if j != i) - ci * sum(-cj * np.log(sl(s + t)) for j, (t, cj) in enumerate(E))
    return tot


for name, (X, Y) in pairs(N0).items():
    EX, EY = ends(N0, X), ends(N0, Y)
    lam = 2 * np.pi ** 2 * Q_closed(EX, EY)
    dl = sum_ell(sorted(EX + EY)) - sum_ell(EX) - sum_ell(EY)
    check("[3] %-26s Lambda = %.8f, -(1/2)(sum l^{XuY} - sum l^X - sum l^Y) = %.8f" % (name, lam, -dl / 2), abs(lam + dl / 2) < 1e-10)

# ---- [4] lattice ||Z||_2^2 against the closed form, homogeneous open chain --------------------------------------------------------------
def hom_open(N):
    E, V = np.linalg.eigh(0.5 * (np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)))
    return V[:, : N // 2] @ V[:, : N // 2].T


def H(lam, n):
    t = lam[(lam > 1e-14) & (lam < 1 - 1e-14)]
    if n == 1:
        return np.sum(-t * np.log(t) - (1 - t) * np.log(1 - t))
    return np.sum(np.log(t ** n + (1 - t) ** n)) / (1 - n)


Ns = (400, 800, 1600)
worst = {N: 0.0 for N in Ns}
mi = {}
for N in Ns:
    P = hom_open(N)
    for name, (X, Y) in pairs(N).items():
        Xi, Yi = idx(X), idx(Y)
        Z2 = (P[np.ix_(Xi, Yi)] ** 2).sum()
        q = Q_closed(ends(N, X), ends(N, Y))
        worst[N] = max(worst[N], N * abs(Z2 - q))
        lam = [np.linalg.eigvalsh(P[np.ix_(S, S)]) for S in (Xi, Yi, np.concatenate([Xi, Yi]))]
        for n in (1, 2, 3):
            mi[(N, name, n)] = (H(lam[0], n) + H(lam[1], n) - H(lam[2], n), (np.pi ** 2 / 3) * (1 + 1 / n) * q, Z2, q)
print("   [4] N * max_pairs | ||Z||_2^2 - Q | = " + ", ".join("%.3f (N=%d)" % (worst[N], N) for N in Ns))
check("[4] lattice ||Z||_2^2 = Q + O(1/N): N * max error <= 0.4 at N = 400, 800, 1600", all(worst[N] <= 0.4 for N in Ns))

# ---- [5] negative controls ------------------------------------------------------------------------------------------------------------
N = 1600
err_noimg = max(abs(mi[(N, nm, 1)][2] - Q_noimage(ends(N, X), ends(N, Y))) for nm, (X, Y) in pairs(N).items())
err_true = max(abs(mi[(N, nm, 1)][2] - mi[(N, nm, 1)][3]) for nm in pairs(N))
check("[5] negative control, image terms dropped: max error %.2e > 20 x the true max error %.1e" % (err_noimg, err_true), err_noimg > 20 * err_true)
err_dbl = max(abs(mi[(N, nm, 1)][2] - 2 * mi[(N, nm, 1)][3]) for nm in pairs(N))
check("[5] negative control, wrong prefactor (1/pi^2 instead of 1/2 pi^2): max error %.2e > 20 x the true max error" % err_dbl, err_dbl > 20 * err_true)

# ---- [6] numerical evidence for I_n (class N) --------------------------------------------------------------------------------------------
print("   [6] I_n(X:Y) - ((1+1/n)/6) Lambda  (class N; n=1 decays like L^-1, n=2,3 slowly: Remark mkcgstatus(f)); columns N = 400, 800, 1600")
for n in (1, 2, 3):
    for nm in pairs(400):
        d = [mi[(N, nm, n)][0] - mi[(N, nm, n)][1] for N in Ns]
        print("       n=%d %-26s %+.2e %+.2e %+.2e   (I_n = %.4f at N=1600)" % (n, nm, d[0], d[1], d[2], mi[(1600, nm, n)][0]))
mx1 = {N: max(abs(mi[(N, nm, 1)][0] - mi[(N, nm, 1)][1]) for nm in pairs(N)) for N in Ns}
check("[6] von Neumann: max_pairs |I_1 - (1/3) Lambda| = %.1e, %.1e, %.1e at N = 400, 800, 1600 (<= 2e-4, ratio N=400/N=1600 >= 4)" % (mx1[400], mx1[800], mx1[1600]),
      mx1[400] <= 2e-4 and mx1[400] >= 4 * mx1[1600])
print("   [6] n = 2, 3: no pass/fail (the residual is the slowly decaying oscillation of remark mkcgstatus(f)); relative errors at N = 1600: " +
      ", ".join("n=%d %.2f" % (n, max(abs(mi[(1600, nm, n)][0] - mi[(1600, nm, n)][1]) / mi[(1600, nm, n)][0] for nm in pairs(1600))) for n in (2, 3)))

print("runtime %.0f s" % (time.time() - T0))
print("RESULT=" + ("PASS" if ok_all else "FAIL"))
raise SystemExit(0 if ok_all else 1)
