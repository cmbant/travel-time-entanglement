#!/usr/bin/env python3
"""Checks for notes/chord_kernel.tex (Theorem thm:chordK): the Fermi projection of a two-Dirichlet-end chain with no
turning point is the travel-time chord kernel, |P(m,n) - K(m,n)| <= C/(L(m-n)) for all 1 <= n < m <= N.

Chains: Y on {1..N}, diagonal b_n = B(n/L), off-diagonal a_n = A(n/L) (a_N := a_{N-1}), Dirichlet at both ends,
P = 1(Y <= mu_F), mu_F the midpoint of the gap above the level mu0.  Two profiles (A, B, no turning point) plus N != L;
a third, kinked, profile for the remark.  Floating point throughout: everything here is numerical evidence (the theorem is proved
in the note); the checks guard the statements and the sign/phase conventions used in the proof.

  [1] Lemma K-image: sum_{k in Z} (-1)^k/(x+2k) = pi/(2 sin(pi x/2)) (symmetric partial sums, alternating tail bound).
  [2] Lemma K-LG: L sup_n |u_pm(n)/f_pm(n) - 1| stays bounded and flat in L and in t = Im z, for t from -1/L to 1e6.
  [3] Theorem thm:chordK: max over ALL pairs 1 <= n < m <= N of L(m-n)|P - K| is bounded and flat in L = 100..800, N != L included.
  [4] Remark (kink): a profile with kinks, outside (S_2), is also flat (numerical only; not proved).
  [5] Negative control: mu_F off the midpoint of the gap fails (L = 400; fractional gap positions 0.5, 0.4, 0.25, 0.1).
  [6] Negative control: the wrong image sign fails.
Exits nonzero if a check fails; the last line is RESULT.
"""
import sys
import numpy as np

FAIL = []


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    sys.stdout.flush()
    if not ok:
        FAIL.append(msg)


PROFILES = {
    'A': (lambda x: 1 + 0.3 * np.sin(2 * x + 0.4) + 0.2 * x, lambda x: 0.3 * np.cos(x + 0.7), 0.2),
    'B': (lambda x: 1.5 + 0.5 * np.cos(5 * x), lambda x: 0.6 * np.sin(3 * x) - 0.2, -0.3),
    'kink': (lambda x: 1 + 0.3 * np.abs(x - 0.3), lambda x: 0.5 * np.abs(x - 0.6) - 0.3, 0.1),
}


def build(L, N, prof):
    A, B, mu0 = PROFILES[prof]
    n = np.arange(1, N + 1.)
    a, b = A(n / L), B(n / L)
    a[N - 1] = a[N - 2]                                   # a_N := a_{N-1}
    Y = np.diag(b) + np.diag(a[:N - 1], 1) + np.diag(a[:N - 1], -1)
    return a, b, Y


def midgap(Y, mu0, frac=0.5):
    ev, V = np.linalg.eigh(Y)
    k = int(np.sum(ev < mu0))
    mu = ev[k - 1] + frac * (ev[k] - ev[k - 1])
    return mu, V[:, :k] @ V[:, :k].T


def sitedata(a, b, z):
    """theta_j, w_j (j = 0..N+1, theta_0 = theta_1, theta_{N+1} = theta_N), abar_j, extended a_0..a_N, Phi_k, S_k."""
    aa = np.concatenate([[a[0]], a])
    ab = np.sqrt(aa[1:] * aa[:-1])
    th = np.arccos(((z - b) / (2 * ab)).astype(complex))
    th = np.concatenate([[th[0]], th, [th[-1]]])
    abx = np.concatenate([[ab[0]], ab, [ab[-1]]])
    w = 1 / (2 * abx * np.sin(th))
    Phi = np.concatenate([[0], np.cumsum(0.5 * (th[:-1] + th[1:]))])
    S = np.concatenate([[0], np.cumsum(0.5 * (w[:-1] + w[1:]))])
    return aa, th, w, Phi, S


def chord_kernel(a, b, mu, image_sign=+1):
    """K(m,n) of the note, as an N x N matrix indexed [m-1, n-1] (entries with m <= n are meaningless)."""
    aa, th, w, Phi, S = sitedata(a, b, mu)
    Phi, S, w = Phi.real, S.real, w.real
    N = len(b)
    al = np.pi / 2 - Phi                                  # trapezoid phase alpha_r
    tau, c = S / S[-1], w / S[-1]
    i = np.arange(1, N + 1)
    m, n = i[:, None], i[None, :]
    with np.errstate(all='ignore'):
        K = 0.5 * np.sqrt(c[m] * c[n]) * (-np.sin(al[n] - al[m]) / np.sin(np.pi * (tau[m] - tau[n]) / 2)
                                          + image_sign * np.sin(al[n] + al[m]) / np.sin(np.pi * (tau[m] + tau[n]) / 2))
    return K, Phi[-1]


def max_pair_error(P, K, L):
    N = P.shape[0]
    i = np.arange(1, N + 1)
    M = i[:, None] - i[None, :]
    return float(np.max((L * M * np.abs(P - K))[M > 0]))


def lg_forward_error(a, b, z):
    """max_n |u_+(n)/f_+(n) - 1|, u_+ the solution with data f_+ at sites 0,1; computed through the ratios f(j+1)/f(j)."""
    N = len(b)
    aa, th, w, Phi, S = sitedata(a, b, z)
    ell = 0.5 * np.log(w)
    vt = 0.5 * (th[:-1] + th[1:])                         # vt[j] = vartheta_{j+1}
    s = np.ones(N + 2, complex)
    for j in range(1, N + 1):
        r_up = np.exp(ell[j + 1] - ell[j] + 1j * vt[j])   # f(j+1)/f(j)
        r_dn = np.exp(ell[j] - ell[j - 1] + 1j * vt[j - 1])  # f(j)/f(j-1)
        s[j + 1] = ((z - b[j - 1]) * s[j] - aa[j - 1] / r_dn * s[j - 1]) / (aa[j] * r_up)
    return float(np.max(np.abs(s - 1)))


def reflect(a, b):
    """The chain n -> N+1-n: a'_k = a_{N-k} (k = 0..N, extended), b'_k = b_{N+1-k}."""
    aa = np.concatenate([[a[0]], a])
    return aa[::-1][1:].copy(), b[::-1].copy()


# ---------------------------------------------------------------- [1]
def check_sum_identity():
    M = 400000
    k = np.arange(1, M + 1)
    worst = 0.0
    for x in (0.05, 0.3, 0.7, 1.0, 1.1, 1.6, 1.95):
        paired = 1 / x + np.sum((-1.0) ** k * 2 * x / (x * x - 4.0 * k * k))   # k and -k together: absolutely convergent
        worst = max(worst, abs(paired - np.pi / (2 * np.sin(np.pi * x / 2))))
    report(worst < 1e-9, "[1] sum_k (-1)^k/(x+2k) = pi/(2 sin(pi x/2)), x in (0,2): max error %.1e" % worst)
    # the same identity as used: A(D)+A(2T-D) with A(D)=sum_p (-1)^p/(D+2pT), by Abel-summed partial sums
    T, D = 3.0, 1.1
    p = np.arange(0, 2000000)
    f = lambda d: np.sum((-1.0) ** p / (d + 2 * p * T))
    avg = lambda d: f(d) - 0.5 * (-1.0) ** p[-1] / (d + 2 * p[-1] * T)            # half the last term: error O(M^-2)
    lhs = avg(D) + avg(2 * T - D)
    rhs = np.pi / (2 * T * np.sin(np.pi * D / (2 * T)))
    report(abs(lhs - rhs) < 1e-9, "[1] A(D)+A(2T-D) = pi/(2T sin(pi D/2T)): error %.1e" % abs(lhs - rhs))


# ---------------------------------------------------------------- [2]
def check_lg():
    ts = [None, 0.0, 1e-3, 0.1, 1.0, 10.0, 100.0, 1e4, 1e6]    # None: Im z = -1/L
    for prof in ('A', 'B'):
        rows = {}
        for L, N in [(100, 100), (200, 140), (400, 400), (800, 800)]:
            a, b, Y = build(L, N, prof)
            mu, _ = midgap(Y, PROFILES[prof][2])
            ar, br = reflect(a, b)
            vals = []
            for t in ts:
                z = mu + 1j * (-1.0 / L if t is None else t)
                vals.append(L * max(lg_forward_error(a, b, z), lg_forward_error(ar, br, z)))
            rows[(L, N)] = vals
            print("   profile %s L=%4d N=%4d  L*err over t = %s" % (prof, L, N, np.round(vals, 3)))
        allv = np.array(list(rows.values()))
        bound = 2.0 if prof == 'B' else 0.8
        report(allv.max() < bound, "[2] profile %s: max L*sup|u/f-1| = %.3f < %.1f over L, N, t in [-1/L, 1e6], both u_+ and u_-" % (prof, allv.max(), bound))
        v100, v800 = np.array(rows[(100, 100)]), np.array(rows[(800, 800)])    # N = L, same profile: flat in L at every t
        report(bool(np.all(v800 <= 1.1 * v100 + 0.02)), "[2] profile %s: flat in L at every t (L=100 -> 800: worst ratio %.2f)" % (prof, np.max(v800 / v100)))
        report(bool(np.all(allv[:, 1:].max(axis=0) <= allv[:, 1:].max(axis=0)[:3].max() * 1.05 + 0.02)),
               "[2] profile %s: no growth in t from 0 to 1e6 (L*err at t=0: %.3f, at t=1e6: %.3f)" % (prof, allv[:, 1].max(), allv[:, -1].max()))


# ---------------------------------------------------------------- [3], [4]
def check_kernel(prof, cases, label, bound, flat=1.5):
    vals = {}
    for L, N in cases:
        a, b, Y = build(L, N, prof)
        mu, P = midgap(Y, PROFILES[prof][2])
        aa = np.concatenate([[a[0]], a])
        margin = float(np.min(1 - np.abs(mu - b) / (2 * np.sqrt(aa[1:] * aa[:-1]))))
        K, PhiT = chord_kernel(a, b, mu)
        gam = abs(((PhiT - np.pi / 2) / np.pi) - round((PhiT - np.pi / 2) / np.pi)) * np.pi
        vals[(L, N)] = max_pair_error(P, K, L)
        print("   profile %s L=%4d N=%4d  no-turning-point margin %.2f  L*gamma %.3f  max L(m-n)|P-K| %.3f" % (prof, L, N, margin, L * gam, vals[(L, N)]))
        assert margin > 0.05, "profile leaves the no-turning-point regime"
    v = np.array(list(vals.values()))
    report(v.max() < bound, "%s profile %s: max over all pairs and sizes of L(m-n)|P-K| = %.3f < %.2f" % (label, prof, v.max(), bound))
    report(v[-1] < flat * v[0] + 0.02, "%s profile %s: flat in L (N = L: L=100: %.3f ... L=800: %.3f)" % (label, prof, v[0], v[-1]))


# ---------------------------------------------------------------- [5], [6]
def check_controls():
    L = 400
    a, b, Y = build(L, L, 'A')
    mu0 = PROFILES['A'][2]
    out = {}
    for frac in (0.5, 0.4, 0.25, 0.1):
        mu, P = midgap(Y, mu0, frac)
        K, PhiT = chord_kernel(a, b, mu)
        g = abs(((PhiT - np.pi / 2) / np.pi) - round((PhiT - np.pi / 2) / np.pi)) * np.pi
        out[frac] = max_pair_error(P, K, L)
        print("   L=400 gap fraction %.2f: gamma %.3f  max L(m-n)|P-K| = %.3f" % (frac, g, out[frac]))
    report(out[0.5] < 0.5 and all(out[f] > 50 * out[0.5] for f in (0.4, 0.25, 0.1)),
           "[5] negative control: off-midpoint mu_F fails (%.2f at the midpoint vs %.0f / %.0f / %.0f at 0.4 / 0.25 / 0.1)" % (out[0.5], out[0.4], out[0.25], out[0.1]))
    good, bad = {}, {}
    for L in (200, 400, 800):
        a, b, Y = build(L, L, 'A')
        mu, P = midgap(Y, mu0)
        good[L] = max_pair_error(P, chord_kernel(a, b, mu)[0], L)
        bad[L] = max_pair_error(P, chord_kernel(a, b, mu, image_sign=-1)[0], L)
        print("   L=%d: image sign +: %.3f   image sign -: %.3f" % (L, good[L], bad[L]))
    report(all(bad[L] > 4 * good[L] and bad[L] > 1.0 for L in bad),
           "[6] negative control: the wrong image sign fails (error %.2f / %.2f / %.2f vs %.3f / %.3f / %.3f)"
           % (bad[200], bad[400], bad[800], good[200], good[400], good[800]))


if __name__ == "__main__":
    check_sum_identity()
    check_lg()
    cases = [(100, 100), (200, 140), (400, 520), (800, 800)]
    check_kernel('A', cases, "[3]", 1.0)
    check_kernel('B', cases, "[3]", 1.0)
    check_kernel('kink', cases, "[4]", 1.0, flat=2.0)
    check_controls()
    print("RESULT: " + ("PASS" if not FAIL else "FAIL (%d)" % len(FAIL)))
    sys.exit(1 if FAIL else 0)
