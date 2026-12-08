#!/usr/bin/env python3
"""Checks for notes/separation_rates.tex, prop:sr-ring and lem:sr-ring: power-law rates of the separation of cuts on a ring.

Statement guarded (class P in the note; the checks are exact identities and numerical evidence): on a ring with (R1)-(R3) (notes/chord_kernel.tex) the dictionary of
notes/gluing.tex satisfies the quantitative strong intertwining (G2q) with eps_1 = 0, eps_2 = C/L, K_L = c sqrt(L): the Lowdin-orthonormalised doublet projections
phi^sigma_r = sum_sigma' (G_r^{-1/2})_{sigma' sigma} Pi_(r) Jbar e^sigma'_r, G_r = Gram matrix of Pi_(r) Jbar e^+-_r, are exactly orthonormal, P phi = 1_{r>=0} phi, and
||Jbar e^sigma_r - phi^sigma_r|| <= C (1+r^2)/L for |r| <= K_L.  With eps_L = C L^{-1/2}: eta, eps~ <= C L^{-1/11}.

  [1] exact: Phi^*Phi = 1 for all |r| <= K, P Phi = Phi diag(1_{r>=0}); doublet r = levels k-2r-2, k-2r-1 (r >= 0 below mu_F, r < 0 above).
  [2] Lowdin defect max_{|r|<=K} ||Jbar e_r - phi_r|| L/(1+r^2) bounded and flat in L (K = floor(0.4 sqrt L)); Gram deviation; doublet splitting L^2, isolation gap L, distance to mu_F L.
      The numbers eps_2 and the optimised eta of prop:sr-ring (ring form of (G2q)) are printed.  Negative control: the wrong labelling Jbar e^-_{+r} (instead of e^-_{-r}) is not in the doublet.
  [3] separation-of-cuts remainder R(h) = D_L(h) + 2<h> ||Z||_2^2 for two arcs (0.10,0.30)N, (0.50,0.80)N, h = H_2, H_1, g_1: power-law decay (fitted slopes);
      negative control: dropping the term 2<h>||Z||^2 leaves an O(1) residual.
"""
import time
import numpy as np

T0 = time.time()
FAIL = []


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


PROF = {      # profiles A, B of verify_w1_ring_gluing.py: a(x), b(x), mu0 (A has exactly degenerate doublets, B splits them)
    'A': (lambda x: 1 + 0.2 * np.cos(2 * np.pi * x), lambda x: 0.3 * np.sin(2 * np.pi * x), 0.2),
    'B': (lambda x: 1.2 + 0.3 * np.cos(4 * np.pi * x + 0.4), lambda x: 0.25 * np.cos(2 * np.pi * x + 1) + 0.1 * np.sin(6 * np.pi * x), -0.3),
}


def setup(N, prof='A'):
    AF, BF, MU0 = PROF[prof]
    s = np.arange(N) / N
    a, b = AF(s + 0.5 / N), BF(s)                       # a[i] links i, i+1 (mod N)
    Y = np.diag(b) + np.diag(a[:-1], 1) + np.diag(a[:-1], -1)
    Y[0, -1] = Y[-1, 0] = a[-1]
    E, V = np.linalg.eigh(Y)
    k0 = int(np.sum(E <= MU0))
    k = min((j for j in range(k0 - 3, k0 + 4) if (N - j) % 2 == 1), key=lambda j: abs(j - k0))     # closed shell: N - n_F odd
    mu = 0.5 * (E[k - 1] + E[k])
    ab = np.sqrt(a * np.roll(a, 1))
    th = np.arccos((mu - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    vp = 0.5 * (np.roll(w, 1) + w)
    S = vp.sum()
    tau = np.cumsum(vp) / S
    Xi = np.cumsum(th) - 0.5 * th
    t_ext = np.concatenate([[0.0], tau, [1 + tau[0]]])
    return dict(N=N, E=E, V=V, k=k, mu=mu, P=V[:, :k] @ V[:, :k].T, c=w / S, edges=0.5 * (t_ext[:-1] + t_ext[1:]), Xh=Xi + np.pi * tau, S=S)


def jbar(d, m, comp):
    """Jbar(eps_m, 0) (comp=+1) or Jbar(0, eps_m) (comp=-1): exact cell integrals of e^{2 pi i m u} (lem:cgr-J)."""
    lo, hi = d['edges'][:-1], d['edges'][1:]
    integ = (hi - lo) if m == 0 else (np.exp(2j * np.pi * m * hi) - np.exp(2j * np.pi * m * lo)) / (2j * np.pi * m)
    return np.exp(1j * comp * d['Xh']) * integ / np.sqrt(d['c'])


def lowdin(d, K, wrong=False):
    """phi^sigma_r for |r| <= K (Lowdin on the doublet projection); returns Phi (N x 2(2K+1)), Jbar e matrix, and per-r data."""
    V, k, E = d['V'], d['k'], d['E']
    cols, jcols, rows = [], [], []
    for r in range(-K, K + 1):
        Q = V[:, [k - 2 * r - 2, k - 2 * r - 1]]
        v = np.stack([jbar(d, r, +1), jbar(d, r if wrong else -r, -1)], axis=1)
        p = Q @ (Q.T @ v)
        G = p.conj().T @ p
        ev, U = np.linalg.eigh(G)
        phi = p @ (U @ np.diag(ev ** -0.5) @ U.conj().T)
        cols.append(phi)
        jcols.append(v)
        rows.append((r, np.linalg.norm(v - phi, axis=0).max(), np.abs(G - np.eye(2)).max(), E[k - 2 * r - 1] - E[k - 2 * r - 2],
                     min(E[k - 2 * r - 2] - E[k - 2 * r - 3], E[k - 2 * r] - E[k - 2 * r - 1]), abs(d['mu'] - E[k - 2 * r - 1 if r >= 0 else k - 2 * r - 2])))
    return np.concatenate(cols, axis=1), np.concatenate(jcols, axis=1), rows


# ---------------------------------------------------------------- [1], [2]
print("   [1],[2]: K = floor(0.4 sqrt N); eps_2 := max_r ||Jbar e_r - phi_r||/(1+r^2); scaled by L: defect, Gram deviation, L^2 splitting, L isolation gap, L dist(mu_F, doublet)")
res = []
for prof, N in [('A', n) for n in (200, 400, 800, 1600, 3200)] + [('B', n) for n in (200, 400, 800, 1600)]:
    d = setup(N, prof)
    K = int(0.4 * np.sqrt(N))
    Phi, J, rows = lowdin(d, K)
    sgn = np.repeat([1.0 if r >= 0 else 0.0 for r in range(-K, K + 1)], 2)
    orth = np.abs(Phi.conj().T @ Phi - np.eye(Phi.shape[1])).max()
    inter = np.abs(d['P'] @ Phi - Phi * sgn[None, :]).max()
    defect = max(N * x[1] / (1 + x[0] ** 2) for x in rows)
    gram = max(N * x[2] / (1 + x[0] ** 2) for x in rows)
    split = max(N ** 2 * x[3] for x in rows)
    iso = min(N * x[4] for x in rows)
    dmu = min(N * x[5] for x in rows)
    eps2 = max(x[1] / (1 + x[0] ** 2) for x in rows)
    _, Jw, roww = lowdin(d, K, wrong=True)
    ctrl = max(x[1] for x in roww)
    res.append((N, K, orth, inter, defect, gram, split, iso, dmu, eps2, prof, ctrl))
    print("     %s N=%5d K=%2d: orth < 1e-11, P-intertwining < 1e-11, defect %.3f, Gram %.3f, splitting*L^2 %s, gap*L %.2f, dist*L %.2f, eps_2 %.2e, wrong-label defect %.2f"
          % (prof, N, K, defect, gram, '< 1e-3' if split < 1e-3 else '%.3f' % split, iso, dmu, eps2, ctrl), flush=True)
report(all(r[2] < 1e-11 and r[3] < 1e-11 for r in res), "[1] Phi^*Phi = 1 and P Phi = Phi diag(1_{r>=0}) for |r| <= K at every N (max dev < 1e-11); doublets r>=0 below mu_F, r<0 above")
for prof in 'AB':
    dv = [r[4] for r in res if r[10] == prof]
    report(max(dv) < 2.0 and max(dv) / min(dv) < 1.5, "[2a] profile %s: Lowdin defect max_{|r|<=K} ||Jbar e_r - phi_r|| L/(1+r^2) bounded and flat in L (%.3f .. %.3f; eps_2 = C/L, eps_1 = 0)" % (prof, min(dv), max(dv)))
report(max(r[5] for r in res) < 2.0 and max(r[6] for r in res) < 5.0 and min(r[7] for r in res) > 1.0 and min(r[8] for r in res) > 1.0,
       "[2b] Gram deviation O((1+r^2)/L); splitting O(L^-2); isolation gap and dist(mu_F, doublet) >= c/L (min gap*L %.2f, min dist*L %.2f)" % (min(r[7] for r in res), min(r[8] for r in res)))
report(min(r[11] for r in res) > 0.5, "[2c] negative control: Jbar e^-_{+r} in place of Jbar e^-_{-r} is far from the doublet (min over N of the defect %.2f)" % min(r[11] for r in res))
e2 = [r[9] * r[0] for r in res]
report(max(e2) / min(e2) < 2.0, "[2d] eps_2 L flat over both profiles (%.3f .. %.3f)" % (min(e2), max(e2)))

# ---------------------------------------------------------------- [3] separation-of-cuts remainder
print("   [3] X = (0.10,0.30)N, Y = (0.50,0.80)N; R(h) = D_L(h) + 2<h>||Z||^2, <H_n> = pi^2/6 (1+1/n), <g_1> = -1/2")
H2 = lambda l: -np.log(np.clip(l ** 2 + (1 - l) ** 2, 1e-300, None))
H1 = lambda l: -(np.clip(l, 1e-300, 1) * np.log(np.clip(l, 1e-300, 1)) + np.clip(1 - l, 1e-300, 1) * np.log(np.clip(1 - l, 1e-300, 1)))
g1 = lambda l: np.log(1 + (np.exp(1j) - 1) * l) - 1j * l
W = {'H_2': (H2, np.pi ** 2 / 6 * 1.5), 'H_1': (H1, np.pi ** 2 / 3), 'g_1': (g1, -0.5)}
Ns = (200, 400, 800, 1600)
Rr = {key: [] for key in W}
ctl = []
for N in Ns:
    d = setup(N)
    P = d['P']
    X, Y = np.arange(int(0.1 * N), int(0.3 * N)), np.arange(int(0.5 * N), int(0.8 * N))
    ev = lambda S: np.linalg.eigvalsh(P[np.ix_(S, S)])
    sp = (ev(np.concatenate([X, Y])), ev(X), ev(Y))
    z2 = np.linalg.norm(P[np.ix_(X, Y)]) ** 2
    out = []
    for key, (f, avg) in W.items():
        D = f(sp[0]).sum() - f(sp[1]).sum() - f(sp[2]).sum()
        Rr[key].append(abs(D + 2 * avg * z2))
        out.append("%s %.2e" % (key, Rr[key][-1]))
        if key == 'H_2':
            ctl.append(abs(D))
    print("     N=%4d: ||Z||^2 %.5f; |R|: %s; control |D_L(H_2)| (term dropped) %.3f" % (N, z2, ", ".join(out), ctl[-1]), flush=True)
lx = np.log(np.array(Ns, float))
for key in W:
    sl = np.polyfit(lx, np.log(np.array(Rr[key])), 1)[0]
    report(sl < -0.5 and Rr[key][-1] < Rr[key][0] / 3, "[3] %s: |R| decays as a power of N, fitted slope %.2f (proved exponent: beta/11 with beta < 1; this is evidence only)" % (key, sl))
report(min(ctl) > 0.05, "[3] negative control: without the term 2<h>||Z||^2 the H_2 residual is O(1) (min over N %.3f)" % min(ctl))

print("TOTAL: %d failure(s)" % len(FAIL))
raise SystemExit(1 if FAIL else 0)
