#!/usr/bin/env python3
"""Checks for notes/gluing.tex, subsection "The ring" (Theorem thm:cgr): separation of cuts (CG_h) on a ring.

Statement guarded: periodic Jacobi ring with (R1)-(R3) of notes/chord_kernel.tex (cyclic (S_1),(S_2), no turning point, closed filling N - n_F odd,
mu_F mid-gap); X, Y disjoint unions of <= K arcs at cyclic distance >= kappa L; Z = 1_X P 1_Y, D(f) = Tr f(C_{XuY}) - Tr f(C_X) - Tr f(C_Y):
    D(f) = -2 <f> ||Z||_2^2 + o(1),   ||Z||_2^2 = ||Z_c||_2^2 + o(1)  (closed form of prop:fkr-cov).
The theorem is proved in the note; the checks are exact identities (to the stated tolerance) and numerical evidence (class N).  Rings: profile A
(a = 1 + 0.2 cos 2 pi x, b = 0.3 sin 2 pi x) and profile B, sites n = 1..N, closed filling nearest to the count at mu0, mu_F mid-gap.

  [1] exact: Abel sum of Pi_+ on R/Z; Jbar Pcal Jbar^* = K_arc (minus sign, real), including pairs across the seam (N,1); control: not +K_arc.
  [2] lem:cgr-eig: L ||(1 - Pi_(r)) Jbar e^{+-}_r||/(1+r^2) bounded and flat (dictionary error), doublets r >= 0 below mu_F (closed shell:
      P Pi_(r) = 1_{r>=0} Pi_(r)); the individual real eigenvectors are NOT close to Jbar e_r (overlaps 1/2).
  [3] lem:cgr-strong: ||(P Jbar - Jbar Pcal) f|| decays, weak isometry <Jbar f, Jbar g> -> <f, g>.
  [4] lem:cgr-Z: N ||Z - K_arc||_2 flat, ||Z||_1 bounded, ||Z||_2^2 against the closed form (two arcs; and for unions of arcs, cor:cgr-mi), ||Z - Jbar Z_cL Jbar^*||_2 = O(1/L).
  [5] exact: D(t(1-t)) = -2||Z||^2 for every configuration.  lem:cgr-cont: geometric decay of the singular values of Z_c; Widom on R/Z (x2).
  [6] prop:cgr-poly, thm:cgr: residuals of D(p_2), D(t^3), D(g_1) (spectral and Fredholm form), D(S_1) for two arcs, three arcs, an arc across the seam.
  [7] negative controls: dropping the term -2<h>||Z||^2, and a wrong weight, fail.
"""
import time
import numpy as np
from scipy.linalg import toeplitz

T0 = time.time()
FAIL = []


def report(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def tiny(x, floor=1e-12):
    # rounding-level residuals are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


PROF = {
    'A': (lambda x: 1 + 0.2 * np.cos(2 * np.pi * x), lambda x: 0.3 * np.sin(2 * np.pi * x), 0.2),
    'B': (lambda x: 1.2 + 0.3 * np.cos(4 * np.pi * x + 0.4), lambda x: 0.25 * np.cos(2 * np.pi * x + 1) + 0.1 * np.sin(6 * np.pi * x), -0.3),
}
_C = {}


def ring(N, prof):
    if (N, prof) not in _C:
        A, B, _ = PROF[prof]
        s = np.arange(N) / N
        a, b = A(s + 0.5 / N), B(s)                    # a[i] links i, i+1 (mod N); site i of the code is site n = i+1 of the notes
        Y = np.diag(b) + np.diag(a[:-1], 1) + np.diag(a[:-1], -1)
        Y[0, -1] = Y[-1, 0] = a[-1]
        E, V = np.linalg.eigh(Y)
        _C[(N, prof)] = (a, b, E, V)
    return _C[(N, prof)]


def setup(N, prof='A'):
    a, b, E, V = ring(N, prof)
    k0 = int(np.sum(E <= PROF[prof][2]))
    k = min((j for j in range(k0 - 3, k0 + 4) if (N - j) % 2 == 1), key=lambda j: abs(j - k0))      # closed: N - n_F odd
    mu = 0.5 * (E[k - 1] + E[k])
    ab = np.sqrt(a * np.roll(a, 1))
    th = np.arccos((mu - b) / (2 * ab))
    w = 1 / (2 * ab * np.sin(th))
    vp = 0.5 * (np.roll(w, 1) + w)
    S = vp.sum()
    tau = np.cumsum(vp) / S                            # tau_1..tau_N, tau_N = 1
    Xi = np.cumsum(th) - 0.5 * th                      # lifts x = 1..N (no seam condition: Xhat is periodic only up to e^{i gamma})
    t_ext = np.concatenate([[0.0], tau, [1 + tau[0]]])
    edges = 0.5 * (t_ext[:-1] + t_ext[1:])             # tau_{x+1/2}; the cell of site n is [edges[n-1], edges[n]]
    return dict(N=N, E=E, V=V, k=k, mu=mu, P=V[:, :k] @ V[:, :k].T, c=w / S, Xi=Xi, tau=tau, edges=edges, Xh=Xi + np.pi * tau)


def Karc(d, X, Y):
    c, Xi, tau = d['c'], d['Xi'], d['tau']
    return -np.sqrt(c[X][:, None] * c[Y][None, :]) * np.sin(Xi[X][:, None] - Xi[Y][None, :]) / np.sin(np.pi * (tau[X][:, None] - tau[Y][None, :]))


def Jbar_modes(d, ms, comp):
    """N x len(ms): columns Jbar(eps_m, 0) (comp=+1) or Jbar(0, eps_m) (comp=-1), exact cell integrals of e^{2 pi i m u}."""
    lo, hi = d['edges'][:-1][:, None], d['edges'][1:][:, None]
    m = np.asarray(ms)[None, :]
    m0 = np.where(m == 0, 1, m)
    integ = np.where(m == 0, hi - lo, (np.exp(2j * np.pi * m0 * hi) - np.exp(2j * np.pi * m0 * lo)) / (2j * np.pi * m0))
    return np.exp(1j * comp * d['Xh'])[:, None] * integ / np.sqrt(d['c'])[:, None]


def spectra(P, X, Y):
    ev = lambda S: np.linalg.eigvalsh(P[np.ix_(S, S)])
    return ev(np.concatenate([X, Y])), ev(X), ev(Y)


def Dof(f, sp):
    return f(sp[0]).sum() - f(sp[1]).sum() - f(sp[2]).sum()


def ent(l):
    l = np.clip(l, 1e-300, 1 - 1e-16)
    return -(l * np.log(l) + (1 - l) * np.log1p(-l))


H = lambda m: sum(1.0 / j for j in range(1, m + 1))
g1 = lambda l: np.log(1 + (np.exp(1j) - 1) * l) - 1j * l
p2 = lambda l: (l * (1 - l)) ** 2
cyc = lambda N, lo, hi: np.arange(lo, hi) % N
Pi = lambda u, v: 1j * np.exp(-1j * np.pi * (u - v)) / (2 * np.sin(np.pi * (u - v)))       # Pi_+(u,u') = 1/(1 - e^{2 pi i (u-u')})


def zc2_pair(a, b, a2, b2):
    """||Z_c||_2^2 (both chiralities) of two arcs [a,b], [a2,b2] of R/Z in cyclic order (prop:fkr-cov): (1/2pi^2) log[...]."""
    s = lambda x: np.sin(np.pi * x)
    return np.log(s(a2 - a) * s(b2 - b) / (s(a2 - b) * s(b2 - a))) / (2 * np.pi ** 2)


# ---------------------------------------------------------------- [1]
rng = np.random.default_rng(1)
D = rng.uniform(0.15, 0.85, 6)
abel = np.array([np.sum((1 - 1e-5) ** np.arange(2000000) * np.exp(2j * np.pi * np.arange(2000000) * x)) for x in D])
report(np.abs(abel - Pi(D, 0 * D)).max() < 1e-4, "[1a] Abel sum of Pi_+ on R/Z: sum_{m>=0} r^m e^{2 pi i m D} -> i e^{-i pi D}/(2 sin pi D): max err %.1e" % np.abs(abel - Pi(D, 0 * D)).max())
d = setup(800)
X, Y = np.array([10, 101, 233, 300, 777]), np.array([420, 555, 600, 790, 3])      # the pairs (777,3), (10,790) lie across the seam (N,1)
sq = np.sqrt(d['c'][X][:, None] * d['c'][Y][None, :])
tx, ty = d['tau'][X][:, None], d['tau'][Y][None, :]
dXh = d['Xh'][X][:, None] - d['Xh'][Y][None, :]
Kd = sq * (np.exp(1j * dXh) * Pi(tx, ty) + np.exp(-1j * dXh) * np.conj(Pi(tx, ty)))
e1 = max(np.abs(Kd.imag).max(), np.abs(Kd.real - Karc(d, X, Y)).max())
report(e1 < 1e-13, "[1b] Jbar Pcal Jbar^* = sqrt(c_x c_y)[e^{i dXihat} Pi_+ + c.c.] = K_arc = -sqrt(cc) sin dXi/sin pi dtau, real, minus sign, incl. seam pairs: max dev %s" % tiny(e1, 1e-14))
e1p = np.abs(Kd.real + Karc(d, X, Y)).max()
report(e1p > 1e-3, "[1c] control: it is not +K_arc (dev %.1e)" % e1p)
Pa = d['P']
report(np.abs(Pa[np.ix_(X, Y)] - Karc(d, X, Y)).max() < 5 / 800 ** 2, "[1d] P(x,y) = K_arc(x,y) + O(1/(L^2 kappa)) at N=800, seam pairs included: max dev %.1e (entries of size 1e-3)" % np.abs(Pa[np.ix_(X, Y)] - Karc(d, X, Y)).max())

# ---------------------------------------------------------------- [2] dictionary vs doublet projections
print("   [2] L max ||(1-Pi_(r)) Jbar e^sigma_r||/(1+r^2), r=-3..3; overlaps of the real eigenvectors of the r=0 doublet with Jbar e^+_0")
rows2 = []
for prof in ('A', 'B'):
    for N in (200, 400, 800, 1600):
        d = setup(N, prof)
        k, V = d['k'], d['V']
        worst, nrm, cross, ov = 0.0, 0.0, 0.0, []
        for r in range(-3, 4):
            Q = V[:, [k - 2 * r - 2, k - 2 * r - 1]]                    # doublet r: the two levels of shell r (r >= 0 below mu_F)
            vs = {s: Jbar_modes(d, [r if s > 0 else -r], s)[:, 0] for s in (+1, -1)}
            for s in (+1, -1):
                worst = max(worst, N * np.linalg.norm(vs[s] - Q @ (Q.T @ vs[s])) / (1 + r * r))
                nrm = max(nrm, N * abs(np.linalg.norm(vs[s]) - 1) / (1 + r * r))
            cross = max(cross, N * abs(np.vdot(vs[+1], vs[-1])) / (1 + r * r))
            if r == 0:
                ov = [abs(Q[:, j] @ vs[+1]) ** 2 for j in range(2)]
        side = all((d['E'][k - 2 * r - 2] < d['mu']) == (r >= 0) and (d['E'][k - 2 * r - 1] < d['mu']) == (r >= 0) for r in range(-3, 4))
        Pq = d['P'] @ V[:, [k - 2, k - 1]]                              # closed shell: P Pi_(0) = Pi_(0)
        shell = np.abs(Pq - V[:, [k - 2, k - 1]]).max()
        rows2.append((prof, N, worst, nrm, cross, ov, side, shell))
        print("     profile %s N=%4d: dictionary error %.3f, norm defect %.3f, chirality overlap %.3f (all scaled by L/(1+r^2)); r=0 overlaps %.3f, %.3f; closed-shell defect %s; doublets on the correct side: %s"
              % (prof, N, worst, nrm, cross, ov[0], ov[1], tiny(shell, 1e-14), side))
for prof in ('A', 'B'):
    w = [r[2] for r in rows2 if r[0] == prof]
    report(max(w) < 3 and max(w) / min(w) < 2.5 and all(r[6] for r in rows2 if r[0] == prof),
           "[2a] profile %s: L ||(1-Pi_(r)) Jbar e_r^sigma||/(1+r^2) bounded and flat (%.3f .. %.3f); doublets r>=0 below mu_F, r<0 above" % (prof, w[0], w[-1]))
    report(max(r[3] for r in rows2 if r[0] == prof) < 3 and max(r[4] for r in rows2 if r[0] == prof) < 3 and max(r[7] for r in rows2 if r[0] == prof) < 1e-12,
           "[2c] profile %s: ||Jbar e|| = 1 + O((1+r^2)/L), <Jbar e^+_r, Jbar e^-_r> = O((1+r^2)/L), and P Pi_(0) = Pi_(0) to 1e-12 (closed shell)" % prof)
ovs = [o for r in rows2 for o in r[5]]
report(min(ovs) > 0.01 and max(ovs) < 0.99, "[2b] real eigenvectors of the r=0 doublet are not close to Jbar e_0 (|overlap|^2 in [%.3f, %.3f]): only the doublet projection converges" % (min(ovs), max(ovs)))

# ---------------------------------------------------------------- [3] strong intertwining, weak isometry
print("   [3] ||(P Jbar - Jbar Pcal) f||, |<Jbar f, Jbar g> - <f, g>| for envelopes f (smooth, indicators truncated at |m| <= 400)")
ms = np.arange(-400, 401)


def env_coef(kind):
    if kind == 'smooth':
        return (np.where(np.abs(ms) <= 3, np.exp(1j * ms) / (1 + ms ** 2), 0).astype(complex), np.where(np.abs(ms) <= 3, 1.0 / (1 + (ms - 1) ** 2), 0).astype(complex))
    m0 = np.where(ms == 0, 1, ms)
    ind = lambda lo, hi: np.where(ms == 0, hi - lo, (np.exp(-2j * np.pi * m0 * hi) - np.exp(-2j * np.pi * m0 * lo)) / (-2j * np.pi * m0))
    return ind(0.1, 0.45).astype(complex), ind(0.3, 0.9).astype(complex)


rows3 = {}
for kind in ('smooth', 'ind'):
    rows3[kind] = []
    fp, fm = env_coef(kind)
    gp, gm = np.roll(fp, 2), fm * np.exp(0.3j * ms)
    for N in (200, 400, 800, 1600):
        d = setup(N)
        Jp, Jm = Jbar_modes(d, ms, +1), Jbar_modes(d, ms, -1)
        Jf = Jp @ fp + Jm @ fm
        err = np.linalg.norm(d['P'] @ Jf - (Jp @ np.where(ms >= 0, fp, 0) + Jm @ np.where(ms <= 0, fm, 0)))
        iso = abs(np.vdot(Jf, Jp @ gp + Jm @ gm) - (np.vdot(fp, gp) + np.vdot(fm, gm)))
        rows3[kind].append((N, err, iso))
        print("     %-6s N=%4d: strong intertwining defect %.2e, weak isometry defect %.2e" % (kind, N, err, iso))
r = rows3['smooth']
report(r[-1][1] < 0.6 * r[0][1] / 4 and r[-1][1] < 0.01 and r[-1][2] < 0.01, "[3a] smooth envelope: intertwining defect %.1e -> %.1e (~1/L), weak isometry defect %.1e" % (r[0][1], r[-1][1], r[-1][2]))
r = rows3['ind']
report(r[-1][1] < r[0][1] and r[-1][1] < 0.1 and r[-1][2] < r[0][2], "[3b] indicator envelope: intertwining defect %.2e -> %.2e, weak isometry defect %.1e -> %.1e (decaying)" % (r[0][1], r[-1][1], r[0][2], r[-1][2]))

# ---------------------------------------------------------------- [4] far-field block
print("   [4] X = arc (0.10,0.30)N, Y = arc (0.50,0.80)N: N||Z-K_arc||_2, ||Z||_1, N|||Z||^2 - closed form|, N||Z - Jbar Z_cL Jbar*||_2")
xg, wg = np.polynomial.legendre.leggauss(8)
rows4 = []
for N in (200, 400, 800, 1600):
    d = setup(N)
    X, Y = cyc(N, int(.1 * N), int(.3 * N)), cyc(N, int(.5 * N), int(.8 * N))
    Z = d['P'][np.ix_(X, Y)]
    ed = d['edges']
    cf = zc2_pair(ed[X[0]], ed[X[-1] + 1], ed[Y[0]], ed[Y[-1] + 1])

    def nodes(S):
        lo, hi = ed[S], ed[S + 1]
        return 0.5 * (lo + hi)[:, None] + 0.5 * (hi - lo)[:, None] * xg[None, :], 0.5 * (hi - lo)[:, None] * wg[None, :]
    (ux, wx), (uy, wy) = nodes(X), nodes(Y)
    Ip = np.einsum('ab,abcd,cd->ac', wx, Pi(ux[:, :, None, None], uy[None, None, :, :]), wy)         # exact cell double integrals of Pi_+
    JZJ = 2 * np.real(np.exp(1j * (d['Xh'][X][:, None] - d['Xh'][Y][None, :])) * Ip) / np.sqrt(d['c'][X][:, None] * d['c'][Y][None, :])
    rows4.append((N, N * np.linalg.norm(Z - Karc(d, X, Y)), np.linalg.svd(Z, compute_uv=False).sum(), N * abs((Z ** 2).sum() - cf), N * np.linalg.norm(Z - JZJ)))
    print("     N=%4d: %.4f  %.4f  %.4f  %.4f" % rows4[-1])
report(max(x[1] for x in rows4) / min(x[1] for x in rows4) < 1.5 and max(x[2] for x in rows4) < 0.3, "[4a] N||Z - K_arc||_2 flat (%.3f .. %.3f), ||Z||_1 <= %.3f" % (rows4[0][1], rows4[-1][1], max(x[2] for x in rows4)))
report(max(x[3] for x in rows4) < 0.05 and max(x[4] for x in rows4) / min(x[4] for x in rows4) < 1.5,
       "[4b] N | ||Z||^2 - (1/2pi^2) log[...] at the cell edges | <= %.4f; N||Z - Jbar Z_cL Jbar*||_2 flat (%.3f .. %.3f)" % (max(x[3] for x in rows4), rows4[0][4], rows4[-1][4]))

# [4c] closed form for unions of arcs (cor:cgr-mi): ||Z_c||^2 = (1/2pi^2) sum_{E_X x E_Y} eps eps' log|sin pi(s - s')|, eps = -1 (left end), +1 (right end)
ARCS = {'two_arcs': ([(.10, .30)], [(.50, .80)]), 'three_arcs': ([(.05, .20), (.70, .80)], [(.40, .55)]), 'seam': ([(.85, 1.15)], [(.40, .65)])}
N, errs = 1600, []
d = setup(N)
for kind, (AX, AY) in ARCS.items():
    ends = lambda AA: [(d['edges'][int(lo * N) % N], -1) for lo, hi in AA] + [(d['edges'][(int(hi * N) - 1) % N + 1], +1) for lo, hi in AA]
    Q = sum(e * e2 * np.log(abs(np.sin(np.pi * (s_ - s2)))) for s_, e in ends(AX) for s2, e2 in ends(AY)) / (2 * np.pi ** 2)
    X, Y = [np.concatenate([cyc(N, int(lo * N), int(hi * N)) for lo, hi in AA]) for AA in (AX, AY)]
    errs.append((kind, N * abs((d['P'][np.ix_(X, Y)] ** 2).sum() - Q), Q))
report(max(e[1] for e in errs) < 0.05, "[4c] ||Z||^2 = (1/2pi^2) sum eps eps' log|sin pi(s-s')| over the cell edges, N=1600: N|diff| = %s (||Z||^2 = %s)" % (", ".join("%s %.4f" % e[:2] for e in errs), ", ".join("%.4f" % e[2] for e in errs)))

# ---------------------------------------------------------------- [5] continuum block
a1, b1, a2, b2 = 0.1, 0.3, 0.5, 0.8
x, wx = np.polynomial.legendre.leggauss(70)
u, wu = (a1 + b1) / 2 + (b1 - a1) / 2 * x, (b1 - a1) / 2 * wx
v, wv = (a2 + b2) / 2 + (b2 - a2) / 2 * x, (b2 - a2) / 2 * wx
svc = np.linalg.svd(np.sqrt(wu)[:, None] * Pi(u[:, None], v[None, :]) * np.sqrt(wv)[None, :], compute_uv=False)
rat = svc[1:8] / svc[:7]
report(rat.max() < 0.3 and abs(2 * (svc ** 2).sum() - zc2_pair(a1, b1, a2, b2)) < 1e-10,
       "[5a] singular values of the one-chirality block %s, ratios <= %.3f; 2 sum s^2 = closed form to %s" % (", ".join("%.1e" % s for s in svc[:6:2]), rat.max(), tiny(2 * (svc ** 2).sum() - zc2_pair(a1, b1, a2, b2), 1e-13)))


def coef(arcs, kq):
    out = np.zeros(len(kq), complex)
    for lo, hi in arcs:
        k0 = np.where(kq == 0, 1, kq)
        out += np.where(kq == 0, hi - lo, (np.exp(-2j * np.pi * k0 * hi) - np.exp(-2j * np.pi * k0 * lo)) / (-2j * np.pi * k0))
    return out


rt = []
for Mt in (400, 800):
    kq = np.arange(-(Mt - 1), Mt)
    TT = lambda arcs: toeplitz(coef(arcs, kq)[Mt - 1:], coef(arcs, kq)[Mt - 1::-1])
    TX, TY, gm, I = TT([(a1, b1)]), TT([(a2, b2)]), np.exp(1j) - 1, np.eye(Mt)
    rt.append(np.log(np.linalg.det(I - gm * TX @ np.linalg.inv(I + gm * TX) @ (gm * TY @ np.linalg.inv(I + gm * TY)))).real / (zc2_pair(a1, b1, a2, b2) / 2))
report(abs(rt[0] - 2) < 0.02 and abs(rt[1] - 2) < 0.02, "[5b] Widom on R/Z (one chirality; a finite Toeplitz matrix has two sharp edges, so x2): log det(1-R_X R_Y)/(theta^2||Z_c^+||^2) = %.4f, %.4f -> 2" % tuple(rt))

# ---------------------------------------------------------------- [5c]-[7] exact identity and residuals
CONF = {
    'two_arcs': lambda N, s: (cyc(N, int(.10 * N) + s, int(.30 * N) + (2 * s) % 5), cyc(N, int(.50 * N) + (3 * s) % 7, int(.80 * N) - s)),
    'three_arcs': lambda N, s: (np.concatenate([cyc(N, int(.05 * N) + s, int(.20 * N)), cyc(N, int(.70 * N) + (2 * s) % 5, int(.80 * N))]), cyc(N, int(.40 * N) - s, int(.55 * N) + (3 * s) % 7)),
    'seam': lambda N, s: (cyc(N, int(.85 * N) + s, int(1.15 * N) + (2 * s) % 5), cyc(N, int(.40 * N) + (3 * s) % 7, int(.65 * N))),     # X across the link (N,1)
}
Ns, NSH, R = (200, 400, 800, 1600), 6, {}
for prof in ('A', 'B'):
    for N in Ns:
        P = setup(N, prof)['P']
        for kind, mk in CONF.items():
            if prof == 'B' and kind == 'seam':
                continue
            rows = []
            for s in range(NSH):
                X, Y = mk(N, s)
                sp, z2 = spectra(P, X, Y), (P[np.ix_(X, Y)] ** 2).sum()
                rows.append(dict(z2=z2, g1=Dof(g1, sp) - z2, g1nc=Dof(g1, sp), S1=Dof(ent, sp) + 2 * np.pi ** 2 / 3 * z2, S1nc=Dof(ent, sp),
                                 p2=Dof(p2, sp) + z2 / 3, t3=Dof(lambda l: l ** 3, sp) - 3 * z2, var=Dof(lambda l: l * (1 - l), sp) + 2 * z2))
            R[(prof, N, kind)] = rows
rms = lambda key, prof, N, kind: np.sqrt(np.mean([abs(r[key]) ** 2 for r in R[(prof, N, kind)]]))
evar = max(abs(r['var']) for v in R.values() for r in v)
report(evar < 1e-11, "[5c] exact: D(t(1-t)) = -2||Z||^2 for every configuration, profile, N and shift: max |diff| %s" % tiny(evar, 1e-11))

for key, lab in (('p2', 'D(p_2)+||Z||^2/3'), ('t3', 'D(t^3)-3||Z||^2')):
    for kind in ('two_arcs', 'three_arcs'):
        v = [rms(key, 'A', N, kind) for N in Ns]
        report(v[-1] < 0.3 * v[0] and v[-1] < 1e-3, "[6a] prop:cgr-poly %s, %s -> 0: %s" % (lab, kind, ", ".join("%.1e" % x for x in v)))
for prof in ('A', 'B'):
    for kind in ('two_arcs', 'three_arcs', 'seam'):
        if (prof, Ns[0], kind) not in R:
            continue
        zz = np.mean([r['z2'] for r in R[(prof, Ns[-1], kind)]])
        for key, lab, w in (('g1', 'g_1', 0.5), ('S1', 'S_1', np.pi ** 2 / 3)):
            v = [rms(key, prof, N, kind) for N in Ns]
            report(v[-1] < 0.5 * v[0] and v[-1] < 2e-3, "[6b] thm:cgr profile %s %-10s |D(%s)+2<.>||Z||^2| = %s (||Z||^2 = %.4f, cross term %.3f)"
                   % (prof, kind, lab, ", ".join("%.1e" % x for x in v), zz, 2 * w * zz))
rf = []
for N in (200, 400, 800):                                              # Fredholm form with the branch continued from theta = 0
    d = setup(N)
    X, Y = CONF['two_arcs'](N, 0)
    P = d['P']
    CX, CY, Z = P[np.ix_(X, X)], P[np.ix_(Y, Y)], P[np.ix_(X, Y)]
    ld, prev = 0.0, 1.0
    for tk in np.linspace(0, 1.0, 9)[1:]:
        gm = np.exp(1j * tk) - 1
        cur = np.linalg.det(np.eye(len(X)) - gm ** 2 * np.linalg.solve(np.eye(len(X)) + gm * CX, Z @ np.linalg.solve(np.eye(len(Y)) + gm * CY, Z.T)))
        ld += np.log(cur / prev)
        prev = cur
    rf.append((abs(ld - (Z ** 2).sum()), abs(ld - Dof(g1, spectra(P, X, Y)))))
report(rf[-1][0] < 1e-3 and rf[-1][0] < rf[0][0] and max(x[1] for x in rf) < 1e-9,
       "[6c] Fredholm form, two arcs, theta=1: |logdet - theta^2||Z||^2| = %s (N=200,400,800); equals D(g_1) to %s" % (", ".join("%.1e" % x[0] for x in rf), tiny(max(x[1] for x in rf), 1e-11)))

# ---------------------------------------------------------------- [7] negative controls
for key in ('g1', 'S1'):
    t, nc = rms(key, 'A', Ns[-1], 'two_arcs'), rms(key + 'nc', 'A', Ns[-1], 'two_arcs')
    report(nc > 20 * t, "[7a] %s without the term -2<h>||Z||^2: rms %.2e > 20x the residual %.1e" % (key, nc, t))
zz = np.mean([r['z2'] for r in R[('A', Ns[-1], 'two_arcs')]])
report(rms('t3', 'A', Ns[-1], 'two_arcs') * 20 < zz, "[7b] weight <t^3> = -3/2 fits (%.1e); the wrong weight -1 is off by ||Z||^2 = %.3f" % (rms('t3', 'A', Ns[-1], 'two_arcs'), zz))

print("runtime %.0f s" % (time.time() - T0))
print("RESULT=" + ("PASS" if not FAIL else "FAIL (%d)" % len(FAIL)))
