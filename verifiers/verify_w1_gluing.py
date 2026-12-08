#!/usr/bin/env python3
"""Checks for paper/parts/gluing.tex (Theorem thm:cgh(iii), chain instance): separation of cuts (CG_h) for two Dirichlet ends.

Statement guarded: for disjoint unions X, Y of segments of an open chain (two Dirichlet ends, (S_2), no turning point, mu_F mid-gap)
at distance >= kappa L, with Z = 1_X P 1_Y and D(f) = Tr f(C_{XuY}) - Tr f(C_X) - Tr f(C_Y),
    D(f) = -2 <f> ||Z||_2^2 + o(1),   <f> = int [f(nu(e)) - f(0) - (f(1)-f(0)) nu(e)] de,   nu(e) = 1/(1+e^e).
The theorem is proved in the note; the checks below are exact identities (to the stated tolerance) and numerical evidence (class N).
Chain: a = 1+0.3 sin(2x+0.4)+0.2x, b = 0.3 cos(x+0.7), x = n/N, n_F = 0.42 N (the chain of verify_w1_master_cuts.py).

  [1] continuum: Abel sum of the Hardy kernel, Pi(u,u') = i/(4 sin(pi(u-u')/2)); the doubled-circle sum
      sqrt(c_x c_y) sum_{s,s'} e^{i s a_x - i s' a_y} Pi(-s t_x, -s' t_y) equals the chord kernel K(y,x) of thm:chordK.
  [2] exact: the p_2 word identity; D(t(1-t)) = -2||Z||^2; the weights <t^n> = -H_{n-1}, <t(1-t)> = 1, <p_2> = 1/6, <g_theta> = -theta^2/2, <S_1> = pi^2/3.
  [3] lemma cg-Z: N||Z - K_chord||_2 flat, ||Z||_1 bounded, ||Z||_2^2 against the closed form (log of sines) at the cell edges.
  [4] lemma cg-sv / cg-cont: singular values of the continuum block Z_c decay geometrically; finite Toeplitz determinant = 2 theta^2 ||Z_c||^2 (two sharp edges).
  [5] prop cg-poly: D(t^n) -> 2 H_{n-1} ||Z||^2 and D(p_2) -> -||Z||^2/3.
  [6] thm cgh: residuals of D(g_1) (and the Fredholm form with its branch), D(S_1), for a bulk interval and for X two segments with Y between, N = 300..2400.
  [7] negative controls: dropping the term, halving <h>, and the wrong weight all fail.
  [8] Renyi weights H_n (n = 2, 3): the residual is small against the cross term but decays slowly (remark mkcgstatus(f)); no rate is claimed.
"""
import time
import numpy as np
from scipy.integrate import quad

T0 = time.time()
ok_all = True


def check(msg, cond):
    global ok_all
    ok_all &= bool(cond)
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def tiny(x, floor=1e-12):
    # rounding-level residuals are printed as a bound, so the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


def H(m):
    return sum(1.0 / j for j in range(1, m + 1))


AF = lambda x: 1 + 0.3 * np.sin(2 * x + 0.4) + 0.2 * x
BF = lambda x: 0.3 * np.cos(x + 0.7)
CACHE = {}


def chain(N):
    """P, and the travel-time data of thm:chordK at mu_F (sites 1..N stored 0-indexed)."""
    if N in CACHE:
        return CACHE[N]
    a = AF(np.arange(1, N) / N)
    b = BF(np.arange(1, N + 1) / N)
    E, V = np.linalg.eigh(np.diag(b) + np.diag(a, 1) + np.diag(a, -1))
    nF = int(round(0.42 * N))
    mu = 0.5 * (E[nF - 1] + E[nF])
    P = V[:, :nF] @ V[:, :nF].T
    ae = np.concatenate([[a[0]], a, [a[-1]]])
    abar = np.sqrt(ae[:-1] * ae[1:])
    th = np.arccos((mu - b) / (2 * abar))
    w = 1 / (2 * abar * np.sin(th))
    we = np.concatenate([[w[0]], w, [w[-1]]])
    S = np.cumsum(0.5 * (we[:-1] + we[1:]))             # S_1..S_{N+1}
    T = S[-1]
    the = np.concatenate([[th[0]], th, [th[-1]]])
    Phi = np.cumsum(0.5 * (the[:-1] + the[1:]))
    tau = S[:N] / T
    t0 = np.concatenate([[0.0], tau, [1.0]])
    d = dict(P=P, tau=tau, alpha=np.pi / 2 - Phi[:N], c=w / T, half=0.5 * (t0[:-1] + t0[1:]), T=T)
    CACHE[N] = d
    return d


def Kchord(d, X, Y):
    """K(y,x) of thm:chordK for x in X < y in Y, as a matrix indexed [x,y]."""
    tau, al, c = d['tau'], d['alpha'], d['c']
    tx, ty, ax, ay = tau[X][:, None], tau[Y][None, :], al[X][:, None], al[Y][None, :]
    return 0.5 * np.sqrt(c[X][:, None] * c[Y][None, :]) * (-np.sin(ax - ay) / np.sin(np.pi * (ty - tx) / 2)
                                                          + np.sin(ax + ay) / np.sin(np.pi * (tx + ty) / 2))


def spectra(P, X, Y):
    XY = np.concatenate([X, Y])
    ev = lambda S: np.linalg.eigvalsh(P[np.ix_(S, S)])
    return ev(XY), ev(X), ev(Y)


def Dof(f, sp):
    return f(sp[0]).sum() - f(sp[1]).sum() - f(sp[2]).sum()


def ent(l):
    l = np.clip(l, 1e-300, 1 - 1e-16)
    return -(l * np.log(l) + (1 - l) * np.log1p(-l))


g_ = lambda th: (lambda l: np.log(1 + (np.exp(1j * th) - 1) * l) - 1j * th * l)
p2 = lambda l: (l * (1 - l)) ** 2
renyi = lambda n: (lambda l: np.log(np.clip(l, 0, 1) ** n + np.clip(1 - l, 0, 1) ** n) / (1 - n))
wt = lambda e: 1 / (1 + np.exp(e))                                    # nu(e)
bulk = lambda N, f1, f2, s=0: (np.arange(int(f1 * N) + s), np.arange(int(f2 * N) + (3 * s) % 5, N))
twoseg = lambda N, s=0: (np.concatenate([np.arange(int(.2 * N) + s), np.arange(int(.7 * N) + N // 8 + (2 * s) % 5, N)]),
                         np.arange(int(.45 * N), int(.7 * N) + (3 * s) % 5))
Zc2 = lambda t1, t2: np.log(np.sin(np.pi * (t1 + t2) / 2) / np.sin(np.pi * (t2 - t1) / 2)) / (2 * np.pi ** 2)

# ---------------------------------------------------------------- [1] continuum identities
rng = np.random.default_rng(1)
s = rng.uniform(0.3, 1.7, 5)                                         # u - u' away from 0 mod 2
k = np.arange(0, 1500000)
r = 1 - 1e-5
abel = [0.5 * np.sum(r ** k * np.exp(1j * np.pi * (k + 0.5) * x)) for x in s]
exact = 1j / (4 * np.sin(np.pi * s / 2))
check(f"[1a] Abel sum (1/2) sum_k r^k e^(i pi (k+1/2) s), r = 1-1e-5, equals i/(4 sin(pi s/2)): max err {np.abs(np.array(abel) - exact).max():.1e} < 1e-4",
      np.abs(np.array(abel) - exact).max() < 1e-4)
d = chain(800)
Pi = lambda u, v: 1j / (4 * np.sin(np.pi * (u - v) / 2))
X, Y = np.array([100, 150, 233, 300]), np.array([420, 555, 600, 790])
tx, ty, ax, ay = d['tau'][X][:, None], d['tau'][Y][None, :], d['alpha'][X][:, None], d['alpha'][Y][None, :]
Kd = sum(np.exp(1j * si * ax - 1j * sj * ay) * Pi(-si * tx, -sj * ty) for si in (1, -1) for sj in (1, -1))
Kd = Kd * np.sqrt(d['c'][X][:, None] * d['c'][Y][None, :])
e1 = max(np.abs(Kd.imag).max(), np.abs(Kd.real - Kchord(d, X, Y)).max())
check(f"[1b] sqrt(c_x c_y) sum_(s,s') e^(i s a_x - i s' a_y) Pi(-s t_x, -s' t_y) = K_chord(y,x) (real): max deviation {tiny(e1, 1e-14)} < 1e-12", e1 < 1e-12)

# ---------------------------------------------------------------- [2] exact identities
d = chain(300)
P = d['P']
X, Y = np.arange(70), np.arange(180, 300)
A, B, Z = P[np.ix_(X, X)], P[np.ix_(Y, Y)], P[np.ix_(X, Y)]
tr, ZZ, WW = np.trace, Z @ Z.T, Z.T @ Z
z2 = tr(ZZ)
rhs = 2 * z2 - 6 * (tr(A @ ZZ) + tr(B @ WW)) + 4 * (tr(A @ A @ ZZ) + tr(B @ B @ WW)) + 4 * tr(A @ Z @ B @ Z.T) + 2 * tr(ZZ @ ZZ)
sp = spectra(P, X, Y)
e2 = abs(Dof(p2, sp) - rhs)
check(f"[2a] D(p_2) = 2||Z||^2 - 6Tr(C_X ZZ* + C_Y Z*Z) + 4Tr(C_X^2 ZZ* + C_Y^2 Z*Z) + 4Tr(C_X Z C_Y Z*) + 2Tr((ZZ*)^2): |diff| = {tiny(e2)} < 1e-12", e2 < 1e-12)
rev = 2 * z2 - 6 * (tr(A @ (np.eye(70) - A) @ ZZ) + tr(B @ (np.eye(120) - B) @ WW)) + 4 * tr(A @ Z @ B @ Z.T) + 2 * tr(ZZ @ ZZ)
check(f"[2b] the earlier (reviewer's) form of that identity is wrong: |D(p_2) - old| = {abs(Dof(p2, sp) - rev):.1e} > 1e-3", abs(Dof(p2, sp) - rev) > 1e-3)
e3 = abs(Dof(lambda l: l * (1 - l), sp) + 2 * z2)
check(f"[2c] D(t(1-t)) = -2||Z||^2 exactly: |diff| = {tiny(e3)} < 1e-12 (||Z||^2 = {z2:.5f});  |D(t)| {tiny(Dof(lambda l: l, sp))}", e3 < 1e-12 and abs(Dof(lambda l: l, sp)) < 1e-12)
wts = {}
for n in (2, 3, 5):
    wts[n] = quad(lambda e: wt(e) ** n - wt(e), -60, 60, limit=300)[0]
w_p2 = quad(lambda e: (wt(e) * (1 - wt(e))) ** 2, -60, 60)[0]
w_g = quad(lambda e: (g_(1.0)(np.array([wt(e)]))[0]).real, -60, 60, limit=300)[0]
w_S = quad(lambda e: ent(np.array([wt(e)]))[0], -60, 60, limit=300)[0]
errw = max(max(abs(wts[n] + H(n - 1)) for n in wts), abs(w_p2 - 1 / 6), abs(w_g + 0.5), abs(w_S - np.pi ** 2 / 3))
check(f"[2d] weights by quadrature: <t^n> = -H_(n-1) (n=2,3,5), <p_2> = 1/6, <g_1> = -1/2, <S_1> = pi^2/3: max err {tiny(errw, 1e-11)} < 1e-9", errw < 1e-9)

# ---------------------------------------------------------------- [3] lemma cg-Z
print("   N, N||Z-K||_2, ||Z||_1, ||Z||_2^2, closed form at the cell edges:")
r3 = []
for N in (300, 600, 1200, 2400):
    d = chain(N)
    n1, n2 = int(.25 * N), int(.65 * N)
    X, Y = np.arange(n1), np.arange(n2, N)
    Z = d['P'][np.ix_(X, Y)]
    sv = np.linalg.svd(Z, compute_uv=False)
    e = N * np.linalg.norm(Z - Kchord(d, X, Y))
    cf = Zc2(d['half'][n1], d['half'][n2])
    r3.append((N, e, sv.sum(), (Z ** 2).sum(), cf))
    print(f"   {N}: {e:.4f}, {sv.sum():.5f}, {(Z ** 2).sum():.6f}, {cf:.6f}")
check(f"[3a] lemma cg-Z: N||Z - K_chord||_2 bounded and flat ({r3[0][1]:.3f} -> {r3[-1][1]:.3f}, ratio {r3[-1][1] / r3[0][1]:.2f} in [0.8,1.25]); ||Z||_1 <= {max(x[2] for x in r3):.4f} < 0.25",
      0.8 < r3[-1][1] / r3[0][1] < 1.25 and max(x[2] for x in r3) < 0.25)
check(f"[3b] N | ||Z||_2^2 - (1/2pi^2) log(sin(pi(t1+t2)/2)/sin(pi(t2-t1)/2)) | <= {max(N * abs(a - c) for N, _, _, a, c in r3):.3f} < 0.5 at the cell edges",
      max(N * abs(a - c) for N, _, _, a, c in r3) < 0.5)

# ---------------------------------------------------------------- [4] continuum block and Toeplitz determinant
t1, t2 = 0.3, 0.62
svc = {}
for m in (40, 70):
    x, wx = np.polynomial.legendre.leggauss(m)
    u, wu = t1 * x, t1 * wx                                          # X~ = [-t1, t1]
    v, wv = 1 + (1 - t2) * x, (1 - t2) * wx                          # Y~ = [t2, 2-t2], centre 1
    Zk = np.sqrt(wu)[:, None] * Pi(u[:, None], v[None, :]) * np.sqrt(wv)[None, :]
    svc[m] = np.linalg.svd(Zk, compute_uv=False)
sv = svc[70]
ratios = sv[1:9] / sv[:8]
check(f"[4a] lemma cg-sv: singular values of Z_c: {', '.join(f'{x:.1e}' for x in sv[:8:2])}; ratios s_(j+1)/s_j <= {ratios.max():.3f} < 0.25 (j<8); "
      f"40 vs 70 nodes agree to {tiny(np.abs(svc[40][:8] - sv[:8]).max(), 1e-13)}; sum s_j^2 = closed form to {tiny((sv ** 2).sum() - Zc2(t1, t2), 1e-13)}",
      ratios.max() < 0.25 and np.abs(svc[40][:8] - sv[:8]).max() < 1e-10 and abs((sv ** 2).sum() - Zc2(t1, t2)) < 1e-10)
d = chain(2400)
n1, n2 = int(.25 * 2400), int(.65 * 2400)
svl = np.linalg.svd(d['P'][:n1, n2:], compute_uv=False)
tt1, tt2 = d['half'][n1], d['half'][n2]
x, wx = np.polynomial.legendre.leggauss(70)
Zk = np.sqrt(tt1 * wx)[:, None] * Pi((tt1 * x)[:, None], (1 + (1 - tt2) * x)[None, :]) * np.sqrt((1 - tt2) * wx)[None, :]
svk = np.linalg.svd(Zk, compute_uv=False)
check(f"[4b] lattice Z (N=2400) vs continuum Z_c at the cell edges: first four singular values differ by {np.abs(svl[:4] - svk[:4]).max():.1e} < 2e-4 ({svl[:4].round(5)})",
      np.abs(svl[:4] - svk[:4]).max() < 2e-4)


def coef(arcs, kk):
    out = np.zeros(len(kk), complex)
    for lo, hi in arcs:
        k0 = np.where(kk == 0, 1, kk)
        out += np.where(kk == 0, (hi - lo) / 2, (np.exp(-1j * np.pi * k0 * hi) - np.exp(-1j * np.pi * k0 * lo)) / (-2j * np.pi * k0))
    return out


from scipy.linalg import toeplitz
rt = []
for M in (400, 800):
    kk = np.arange(-(M - 1), M)
    TT = lambda arcs: toeplitz(coef(arcs, kk)[M - 1:], coef(arcs, kk)[M - 1::-1])
    TX, TY = TT([(-t1, t1)]), TT([(t2, 2 - t2)])
    th = 1.0
    gm = np.exp(1j * th) - 1
    I = np.eye(M)
    RX, RY = gm * TX @ np.linalg.inv(I + gm * TX), gm * TY @ np.linalg.inv(I + gm * TY)
    rt.append(np.log(np.linalg.det(I - RX @ RY)).real / (th ** 2 * Zc2(t1, t2)))
check(f"[4c] lemma cg-cont (remark): finite Toeplitz T_M (two sharp edges) log det(1-R_X R_Y)/(theta^2 ||Z_c||^2) at theta=1, M=400, 800: {rt[0]:.4f}, {rt[1]:.4f} -> 2 (|dev| < 0.02)",
      abs(rt[0] - 2) < 0.02 and abs(rt[1] - 2) < 0.02)

# ---------------------------------------------------------------- [5], [6], [7] residuals
Ns = (300, 600, 1200, 2400)
NT = (3, 4, 6)
R = {}
for N in Ns:
    d = chain(N)
    P = d['P']
    rows = []
    for kind, mk in (('bulk', lambda s: bulk(N, (.25, .2, .3)[s % 3], (.65, .55, .8)[s % 3], s)), ('two', lambda s: twoseg(N, s))):
        for sh in range(6):
            X, Y = mk(sh)
            sp = spectra(P, X, Y)
            z2 = (P[np.ix_(X, Y)] ** 2).sum()
            row = dict(kind=kind, z2=z2, g1=Dof(g_(1.0), sp) - z2, g1nc=Dof(g_(1.0), sp), g1half=Dof(g_(1.0), sp) - z2 / 2,
                       S1=Dof(ent, sp) + 2 * np.pi ** 2 / 3 * z2, S1nc=Dof(ent, sp), p2=Dof(p2, sp) + z2 / 3,
                       R2=Dof(renyi(2), sp) + 2 * np.pi ** 2 / 6 * 1.5 * z2, R3=Dof(renyi(3), sp) + 2 * np.pi ** 2 / 6 * (4 / 3) * z2)
            for n in NT:
                row[f't{n}'] = Dof(lambda l: l ** n, sp) - 2 * H(n - 1) * z2
            rows.append(row)
    R[N] = rows
rms = lambda N, key, kind: np.sqrt(np.mean([abs(r[key]) ** 2 for r in R[N] if r['kind'] == kind]))
mx = lambda N, key, kind: max(abs(r[key]) for r in R[N] if r['kind'] == kind)
for key, label in (('p2', 'D(p_2)+||Z||^2/3'), ('t3', 'D(t^3)-3||Z||^2'), ('t4', 'D(t^4)-(11/3)||Z||^2'), ('t6', 'D(t^6)-2H_5||Z||^2')):
    v = [rms(N, key, 'bulk') for N in Ns]
    print(f"   [5] rms over 6 bulk cut shifts, {label}: " + ", ".join(f"{x:.1e}" for x in v) + f"  (N = {Ns})")
    check(f"[5] prop cg-poly {label} -> 0: rms {v[0]:.1e} -> {v[-1]:.1e}, ratio {v[-1] / v[0]:.2f} < 0.5 and last < 1e-3", v[-1] / v[0] < 0.5 and v[-1] < 1e-3)
for kind, name in (('bulk', 'bulk interval (X = [1,n1], Y = [n2+1,N])'), ('two', 'X two segments, Y the segment between')):
    zz = np.mean([r['z2'] for r in R[Ns[-1]] if r['kind'] == kind])
    for key, label, tol in (('g1', 'g_1 (theta=1)', 1e-3), ('S1', 'S_1', 1e-3)):
        v = [rms(N, key, kind) for N in Ns]
        print(f"   [6] {name}: rms |D({label}) + 2<.>||Z||^2| = " + ", ".join(f"{x:.1e}" for x in v) + f"  (N = {Ns}; mean ||Z||^2 = {zz:.3f})")
        check(f"[6] thm cgh, {name}, {label}: residual {v[0]:.1e} -> {v[-1]:.1e} (ratio {v[-1] / v[0]:.2f} < 0.6), last < {tol:.0e}", v[-1] / v[0] < 0.6 and v[-1] < tol)

# Fredholm form with its branch (continuous from theta = 0), bulk interval
rf = []
for N in (300, 600, 1200):
    d = chain(N)
    P = d['P']
    X, Y = bulk(N, .25, .65)
    CX, CY, Z = P[np.ix_(X, X)], P[np.ix_(Y, Y)], P[np.ix_(X, Y)]
    th, ld, prev = 1.0, 0.0, 1.0
    for tk in np.linspace(0, th, 7)[1:]:
        gm = np.exp(1j * tk) - 1
        Mx = np.eye(len(X)) - gm ** 2 * np.linalg.solve(np.eye(len(X)) + gm * CX, Z @ np.linalg.solve(np.eye(len(Y)) + gm * CY, Z.T))
        cur = np.linalg.det(Mx)
        ld += np.log(cur / prev)
        prev = cur
    sp = spectra(P, X, Y)
    rf.append((abs(ld - th ** 2 * (Z ** 2).sum()), abs(ld - Dof(g_(th), sp))))
check(f"[6] Fredholm form log det[1 - g^2 (1+gC_X)^-1 Z (1+gC_Y)^-1 Z*] (continued from 0), theta=1, bulk, N = 300, 600, 1200: |.-theta^2||Z||^2| = "
      + ", ".join(f"{x[0]:.1e}" for x in rf) + f"; equals D(g_1) (lemma mkschur) to {tiny(max(x[1] for x in rf), 1e-11)}", rf[-1][0] < 1e-3 and max(x[1] for x in rf) < 1e-9)

# negative controls
N = Ns[-1]
true = rms(N, 'g1', 'bulk')
for key, label in (('g1nc', 'no -2<h>||Z||^2 term'), ('g1half', '<h> halved')):
    v = rms(N, key, 'bulk')
    check(f"[7] negative control g_1, {label}: rms {v:.1e} > 20x the true residual {true:.1e}", v > 20 * true)
v = rms(N, 'S1nc', 'bulk')
check(f"[7] negative control S_1, no -2<h>||Z||^2 term: rms {v:.2f} > 20x the true residual {rms(N, 'S1', 'bulk'):.1e}", v > 20 * rms(N, 'S1', 'bulk'))
zb = np.mean([r['z2'] for r in R[N] if r['kind'] == 'bulk'])
check(f"[7] negative control t^3: the weight <t^3> = -3/2 (D -> 3||Z||^2) fits to {mx(N, 't3', 'bulk'):.1e} < 2e-3, while the wrong weight <t^3> = -1 (D -> 2||Z||^2) is off by {zb:.3f} > 20x",
      mx(N, 't3', 'bulk') < 2e-3 and zb > 20 * mx(N, 't3', 'bulk'))

v2 = [rms(N, 'R2', 'bulk') for N in Ns]
v3 = [rms(N, 'R3', 'bulk') for N in Ns]
print("   [8] rms residual of D(H_n) + 2<H_n>||Z||^2 over 6 bulk cut shifts, N = 300, 600, 1200, 2400:")
print("       n=2: " + ", ".join(f"{x:.1e}" for x in v2) + ";  n=3: " + ", ".join(f"{x:.1e}" for x in v3))
cross = np.mean([2 * np.pi ** 2 / 6 * 1.5 * r['z2'] for r in R[Ns[-1]] if r['kind'] == 'bulk'])
check(f"[8] Renyi weights: residual at N=2400 is {v2[-1]:.1e} (n=2), {v3[-1]:.1e} (n=3) against the cross term {cross:.3f} (n=2); decay factor over 8x in N: {v2[0] / v2[-1]:.1f}, {v3[0] / v3[-1]:.1f} "
      f"(a decay like L^-1 would give 8; no exponent claimed); residual < 0.05 cross term",
      v2[-1] < 0.05 * cross and v3[-1] < 0.1 * cross)
print(f"runtime {time.time() - T0:.0f} s")
print("RESULT=" + ("PASS" if ok_all else "FAIL"))
raise SystemExit(0 if ok_all else 1)
