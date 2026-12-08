#!/usr/bin/env python3
"""Checks for notes/edge_crossover.tex (the uniform cut-to-edge crossover; Remark rem:ec-num).  Numerical evidence only.

Quantities Q of the note: variance V, von Neumann S1, Renyi S2 and S_{1/2} (Sh), centred counting statistics Re[log chi(pi/2) - i (pi/2) <N>] (F).
Orbit values at scale Lam: V=(log Lam+1+gamma)/2pi^2, S_a=(1+1/a)/12 log Lam + E_a, F=-(1/16) log Lam + log G(5/4)G(3/4),
with E_a = -(1/2pi) int H_a(f(x)) Re psi(1/2+ix/2) dx (thm:entropy; E_2 also checked against its Barnes form).
[1] cor:ec-airyasym: Q_Ai(u) - Q_orb(8|u|^{3/2}) for u = -4..-128 (Airy kernel on (u, inf), Gauss-Legendre Nystrom).
[2] thm:ec-airy / cor:ec-quant: lattice trap a_n=1, b_n=4(2n/N-1)^2, Fermi level 0, A = sites 1..n0 (left turn), N = 2000, 16000:
    |Q - Q_Ai(u_L)| against the first two terms of the bound, B = L^{-2/3}[(log L)^{2/3}(1+|u|)^{3/2} + (1+|u|)^{5/2}] of thm:ec-airy, and its observed N-scaling at fixed u.
[5] thm:ec-airy, lem:ec-mixed, lem:ec-langer, lem:ec-deform: (a) the exact rank-two identity of lem:ec-mixed at sample points, and the trace norms of the first-order
    term on the cut side (K-picture, ~ (1+|u|)) and on the Gram side (~ (1+|u|)^{5/2}); (b) the amplitude identity m^2 = Psi_s Psi_zeta + 2 Psi Psi_{s zeta} of
    lem:ec-langer(iv) for the trap; (c) the exact comparison kernel b = m Ai(Psi) of the trap (N = 16000): d_1(B B^*, K_{u'}) at the Langer-corrected cut u' = Psi(u_L, 0)
    against (1+|u|) L^{-2/3}; (d) the lattice trap, N = 2000, 16000: d_1(K_d, K_{u_L}) against L^{-2/3}(1+|u|)^{5/2} (it is the trace difference) and
    d_1(K_d, K_{u'}) against L^{-2/3}(1+|u|).
[4] lem:ec-olver: single columns phi_r (r = 1, 5, 20 above the Fermi level) against kappa g Ai(x_n) with GBVA's discrete Langer variable x_n and amplitude g,
    relative error on x_n in [-1, (log N)^{2/3}], against the lemma's L^{-2/3}(log L)^{2/3} and the GBVA-only scale h Bi/Ai at the right end.
[3] cor:ec-composite: max over the cuts of [2] of |Q - Q_comp| decreases with N for V, S1, S_1/2 (S2, F printed).
"""
import os
import sys
import numpy as np
import scipy.linalg as sl
from scipy.special import airy, digamma
from scipy.integrate import quad
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_w1_traps as vt

EG = np.euler_gamma
KEYS = ('V', 'S1', 'S2', 'Sh', 'F')
TH = np.pi / 2
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def H(a, l):
    l = np.clip(l, 1e-300, 1 - 1e-16)
    if a == 1:
        return np.sum(-(l * np.log(l) + (1 - l) * np.log1p(-l)))
    return np.sum(np.log(l ** a + (1 - l) ** a)) / (1 - a)


def quants(l):
    l = np.clip(l, 0, 1)
    l = np.where(l < 1e-12, 0.0, l)
    fc = np.sum(np.log(1 + (np.exp(1j * TH) - 1) * l)) - 1j * TH * np.sum(l)
    return dict(V=np.sum(l * (1 - l)), S1=H(1, l), S2=H(2, l), Sh=H(0.5, l), F=fc.real)


def Econst(n):
    f = lambda x: np.clip(1 / (1 + np.exp(-np.pi * x)), 1e-300, 1 - 1e-16)
    def h(x):
        l = f(x)
        return -(l * np.log(l) + (1 - l) * np.log1p(-l)) if n == 1 else np.log(l ** n + (1 - l) ** n) / (1 - n)
    return -quad(lambda x: h(x) * digamma(0.5 + 0.5j * x).real, -60, 60, limit=400)[0] / (2 * np.pi)


EC = {k: Econst(a) for k, a in (('S1', 1), ('S2', 2), ('Sh', 0.5))}
GG = float(mp.log(mp.barnesg(1.25) * mp.barnesg(0.75)))


def orbit(Lam):
    l = np.log(Lam)
    return dict(V=(l + 1 + EG) / (2 * np.pi ** 2), S1=l / 6 + EC['S1'], S2=l / 8 + EC['S2'], Sh=l / 4 + EC['Sh'], F=-l / 16 + GG)


def airy_spec(u, top=12.0):
    m = int(80 + 10 * max(0.0, -u) ** 1.1)
    x, w = np.polynomial.legendre.leggauss(m)
    x = 0.5 * (top - u) * (x + 1) + u
    w = 0.5 * (top - u) * w
    A, Ap, _, _ = airy(x)
    X, Y = np.meshgrid(x, x, indexing='ij')
    with np.errstate(all='ignore'):
        K = (np.outer(A, Ap) - np.outer(Ap, A)) / (X - Y)
    K[np.diag_indices(m)] = Ap ** 2 - x * A ** 2
    sw = np.sqrt(w)
    return np.linalg.eigvalsh(sw[:, None] * K * sw[None, :])


def part1():
    print('[1] Airy kernel constants against the orbit law at Lambda = 8|u|^{3/2} (cor:ec-airyasym)')
    print(f'    E_1={EC["S1"]:.6f} E_2={EC["S2"]:.6f} (Barnes form {-2 * GG:.6f}) E_1/2={EC["Sh"]:.6f}')
    check(abs(EC['S2'] + 2 * GG) < 1e-8, 'E_2 integral equals its Barnes form -2 log G(5/4)G(3/4)')
    us = (-4, -8, -16, -32, -64, -128)
    D = {}
    for u in us:
        q, o = quants(airy_spec(u)), orbit(8 * abs(u) ** 1.5)
        D[u] = {k: q[k] - o[k] for k in KEYS}
        # S_1/2 magnifies tiny eigensolver differences; its last printed digit is not stable across libraries.
        # Keep every check at full precision and print this diagnostic to two significant digits.
        fields = (f'{k}:{D[u][k]:+.1e}' if k == 'Sh' else f'{k}:{D[u][k]:+.2e}' for k in KEYS)
        print(f'    u={u:5d} Lam={8 * abs(u) ** 1.5:9.1f}  ' + '  '.join(fields))
    for k in ('V', 'S1', 'F'):
        lo = max(abs(D[u][k]) for u in (-8, -16))
        hi = max(abs(D[u][k]) for u in (-64, -128))
        check(hi < lo / 4 and abs(D[-128][k]) < 2e-3, f'{k}: difference decays ({lo:.1e} on |u| in [8,16] -> {hi:.1e} on [64,128])')
    check(abs(D[-128]['S2']) < 5e-3 and abs(D[-128]['Sh']) < 1e-3, 'S2, S_1/2: difference small at u=-128')


def chain(N):
    n = np.arange(1, N + 1)
    a = np.ones(N - 1)
    b = 4.0 * (2.0 * n / N - 1.0) ** 2
    E = sl.eigh_tridiagonal(b, a, eigvals_only=True, select='v', select_range=(-0.05, 0.05))
    muF = 0.5 * (E[E <= 0].max() + E[E > 0].min())
    A_, dA, B_, dB, _, _ = vt.TRAPS['harm']
    return a, b, muF, vt.Profile(A_, dA, B_, dB, muF, ell=(N + 1) / N)


US = (2, 1, 0, -1, -2, -4, -8, -16, -32, -64)
SPEC = {}


def lattice(N):
    a, b, muF, pr = chain(N)
    nt = N / 2 * (1 - np.sqrt((muF + 2) / 4))      # zero of b - 2 a - muF (a = 1, so site-centred = plain)
    le = (N / (16 * abs(2 * nt / N - 1))) ** (1 / 3)
    EA = le ** -2
    rows = []
    for u in US:
        n0 = int(round(nt - u * le - 0.5))
        uL = (nt - (n0 + 0.5)) / le
        E, V = sl.eigh_tridiagonal(b, a, select='v', select_range=(muF - (abs(uL) + 14) * EA, muF))
        Phi = V[:n0]
        q = quants(np.linalg.eigvalsh(Phi.T @ Phi))
        qa = quants(airy_spec(uL))
        LF = np.nan
        cc = (muF - b[n0 - 1]) / 2
        if uL < -0.4 and abs(cc) < 1:
            tl, tr = pr.s(n0 / N) / pr.T, pr.s((n0 + 1) / N) / pr.T
            LF = 4 * np.sqrt(1 - cc ** 2) * np.sin(np.pi * 0.5 * (tl + tr)) / (np.pi * (tr - tl))
        if uL <= -1:
            o1, o2 = orbit(LF), orbit(8 * abs(uL) ** 1.5)
            comp = {k: qa[k] + o1[k] - o2[k] for k in KEYS}
        else:
            comp = qa
        rows.append((uL, LF, q, qa, comp))
        SPEC.setdefault(N, []).append((uL, np.sort(np.clip(np.linalg.eigvalsh(Phi.T @ Phi), 0, 1))[::-1], n0, muF, nt))
    return le, rows


def part23():
    res = {}
    for N in (2000, 16000):
        le, rows = lattice(N)
        res[N] = rows
        print(f'[2] lattice trap N={N}, ell_e={le:.3f}: Q - Q_Ai(u_L), and the leading-bound shape B = N^(-2/3)[(log N)^(2/3)(1+|u|)^(3/2) + (1+|u|)^(5/2)]')
        worst = 0.0
        for uL, LF, q, qa, comp in rows:
            err = max(abs(q[k] - qa[k]) for k in KEYS)
            B = N ** (-2 / 3) * (np.log(N) ** (2 / 3) * (1 + abs(uL)) ** 1.5 + (1 + abs(uL)) ** 2.5)
            worst = max(worst, err / B)
            print(f'    u={uL:7.2f} LF={LF:8.1f}  ' + '  '.join(f'{k}:{q[k] - qa[k]:+.1e}' for k in KEYS) + f'   max/B={err / B:.1e}')
        res[('w', N)] = worst
        check(worst < 0.25, f'N={N}: max over u and Q of |Q-Q_Ai|/B = {worst:.2e} < 0.25')
    print('    observed scaling: log_8 of err(2000)/err(16000) at fixed u (max over Q); 2/3 means N^{-2/3}')
    check(res[('w', 16000)] < 1.2 * res[('w', 2000)], 'the ratio to B stays within 20% of its N=2000 value at N=16000')
    sl_ = []
    for (u1, _, q1, a1, _), (u2, _, q2, a2, _) in zip(res[2000], res[16000]):
        if u1 > -0.9:
            continue
        e1 = max(abs(q1[k] - a1[k]) for k in KEYS)
        e2 = max(abs(q2[k] - a2[k]) for k in KEYS)
        s = np.log(e1 / e2) / np.log(8)
        sl_.append(s)
        print(f'    u~{u2:6.1f}: exponent {s:.3f}   err(16000)/(N^(-2/3)|u|) = {e2 / (16000 ** (-2 / 3) * abs(u2)):.3f}')
    check(min(sl_) > 0.5, f'error decreases at least like N^-0.5 at every fixed u (min exponent {min(sl_):.3f})')
    print('[3] composite (cor:ec-composite): max over the cuts above of |Q - Q_comp|')
    m = {}
    for N in (2000, 16000):
        m[N] = {k: max(abs(q[k] - c[k]) for _, _, q, _, c in res[N]) for k in KEYS}
        print(f'    N={N}: ' + '  '.join(f'{k}:{m[N][k]:.2e}' for k in KEYS))
    check(all(m[16000][k] < m[2000][k] for k in ('V', 'S1', 'Sh')),
          'composite error decreases from N=2000 to N=16000 for V, S1, S_1/2')
    print('    (S2 and F carry oscillating subleading terms, with phases set by <N_A>; on this sparse grid their maximum is not monotone in N)')


GL_W, GL_V = np.polynomial.legendre.leggauss(40)


def langer(t, ts, e, N):
    # GBVA's discrete Langer variable for a_n = 1, b(t) = 4(2t-1)^2 near the left turn ts (forbidden for t < ts),
    # (2/3) x^{3/2} = N int_t^ts arccosh((b-e)/2) on the forbidden side, arccos on the allowed side; t = ts -/+ d w^2.
    d = abs(ts - t)
    w = 0.5 * (GL_W + 1)
    s = ts - d * w ** 2 if t < ts else ts + d * w ** 2
    z = (4 * (2 * s - 1) ** 2 - e) / 2
    f = np.arccosh(np.maximum(z, 1)) if t < ts else np.arccos(np.minimum(z, 1))
    I = np.sum(0.5 * GL_V * f * 2 * d * w)
    x = (1.5 * N * I) ** (2 / 3)
    return x if t < ts else -x


def part4():
    print('[4] lem:ec-olver: columns against kappa g Ai(x_n) on x_n in [-1, (log N)^{2/3}] (relative error)')
    rel = {}
    for N in (2000, 16000):
        n = np.arange(1, N + 1)
        a, b, muF, _ = chain(N)
        i0 = len(sl.eigh_tridiagonal(b, a, eigvals_only=True, select='v', select_range=(-5, muF)))
        E, V = sl.eigh_tridiagonal(b, a, select='i', select_range=(i0, i0 + 19))
        X0 = np.log(N) ** (2 / 3)
        for r in (1, 5, 20):
            e, v = E[r - 1], V[:, r - 1] * (-1.0) ** n
            ts = (1 - np.sqrt((e + 2) / 4)) / 2
            le = (N / (16 * abs(2 * ts - 1))) ** (1 / 3)
            idx = np.arange(int(ts * N - 1.3 * (X0 + 2) * le), int(ts * N + 2 * le))
            x = np.array([langer(m / N, ts, e, N) for m in idx])
            D = 4 - (e - 4 * (2 * idx / N - 1) ** 2) ** 2
            F = (4 * np.abs(x) / N ** (2 / 3) / np.abs(D)) ** 0.25 * airy(x)[0]
            sel = (x >= -1) & (x <= X0)
            ref = np.argmin(np.abs(x + 1))
            rr = np.abs(v[idx - 1][sel] / (v[idx - 1][ref] / F[ref] * F[sel]) - 1).max()
            Ai, _, Bi, _ = airy(X0)
            rel[(N, r)] = rr
            print(f'    N={N} r={r:2d}: max rel. error {rr:.2e}   lemma scale N^(-2/3)(log N)^(2/3)={N ** (-2 / 3) * np.log(N) ** (2 / 3):.2e}'
                  f'   GBVA-only scale h Bi/Ai at X0={Bi / Ai / N:.2e}')
    check(all(rel[k] < 0.1 * k[0] ** (-2 / 3) for k in rel), 'relative column error below 0.1 N^(-2/3) on [-1, (log N)^{2/3}]')
    m1, m2 = (max(rel[(N, r)] for r in (1, 5, 20)) for N in (2000, 16000))
    print(f'    max over r: {m1:.2e} -> {m2:.2e}, exponent {np.log(m1 / m2) / np.log(8):.2f} in N')
    check(m2 < m1 / 4, 'the maximum over r decreases at least like N^(-2/3)')


def d1(l1, l2):
    n = max(len(l1), len(l2))
    a, b = np.zeros(n), np.zeros(n)
    a[:len(l1)], b[:len(l2)] = l1, l2
    return np.abs(a - b).sum()


def gl(a, b, m):
    x, w = np.polynomial.legendre.leggauss(m)
    return 0.5 * (b - a) * (x + 1) + a, 0.5 * (b - a) * w


def psi_g2(t, E, N):
    """Langer variable x (> 0 forbidden, t < t*(E)) and g^2 = (|x|/N^{2/3})^{1/2} / sinh(eta) for the trap a = 1, b = 4(2t-1)^2, cosh(eta) = (b - E)/2, vectorised."""
    t, E = np.broadcast_arrays(np.asarray(t, float), np.asarray(E, float))
    ts = 0.5 * (1 - np.sqrt((E + 2) / 4))
    d = np.abs(ts - t).reshape(-1, 1)
    ts_, E_, t_ = ts.reshape(-1, 1), E.reshape(-1, 1), t.reshape(-1, 1)
    forb = t_ < ts_
    w = 0.5 * (GL_W + 1)[None, :]
    s_ = np.where(forb, ts_ - d * w ** 2, ts_ + d * w ** 2)
    z = (4 * (2 * s_ - 1) ** 2 - E_) / 2
    f = np.where(forb, np.arccosh(np.maximum(z, 1)), np.arccos(np.minimum(z, 1)))
    x = (1.5 * N * np.sum(0.5 * GL_V[None, :] * f * 2 * d * w, axis=1)) ** (2 / 3)
    x = np.where(forb[:, 0], x, -x)
    cc = ((4 * (2 * t_[:, 0] - 1) ** 2 - E_[:, 0]) / 2)
    sh = np.where(x > 0, np.sinh(np.arccosh(np.maximum(cc, 1))), np.sin(np.arccos(np.clip(cc, -1, 1))))
    g2 = np.abs(x / N ** (2 / 3)) ** 0.5 / np.maximum(sh, 1e-300)
    return x.reshape(t.shape), g2.reshape(t.shape)


def part5():
    print('[5] thm:ec-airy: first-order term, amplitude identity, comparison kernel, and the spectral distance at the Langer-corrected cut')
    Ai = lambda x: airy(x)[0]
    Aip = lambda x: airy(x)[1]
    # (a) the rank-two identity of lem:ec-mixed
    worst = 0.0
    for x, y in ((-5.0, -3.0), (2.0, -7.0), (-10.0, -10.5), (1.0, 3.0), (-20.0, -1.0)):
        def d(s_, z_):
            return s_ * z_ * Aip(s_ + z_) + 1.5 * (s_ + z_) * Ai(s_ + z_)
        lhs = quad(lambda z_: d(x, z_) * Ai(y + z_) + Ai(x + z_) * d(y, z_), 0, 45, limit=1000)[0]
        worst = max(worst, abs(lhs + 0.5 * (Aip(x) * Ai(y) + Ai(x) * Aip(y))))
    check(worst < 1e-9, f'(a) lem:ec-mixed: kernel of D A* + A D* equals -(1/2)[Ai\'(x)Ai(y)+Ai(x)Ai\'(y)], max deviation {worst:.1e}')
    rat, ratg = {}, {}
    for u in (-4, -8, -16, -32, -64):
        ms = int(120 + 12 * abs(u) ** 1.1)
        sg, ws = gl(u, 14, ms)
        zg, wz = gl(0, abs(u) + 14, ms)
        S, Zm = np.meshgrid(sg, zg, indexing='ij')
        Am, Ap = airy(S + Zm)[:2]
        sw = np.sqrt(ws)[:, None] * np.sqrt(wz)[None, :]
        Dm = (S * Zm * Ap + 1.5 * (S + Zm) * Am) * sw
        Am = Am * sw
        Mk = Dm @ Am.T
        Mg = Dm.T @ Am
        rat[u] = np.abs(np.linalg.eigvalsh(Mk + Mk.T)).sum() / (1 + abs(u))
        ratg[u] = np.abs(np.linalg.eigvalsh(Mg + Mg.T)).sum() / (1 + abs(u)) ** 2.5
    print('    trace norm of the first-order term for u=-4..-64: cut side / (1+|u|): ' + '  '.join(f'{r:.3f}' for r in rat.values())
          + ';  Gram side / (1+|u|)^{5/2}: ' + '  '.join(f'{r:.3f}' for r in ratg.values()))
    check(max(rat.values()) < 0.25, '(a) the cut-side first-order term has trace norm below 0.25 (1+|u|)')
    check(min(ratg.values()) > 0.15 and max(ratg.values()) < 0.4,
          '(a) sampled Gram-side trace norm / (1+|u|)^{5/2} is between 0.15 and 0.4')
    # (b) the amplitude identity for the trap
    N = 2000
    a_, b_, muF, nt, le = setup5(N)
    EA = le ** -2
    ts = nt / N
    gs2 = 1 / (N ** (1 / 3) * EA * le)
    h = 0.05
    Psi = lambda s_, z_: psi_g2(ts - le * np.asarray(s_) / N, muF - EA * np.asarray(z_), N)[0]
    worst = 0.0
    for s_, z_ in ((-4.0, 2.0), (-10.0, 5.0), (3.0, 1.0), (-20.0, 10.0), (0.5, 0.5)):
        m2 = psi_g2(ts - le * s_ / N, muF - EA * z_, N)[1] / gs2
        Ps = (Psi(s_ + h, z_) - Psi(s_ - h, z_)) / (2 * h)
        Pz = (Psi(s_, z_ + h) - Psi(s_, z_ - h)) / (2 * h)
        Psz = (Psi(s_ + h, z_ + h) - Psi(s_ + h, z_ - h) - Psi(s_ - h, z_ + h) + Psi(s_ - h, z_ - h)) / (4 * h * h)
        worst = max(worst, abs(m2 - (Ps * Pz + 2 * Psi(s_, z_) * Psz)) / m2)
    check(worst < 1e-5, f'(b) lem:ec-langer(iv): m^2 = Psi_s Psi_zeta + 2 Psi Psi_(s zeta) for the trap at 5 points, max relative deviation {worst:.1e}')
    # (c) the exact comparison kernel b = m Ai(Psi), N = 16000
    N = 16000
    a_, b_, muF, nt, le = setup5(N)
    EA = le ** -2
    ts = nt / N
    gs2 = 1 / (N ** (1 / 3) * EA * le)
    eps = N ** (-2 / 3)
    rc = []
    for u in (-2, -4, -8, -16, -32):
        n0 = int(round(nt - u * le - 0.5))
        uL = (nt - (n0 + 0.5)) / le
        ms = int(120 + 12 * abs(u) ** 1.1)
        sg, ws = gl(uL, 13.0, ms)
        zg, wz = gl(0, abs(uL) + 13.0, ms)
        S, Zm = np.meshgrid(sg, zg, indexing='ij')
        x, g2 = psi_g2(ts - le * S / N, muF - EA * Zm, N)
        M = np.sqrt(g2 / gs2) * airy(x)[0] * (np.sqrt(ws)[:, None] * np.sqrt(wz)[None, :])
        ev = np.sort(np.linalg.eigvalsh(M @ M.T))[::-1]
        up = float(psi_g2(np.array([ts - le * uL / N]), np.array([muF]), N)[0][0])
        e1 = d1(ev, np.sort(np.clip(airy_spec(up), 0, 1))[::-1])
        rc.append(e1 / (eps * (1 + abs(uL))))
        print(f'    (c) u_L={uL:8.3f}  u\'-u_L={up - uL:+.3e}  d_1(B B*, K_u\')/(eps U) = {rc[-1]:.3f}')
    check(max(rc) < 0.1, f'(c) deformation of lem:ec-deform: d_1(B B*, K_u\') < 0.1 N^(-2/3)(1+|u|) for u = -2..-32 at N=16000 (max {max(rc):.3f})')
    # (d) the lattice trap
    out = {}
    for N in (2000, 16000):
        eps = N ** (-2 / 3)
        print(f'    (d) N={N}: d_1(K_d,K_u_L)/(eps U^(5/2)); trace difference/(eps U^(5/2)); d_1(K_d,K_u\')/(eps U) at u\' = Psi(u_L,0)')
        r0, r1 = [], []
        for uL, ev, n0, muF, nt in SPEC[N]:
            U = 1 + abs(uL)
            la = np.sort(np.clip(airy_spec(uL), 0, 1))[::-1]
            e0 = d1(ev, la)
            up = langer((n0 + 0.5) / N, nt / N, muF, N)
            e1 = d1(ev, np.sort(np.clip(airy_spec(up), 0, 1))[::-1])
            if abs(uL) >= 2:
                r0.append(e0 / (eps * U ** 2.5))
                r1.append(e1 / (eps * U))
            print(f'        u_L={uL:7.2f}  {e0 / (eps * U ** 2.5):.4f}  trdiff {abs(ev.sum() - la.sum()) / (eps * U ** 2.5):.4f}  u\'-u_L={up - uL:+.2e}  {e1 / (eps * U):.3f}')
        out[N] = (max(r0), max(r1))
    check(all(out[N][0] < 0.1 for N in out), f'(d) d_1(K_d,K_u_L) < 0.1 N^(-2/3)(1+|u|)^(5/2) at N=2000 and 16000 (max {max(o[0] for o in out.values()):.3f})')
    check(all(out[N][1] < 0.3 for N in out), f'(d) d_1(K_d,K_u\') < 0.3 N^(-2/3)(1+|u|) at the Langer-corrected cut for |u| >= 2 (max {max(o[1] for o in out.values()):.3f})')


def setup5(N):
    a, b, muF, pr = chain(N)
    nt = N / 2 * (1 - np.sqrt((muF + 2) / 4))
    le = (N / (16 * abs(2 * nt / N - 1))) ** (1 / 3)
    return a, b, muF, nt, le


if __name__ == '__main__':
    part1()
    part23()
    part4()
    part5()
    print('ALL PASS' if not FAIL else f'{len(FAIL)} FAILURES')
    sys.exit(1 if FAIL else 0)
