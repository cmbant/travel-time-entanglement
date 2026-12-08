#!/usr/bin/env python3
"""Verifier for notes/mesoscopic_cuts.tex: the higher weights of rem:meso-weight (k = 1, 2, 3), lem:tthilbert, prop:meso-ttreduce, rem:meso-herglotz and the
travel-time kernel bound (thm:meso-tt; proved in the note, the checks here are numerical regressions).

Chains 'harm' and 'nonq' of verify_w1_traps.py (via verify_w1_mesoscopic_cuts.Chain), block A = sites 1..n0 (turning point and forbidden region), cuts at Lambda = LF = 100, 400, so that
s = sin(phi) falls from ~0.8 to ~0.33 at fixed Lambda.  B = (1-W)PW, Ahat = Omega_T^{-1} WTW, T = gH + Hg, F_i(H) = H^i Id(H <= 0), D_n = 4 a_n a_{n-1} - (b_n - mu_F)^2,
w_n = min(|D_n|^{-1/2}, L^{1/3}) (the travel-time weight, varpi_n of the note), sigma(n,n') = sum_{m=n}^{n'} w_m.
 [1] (exact-numeric) normal ordering (lem:normalorder of notes/far_weight_higher.tex, recurrence eq:Drec) at mesoscopic distance: B Ahat^k = Omega_T^{-k} sum_i (1-W) F_i(H) D_{k,i} W,
     k = 2, 3, to rounding; negative control: D_{2,1} with the coefficients (-4,-4) instead of (-6,-2) fails by O(1).  Step 1 of the proof: L^k max |(D_{k,i}W)(p,n)| / (1+j)^i is bounded in L.
 [2] (exact majorant + numerical evidence) the pointwise majorant of step 3, |B Ahat^k (n',n)| <= C_k (L Omega_T)^{-k} sqrt(rho_n rho_n')/(1+n'-n) on all pairs, k = 1, 2, 3, with C_k
     bounded and not growing as s falls; the HS majorant M_k = (L Omega_T)^{-2k} sum rho rho/(1+r)^2 has M_k s^{2k} d/(1+log L) bounded (the proved loss); the measured ||B Ahat^k||, HS^2
     are flat in s (class N).
 [3] (exact arithmetic) the range of rem:meso-weight: gamma < 2 kappa/(k+1+3 kappa) iff kappa > (k+1) gamma/(2-3 gamma); sup over kappa < k/4 is 2k/(7k+4) = 2/11, 2/9, 6/25.
 [4] (exact-numeric) lem:tthilbert: for random positive weights the extremal kernel sqrt(w_n w_n')/sigma(n,n') has norm <= pi and HS^2 <= 1 + log(Y/w_(n0+1)); on the chain weights the
     r-metric kernel sqrt(w_n w_n')/(1+r) has norm growing like 1/s (negative control: the travel-time metric is needed).
 [5] (numerical regression for thm:meso-tt (proved); mandatory negative regression) over ALL pairs n <= n0 < n': sup |B Ahat| sigma/sqrt(w w'), sup |P| sigma/sqrt(w w'), sup |F_1| sigma^2/sqrt(w w')
     are flat in s, and so is sup |P| sigma/sqrt(w w') over the same-side pairs n < m <= n0 (thm:meso-tt(ii), the input of rem:meso-tttail); the r-metric bound with the partner anywhere, sup |P(n',n)| (n'-n) over n within N_d/2 of the cut, grows like 1/s (second turning point).
 [6] (exact-numeric) rem:meso-herglotz: |G(n,n';iy)|^2 = |G(n,n)|^2 J_{n+1}/(y+J_{n'+1}) prod_{r=n+2}^{n'} (1+y/J_r)^{-1}, J_r = a_{r-1}^2 Im m_r (right Weyl functions), to rounding,
     and the inequality |G(n,n')|^2 <= [(y+J_{n+1})(y+J_{n'+1})]^{-1} prod(1+y/J_r)^{-1}; evidence for step A1 (class N): 2 J_r w_r on the near stretch for y = 8/(L s) >= y_1 = C_3/L (lem:meso-weyl, lem:meso-wkb); at y = 0.1/L < y_1 no comparability is claimed (the shell y < y_1 is bounded spectrally, step A3).
Exits nonzero if a check fails.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
import sys
import os
from fractions import Fraction as Fr
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_w1_mesoscopic_cuts as vm
from verify_w1_meso_weight import rho_sites

FAIL = []
DELTA0 = 0.07       # layer width delta_0 of def:globalclass for these chains (t_- >= 2 delta_0: t_* = 0.146 (harm), 0.142 (nonq))


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


class Cut:
    """exact data of one chain and one cut: H (sparse), g, Ahat, Omega_T, P and F_i blocks, the weights w and rho"""

    def __init__(self, ch, n0):
        self.ch, self.n0, N = ch, n0, ch.N
        Ad, Ao, self.Om, th, tc, dc, self.LF = ch.cut(n0)
        self.s, self.N = np.sin(th), N
        self.d = (n0 + 0.5) / N - ch.ts
        self.Nd = n0 + 0.5 - ch.nt
        self.bt = ch.b - ch.muF
        self.H = sp.diags([self.bt, ch.a, ch.a], [0, 1, -1], format='csr')
        self.g = ch.c - 0.5 * (ch.c[n0 - 1] + ch.c[n0])
        self.Ah = sp.diags([Ad, Ao, Ao], [0, 1, -1], format='csr')
        nF = ch.Vo.shape[1]
        self.Ek = sl.eigh_tridiagonal(ch.b, ch.a, eigvals_only=True)[:nF] - ch.muF
        D = 4 * ch.abar ** 2 - self.bt ** 2
        self.w = np.minimum(np.abs(D) ** -0.5, N ** (1 / 3))
        self.rho = rho_sites(ch)
        self.cols, self.rows = np.arange(n0), np.arange(n0, N)
        self.r = (self.rows[:, None] - self.cols[None, :]).astype(float)
        cs = np.concatenate([[0.0], np.cumsum(self.w)])
        self.sig = cs[self.rows + 1][:, None] - cs[self.cols][None, :]
        self.ww = np.sqrt(self.w[self.rows][:, None] * self.w[self.cols][None, :])

    def F(self, i, ncol):
        V = self.ch.Vo
        return (V[self.n0:] * self.Ek ** i) @ V[:ncol].T

    def BA(self, k):
        if not hasattr(self, '_BA'):
            M, self._BA = self.F(0, self.n0), {}
            self.P = M
            for q in (1, 2, 3):
                M = (self.Ah.T @ M.T).T                     # (B Ahat^q) = (B Ahat^{q-1}) Ahat, Ahat symmetric
                self._BA[q] = M
        return self._BA[k]


def ad(H, X):
    return (H @ X - X @ H).tocsr()


def Dmat(H, g, K):
    """D_{k,i} of lem:normalorder by the recurrence D_{k+1,i} = 2 D_{k,i-1} g - 2 ad(D_{k,i}) g - D_{k,i} ad(g)"""
    G = sp.diags(g, 0, format='csr')
    aG = ad(H, G)
    I = sp.identity(H.shape[0], format='csr')
    D = {(0, 0): I}
    for k in range(K):
        for i in range(k + 2):
            t = sp.csr_matrix(H.shape)
            if (k, i - 1) in D:
                t = t + 2 * D[(k, i - 1)] @ G
            if (k, i) in D:
                t = t - 2 * ad(H, D[(k, i)]) @ G - D[(k, i)] @ aG
            D[(k + 1, i)] = t.tocsr()
    return D, G, aG


def part_order(cases):
    print('[1] normal ordering B Ahat^k = Omega_T^{-k} sum_i (1-W) F_i D_{k,i} W at mesoscopic distance (lem:normalorder), and the sizes of D_{k,i} W')
    worst, ctl, sizes, decay = 0.0, 1e9, {}, []
    for c in cases:
        n0 = c.n0
        D, G, aG = Dmat(c.H, c.g, 3)
        Fs = [c.F(i, n0 + 4) for i in range(4)]
        for k in (2, 3):
            BA = c.BA(k)
            form = sum(Fs[i] @ D[(k, i)][:n0 + 4, :n0].toarray() for i in range(k + 1)) / c.Om ** k
            scale = sum(np.abs(Fs[i]).max() * np.abs(D[(k, i)][:n0 + 4, :n0]).max() for i in range(k + 1)) / c.Om ** k
            worst = max(worst, np.abs(BA - form).max() / scale)
            if k == 2:
                bad = (-4 * aG @ G - 4 * G @ aG)[:n0 + 4, :n0].toarray()
                formb = (Fs[2] @ D[(2, 2)][:n0 + 4, :n0].toarray() + Fs[1] @ bad + Fs[0] @ D[(2, 0)][:n0 + 4, :n0].toarray()) / c.Om ** 2
                ctl = min(ctl, np.abs(BA - formb).max() / np.abs(BA).max())
            j = n0 - 1 - np.arange(n0)
            lay = np.arange(1, n0 + 1) >= c.N * (c.ch.ts - DELTA0 / 2)      # columns outside the far zone (sites n >= L(t_* - delta_0/2))
            for i in range(k + 1):
                Dk = np.abs(D[(k, i)][:n0 + 4, :n0].toarray()).max(axis=0)
                sizes.setdefault((k, i), []).append((c.N, np.max((Dk * c.N ** k / (1 + j) ** i)[lay])))
        far = int(np.floor(c.N * (c.ch.ts - DELTA0 / 2)))
        pe = np.sqrt(np.max(np.sum(c.ch.Vo[:far] ** 2, axis=1)))
        decay.append((c.ch.kind, c.N, pe))
    for (k, i), v in sorted(sizes.items()):
        print(f'  k={k} i={i}: L^k max|D_ki W|/(1+j)^i = ' + ', '.join(f'{x:.2f} (N={N})' for N, x in v))
    check(worst < 1e-10, f'normal-ordered kernel identity for k=2,3 holds to rounding on the chains (error/natural scale <= {worst:.1e})')
    check(ctl > 0.1, f'negative control: D_21 with coefficients (-4,-4) in place of (-6,-2) changes the kernel by >= {ctl:.2f} (relative)')
    big = max(x for v in sizes.values() for _, x in v)
    grow = max(max(x for N, x in v if N == 2000) / max(x for N, x in v if N == 1000) for v in sizes.values())
    check(big < 1000.0 and grow < 1.3, f'step 2: |(D_ki W)(p,n)| <= C (1+j)^i L^-k for n >= L(t_* - delta_0/2), constant <= {big:.0f}, ratio N=2000/N=1000 <= {grow:.2f}')
    print('  far zone: max_{q < L(t_* - delta_0/2)} ||P e_q|| = ' + ', '.join(f'{v:.1e} ({k} N={N})' for k, N, v in decay))
    pairs = [(min(v for k2, N, v in decay if k2 == k and N == min(N2 for k3, N2, _ in decay if k3 == k)),
              min(v for k2, N, v in decay if k2 == k and N == max(N2 for k3, N2, _ in decay if k3 == k))) for k in set(k for k, _, _ in decay)]
    check(all(b <= a ** 1.5 for a, b in pairs if a != b) and max(v for _, _, v in decay) < 1e-7,
          f'far-zone input of step 2: ||P e_q|| beyond depth delta_0/2 is exponentially small (<= {max(v for _, _, v in decay):.0e}; doubling L raises it to a power >= 1.5)')


def part_weights(cases):
    print('[2] B Ahat^k, k = 1, 2, 3: pointwise and HS majorants of the proof (exact), measured norms (class N)')
    rows = []
    for c in cases:
        LO = c.N * c.Om
        maj = np.sqrt(c.rho[c.rows][:, None] * c.rho[c.cols][None, :]) / (1 + c.r)
        e = dict(s=c.s, L=c.LF)
        line = f'  {c.ch.kind} N={c.N} Lambda={c.LF:5.0f} s={c.s:.3f}:'
        for k in (1, 2, 3):
            BA = c.BA(k)
            Cpt = np.max(np.abs(BA) * LO ** k / maj)               # over all pairs n <= n0 < n'
            M = np.sum(maj ** 2) / LO ** (2 * k)
            hs = np.sum(BA ** 2)
            op = np.linalg.norm(BA, 2)
            e[k] = (op, hs, Cpt, M, M * c.s ** (2 * k) * c.d / (1 + np.log(c.N)))
            line += f'  k={k}: ||.||={op:.4f} HS2={hs:.4f} C_pt={Cpt:.2f} M s^2k d/(1+log L)={e[k][4]:.2e}'
        print(line)
        rows.append(e)
    for k in (1, 2, 3):
        ops = np.array([e[k][0] for e in rows]); hss = np.array([e[k][1] for e in rows])
        mr = [e[k][4] for e in rows]
        lam = sorted(set(round(e['L'], -2) for e in rows))
        mono = all(min((e for e in rows if round(e['L'], -2) == T), key=lambda e: e['s'])[k][2] <= 1.05 * max((e for e in rows if round(e['L'], -2) == T), key=lambda e: e['s'])[k][2] for T in lam)
        check(max(e[k][2] for e in rows) <= 30.0 and mono and max(mr) / min(mr) <= 3.0,
              f'k={k}: pointwise majorant holds on all pairs with C_pt <= {max(e[k][2] for e in rows):.2f} (not growing as s falls at fixed Lambda), '
              f'M s^(2k) d/(1+log L) in [{min(mr):.2e},{max(mr):.2e}] (the proved loss is s^-2k d^-1)')
        check(ops.max() / ops.min() <= 1.3 and hss.max() <= 0.04,
              f'k={k} (class N): ||B Ahat^k|| in [{ops.min():.4f},{ops.max():.4f}], HS^2 <= {hss.max():.4f}, flat as s falls from {max(e["s"] for e in rows):.2f} to {min(e["s"] for e in rows):.2f}')
    sm, lg = min(rows, key=lambda e: e['s']), max(rows, key=lambda e: e['s'])
    check(sm[3][3] / lg[3][3] >= 10 and sm[3][1] <= 1.5 * lg[3][1],
          f'negative control: the proved majorant M_3 grows by {sm[3][3] / lg[3][3]:.0f} as s falls while the measured HS^2 changes by {sm[3][1] / lg[3][1]:.2f}')


def part_range():
    print('[3] range of rem:meso-weight: gamma_max(k, kappa) = 2 kappa/(k+1+3 kappa), sup over kappa < k/4')
    ok = True
    for k in (1, 2, 3):
        for kap in (Fr(k, 8), Fr(k, 5), Fr(k, 4)):
            gm = 2 * kap / (k + 1 + 3 * kap)
            for gam, inside in ((gm * Fr(99, 100), True), (gm * Fr(101, 100), False)):
                lhs = (k + 1) * gam < 2 * kap * (1 - Fr(3, 2) * gam)       # d^{-(k+1)} <= Lambda^{2 kappa} at d = L^-gamma
                ok &= (lhs == inside) and ((kap > (k + 1) * gam / (2 - 3 * gam)) == inside)
        sup = 2 * Fr(k, 4) / (k + 1 + 3 * Fr(k, 4))
        ok &= sup == Fr(2 * k, 7 * k + 4)
        print(f'  k={k}: sup gamma = {sup} = {float(sup):.4f}')
    check(ok, 'gamma < 2 kappa/(k+1+3 kappa) iff kappa > (k+1) gamma/(2-3 gamma), both sides tested; sup = 2k/(7k+4): 2/11, 2/9, 6/25')


def part_hilbert(cases):
    print('[4] lem:tthilbert: Schur test in the travel-time metric')
    rng = np.random.default_rng(7)
    ok, worst = True, 0.0
    for t in range(6):
        n_l, n_r = 150 + 50 * t, 300
        w = np.exp(rng.uniform(-3, 3, n_l + n_r))
        cs = np.concatenate([[0.0], np.cumsum(w)])
        cols, rows = np.arange(n_l), np.arange(n_l, n_l + n_r)
        K = np.sqrt(w[rows][:, None] * w[cols][None, :]) / (cs[rows + 1][:, None] - cs[cols][None, :])
        nrm, hs = np.linalg.norm(K, 2), np.sum(K ** 2)
        X = cs[-1] - cs[n_l]
        ok &= nrm <= np.pi and hs <= 1 + np.log(X / w[n_l])
        worst = max(worst, nrm / np.pi)
    check(ok, f'random weights (6 draws, w in [e^-3, e^3]): ||K|| <= pi (max ratio {worst:.3f}) and HS^2 <= 1 + log(Y/w_(n0+1)), Y = sum_(m > n0) w_m')
    rs = []
    for c in cases:
        Kt = c.ww / c.sig
        Kr = c.ww / (1 + c.r)
        rs.append((c.s, np.linalg.norm(Kt, 2), np.linalg.norm(Kr, 2)))
        print(f'  {c.ch.kind} N={c.N} s={c.s:.3f}: ||sqrt(ww)/sigma|| = {rs[-1][1]:.3f}   ||sqrt(ww)/(1+r)|| = {rs[-1][2]:.3f}')
    sm, lg = min(rs), max(rs)
    check(max(x[1] for x in rs) <= np.pi, f'chain weights: travel-time kernel norm <= {max(x[1] for x in rs):.3f} <= pi')
    check(sm[2] / lg[2] >= 0.6 * lg[0] / sm[0] and sm[2] / lg[2] >= 1.3,
          f'negative control: the r-metric kernel norm grows by {sm[2] / lg[2]:.2f} while 1/s grows by {lg[0] / sm[0]:.2f}')


def part_tt(cases):
    print('[5] travel-time kernel bounds over all pairs n <= n0 < n\' (thm:meso-tt, numerical regression); negative regression: r-metric with the partner anywhere')
    rows = []
    for c in cases:
        BA = c.BA(1)
        P = c.P
        F1 = c.F(1, c.n0)
        kBA = np.max(np.abs(BA) * c.sig / c.ww)
        kP = np.max(np.abs(P) * c.sig / c.ww)
        kF = np.max(np.abs(F1) * c.sig ** 2 / c.ww)
        near = (c.n0 - 1 - c.cols)[None, :] <= c.Nd / 2
        rP = np.max(np.abs(P) * c.r * near)
        V = c.ch.Vo[:c.n0]                                   # same-side pairs n < m <= n0 (block A), used by rem:meso-tttail
        PA = V @ V.T
        cs = np.concatenate([[0.0], np.cumsum(c.w[:c.n0])])
        sA = cs[None, 1:] - cs[:-1, None]                  # sigma(n, m) = sum_{q=n}^{m} w_q for n <= m
        wA = np.sqrt(c.w[:c.n0, None] * c.w[None, :c.n0])
        up = np.triu(np.ones((c.n0, c.n0), bool), 1)
        kPA = np.max(np.abs(PA[up]) * sA[up] / wA[up])
        rows.append((c.s, kBA, kP, kF, rP, c.N, c.LF, kPA))
        print(f'  {c.ch.kind} N={c.N} Lambda={c.LF:5.0f} s={c.s:.3f}: sup|BA| sigma/sqrt(ww)={kBA:.3f}  sup|P| sigma/sqrt(ww)={kP:.3f}  sup|F1| sigma^2/sqrt(ww)={kF:.3f}'
              f'  same side (A x A): {kPA:.3f}  | r-metric, partner anywhere: sup|P| r = {rP:.3f}')
    a = np.array(rows)
    check(a[:, 7].max() <= 1.0 and a[:, 7].max() / a[:, 7].min() <= 1.3,
          f'same-side pairs n < m <= n0: sup|P| sigma/sqrt(ww) <= {a[:, 7].max():.3f}, varies by {a[:, 7].max() / a[:, 7].min():.2f} (the input of rem:meso-tttail)')
    check(a[:, 1].max() <= 0.5 and a[:, 2].max() <= 1.0 and a[:, 3].max() <= 0.7 and a[:, 1].max() / a[:, 1].min() <= 1.25,
          f'travel-time constants: BA <= {a[:, 1].max():.3f}, P <= {a[:, 2].max():.3f}, F1 <= {a[:, 3].max():.3f}; BA varies by {a[:, 1].max() / a[:, 1].min():.2f} over s in [{a[:, 0].min():.2f},{a[:, 0].max():.2f}]')
    for L in sorted(set(a[:, 6].round(-2))):
        b = a[a[:, 6].round(-2) == L]
        b = b[np.argsort(-b[:, 0])]
        if len(b) >= 2:
            check(b[-1, 4] / b[0, 4] >= 0.8 * b[0, 0] / b[-1, 0] and b[-1, 2] / b[0, 2] <= 1.1,
                  f'negative regression at Lambda~{L:.0f}: with the partner anywhere sup|P| r grows by {b[-1, 4] / b[0, 4]:.2f} as 1/s grows by {b[0, 0] / b[-1, 0]:.2f}; '
                  f'the travel-time constant of P changes by {b[-1, 2] / b[0, 2]:.3f}')


def part_herglotz(c):
    print('[6] rem:meso-herglotz: exact telescoping of |G(n,n\';iy)|^2 through the right Weyl functions')
    N, n0 = c.N, c.n0
    a = c.ch.a
    errs, ineq, ratio = [], True, []
    for y in (0.1 / N, 8.0 / (N * c.s), 0.05):
        z = 1j * y
        m = np.zeros(N + 2, complex)                        # m[r], r = 1..N (1-based), m[N+1] = 0
        for r in range(N, 0, -1):
            ar2 = a[r - 1] ** 2 if r < N else 0.0          # a_r links r, r+1
            m[r] = 1.0 / (c.bt[r - 1] - z - ar2 * m[r + 1])
        J = np.zeros(N + 2)
        J[2:N + 1] = a[:N - 1] ** 2 * m[2:N + 1].imag        # J_r = a_{r-1}^2 Im m_r
        A = (c.H - z * sp.identity(N, format='csc')).tocsc()
        for n in (n0 - int(c.Nd / 3), n0):                   # 1-based site n
            e = np.zeros(N, complex); e[n - 1] = 1.0
            Gc = spl.spsolve(A, e)
            nps = np.arange(n + 1, N + 1)
            logprod = np.concatenate([[0.0], np.cumsum(-np.log1p(y / J[n + 2:N + 1]))])   # prod_{r=n+2}^{n'}
            pred = np.abs(Gc[n - 1]) ** 2 * J[n + 1] / (y + J[nps + 1]) * np.exp(logprod[nps - n - 1])
            got = np.abs(Gc[nps - 1]) ** 2
            msk = pred > 1e-24 * pred.max()
            errs.append(np.max(np.abs(got[msk] / pred[msk] - 1)))
            bound = np.exp(logprod[nps - n - 1]) / ((y + J[n + 1]) * (y + J[nps + 1]))
            ineq &= bool(np.all(got <= bound * (1 + 1e-9)))
        stretch = np.arange(n0 - int(c.Nd / 2), n0 + int(c.Nd) + 1)
        q = 2 * J[stretch] * c.w[stretch - 1]
        ratio.append((y, q.min(), q.max()))
        print(f'  y={y:.2e} (y L s = {y * N * c.s:.2f}): 2 J_r w_r on the near stretch in [{q.min():.3f}, {q.max():.3f}]')
    check(max(errs) < 1e-8 and ineq, f'telescoping identity to {max(errs):.1e} (relative) and the inequality hold for y = 0.1/L, 8/(L s), 0.05')
    check(0.5 <= ratio[1][1] and ratio[1][2] <= 2.0 and (ratio[0][2] / ratio[0][1] > 5),
          f'(class N) at y = 8/(L s): 2 J_r w_r in [{ratio[1][1]:.2f},{ratio[1][2]:.2f}] (the local velocity), at y = 0.1/L (below y_1 = C_3/L of lem:meso-wkb) not comparable (spread {ratio[0][2] / ratio[0][1]:.1f}), as expected: the shell y < y_1 is handled spectrally (step A3), and A1 is claimed only for y >= y_1')


if __name__ == '__main__':
    cases = []
    for kind, Ns in (('harm', (1000, 2000, 4000)), ('nonq', (1500, 3000))):
        for N in Ns:
            ch = vm.Chain(kind, N)
            for T in (100.0, 400.0):
                n0 = ch.n0_for_LF(T)
                if n0 is not None:
                    cases.append(Cut(ch, n0))
    part_order([c for c in cases if c.N <= 2000])
    part_weights(cases)
    part_range()
    part_hilbert([c for c in cases if c.ch.kind == 'harm' and c.LF < 200])
    part_tt(cases)
    part_herglotz([c for c in cases if c.ch.kind == 'harm' and c.N == 2000 and c.LF < 200][0])
    print('FAILED: ' + '; '.join(FAIL) if FAIL else 'all checks passed')
    sys.exit(1 if FAIL else 0)
