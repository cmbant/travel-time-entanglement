#!/usr/bin/env python3
"""Verifier for notes/mesoscopic_cuts.tex (cut at mesoscopic distance d from a simple turning point).

Checks (trap chains 'harm' and 'nonq' of verify_w1_traps.py, block A = sites 1..n0 containing the turning point and the forbidden region):
 (A) [exact-numeric, prop:langer] the constants of the travel-time block against their closed forms in the turning data
       sin(phi)=sqrt(D'd)/(2A), tau_c=kappa0 sqrt(d), delta_c=kappa0/(2 L sqrt d), LF=(4 sqrt(D')/A) L d^(3/2), Omega_T L/sqrt(d)=4 w0^2/sqrt(D'),
     (d the distance of the cut link from the turning point, D'=dD/dt and A=A(t) at t_*, kappa0=2/(T_orb sqrt D'), w0=pi/T_orb); and LF/(8|u|^(3/2)) with the Airy variable u.
 (B) [exact-numeric, prop:cornerform] the Meixner-Pollaczek corner form |a_j-a^MP_j|+|b_j-b^MP_j| <= K (j+1)^2/(L sin(phi)) with K independent of d, while the constant
     K_0 of eq:cornerform of the paper (no 1/sin(phi)) grows like 1/sin(phi): K_0 sin(phi) is flat.
 (C) [numerical evidence, conj:meso] central calibration |<u,Cu>-nu(2 pi x)|, central level mismatch |e_r/2pi-x_r| and the variance error of cor:ttvar, each times LF,
     for |x| <= 1/2, at cuts with LF between 10 and ~800 (d from ~L^(-2/3) up), and their independence of L at fixed LF.
(D) [numerical evidence, open lemma O2] the corner kernel: ||chi_M (C-P_arc) chi_M|| ~ c M^2/(L sin(phi)) (M sites from the cut), against M^2/L of lem:ttkc.
(E) [numerical evidence, open lemma O4] the polynomial weight of prop:ttfar: ||(1-W)PW Ahat|| and its Hilbert-Schmidt norm stay bounded (no 1/sin(phi) growth, which the kernel-decay proof of the paper would give).
(F) [numerical evidence, cor:matching] V_Ai(u)=Tr K_u(1-K_u) against (3 log|u|/2 + log 8 + 1 + gamma_E)/(2 pi^2), the bulk formula with LF=8|u|^(3/2): difference times |u|^(3/2).
(G) [thm:mesocorner and its lemmas] (G1) Meixner-Pollaczek phase error * n sin(phi)/(1+X^2) bounded uniformly in phi down to 0.01 (lem:mpsmall); (G2) on the chains at LF ~ 800,
     n_* = ceil(LF^a/sin(phi)): measured phase error below the proved bound (eps_n of lem:sturmsandwich and ||E|| of lem:anglemap measured on the block) and ~ n_*/(L sin^2 phi);
     (G3) negative control: a non-smooth corner-form perturbation of the allowed size changes the x-dependence of the phase by ~0.6 at n s = LF^(1/2), no decay in LF.
No quantity here is a proof; (A), (B) verify the calculus of the note, (C) is the evidence for the conjecture, (G) checks the inequalities of the proof of thm:mesocorner.
"""
import sys
import os
import numpy as np
import scipy.linalg as sl
from scipy.special import airy, loggamma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_w1_traps as vt

EG = np.euler_gamma
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


class Chain:
    def __init__(self, kind, N, vec=True):
        self.kind, self.N = kind, N
        A, dA, B, dB, mu0, _ = vt.TRAPS[kind]
        n = np.arange(1, N + 1)
        self.a, self.b = A(n[:-1] / N), B(n / N)
        E, V = sl.eigh_tridiagonal(self.b, self.a) if vec else (sl.eigvalsh_tridiagonal(self.b, self.a), None)
        nF = int(np.searchsorted(E, mu0))
        self.muF = 0.5 * (E[nF - 1] + E[nF])
        self.Vo = V[:, :nF] if vec else None
        pr = self.pr = vt.Profile(A, dA, B, dB, self.muF, ell=(N + 1) / N)
        self.c = np.array([pr.G(t) for t in n / N])
        self.abar = np.sqrt(np.r_[self.a[0], self.a] * np.r_[self.a, self.a[-1]])
        ts = pr.tm
        self.ts, self.Dp, self.As, self.To, self.w0 = ts, pr.dD(ts), A(ts), pr.T, pr.w0
        self.nt = ts * N
        self.bp = abs(dB(ts))
        self.ell_e = (self.As * N / self.bp) ** (1 / 3)

    def cut(self, n0):
        """exact data of the cut after site n0 (1-based): Ahat, Omega_T, C, and the scalars of def:tt"""
        N, pr = self.N, self.pr
        g = self.c - 0.5 * (self.c[n0 - 1] + self.c[n0])
        Td = 2 * g[:n0] * (self.b[:n0] - self.muF)
        To = (g[:n0 - 1] + g[1:n0]) * self.a[:n0 - 1]
        th = np.arccos((self.muF - self.b[n0 - 1]) / (2 * self.abar[n0 - 1]))
        tl, tr = pr.s(n0 / N) / pr.T, pr.s((n0 + 1) / N) / pr.T
        tc, dc = 0.5 * (tl + tr), tr - tl
        LF = 4 * np.sin(th) * np.sin(np.pi * tc) / (np.pi * dc)
        Om = 2 * np.sin(th) * (g[n0 - 2] + g[n0 - 1]) * self.a[n0 - 2]
        return Td / Om, To / Om, Om, th, tc, dc, LF

    def n0_for_LF(self, target):
        n0 = int(np.ceil(self.nt)) + 2
        while n0 < self.N // 2:
            cc = (self.muF - self.b[n0 - 1]) / (2 * self.abar[n0 - 1])
            if abs(cc) < 1 and self.cut(n0)[-1] >= target:
                return n0
            n0 += 1
        return None


def part_A(ch, n0s):
    N = ch.N
    k0 = 2 / (ch.To * np.sqrt(ch.Dp))
    worst = {}
    for n0 in n0s:
        Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
        d = (n0 + 0.5) / N - ch.ts                   # the cut link sits at (n0+1/2)/N
        pred = dict(sin_phi=np.sqrt(ch.Dp * d) / (2 * ch.As), tau_c=k0 * np.sqrt(d), delta_c=k0 / (2 * N * np.sqrt(d)),
                    LF=4 * np.sqrt(ch.Dp) / ch.As * N * d ** 1.5, Om=4 * ch.w0 ** 2 / np.sqrt(ch.Dp) * np.sqrt(d) / N)
        num = dict(sin_phi=np.sin(th), tau_c=tc, delta_c=dc, LF=LF, Om=Om)
        u = (ch.nt - n0 - 0.5) / ch.ell_e
        for k in pred:
            r = num[k] / pred[k]
            worst[k] = max(worst.get(k, 0.0), abs(r - 1) / (d + 1.0 / (N * d)))
        worst['LF/8|u|^1.5-1'] = max(worst.get('LF/8|u|^1.5-1', 0.0), abs(LF / (8 * abs(u) ** 1.5) - 1) / (d + 1.0 / (N * d)))
    return worst


def part_B(ch, n0s):
    """corner form: sup_j (|da|+|db|) L /(j+1)^2, with and without the factor sin(phi); j up to 2 N d"""
    N = ch.N
    out = []
    for n0 in n0s:
        Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
        d = (n0 + 0.5) / N - ch.ts
        J = min(n0 - 2, int(2 * N * d))
        j = np.arange(0, J + 1)
        aj, bj = Ao[n0 - j - 2], Ad[n0 - 1 - j]
        s = np.sin(th)
        da = np.abs(aj - (j + 1) / (2 * s)) + np.abs(bj + (j + 0.5) * np.cos(th) / s)
        r = N * da / (j + 1) ** 2
        out.append((d, s, r.max(), r.max() * s))
    return out


def part_C(ch, targets, X0=0.5):
    rows = []
    nu = lambda e: 1.0 / (1.0 + np.exp(e))
    for T in targets:
        n0 = ch.n0_for_LF(T)
        Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
        x, U = sl.eigh_tridiagonal(Ad, Ao)
        C = ch.Vo[:n0] @ ch.Vo[:n0].T
        lam = np.einsum('ik,ij,jk->k', U, C, U)
        win = np.abs(x) <= X0
        cal = np.max(np.abs(lam[win] - nu(2 * np.pi * x[win])))
        lc = np.clip(np.linalg.eigvalsh(C), 1e-300, 1 - 1e-16)
        e = np.log((1 - lc) / lc) / (2 * np.pi)
        spec = max(np.min(np.abs(e - xv)) for xv in x[win])
        var = np.sum(lc * (1 - lc)) - (np.log(LF) + 1 + EG) / (2 * np.pi ** 2)
        rows.append((n0, (n0 + 0.5) / ch.N - ch.ts, LF, int(win.sum()), cal * LF, spec * LF, var * LF))
    return rows


def part_D(ch, targets, Ms=(5, 10, 20, 40)):
    rows = []
    for T in targets:
        n0 = ch.n0_for_LF(T)
        Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
        C = ch.Vo[:n0] @ ch.Vo[:n0].T
        s = np.sin(th)
        for M in Ms:
            idx = n0 - 1 - np.arange(0, M + 1)
            j = np.arange(M + 1)
            Dj = j[:, None] - j[None, :]
            with np.errstate(all='ignore'):
                Pa = -np.sin(th * Dj) / (np.pi * Dj)
            Pa[np.diag_indices(M + 1)] = 1 - th / np.pi
            err = np.linalg.norm(C[np.ix_(idx, idx)] - Pa, 2)
            rows.append((LF, s, M, err, err * ch.N / M ** 2, err * ch.N * s / M ** 2))
    return rows


def airy_var(u, m=120, top=14.0):
    """Tr K(1-K), K the Airy kernel on (u, inf), Gauss-Legendre Nystrom (as in explore_w1_mesoscopic_edge.py)."""
    top = max(top, u + 6.0)
    m = int(m + 8 * max(0.0, -u))
    x, w = np.polynomial.legendre.leggauss(m)
    x, w = 0.5 * (top - u) * (x + 1) + u, 0.5 * (top - u) * w
    A, Ap, _, _ = airy(x)
    X, Y = np.meshgrid(x, x, indexing='ij')
    with np.errstate(all='ignore'):
        K = (np.outer(A, Ap) - np.outer(Ap, A)) / (X - Y)
    K[np.diag_indices(m)] = Ap ** 2 - x * A ** 2
    K = np.sqrt(w)[:, None] * K * np.sqrt(w)[None, :]
    return np.trace(K) - np.sum(K * K)


def part_E(ch, targets):
    rows = []
    for T in targets:
        n0 = ch.n0_for_LF(T)
        Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
        Ah = np.diag(Ad) + np.diag(Ao, 1) + np.diag(Ao, -1)
        BA = (ch.Vo[n0:] @ ch.Vo[:n0].T) @ Ah
        rows.append((LF, np.sin(th), np.linalg.norm(BA, 2), np.sum(BA ** 2) / np.log(LF)))
    return rows


def alpha_vec(a, b, xs, n):
    """Z-angle alpha_n(x) (S_n^{-1} Psi_n of eq:phaseB, corner coordinates) on an array of x; None if some x is not elliptic at n"""
    up, uc = np.zeros_like(xs), np.ones_like(xs)
    for j in range(n + 1):
        up, uc = uc, ((xs - b[j]) * uc - (a[j - 1] if j else 0.0) * up) / a[j]
        up, uc = up / np.maximum(abs(up), abs(uc)), uc / np.maximum(abs(up), abs(uc))
    t = (xs - b[n]) / np.sqrt(a[n] * a[n - 1])
    if np.any(abs(t) >= 2):
        return None
    th, y2 = np.arccos(t / 2), np.sqrt(a[n - 1]) * up
    return np.unwrap(np.arctan2((np.sqrt(a[n]) * uc - np.cos(th) * y2) / np.sin(th), y2))


def mp_ab(phi, n):
    return (np.arange(n + 2) + 1) / (2 * np.sin(phi)), -(np.arange(n + 2) + 0.5) / np.tan(phi)


def phase_err(al, xs, n, s):
    f, i0 = xs * np.log(2 * n * s) - np.imag(loggamma(0.5 + 1j * xs)), np.argmin(abs(xs))
    return np.max(np.abs((al - al[i0]) - (f - f[i0])))


def part_G(chains):
    xs = lambda X: np.arange(-X, X + 1e-9, 0.02)
    print('(G1) lem:mpsmall: max_{|x|<=X}|alpha_n(x)-alpha_n(0)-formula| * n s/(1+X^2) over X=2,6 and n s/(1+X)=4,64')
    wG = 0.0
    for phi in (0.01, 0.1, 0.5, np.pi / 2):
        s, row = np.sin(phi), []
        for X in (2.0, 6.0):
            for q in (4, 64):
                n = int(np.ceil(q * (1 + X) / s))
                a, b = mp_ab(phi, n + 1)
                row.append(phase_err(alpha_vec(a, b, xs(X), n), xs(X), n, s) * n * s / (1 + X * X))
        print(f'  phi={phi:.4f}: ' + ' '.join(f'{r:.3f}' for r in row))
        wG = max(wG, max(row))
    check(wG <= 0.7, f'MP phase error <= 0.7 (1+X^2)/(n sin(phi)) for phi down to 0.01, n sin(phi) >= 4(1+X) (max {wG:.3f})')
    print('(G2) thm:mesocorner on the chains, X=2, a=0.4: measured error vs proved bound 2*0.7(1+(X+eps)^2)/(n s) + 2 eps_n max(d alpha^v/dx) + 4 ||E|| (lem:mpsmall, lem:sturmsandwich, lem:anglemap)')
    ok, ratio, x = True, [], xs(2.0)
    for ch in chains:
        n0 = ch.n0_for_LF(800)
        Ad, Ao, _, th, _, _, LF = ch.cut(n0)
        a, b, s = Ao[::-1], Ad[::-1], np.sin(th)
        n = int(np.ceil(LF ** 0.4 / s))
        am, bm = mp_ab(th, n + 1)
        da, db = np.abs(a[:n + 1] - am[:n + 1]), np.abs(b[:n + 1] - bm[:n + 1])
        eps = np.max(db + da + np.r_[0.0, da[:-1]])
        cW = lambda a_, b_, y: ((y - b_[n]) / 2, np.sqrt(a_[n] * a_[n - 1] - ((y - b_[n]) / 2) ** 2))
        nE = max(np.max(np.abs(cW(am, bm, x + g * eps)[1] / cW(a, b, x)[1] - 1) + np.abs(cW(a, b, x)[0] - cW(am, bm, x + g * eps)[0]) / cW(a, b, x)[1]) for g in (-1, 1))
        err = phase_err(alpha_vec(a, b, x, n), x, n, s)
        bound = 1.4 * (1 + (2 + eps) ** 2) / (n * s) + 2 * eps * np.max(np.gradient(alpha_vec(am, bm, x, n), x)) + 4 * nE
        ratio.append(err / (2 * n / (n0 + 0.5 - ch.nt)))
        print(f'  {ch.kind} N={ch.N} s={s:.3f} LF={LF:.0f} n_*={n} (n s={n * s:.1f}): K_corner={np.max((da + db) * ch.N * s / (np.arange(n + 1) + 1) ** 2):.2f} '
              f'eps_n={eps:.3f} ||E||={nE:.3f} error={err:.4f} <= bound={bound:.3f}; error/(X n_*/(L d))={ratio[-1]:.2f}')
        ok &= err <= bound
    check(ok and max(ratio) <= 1.0, f'measured phase error below the bound of thm:mesocorner on every chain; error/(X n_*/(L d)) in [{min(ratio):.2f},{max(ratio):.2f}], no growth as s decreases')
    print('(G3) negative control: x-oscillation of alpha^u-alpha^v for b_j -> b_j + sgn_j (j+1)^2/(L s) (K=1), MP chain phi=0.1, |x|<=2, sgn_j=sign of the oscillating part of v_j(0)^2')
    s, osc = np.sin(0.1), {}
    for LF in (400.0, 1600.0, 6400.0):
        for ae in (0.3, 0.5):
            n = int(LF ** ae / s)
            a, b = mp_ab(0.1, n)
            v = [1.0, -b[0] / a[0]]
            for j in range(1, n + 1):
                v.append((-b[j] * v[j] - a[j - 1] * v[j - 1]) / a[j])
            v2 = np.array(v[:n + 2]) ** 2
            j1, av = np.arange(n + 2) + 1.0, alpha_vec(a, b, x, n)
            osc[LF, ae] = [np.ptp(alpha_vec(a, b + p * j1 ** 2 * s * s / LF, x, n) - av) for p in (np.ones(n + 2), np.sign(v2 - np.convolve(v2, np.ones(5) / 5, mode='same')))]
            print(f'  LF={LF:6.0f} a={ae}: n s={n * s:5.1f} n^2/(L s)={n * n * s * s / LF:.2f}  smooth {osc[LF, ae][0]:.3f}  correlated {osc[LF, ae][1]:.3f}')
    check(all(osc[LF, 0.5][1] >= 0.3 for LF in (400.0, 1600.0, 6400.0)) and osc[6400.0, 0.3][1] <= 0.1,
          'non-smooth corner-form perturbation: phase x-dependence changes by >= 0.3 at n s = LF^(1/2) (no decay), <= 0.1 at n s = LF^0.3, LF=6400')


if __name__ == '__main__':
    chains = [Chain('harm', 2000), Chain('harm', 4000), Chain('nonq', 3000)]
    print('(A) constants of the block against their closed forms in the turning data; entries: max over the cuts of |ratio-1|/(d+1/(L d))')
    for ch in chains:
        n0s = [int(round(ch.nt + m)) for m in (6, 10, 20, 40, 80, 160) if ch.nt + m < ch.N // 3]
        w = part_A(ch, n0s)
        print(f'  {ch.kind} N={ch.N}: t_*={ch.ts:.4f} D\'={ch.Dp:.3f} A_*={ch.As:.3f} T_orb={ch.To:.4f} w0={ch.w0:.3f} '
              f'4w0^2/sqrt(D\')={4 * ch.w0 ** 2 / np.sqrt(ch.Dp):.3f}; ' + '; '.join(f'{k}: {v:.2f}' for k, v in w.items()))
        check(max(w.values()) <= 6.0, f'{ch.kind} N={ch.N}: closed forms hold with relative error <= 6 (d + 1/(L d)) for cuts with L d from 6 to 160')
    print('(B) corner form: (L/(j+1)^2)(|da|+|db|) sup over j<=2Nd: K_0 (paper form) and K_0 sin(phi) (form of prop:cornerform)')
    kmax, kspread = 0.0, []
    for ch in chains:
        n0s = [int(round(ch.nt + m)) for m in (8, 20, 60, 160, 400) if ch.nt + m < ch.N // 3]
        for d, s, k0, k1 in part_B(ch, n0s):
            print(f'  {ch.kind} N={ch.N} d={d:.4f} sin(phi)={s:.3f}  K_0={k0:7.2f}  K_0 sin(phi)={k1:.3f}')
            kmax = max(kmax, k1)
            kspread.append((s, k0))
    check(kmax <= 6.0, f'K_0 sin(phi) <= 6 uniformly in d (max {kmax:.2f}); K_0 itself reaches {max(k for _, k in kspread):.1f} at sin(phi)={min(s for s, _ in kspread):.3f}')
    print('(C) numerical evidence: central |x|<=1/2 errors times LF (cal: <u,Cu> vs nu(2 pi x); spec: e_r/2pi vs x_r; var: Tr C(1-C) - (log LF+1+gamma)/2pi^2)')
    worst = 0.0
    for ch, tg in ((chains[0], (10, 25, 60, 150, 400)), (chains[1], (10, 25, 60, 150, 400)), (chains[2], (10, 25, 60, 150, 400))):
        for n0, d, LF, nw, cl, sl_, vl in part_C(ch, tg):
            print(f'  {ch.kind} N={ch.N} n0={n0} d={d:.4f} LF={LF:7.1f} (n_win={nw}): cal*LF={cl:5.2f} spec*LF={sl_:5.2f} var*LF={vl:+5.2f}')
            worst = max(worst, cl, sl_, abs(vl))
    check(worst <= 2.5, f'max of cal*LF, spec*LF, |var*LF| over the table is {worst:.2f} <= 2.5 (error O(1/LF), uniform in d down to L d ~ 10; numerical evidence)')
    print('(D) corner kernel ||chi_M(C-P_arc)chi_M|| (harm N=4000), entries kept when the norm is below 0.4: L||.||/M^2 (paper form) and L sin(phi)||.||/M^2')
    kk, k0 = 0.0, []
    for LF, s, M, err, r0, r1 in part_D(chains[1], (25, 100, 400, 1600)):
        if err < 0.4:
            print(f'  LF={LF:7.1f} sin(phi)={s:.3f} M={M:3d}  ||.||={err:.2e}  L||.||/M^2={r0:5.2f}  L sin(phi)||.||/M^2={r1:5.2f}')
            kk = max(kk, r1)
            k0.append((s, r0))
    check(kk <= 2.0, f'L sin(phi) ||chi_M(C-P_arc)chi_M||/M^2 <= 2 (max {kk:.2f}) while L||.||/M^2 reaches {max(r for _, r in k0):.2f} at sin(phi)={min(s for s, _ in k0):.3f}')
    print('(E) polynomial weight (harm N=4000): ||(1-W)PW Ahat||, ||.||_HS^2/log LF')
    rr = part_E(chains[1], (25, 100, 400, 1600))
    for LF, sp, nb, hs in rr:
        print(f'  LF={LF:7.1f} sin(phi)={sp:.3f}  ||.||={nb:.3f}  HS^2/log(LF)={hs:.4f}')
    check(max(r[2] for r in rr) <= 0.3 and max(r[3] for r in rr) <= 0.05, 'weight ||(1-W)PW Ahat|| <= 0.3 and HS^2 <= 0.05 log LF at all four cuts (bounded as sin(phi)->0.15)')
    print('(F) Airy variance against the bulk formula at LF=8|u|^1.5: (V_Ai(u)-f(u))|u|^1.5')
    wf = 0.0
    for u in (-10.0, -20.0, -40.0, -80.0):
        v, f = airy_var(u), (1.5 * np.log(abs(u)) + np.log(8) + 1 + EG) / (2 * np.pi ** 2)
        print(f'  u={u:6.1f}  V_Ai={v:.5f}  f={f:.5f}  (V-f)|u|^1.5={(v - f) * abs(u) ** 1.5:+.3f}')
        wf = max(wf, abs((v - f) * abs(u) ** 1.5))
    check(wf <= 0.5, f'|V_Ai(u)-f(u)| |u|^(3/2) <= 0.5 for u=-10..-80 (max {wf:.2f}): the Airy and bulk constants agree, error O(1/LF)')
    part_G([chains[0], Chain('harm', 16000, vec=False), Chain('nonq', 24000, vec=False)])
    print('FAILED: ' + '; '.join(FAIL) if FAIL else 'all checks passed')
    sys.exit(1 if FAIL else 0)
