#!/usr/bin/env python3
"""Verifier for notes/mesoscopic_cuts.tex, Section 'The commutator and the assembly' (prop:mesocomm, thm:mesoentropy, rem:meso-audit).

Chains 'harm' and 'nonq' of verify_w1_traps.py (via verify_w1_mesoscopic_cuts.Chain), block A = sites 1..n0 containing the turning point and the forbidden region, cuts chosen
at a prescribed Lambda = LF = 4 sin(phi) sin(pi tau_c)/(pi delta_c) = 100, 400 for several L, so that s = sin(phi) decreases (about 0.8 -> 0.26) at fixed Lambda.
 [1] (prop:mesocomm, exact-numeric) [T,P] does not depend on the cut (T^(n0) - T^(m) = const * H, [H,P] = 0): the norm of the difference of the commutators is at rounding level for three cuts;
     L^2 ||[T,P]|| is bounded; and ||[Ahat,C]|| L s is bounded (the bound C/(L s) = C' s^2/Lambda of the proposition).
 [2] (Cal), numerical evidence: max over the modes |x| <= 2.5 of |<u,Cu> - nu(2 pi x)| * Lambda, no growth as s decreases.
 [3] (Wt), numerical evidence: ||(1-W)PW Ahat|| against its value max_x |x|/(2 cosh pi x) for exactly commuting Ahat, C (a calibrated lattice), and HS^2/log Lambda.
 [4] (thm:mesoentropy (c), (d), numerical evidence) (Tr C(1-C) - (log Lambda + 1 + gamma_E)/(2 pi^2)) * Lambda and (S_vN - (log Lambda/6 + E_1)) * Lambda, E_1 = -(1/2pi) int H_1(f) Re psi(1/2 + i xi/2) dxi.
 [5] (rem:meso-audit, numerical evidence) near-cut kernel of the Fermi projection, both indices within N_d/2 of the cut (N_d = L d): sup |P(n',n)| r, sup |P(n',n-1)-P(n',n+1)| r/s and
     sup |(HP)(n',n)| r^2/s (r = n'-n) are flat in s; the same sup |P| r with the partner n' anywhere grows like 1/s (second turning point), so the hypothesis must be local.
 [N] negative controls: (a) calibration with the argument of nu rescaled by 1.25 fails by >= 4x the true error; (b) the local kernel statement of [5] is false for a partner anywhere.
Numerical evidence for (Cal), (Wt) and for the constants of the theorem; [1] verifies the commutator statement on the chains. Exits nonzero if a check fails.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import sys
import os
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.special import psi
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_w1_mesoscopic_cuts as vm

EG = np.euler_gamma
FAIL = []
nu = lambda e: 1.0 / (1.0 + np.exp(e))


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def H1f(xi):                       # H_1(f(xi)), f(xi) = 1/(1+exp(-pi xi))
    a = np.pi * abs(xi)
    return np.log1p(np.exp(-a)) + a / (np.exp(a) + 1.0)


E1 = -quad(lambda xi: H1f(xi) * np.real(psi(0.5 + 0.5j * xi)), -80, 80, limit=400)[0] / (2 * np.pi)
xg = np.linspace(0, 3, 300001)
WMODEL = np.max(xg / (2 * np.cosh(np.pi * xg)))


def cut_data(ch, n0):
    Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
    Ah = np.diag(Ad) + np.diag(Ao, 1) + np.diag(Ao, -1)
    C = ch.Vo[:n0] @ ch.Vo[:n0].T
    return Ah, C, Om, np.sin(th), th, LF


def entry(ch, T, X0=2.5):
    """all scalar quantities of one cut: Lambda target T"""
    n0 = ch.n0_for_LF(T)
    Ah, C, Om, s, th, LF = cut_data(ch, n0)
    N = ch.N
    eps = np.linalg.norm(Ah @ C - C @ Ah, 2)
    x, U = sl.eigh_tridiagonal(np.diag(Ah), np.diag(Ah, 1))
    lam = np.einsum('ik,ij,jk->k', U, C, U)
    win = np.abs(x) <= X0
    cal = np.max(np.abs(lam[win] - nu(2 * np.pi * x[win])))
    ctl = np.max(np.abs(lam[win] - nu(2 * np.pi * 1.25 * x[win])))
    BA = (ch.Vo[n0:] @ ch.Vo[:n0].T) @ Ah
    wt, hs = np.linalg.norm(BA, 2), np.sum(BA ** 2) / np.log(LF)
    var, S = [], []
    for dn in (0, 2):                                    # two neighbouring cuts: the error oscillates with the lattice offset
        if dn:
            Ah2, C2, _, _, _, LF2 = cut_data(ch, n0 + dn)
        else:
            C2, LF2 = C, LF
        lc = np.clip(np.linalg.eigvalsh(C2), 1e-300, 1 - 1e-16)
        var.append((np.sum(lc * (1 - lc)) - (np.log(LF2) + 1 + EG) / (2 * np.pi ** 2)) * LF2)
        S.append((-np.sum(lc * np.log(lc) + (1 - lc) * np.log(1 - lc)) - (np.log(LF2) / 6 + E1)) * LF2)
    return dict(n0=n0, s=s, LF=LF, N=N, d=(n0 + 0.5) / N - ch.ts, nwin=int(win.sum()), eL_s=eps * N * s, eps_rel=eps * LF / s ** 2,
                cal=cal * LF, ctl=ctl * LF, wt=wt, hs=hs, var=max(map(abs, var)), S=max(map(abs, S)))


def part_commutator(kind='harm'):
    print('[1] [T,P]: cut independence and L^2 ||[T,P]|| (full N x N commutator, three cuts)')
    ok_dep, worst, rng = True, 0.0, []
    for N in (1000, 2000):
        ch = vm.Chain(kind, N)
        Hm = sp.diags([ch.b - ch.muF, ch.a, ch.a], [0, 1, -1], format='csr')
        P = ch.Vo @ ch.Vo.T
        cms = []
        for n0 in (ch.n0_for_LF(60), ch.n0_for_LF(300), int(0.42 * N)):
            g = ch.c - 0.5 * (ch.c[n0 - 1] + ch.c[n0])
            Gd = sp.diags(g, 0, format='csr')
            T = Gd @ Hm + Hm @ Gd
            cms.append(T @ P - P @ T)
        d = max(np.linalg.norm(cms[0] - m, 2) for m in cms[1:])
        v = np.linalg.norm(cms[0], 2) * N ** 2
        print(f'  {kind} N={N}: ||[T,P]|| L^2 = {v:.4f}; max difference between the commutators of three cuts = {_fl(d)}')
        ok_dep &= d < 1e-10
        worst, rng = max(worst, v), rng + [v]
    check(ok_dep, '[T,P] is the same matrix for the three cuts (difference < 1e-10, prop:mesocomm(i))')
    check(worst <= 1.0 and min(rng) > 0.3, f'L^2 ||[T,P]|| in [{min(rng):.3f},{worst:.3f}]: bounded and not zero (the exponent 2 is attained)')


def part_kernel(kind='harm', T=100.0):
    print(f'[5] near-cut kernel of P at Lambda={T:.0f} (both indices within N_d/2 of the cut); "all" = partner n\' anywhere')
    rows = []
    for N in (1000, 2000, 4000, 8000):
        ch = vm.Chain(kind, N)
        n0 = ch.n0_for_LF(T)
        Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
        s = np.sin(th)
        Nd = int(n0 + 0.5 - ch.nt)
        nF = ch.Vo.shape[1]
        Ek = sl.eigh_tridiagonal(ch.b, ch.a, eigvals_only=True)[:nF] - ch.muF
        Pb = ch.Vo[n0:] @ ch.Vo[:n0].T
        F1 = (ch.Vo[n0:] * Ek) @ ch.Vo[:n0].T
        r = np.arange(n0, N)[:, None] - np.arange(0, n0)[None, :]
        jj, jp = n0 - 1 - np.arange(0, n0)[None, :], np.arange(n0, N)[:, None] - n0
        m = (jj <= Nd // 2) & (jp <= Nd // 2)
        K1 = np.max(np.abs(Pb)[m] * r[m])
        K1all = np.max(np.abs(Pb) * r * (jj <= Nd // 2))
        mm = m[:, 1:-1] & (r[:, 1:-1] >= 3)
        K2 = np.max(np.abs(Pb[:, :-2] - Pb[:, 2:])[mm] * r[:, 1:-1][mm]) / s
        m3 = m & (r >= 2)
        K3 = np.max(np.abs(F1)[m3] * r[m3] ** 2) / s
        C = ch.Vo[:n0] @ ch.Vo[:n0].T
        ent = []
        for M in (10, 20, 40):
            idx = n0 - 1 - np.arange(M + 1)
            jx = np.arange(M + 1)
            Dj = jx[:, None] - jx[None, :]
            with np.errstate(all='ignore'):
                Pa = -np.sin(th * Dj) / (np.pi * Dj)
            Pa[np.diag_indices(M + 1)] = 1 - th / np.pi
            ent.append(np.max(np.abs(C[np.ix_(idx, idx)] - Pa)) * N * s / (M + 1))
        rows.append((s, K1, K1all, K2, K3, max(ent)))
        print(f'  {kind} N={N}: s={s:.3f} N_d={Nd}  sup|P|r={K1:.3f}  sup|dP|r/s={K2:.3f}  sup|HP|r^2/s={K3:.3f}  corner entry error L s/(M+1) <= {max(ent):.2f}  | all: sup|P|r={K1all:.3f}')
    a = np.array(rows)
    check(a[:, 1].max() <= 0.5 and a[:, 3].max() <= 0.85 and a[:, 4].max() <= 0.85 and a[:, 5].max() <= 3.5,
          f'near-cut kernel constants flat in s: sup|P|r <= {a[:, 1].max():.2f}, sup|dP|r/s <= {a[:, 3].max():.2f}, sup|HP|r^2/s <= {a[:, 4].max():.2f}, entry error L s/(M+1) <= {a[:, 5].max():.2f} (s from {a[0, 0]:.2f} to {a[-1, 0]:.2f})')
    check(a[-1, 1] / a[0, 1] <= 1.05 and a[-1, 2] / a[0, 2] >= 1.5 and a[-1, 0] < 0.6 * a[0, 0],
          f'negative control: with the partner anywhere sup|P|r grows by {a[-1, 2] / a[0, 2]:.2f} while s falls by {a[0, 0] / a[-1, 0]:.2f} (the kernel hypothesis is local); local value changes by {a[-1, 1] / a[0, 1]:.3f}')


if __name__ == '__main__':
    print(f'E_1 = {E1:.6f}; model weight max_x |x|/(2 cosh pi x) = {WMODEL:.4f}')
    part_commutator()
    chains = [vm.Chain('harm', n) for n in (1000, 2000, 4000, 8000)] + [vm.Chain('nonq', n) for n in (1500, 3000, 6000)]
    res = {}
    print('[2]-[4] per cut: s, Lambda, ||[Ahat,C]|| L s, ||[Ahat,C]|| Lambda/s^2, central calibration error*Lambda (|x|<=2.5, n_win modes), weight, HS^2/log Lambda, variance and entropy error*Lambda')
    for T in (100.0, 400.0):
        for ch in chains:
            e = entry(ch, T)
            res.setdefault(T, []).append(e)
            print(f'  {ch.kind:4s} N={e["N"]:5d} d={e["d"]:.4f} s={e["s"]:.3f} Lambda={e["LF"]:6.1f}: eL_s={e["eL_s"]:.4f} eps*Lam/s^2={e["eps_rel"]:.4f} cal*Lam={e["cal"]:.2f} (n={e["nwin"]}) '
                  f'wt={e["wt"]:.4f} HS2/log={e["hs"]:.4f} var*Lam={e["var"]:.2f} S*Lam={e["S"]:.2f} [ctl cal*Lam={e["ctl"]:.1f}]', flush=True)
    allr = [e for T in res for e in res[T]]
    smin = min(e['s'] for e in allr)
    check(max(e['eL_s'] for e in allr) <= 0.1 and max(e['eps_rel'] for e in allr) <= 0.05,
          f'[Ahat,C]: ||.|| L s <= {max(e["eL_s"] for e in allr):.3f} and ||.|| Lambda/s^2 <= {max(e["eps_rel"] for e in allr):.3f} for s down to {smin:.2f} (prop:mesocomm: both O(1))')
    check(max(e['cal'] for e in allr) <= 2.0 and min(e['nwin'] for e in allr) >= 5,
          f'(Cal): central calibration error <= {max(e["cal"] for e in allr):.2f}/Lambda over >= {min(e["nwin"] for e in allr)} modes, uniform in s')
    check(all(abs(e['wt'] / WMODEL - 1) <= 0.15 for e in allr) and max(e['hs'] for e in allr) <= 0.05,
          f'(Wt): weight in [{min(e["wt"] for e in allr):.4f},{max(e["wt"] for e in allr):.4f}] against the lattice value {WMODEL:.4f}; HS^2/log Lambda <= {max(e["hs"] for e in allr):.4f}')
    check(max(e['var'] for e in allr) <= 3.0 and max(e['S'] for e in allr) <= 3.0,
          f'variance and von Neumann entropy of thm:mesoentropy: errors <= {max(e["var"] for e in allr):.2f}/Lambda and {max(e["S"] for e in allr):.2f}/Lambda, no growth as s decreases')
    for T in res:                                         # flatness: the smallest-s entry is not worse than the largest-s one by more than a factor 3 (plus slack)
        lo, hi = min(res[T], key=lambda e: e['s']), max(res[T], key=lambda e: e['s'])
        check(lo['cal'] <= 3 * hi['cal'] + 0.3 and lo['var'] <= 3 * hi['var'] + 1.0 and lo['S'] <= 3 * hi['S'] + 1.0,
              f'Lambda~{T:.0f}: s={hi["s"]:.2f} -> {lo["s"]:.2f} changes cal*Lambda {hi["cal"]:.2f}->{lo["cal"]:.2f}, var*Lambda {hi["var"]:.2f}->{lo["var"]:.2f}, S*Lambda {hi["S"]:.2f}->{lo["S"]:.2f}')
    worst_ctl = min(e['ctl'] / max(e['cal'], 1e-9) for e in allr if e['LF'] < 150)
    check(worst_ctl >= 4.0, f'negative control (a): rescaling the argument of nu by 1.25 multiplies the calibration error by >= {worst_ctl:.1f}')
    part_kernel()
    print('FAILED: ' + '; '.join(FAIL) if FAIL else 'all checks passed')
    sys.exit(1 if FAIL else 0)
