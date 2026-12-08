#!/usr/bin/env python3
"""Verifier for notes/mesoscopic_cuts.tex, Remark 'The weights at mesoscopic distance, with a power loss' (rem:meso-weight, def:calwt, rem:meso-audit (1), (3)).

Chains 'harm' and 'nonq' of verify_w1_traps.py (via verify_w1_mesoscopic_cuts.Chain); block A = sites 1..n0 containing the turning point and the forbidden region; cuts at a prescribed
Lambda = LF = 100, 400, so that s = sin(phi) decreases from ~0.8 to ~0.26.  Notation of the note: B = (1-W) P W, Ahat = Omega_T^{-1} W T W, T = gH + Hg, F_i(H) = H^i Id(H <= 0).
 [1] (exact-numeric, step 1 of the proof of rem:meso-weight) the kernel identity  B Ahat = Omega_T^{-1} (1-W) (2 F_1 g - F_0 ad_H(g)) W,  ad_H(g) = [H,g]  (error at rounding level);
     negative controls: the identity with the sign of the ad_H term flipped fails by an O(1) relative error, and with the constant of g shifted (so that [T,W] != 0, g_{n0} + g_{n0+1} != 0)
     the identity with Ahat = Omega_T^{-1} W T W fails by a relative error > 1.
 [2] (exact-numeric, step 3) the sums of the proof, for the explicit weight rho_n = min(d_n^{-1/2}, L^{1/3}) of lem:ttwkb on a model orbit [0.30, 0.70] with two turning ends:
     S = sum_{j=0}^{c_1 L} rho_{n0-j}/(1+j) <= C_S d^{-1/2} (1 + log L) and sum_n rho_n <= C_rho L, for L = 1e4..1e7 and d from L^{-2/3+0.02} to 0.1 (so Lambda = L d^{3/2} from ~L^0.03).
 [3] (exact arithmetic) the range of the corollary: d >= L^{-gamma} gives d^{-1} <= Lambda^kappa (for large L) iff gamma < 2 kappa/(2+3 kappa), and the supremum over kappa < 1/4 is 2/11.
 [4] (numerical evidence + exact majorant) on the chains: ||B Ahat|| and ||B Ahat||_HS^2 are flat in s (they do not follow the proved loss d^{-1}, d^{-2}); the pointwise majorant of step 2,
     |(B Ahat)(n',n)| <= C (L Omega_T)^{-1} sqrt(rho_n rho_n')/(1+n'-n), holds with C <= 1 on the pairs with n'-n <= L/10; the HS majorant M = (L Omega_T)^{-2} sum rho rho/(1+r)^2 (r <= L/10) plus the
     far pairs dominates the measured HS^2 and M s^2 d/(1+log L) is bounded; the split of the measured HS^2 into the near block (both indices within N_d/2 of the cut), the columns beyond N_d/2 and
     the rows beyond N_d/2 shows all three blocks O(1) (rem:meso-audit (3)).
Exits nonzero if a check fails.  Numerical evidence for the open weight; [1], [2], [3] verify the calculus of the proof.
"""
import os as _os_pin
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os_pin.environ[_v] = "1"  # BLAS thread count changes rounding-level output
def _fl(x, floor=1e-12):
    """Rounding-level residuals print as a bound, not as noise."""
    return f"<{floor:.0e}" if abs(x) < floor else f"{x:.1e}"
import sys
import os
from fractions import Fraction
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_w1_mesoscopic_cuts as vm

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def tiny(x, floor=1e-12):
    # rounding-level quantities are printed as a bound, so that the log does not depend on BLAS/thread rounding
    return '< %.0e' % floor if abs(x) < floor else '%.1e' % abs(x)


def rho_sites(ch):
    """rho_n = min(d_n^{-1/2}, L^{1/3}), n = 1..N, d_n the distance of n/L from the nearest turning end (lem:ttwkb)"""
    N, pr = ch.N, ch.pr
    t = np.arange(1, N + 1) / N
    ends = [pr.tm] + ([] if pr.dirR else [pr.tp])
    dn = np.min([np.abs(t - e) for e in ends], axis=0)
    return np.minimum(dn ** -0.5, N ** (1 / 3))


def kernel(ch, n0, shift=0.0):
    """B Ahat (rows n0.., columns <n0), the formula (1-W)(2 F_1 g - F_0 ad_H g)W / Omega_T, and the flipped-sign one"""
    N = ch.N
    Hs = sp.diags([ch.b - ch.muF, ch.a, ch.a], [0, 1, -1], format='csr')
    g = ch.c - 0.5 * (ch.c[n0 - 1] + ch.c[n0]) + shift
    Gs = sp.diags(g, 0, format='csr')
    adH = (Hs @ Gs - Gs @ Hs).tocsr()
    Ek = np.einsum('ij,ij->j', ch.Vo, Hs @ ch.Vo)
    Prow = ch.Vo[n0:] @ ch.Vo.T
    F1 = (ch.Vo[n0:] * Ek) @ ch.Vo[:n0].T
    PadH = (adH[:, :n0].T @ Prow.T).T
    # Ahat: tridiagonal Omega_T^{-1} T restricted to A, with the (shifted) profile g
    Om = 2 * np.sin(np.arccos((ch.muF - ch.b[n0 - 1]) / (2 * ch.abar[n0 - 1]))) * (g[n0 - 2] + g[n0 - 1]) * ch.a[n0 - 2]
    Td = 2 * g[:n0] * (ch.b[:n0] - ch.muF)
    To = (g[:n0 - 1] + g[1:n0]) * ch.a[:n0 - 1]
    Ah = (np.diag(Td) + np.diag(To, 1) + np.diag(To, -1)) / Om
    BA = Prow[:, :n0] @ Ah
    Z = 2 * F1 * g[:n0] - PadH
    Zflip = 2 * F1 * g[:n0] + PadH
    return BA, Z / Om, Zflip / Om, Prow


def part_identity():
    print('[1] kernel identity B Ahat = Omega_T^{-1} (1-W)(2 F_1 g - F_0 ad_H(g)) W')
    worst, ctl_a, ctl_b = 0.0, 1e9, 1e9
    for kind, N, T in (('harm', 1000, 100.0), ('harm', 2000, 100.0), ('harm', 2000, 400.0), ('nonq', 1500, 100.0), ('nonq', 3000, 400.0)):
        ch = vm.Chain(kind, N)
        n0 = ch.n0_for_LF(T)
        if n0 is None:
            continue
        BA, K, Kf, _ = kernel(ch, n0)
        nrm = np.abs(BA).max()
        e = np.abs(BA - K).max() / nrm
        ea = np.abs(BA - Kf).max() / nrm
        BAs, Ks, _, _ = kernel(ch, n0, shift=0.02)
        eb = np.abs(BAs - Ks).max() / nrm
        print(f'  {kind} N={N} Lambda~{T:.0f} n0={n0}: max|BA|={nrm:.3e}  rel. error of the identity {_fl(e, 1e-11)}; flipped sign {ea:.2f}; shifted constant (T no longer commutes with W) {eb:.1e}')
        worst, ctl_a, ctl_b = max(worst, e), min(ctl_a, ea), min(ctl_b, eb)
    check(worst < 1e-9, f'kernel identity holds to rounding on all chains (rel. error <= {_fl(worst, 1e-11)})')
    check(ctl_a > 0.1, f'negative control: flipping the sign of the ad_H(g) term changes the kernel by >= {ctl_a:.2f} (relative)')
    check(ctl_b > 1.0, f'negative control: shifting the constant of g (g_n0 + g_n0+1 != 0, so [T,W] != 0) breaks the identity by >= {ctl_b:.1f} (relative)')


@np.errstate(divide='ignore')
def model_sums(L, d, ts=0.30, tp=0.70, c1=0.1):
    n0 = int(np.floor(L * (ts + d) - 0.5))
    da = (n0 + 0.5) / L - ts
    J = min(n0 - 1, int(c1 * L))
    j = np.arange(0, J + 1)
    u = np.abs(da - (j + 0.5) / L)
    rho = np.minimum(u ** -0.5, L ** (1 / 3))
    S = np.sum(rho / (1 + j))
    n = np.arange(1, int(L) + 1)
    dn = np.minimum(np.abs(n / L - ts), np.abs(n / L - tp))
    return da, S, np.sum(np.minimum(dn ** -0.5, L ** (1 / 3))) / L


def part_sums():
    print('[2] the sums of the proof on a model orbit (turning ends at 0.30 and 0.70)')
    cS, cR = 0.0, 0.0
    for L in (1e4, 1e5, 1e6, 1e7):
        row = []
        for eps in (0.02, 0.1, 0.3, 0.6):
            d = min(L ** (-2 / 3 + eps), 0.1)
            da, S, R = model_sums(L, d)
            c = S * np.sqrt(da) / (1 + np.log(L))
            cS, cR = max(cS, c), max(cR, R)
            row.append(f'd={da:.1e}: {c:.2f}')
        print(f'  L={L:.0e}: S sqrt(d)/(1+log L)  ' + '; '.join(row))
    check(cS <= 6.0, f'S = sum_j rho_(n0-j)/(1+j) <= {cS:.2f} d^(-1/2) (1+log L) uniformly in L, d (step 3 of the proof)')
    check(cR <= 8.0, f'sum_n rho_n <= {cR:.2f} L (lem:ttwkb(ii))')


def part_range():
    print('[3] range of the corollary: gamma_max(kappa) = 2 kappa/(2+3 kappa)')
    ok = True
    for kap in (Fraction(1, 20), Fraction(1, 10), Fraction(1, 5), Fraction(1, 4)):
        gm = 2 * kap / (2 + 3 * kap)
        # d = L^-g: d^-1 = L^g, Lambda^kappa ~ L^{kappa (1 - 3g/2)}; need g < kappa (1 - 3 g/2)  <=>  g < gm
        for g in (gm * Fraction(9, 10), gm * Fraction(99, 100)):
            ok &= g < kap * (1 - Fraction(3, 2) * g)
        for g in (gm * Fraction(101, 100), gm * Fraction(11, 10)):
            ok &= not (g < kap * (1 - Fraction(3, 2) * g))
        print(f'  kappa={kap}: gamma_max={gm} = {float(gm):.4f}')
    check(ok, 'g < kappa (1 - 3g/2) iff g < 2 kappa/(2+3 kappa), tested on both sides of the threshold')
    check(2 * Fraction(1, 4) / (2 + Fraction(3, 4)) == Fraction(2, 11), 'sup over kappa < 1/4 of gamma_max is 2/11')


def chain_entry(ch, n0):
    N = ch.N
    BA, K, _, Prow = kernel(ch, n0)
    Ad, Ao, Om, th, tc, dc, LF = ch.cut(n0)
    s = np.sin(th)
    d = (n0 + 0.5) / N - ch.ts
    Nd = int(n0 + 0.5 - ch.nt)
    rho = rho_sites(ch)
    cols = np.arange(n0)                       # 0-based site n-1, n = cols+1
    j = n0 - 1 - cols
    jp = np.arange(n0, N) - n0 + 1             # n' = n0 + jp
    r = jp[:, None] + j[None, :] + 0.0         # n' - n
    wt = np.sqrt(rho[n0:][:, None] * rho[:n0][None, :])
    R1 = r <= 0.1 * N
    LO = N * Om
    maj = wt / (r + 1)                         # pointwise majorant of step 2 without constants and without 1/(L Omega_T)
    Cpt = np.max(np.abs(BA)[R1] * LO / maj[R1])
    hs = BA ** 2
    M1 = np.sum(maj[R1] ** 2) / LO ** 2
    M2 = np.sum(maj[~R1] ** 2) / LO ** 2
    near = (j <= Nd // 2)[None, :] & (jp <= Nd // 2)[:, None]
    colfar = np.broadcast_to((j > Nd // 2)[None, :], hs.shape)
    rowfar = (jp > Nd // 2)[:, None] & (j <= Nd // 2)[None, :]
    return dict(s=s, d=d, N=N, LF=LF, Nd=Nd, op=np.linalg.norm(BA, 2), hs=hs.sum(), Cpt=Cpt, M=M1 + M2, ratioM=(M1 + M2) * s ** 2 * d / (1 + np.log(N)),
                near=hs[near].sum(), colfar=hs[colfar].sum(), rowfar=hs[rowfar].sum())


def part_chains():
    print('[4] chains: weight, HS^2, pointwise and HS majorants of step 2, block split of the HS^2')
    rows = []
    for kind, Ns in (('harm', (1000, 2000, 4000)), ('nonq', (1500, 3000))):
        for N in Ns:
            ch = vm.Chain(kind, N)
            for T in (100.0, 400.0):
                n0 = ch.n0_for_LF(T)
                if n0 is None:
                    continue
                e = chain_entry(ch, n0)
                rows.append(e)
                print(f'  {kind:4s} N={N:5d} Lambda={e["LF"]:6.1f} s={e["s"]:.3f} d={e["d"]:.4f} N_d={e["Nd"]:4d}: ||BA||={e["op"]:.4f} HS2={e["hs"]:.4f} (near {e["near"]:.4f}, cols>N_d/2 {e["colfar"]:.4f}, '
                      f'rows>N_d/2 {e["rowfar"]:.4f})  C_pointwise={e["Cpt"]:.3f}  majorant M={e["M"]:.3f}  M s^2 d/(1+log L)={e["ratioM"]:.3f}')
    a = lambda k: np.array([e[k] for e in rows])
    check(a('op').max() <= 0.12 and a('op').min() >= 0.08 and a('hs').max() <= 0.03,
          f'measured weight ||B Ahat|| in [{a("op").min():.3f},{a("op").max():.3f}] and HS^2 <= {a("hs").max():.4f}: flat in s (s from {a("s").max():.2f} to {a("s").min():.2f}), no loss d^(-1)')
    check(a('Cpt').max() <= 1.0, f'pointwise majorant of step 2 holds on the pairs n\'-n <= L/10 with constant <= {a("Cpt").max():.3f}')
    check(np.all(a('M') >= a('hs')) and a('ratioM').max() <= 2.0,
          f'HS majorant M >= measured HS^2 (min ratio {np.min(a("M") / a("hs")):.1f}) and M s^2 d/(1+log L) <= {a("ratioM").max():.2f}: the proved loss is s^-2 d^-1 = O(d^-2)')
    big = max(a('near').max(), a('colfar').max(), a('rowfar').max())
    check(big <= 0.02, f'each block of the HS^2 is O(1) (largest {big:.4f}), also for the smallest s')
    sm, lg = min(rows, key=lambda e: e['s']), max(rows, key=lambda e: e['s'])
    check(sm['M'] / lg['M'] >= 5.0 and sm['hs'] <= 1.5 * lg['hs'],
          f'negative control: the proved majorant grows by {sm["M"] / lg["M"]:.0f} as s falls from {lg["s"]:.2f} to {sm["s"]:.2f} while the measured HS^2 changes by {sm["hs"] / lg["hs"]:.2f} (the loss is in the method, not in the weight)')


def part_velocity():
    print('[5] operator identity behind the local-velocity lemma (rem:meso-audit (3)): -[H,X]^2 = D(X) - H^2 + (b H + H b) + O(1/L), exact for constant a')
    res = {}
    for kind, N in (('harm', 1000), ('nonq', 1000), ('nonq', 2000)):
        ch = vm.Chain(kind, N)
        bt = ch.b - ch.muF
        Hd = (np.diag(bt) + np.diag(ch.a, 1) + np.diag(ch.a, -1))
        X = np.diag(np.arange(1.0, N + 1))
        V = Hd @ X - X @ Hd
        D = np.diag(4 * ch.abar ** 2 - bt ** 2)
        B = np.diag(bt)
        full = D - Hd @ Hd + B @ Hd + Hd @ B
        inner = slice(3, N - 3)
        err = np.abs((-V @ V - full)[inner, inner]).max()
        ctl = np.abs((-V @ V - (D - Hd @ Hd))[inner, inner]).max()      # negative control: without the (bH + Hb) term
        res[(kind, N)] = (err, ctl)
        print(f'  {kind} N={N}: max interior |-V^2 - (D - H^2 + bH + Hb)| = {tiny(err)} (x N = {err * N:.2f}); without the bH+Hb term: {ctl:.2f}')
    check(res[('harm', 1000)][0] < 1e-10, 'identity exact (rounding) for the chain with constant hopping')
    check(all(res[k][0] * k[1] < 2.0 for k in res), 'for variable hopping the error is O(1/L)')
    check(all(res[k][1] > 0.5 for k in res), 'negative control: dropping the (bH+Hb) term gives an O(1) error')


if __name__ == '__main__':
    part_identity()
    part_sums()
    part_range()
    part_chains()
    part_velocity()
    print('FAILED: ' + '; '.join(FAIL) if FAIL else 'all checks passed')
    sys.exit(1 if FAIL else 0)
