#!/usr/bin/env python3
"""W1 Theorem FM (notes/racah_chain.tex, thm:FM; formerly paper a research note): fractional transition moments.

The proof is analytic: the CD identity (q^2-q'^2)P(q,q') = t_R[...] makes the
cross block A = (1-W)PW a rank-two displacement solution,
X_out A - A X_in = rank <= 2, with X = diag(q^2); the spectra of X on the two
sides lie in E = [-1, Q^2] and F = [(Q+2)^2, 2L^2+1].  Beckermann--Townsend
then give s_{1+2k}(A) <= 4 exp(-pi^2 k / Lam) s_1(A), Lam = log(16 gamma),
gamma the cross-ratio, gamma <= (Q+5)/4, and hence for every 0<p
   Tr[C(1-C)]^p <= 2^{1+2p} (1 + Lam/(2 p pi^2)),  Lam <= log(4(L+5)).
This script checks, in 60-digit arithmetic on the exact folded model (eq:model):
  (1) rank of the displacement X_out A - A X_in is <= 2;
  (2) the cross-ratio bound gamma <= (Q+5)/4;
  (3) the singular-value bound for every k;
  (4) the trace bound for p in {0.05, 0.25, 0.5, 0.9};
  (5) Proposition prop:FMjacobi (spectral side): B = (1-P)WP has displacement
      Y B - B Y = (1-P)[Y,W]P of rank <= 2, the same nonzero singular values
      as A, and obeys the bound with gamma_F = L^2/(4R+4).
Finite matrices only: this illustrates, it does not prove, the uniform bound.
"""
# log: verify_w1_fractional_moments.txt
import mpmath as mp

mp.mp.dps = 60


def model(L):
    qs = list(range(0, L + 1, 2))
    n = len(qs)
    Lam = L * (L + 1)
    Y = mp.zeros(n, n)
    for i, q in enumerate(qs):
        Y[i, i] = mp.mpf(Lam - q * q) / 2
        if i + 1 < n:
            yo = mp.sqrt(mp.mpf((L - q) * (L - q - 1) * (L + q + 1) * (L + q + 2))) / 4
            if q == 0:
                yo *= mp.sqrt(2)
            Y[i, i + 1] = Y[i + 1, i] = yo
    w, U = mp.eigsy(Y)
    return qs, w, U


def run(L, Q, R, qs, w, U, report):
    n = len(qs)
    occ = [j for j in range(n) if w[j] <= R * R + mp.mpf('0.5')]
    assert len(occ) == R // 2 + 1
    P = mp.zeros(n, n)
    for j in occ:
        for a in range(n):
            for b in range(n):
                P[a, b] += U[a, j] * U[b, j]
    ins = [i for i, q in enumerate(qs) if q <= Q]
    out = [i for i, q in enumerate(qs) if q > Q]
    A = mp.matrix([[P[a, b] for b in ins] for a in out])
    # (5) spectral side, in the Y eigenbasis: Y = diag(w), W -> U^T W U
    Wt = mp.matrix([[sum(U[i, r] * U[i, c] for i in ins) for c in occ] for r in range(n)
                    if r not in occ])
    unocc = [r for r in range(n) if r not in occ]
    DB = mp.matrix([[(w[r] - w[c]) * Wt[i, j] for j, c in enumerate(occ)]
                    for i, r in enumerate(unocc)])
    sDB = mp.svd_r(DB, compute_uv=False) if len(unocc) else []
    rankB = sum(1 for x in sDB if x > mp.mpf(10) ** -40 * max(1, sDB[0]))
    assert rankB <= 2, rankB
    sB = sorted([x for x in (mp.svd_r(Wt, compute_uv=False) if len(unocc) else [])
                 if x > mp.mpf(10) ** -45], reverse=True)
    gF = mp.mpf(L * L) / (4 * R + 4)
    for i, x in enumerate(sB):
        assert x <= 4 * mp.exp(-mp.pi ** 2 * (i // 2) / mp.log(16 * gF)) * sB[0] + mp.mpf(10) ** -50
    # (1) displacement rank
    D = mp.matrix([[(qs[a] ** 2 - qs[b] ** 2) * P[a, b] for b in ins] for a in out])
    sD = mp.svd_r(D, compute_uv=False)
    rank = sum(1 for s in sD if s > mp.mpf(10) ** -40 * max(1, sD[0]))
    assert rank <= 2, rank
    # (2) cross-ratio with E=[a,b]=[-1,Q^2], F=[c,d]=[(Q+2)^2, 2L^2+1]
    a, b, c, d = -1, Q * Q, (Q + 2) ** 2, 2 * L * L + 1
    gamma = mp.mpf((c - a) * (d - b)) / ((c - b) * (d - a))
    assert gamma <= mp.mpf(Q + 5) / 4
    Lm = mp.log(16 * gamma)
    assert Lm <= mp.log(4 * (L + 5))
    # (3) singular values
    s = sorted(mp.svd_r(A, compute_uv=False), reverse=True)
    sA = [x for x in s if x > mp.mpf(10) ** -45]
    assert len(sA) == len(sB) and all(abs(x - y) < mp.mpf(10) ** -40 for x, y in zip(sA, sB))
    assert s[0] <= mp.mpf(1) / 2 + mp.mpf(10) ** -50
    worst = 0
    for i, si in enumerate(s):
        k = i // 2
        bound = 4 * mp.exp(-mp.pi ** 2 * k / Lm) * s[0]
        assert si <= bound + mp.mpf(10) ** -50, (L, Q, R, i, si, bound)
        if si > mp.mpf(10) ** -45:
            worst = max(worst, si / bound)
    # (4) trace bounds (C(1-C) eigenvalues are s_j^2)
    line = []
    for p in (mp.mpf('0.05'), mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9')):
        tr = sum(si ** (2 * p) for si in s if si > mp.mpf(10) ** -55)
        bnd = 2 ** (1 + 2 * p) * (1 + Lm / (2 * p * mp.pi ** 2))
        assert tr <= bnd, (L, Q, R, p, tr, bnd)
        line.append(f'p={mp.nstr(p, 2)}: {mp.nstr(tr, 5)} <= {mp.nstr(bnd, 5)}')
    if report:
        print(f'L={L} Q={Q} R={R}: disp rank {rank} (Y-side {rankB}), gamma={mp.nstr(gamma, 4)}, '
              f'max s_j/bound={mp.nstr(worst, 3)}; ' + '; '.join(line))


def main():
    for L in (24, 40):
        qs, w, U = model(L)
        cnt = 0
        for Q in range(0, L, 2):
            for R in range(0, L, 2):
                rep = (Q, R) in ((0, L // 2), (L // 2, L // 2), (L // 4, 3 * L // 4),
                                 (L - 2, 2), (L // 2, L - 2))
                run(L, Q, R, qs, w, U, rep)
                cnt += 1
        print(f'L={L}: all {cnt} cuts (Q,R) pass checks (1)-(5)')
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    main()
