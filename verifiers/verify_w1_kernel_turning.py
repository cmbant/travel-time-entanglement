#!/usr/bin/env python3
"""Verifier for notes/kernel_turning.tex (thm:kt): the orbit kernel through a turning end at ALL separations,
|P(m,n) - K_orb(m,n)| <= C/(L(m-n)).  The theorem is class H (under the connection input (C)); this script is numerical evidence for it and for the
steps of its proof that are statements about the chain.  Chains: 'half' A=1+0.2s, B=4s^2, mu~0.2 (Dirichlet left end, turning right end at s~0.79);
'ho' A=1, B=4(2s-1)^2, mu~0 and 'ntrap' A=1+0.25 sin 2 pi s, B=3(2s-1)^2+0.8(2s-1)^3, mu~-0.5 (two turning ends).  N=L, a_n=A((n+1/2)/L), b_n=B(n/L),
mu_F mid-gap.
  [1] all pairs, half chain (case DT): L(m-n)|P-K_orb| over ALL 1<=n<m<=n_0=0.4L (not only rows near the cut); NEGATIVE control: the kernel with the
      travel time of the elliptic part only (the right turning layer dropped from T) has error ~ O(1) at separations ~ L.
  [2] all pairs between the two turning layers (case TT, chains ho, ntrap): L(m-n)|P-K_orb|, Maslov phase at the left end, pairs in [zl+d,zr-d]L, d=0.12 (at d=0.06 the values are 2.5-3.6, rising slowly: the layer error ~ d^{-3/2} at finite L);
      NEGATIVE control: Dirichlet phase pi/2 at the turning end grows ~ L.
  [3] the reflection function q(z) at complex z (half chain; stretch [0,k_+], k_+=0.55L): L|q(mu)+1| bounded (quantisation, lem:kt-quant), and
      L|q(mu+iy)/(q(mu)exp(-2 T y)) - 1| bounded for y=A/L, A=0.25..4 (lem:kt-strip), flat in L; NEGATIVE control: slope 1.1 T gives an O(L) error.
  [4] the Green function formula (lem:kt-green): L|G-G^main|/(sum of the four terms/|1-q|) bounded, exact G (two recursions) against the Liouville-Green
      form with the TRUE q, at y = 0 ... 0.1 and pairs of both sides of the cut.
  [5] the image identity (step 4-5 of the proof): P^{q,lin} = -(1/pi) Re int_0^inf i g q_l (e^{-iX1}+e^{iX1}-e^{-iX2}-e^{iX2})/(1-q_l) dt, q_l=-exp(-2 T t),
      with the Liouville-Green phases at complex energy, equals K_orb - B^(1) (B^(1)=(g/pi)(-sin X1/D1 + sin X2/D3)) up to O(L^-2); NEGATIVE control q_0=-exp(0.5i).
Exits nonzero on failure.  Runs in under 120 s."""
import sys
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.integrate import simpson

FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok: FAIL.append(msg)


PROFS = {'half': (lambda t: 1 + 0.2 * t, lambda t: 4 * t ** 2, 0.2),
         'ho': (lambda t: np.ones_like(t), lambda t: 4 * (2 * t - 1) ** 2, 0.0),
         'ntrap': (lambda t: 1 + 0.25 * np.sin(2 * np.pi * t), lambda t: 3 * (2 * t - 1) ** 2 + 0.8 * (2 * t - 1) ** 3, -0.5)}


class Chain:
    def __init__(s, L, prof, M=200001):
        A, B, mu0 = PROFS[prof]; s.A, s.B, s.N = A, B, L; N = L; n = np.arange(1, N + 1)
        s.a = A((n[:-1] + 0.5) / N); s.b = B(n / N); ev, V = eigh_tridiagonal(s.b, s.a); nF = int(np.searchsorted(ev, mu0))
        s.mu = mu = 0.5 * (ev[nF - 1] + ev[nF]); s.P = V[:, :nF] @ V[:, :nF].T
        s.D = D = lambda t: 4 * A(np.asarray(t, float)) ** 2 - (mu - B(np.asarray(t, float))) ** 2
        ts = np.linspace(0, (N + 1) / N, 100001); dd = D(ts)
        zs = [brentq(lambda t: float(D(t)), ts[i], ts[i + 1], xtol=1e-15) for i in range(len(ts) - 1) if dd[i] * dd[i + 1] < 0]
        s.lt = dd[0] < 0; s.zl = zl = zs[0] if s.lt else 0.0; s.zr = zr = zs[-1]
        s.af = np.concatenate([[s.a[0]], s.a, [s.a[-1]]]); ab = np.sqrt(s.af[1:N + 1] * s.af[0:N])
        s.th = np.arccos(np.clip((mu - s.b) / (2 * ab), -1, 1)); s.thn = np.concatenate([[s.th[0]], s.th])
        s.w = np.concatenate([[0.0], 1 / (2 * ab * np.sin(s.th)), [np.nan]]); s.w[0] = s.w[1]
        if s.lt:   # continuum travel time from the turning point (spline in the Chebyshev angle), Definition fkt-data
            ph = np.linspace(0, np.pi, M); t = zl + (zr - zl) * (1 - np.cos(ph)) / 2; dt = (zr - zl) / 2 * np.sin(ph)
            with np.errstate(divide='ignore', invalid='ignore'): fw = dt / np.sqrt(np.abs(D(t)))
            fw[0] = 3 * fw[1] - 3 * fw[2] + fw[3]; fw[-1] = 3 * fw[-2] - 3 * fw[-3] + fw[-4]
            h = ph[1] - ph[0]; cw = np.concatenate([[0], np.cumsum((fw[1:] + fw[:-1]) / 2 * h)]); s.Sspl = CubicSpline(ph, N * cw); s.T = N * cw[-1]
            s.tau_arr = s.tau(np.arange(N + 2) / N)
        else:      # Dirichlet left end: S_n = sum vartheta-weights w, layer integral over the last 0.05 beyond n_c
            nc = int(np.floor(N * (zr - 0.05))); S = np.concatenate([[0.0], np.cumsum(0.5 * (s.w[0:N] + s.w[1:N + 1]))])
            gg = lambda x: 2 * x / np.sqrt(float(D(zr - x * x))) if x > 1e-7 else 2 / np.sqrt(float(D(zr - 1e-14)) / 1e-14)
            ss = np.linspace(0, np.sqrt(zr - nc / N), 4001); s.T = S[nc] + N * simpson([gg(x) for x in ss], x=ss)
            s.S = S; s.tau_arr = np.concatenate([S / s.T, [np.nan]])
        s.abar = np.concatenate([[ab[0]], ab])

    def tau(s, t): return s.Sspl(np.arccos(np.clip(1 - 2 * (np.clip(np.asarray(t, float), s.zl, s.zr) - s.zl) / (s.zr - s.zl), -1, 1))) / s.T

    def c(s, tt):    # c_n = wbar_n/T, wbar = D^{-1/2} in the layers (t within 0.05 of a turning point), w_n elsewhere
        N = s.N; c = s.w.copy() / s.T; c[N + 1] = np.nan
        with np.errstate(all='ignore'):
            for turn in ([s.zl] if s.lt else []) + [s.zr]:
                lay = abs(tt - turn) < 0.05; c[lay] = 1 / np.sqrt(np.abs(s.D(tt[lay]))) / s.T
        return c

    def phase(s, beta_L=None, frac=0.05):
        """alpha_n = beta_L - Phi_n: Dirichlet left end: Phi_n = sum_{r<=n} vartheta_r; turning left end: Maslov, layer integral then partial sums."""
        N = s.N; th = s.thn
        if not s.lt:
            Phi = np.cumsum(0.5 * (th[:-1] + th[1:])); Phi = np.concatenate([[0.0], Phi]); Phi = np.concatenate([Phi, [np.nan]]); return np.pi / 2 - Phi
        zl = s.zl; thb = lambda t: np.arccos(np.clip((s.mu - s.B(np.array(t))) / (2 * s.A(np.array(t))), -1, 1))
        tht = float(np.round(thb(zl + 1e-9) / np.pi) * np.pi); bL = np.pi / 4 - tht / 2 if beta_L is None else beta_L
        nm = int(np.floor(N * (zl + frac))); nlay = np.arange(int(np.ceil(zl * N)), nm + 1); Phi = np.full(N + 2, np.nan)
        sg = np.linspace(0, np.sqrt(nlay[-1] / N - zl), 20001); fg = np.array([2 * x * (float(thb(zl + x * x)) - tht) for x in sg])
        cs = CubicSpline(sg, np.concatenate([[0], np.cumsum((fg[1:] + fg[:-1]) / 2 * (sg[1] - sg[0]))]))
        Phi[nlay] = tht * nlay + N * cs(np.sqrt(np.maximum(nlay / N - zl, 0))); Phi[nm + 1:N + 1] = Phi[nm] + np.cumsum(0.5 * (th[nm:N] + th[nm + 1:N + 1]))
        return bL - Phi


def kernel(ch, alpha, c, tau, rows, cols):
    m, n = rows[:, None], cols[None, :]
    np.seterr(divide='ignore', invalid='ignore')
    return 0.5 * np.sqrt(c[m] * c[n]) * (-np.sin(alpha[n] - alpha[m]) / np.sin(np.pi * (tau[m] - tau[n]) / 2) + np.sin(alpha[n] + alpha[m]) / np.sin(np.pi * (tau[m] + tau[n]) / 2))


def allpairs(ch, alpha, lo, hi, T=None, tau=None):
    N = ch.N; tt = np.arange(N + 2) / N; tau = ch.tau_arr if tau is None else tau; c = ch.c(tt)
    idx = np.arange(lo, hi + 1); K = kernel(ch, alpha, c, tau, idx, idx); Pm = ch.P[np.ix_(idx - 1, idx - 1)]
    sep = (idx[:, None] - idx[None, :]).astype(float); msk = sep > 0
    return float(np.abs((Pm - K) * ch.N * sep)[msk].max())


def bdd(v, B, g=1.6): return max(v) < B and v[-1] <= g * v[0]


# ---------------- LG quantities at complex energy and the reflection function (half chain) ----------------
def lgz(z, a, b, K):
    af = np.concatenate([[a[0]], a, [a[-1]]]); j = np.arange(0, K + 2); abar = np.sqrt(af[np.maximum(j, 1) - 1] * af[np.maximum(j, 1)]); abar[0] = abar[1]
    bb = np.concatenate([[b[0]], b])[j]; th = np.arccos((z - bb) / (2 * abar)); w = 1 / (2 * abar * np.sin(th))
    vth = np.zeros(K + 2, complex); vth[1:] = 0.5 * (th[:-1] + th[1:]); vp = np.zeros(K + 2, complex); vp[1:] = 0.5 * (w[:-1] + w[1:])
    return np.cumsum(vth), np.cumsum(vp), w


def qfun(z, N, a, b, k2):
    Phi, S, w = lgz(z, a, b, k2); sw = np.sqrt(w); fp, fm = sw * np.exp(1j * Phi), sw * np.exp(-1j * Phi)
    af = np.concatenate([[a[0]], a, [a[-1]]]); bb = np.concatenate([[b[0]], b]); u = np.zeros(k2 + 2, complex); u[0], u[1] = fp[0], fp[1]
    for j in range(1, k2 + 1): u[j + 1] = ((z - bb[j]) * u[j] - af[j - 1] * u[j - 1]) / af[j]
    psi = np.zeros(N + 2, complex); psi[N] = 1
    for j in range(N, k2, -1): psi[j - 1] = ((z - bb[j]) * psi[j] - af[j] * psi[j + 1]) / af[j - 1]
    M = psi[k2 + 1] / psi[k2]
    return (fm[k2 + 1] - M * fm[k2]) / (u[k2 + 1] - M * u[k2]), fp, fm


def exactG(z, N, a, b, n, m):
    af = np.concatenate([[a[0]], a, [a[-1]]]); bb = np.concatenate([[b[0]], b]); pl = np.zeros(m + 2, complex); pl[1] = 1
    for j in range(1, m + 1): pl[j + 1] = ((z - bb[j]) * pl[j] - af[j - 1] * pl[j - 1]) / af[j]
    pr = np.zeros(N + 2, complex); pr[N] = 1
    for j in range(N, m - 1, -1): pr[j - 1] = ((z - bb[j]) * pr[j] - af[j] * pr[j + 1]) / af[j - 1]
    return pl[n] * pr[m] / (af[m] * (pl[m] * pr[m + 1] - pl[m + 1] * pr[m]))


LS = [200, 400, 800]
print('[1] half chain (Dirichlet left, turning right): all pairs 1<=n<m<=0.4L, L(m-n)|P-K_orb|; control: T of the elliptic part only')
v, w = [], []
for L in LS + [1600]:
    ch = Chain(L, 'half'); n0 = int(0.4 * L); al = ch.phase(); tt = np.arange(L + 2) / L; v.append(allpairs(ch, al, 1, n0))
    nc = int(np.floor(L * (ch.zr - 0.05))); Te = ch.S[nc]; idx = np.arange(1, n0 + 1); Kc = kernel(ch, al, ch.w / Te, np.concatenate([ch.S, [np.nan]]) / Te, idx, idx)
    sep = (idx[:, None] - idx[None, :]).astype(float); w.append(float(np.abs((ch.P[np.ix_(idx - 1, idx - 1)] - Kc) * L * sep)[sep > 0].max()))
check(bdd(v, 2.0, 1.4), 'half: L(m-n)|P-K_orb| = %s over all pairs <= n_0 (case DT)' % np.round(v, 3))
check(w[-1] > 3 * v[-1] and w[-1] > 1.5 * w[0], 'half control: T without the turning layer: %s (grows ~ L)' % np.round(w, 2))

print('[2] two turning ends (case TT): all pairs in [zl+d, zr-d] L, d=0.12, Maslov phase at the left end; control: Dirichlet phase pi/2')
for prof in ('ho', 'ntrap'):
    v, w = [], []
    for L in LS + [1600]:
        ch = Chain(L, prof); lo, hi = int(np.ceil(L * (ch.zl + 0.12))), int(np.floor(L * (ch.zr - 0.12)))
        v.append(allpairs(ch, ch.phase(), lo, hi)); w.append(allpairs(ch, ch.phase(beta_L=np.pi / 2), lo, hi))
    check(bdd(v, 2.0, 1.3) and w[-1] > 3 * v[-1] and w[-1] > 1.5 * w[0], '%s: L(m-n)|P-K_orb| = %s; Dirichlet-phase control %s' % (prof, np.round(v, 3), np.round(w, 1)))

print('[3] reflection function q at complex energy, half chain, stretch [0, 0.55 L]')
for L in LS + [1600]:
    ch = Chain(L, 'half'); N, a, b, mu, T = L, ch.a, ch.b, ch.mu, ch.T; k2 = int(0.55 * N); q0, _, _ = qfun(mu + 0j, N, a, b, k2)
    eps = [L * abs(qfun(mu + 1j * A / L, N, a, b, k2)[0] / (q0 * np.exp(-2 * T * A / L)) - 1) for A in (0.25, 0.5, 1, 2, 4)]
    ctl = L * abs(qfun(mu + 1j / L, N, a, b, k2)[0] / (q0 * np.exp(-2.2 * T / L)) - 1)
    check(L * abs(q0 + 1) < 2 and abs(abs(q0) - 1) < 1e-3 and max(eps[:3]) < 0.1 and eps[-1] < 1.0 and ctl > 0.04 * L,
          'L=%d: |q0|-1=%.1e, L|q0+1|=%.3f, L|q(mu+iA/L)/(q0 e^{-2TA/L})-1| (A=.25,.5,1,2,4) = %s, slope 1.1T control %.1f' % (L, abs(q0) - 1, L * abs(q0 + 1), np.round(eps, 3), ctl))

print('[4] G versus G^main (exact Green function against the LG form with the true q), L max |G-Gmain| / (sum of the four terms / |1-q|)')
for L in LS + [1600]:
    ch = Chain(L, 'half'); N, a, b, mu = L, ch.a, ch.b, ch.mu; k2 = int(0.55 * N); worst = 0
    for (n, m) in ((int(.05 * N), int(.1 * N)), (int(.1 * N), int(.3 * N)), (3, 8), (int(.2 * N), int(.38 * N))):
        for y in (0.0, 0.5 / L, 2 / L, 10 / L, 0.1):
            z = mu + 1j * y; q, fp, fm = qfun(z, N, a, b, k2); G = exactG(z, N, a, b, n, m)
            Gm = 1j / (1 - q) * (fp[n] - fm[n]) * (fm[m] - q * fp[m]); sc = (abs(fp[n] * fm[m]) + abs(fm[n] * fm[m]) + abs(q * fp[n] * fp[m]) + abs(q * fm[n] * fp[m])) / abs(1 - q)
            worst = max(worst, L * abs(G - Gm) / sc)
    check(worst < 0.5, 'L=%d: L|G-G^main|/(...) <= %.3f' % (L, worst))

print('[5] image identity: P^{q,lin} (LG phases at complex energy, q_l=q_0 exp(-2Tt)) against K_orb - B^(1)')
for L in LS:
    ch = Chain(L, 'half'); N, a, b, mu, T = L, ch.a, ch.b, ch.mu, ch.T; K = int(0.55 * N); Ph0, S0, w0 = lgz(mu + 0j, a, b, K); Ph0, S0, w0 = Ph0.real, S0.real, w0.real
    ts = np.linspace(0, 60.0 / L, 3001); Z = [lgz(mu + 1j * t, a, b, K) for t in ts]; Phs = np.array([z[0] for z in Z]); ws = np.array([z[2] for z in Z]); res, ctl = [], []
    for (n, m) in ((int(.05 * N), int(.1 * N)), (int(.1 * N), int(.3 * N)), (3, 8), (int(.2 * N), int(.38 * N)), (10, int(.2 * N))):
        g = np.sqrt(w0[n] * w0[m]); X1, X2, D1, D3 = Ph0[m] - Ph0[n], Ph0[m] + Ph0[n], S0[m] - S0[n], S0[m] + S0[n]
        B1 = g / np.pi * (-np.sin(X1) / D1 + np.sin(X2) / D3); al = lambda k: np.pi / 2 - Ph0[k]; ta = lambda k: S0[k] / T; cc = lambda k: w0[k] / T
        Kr = 0.5 * np.sqrt(cc(m) * cc(n)) * (-np.sin(al(n) - al(m)) / np.sin(np.pi * (ta(m) - ta(n)) / 2) + np.sin(al(n) + al(m)) / np.sin(np.pi * (ta(m) + ta(n)) / 2))
        gz = np.sqrt(ws[:, n] * ws[:, m]); X1z, X2z = Phs[:, m] - Phs[:, n], Phs[:, m] + Phs[:, n]
        for q0, lst in ((-1.0, res), (-np.exp(0.5j), ctl)):
            ql = q0 * np.exp(-2 * T * ts); Gq = 1j * gz * ql * (np.exp(-1j * X1z) + np.exp(1j * X1z) - np.exp(-1j * X2z) - np.exp(1j * X2z)) / (1 - ql)
            lst.append(L * L * abs(-(1 / np.pi) * np.real(simpson(Gq, x=ts)) - (Kr - B1)))
    check(max(res) < 0.1 and max(ctl) > 10 * max(res) and (L == LS[0] or max(ctl) > 1.5 * ctl_prev), 'L=%d: L^2|P^{q,lin}-(K_orb-B^(1))| = %s; control q_0=-e^{0.5i}: %s' % (L, np.round(res, 4), np.round(ctl, 2)))
    ctl_prev = max(ctl)

print('ALL PASS' if not FAIL else 'FAILURES: %d' % len(FAIL)); sys.exit(1 if FAIL else 0)
