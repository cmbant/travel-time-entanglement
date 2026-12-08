"""Numerical evidence (class N) for notes/turning_layer.tex (rem:fkt2-num) and the row-edge correction of a research note.

Chains (L = N, sites 1..N, links a_n = A((n+1/2)/N), b_n = B(n/N)): harmonic trap A=1, B=4(2t-1)^2, mu~0; non-quadratic trap
A=1+0.25 sin 2 pi t, B=3(2t-1)^2+0.8(2t-1)^3, mu~-0.5; half trap reversed (turning end on the left, Dirichlet end on the right)
A=1+0.2(1-t), B=4(1-t)^2, mu~0.2.  mu_F is mid-gap.  Pruefer variables as in paper eq:phaseB: Psi_n = sqrt(a_n)(u_{n+1},u_n),
2cos theta_n = (E-b_n)/sqrt(a_n a_{n-1}), r_n = sqrt(a_n/a_{n-1}), Z_n = S_n^{-1} Psi_n, alpha_n = lift of arg Z_n, N_n = r_n sin(theta_n)|Z_n|^2.
Sections:
 [0] Airy facts: |u~_1| = M (Bi-sized for x>0) for the weight of Geronimo 2009 eq. (2.22)/(2.25); Ai^2 primitive; G(X) asymptotics;
     row-edge bound eq:rowedge of the Racah rows: violated only at the last node q=L, by ~0.207L (a research note).
 [a] phase/amplitude transport (lem:fkt2-tr): L d^{3/2}|err| on dyadic shells; exact dE formula (lem:fkt2-dE) vs finite differences.
 [b] turning-layer mass defect (thm:fkt2-M, lem:turnmass of the paper): sum_{i<=m}u_i^2/N_m - S_m(E); full normalisation 1/N^phi - T(E).
 [c] Pruefer-offset dictionary (lem:fkt2-off, lem:fkt2-eig, thm:fkt2-unc): N(gamma_L-beta_L); far-field kernel with gamma_L and with the
     exact Pruefer phase; eigenvector shells N d^{3/2}|err|; strong intertwining norm on the delta-bulk.
 [d] Airy form (G) of the physical solution (lem:fkt2-rec): L max|r'|/M over the corridor incl. the forbidden side to X0+1.
 [e] corridor Groenwall bound (step (b) of the proof of lem:turnmass in the paper): max W^2/(N L^{1/3}), max u^2/(N L^{1/3}), (corridor+forbidden mass)/(N L^{2/3}).
"""
import numpy as np, mpmath as mp
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
from scipy.special import airy

NS = [200, 400, 800, 1600, 3200]
MODELS = {
    'trap': (lambda t: np.ones_like(np.asarray(t, float)), lambda t: 4 * (2 * t - 1) ** 2, 0.0, 'T'),
    'nonquad': (lambda t: 1 + 0.25 * np.sin(2 * np.pi * t), lambda t: 3 * (2 * t - 1) ** 2 + 0.8 * (2 * t - 1) ** 3, -0.5, 'T'),
    'halftrapR': (lambda t: 1 + 0.2 * (1 - t), lambda t: 4 * (1 - t) ** 2, 0.2, 'D'),
}


class Chain:
    def __init__(self, name, N):
        A, B, mu0, self.endR = MODELS[name]
        self.name, self.N, self.A, self.B = name, N, A, B
        self.a = A((np.arange(1, N) + 0.5) / N); self.b = B(np.arange(1, N + 1) / N)
        self.E, self.V = eigh_tridiagonal(self.b, self.a)
        self.nF = int(np.searchsorted(self.E, mu0))
        self.mu = 0.5 * (self.E[self.nF - 1] + self.E[self.nF])
        self.Abar = lambda t: np.sqrt(A(t - 0.5 / N) * A(t + 0.5 / N))

    def Dbar(self, E):
        return lambda t: 4 * self.Abar(t) ** 2 - (E - self.B(t)) ** 2

    def tstar(self, E, side='L'):
        D = self.Dbar(E)
        t = np.linspace(0, 0.5, 20001) if side == 'L' else np.linspace(0.5, 1, 20001)
        d = D(t)
        i = np.where((d[:-1] < 0) & (d[1:] >= 0))[0][0] if side == 'L' else np.where((d[:-1] >= 0) & (d[1:] < 0))[0][0]
        return brentq(D, t[i], t[i + 1], xtol=1e-15)

    def travel(self, E, t1):
        ts = self.tstar(E); D = self.Dbar(E)
        v, _ = quad(lambda s: 2 * s / np.sqrt(max(D(ts + s * s), 1e-300)), 0, np.sqrt(t1 - ts), limit=400, epsabs=1e-13, epsrel=1e-13)
        return self.N * v

    def full_travel(self, E):
        tl = self.tstar(E); tr = self.tstar(E, 'R') if self.endR == 'T' else (self.N + 1) / self.N
        D = self.Dbar(E)
        f = lambda p: (tr - tl) / 2 * np.sin(p) / np.sqrt(max(D(tl + (tr - tl) * (1 - np.cos(p)) / 2), 1e-300))
        v, _ = quad(f, 0, np.pi, limit=400, epsabs=1e-12, epsrel=1e-13)
        return self.N * v


def pruefer(ch, E, tmax=None, vec=None):
    """left solution (or a given vector) -> Pruefer data on sites 2..nmax-1"""
    N, a, b = ch.N, ch.a, ch.b
    nmax = N if tmax is None else min(N, int(tmax * N) + 3)
    u = np.zeros(N + 2); mass = np.zeros(N + 1)
    if vec is None:
        u[1] = 1.0; m = 1.0; mass[1] = 1.0
        for n in range(1, nmax):
            am1 = a[n - 2] if n >= 2 else 0.0
            u[n + 1] = ((E - b[n - 1]) * u[n] - am1 * u[n - 1]) / a[n - 1]
            m += u[n + 1] ** 2; mass[n + 1] = m
            if abs(u[n + 1]) > 1e100:
                u[:n + 2] *= 1e-100; mass[:n + 2] *= 1e-200; m *= 1e-200
    else:
        u[1:N + 1] = vec; mass[1:] = np.cumsum(vec ** 2)
    n = np.arange(2, nmax)
    an, anm1 = a[n - 1], a[n - 2]
    tn = (E - b[n - 1]) / np.sqrt(an * anm1)
    allowed = np.abs(tn) < 2
    th = np.arccos(np.clip(tn / 2, -1, 1)); r = np.sqrt(an / anm1)
    p = np.sqrt(an) * u[n + 1]; q = np.sqrt(an) * u[n] / r
    s, c = np.sin(th), np.cos(th)
    with np.errstate(divide='ignore', invalid='ignore'):
        Z2 = (p - q * c) / s
    raw = np.arctan2(Z2, q)
    idx = np.where(allowed)[0]; mid = idx[np.argmin(np.abs(idx - len(n) // 2))]
    lo = mid
    while lo - 1 >= 0 and allowed[lo - 1]: lo -= 1
    hi = mid
    while hi + 1 < len(n) and allowed[hi + 1]: hi += 1
    alpha = np.full(len(n), np.nan); alpha[lo] = raw[lo]
    for j in range(lo + 1, hi + 1):
        d = (raw[j] - alpha[j - 1] + th[j] + np.pi) % (2 * np.pi) - np.pi
        alpha[j] = alpha[j - 1] + d - th[j]
    return dict(n=n, u=u[n], mass=mass[n], alpha=alpha, Namp=r * s * (q ** 2 + Z2 ** 2), theta=th, lo=lo, hi=hi)


def orbit(ch):
    """orbit data at mu_F (Definition fkt-data, as in checks/verify_w1_turning_ends.py): tau, c, Maslov alpha as functions of the site."""
    N, mu, A, B = ch.N, ch.mu, ch.A, ch.B
    tl = ch.tstar(mu); tr = ch.tstar(mu, 'R') if ch.endR == 'T' else (N + 1) / N
    th = lambda t: np.arccos(np.clip((mu - B(t)) / (2 * A(t)), -1, 1))
    D = lambda t: 4 * A(t) ** 2 - (mu - B(t)) ** 2
    phi = np.linspace(0, np.pi, 400001); t = tl + (tr - tl) * (1 - np.cos(phi)) / 2; dt = (tr - tl) / 2 * np.sin(phi)
    with np.errstate(divide='ignore', invalid='ignore'):
        fw = dt / np.sqrt(np.abs(D(t)))
    fw[0] = 3 * fw[1] - 3 * fw[2] + fw[3]
    if ch.endR == 'T': fw[-1] = 3 * fw[-2] - 3 * fw[-3] + fw[-4]
    h = phi[1] - phi[0]
    cw = np.concatenate([[0], np.cumsum((fw[1:] + fw[:-1]) / 2 * h)]); fth = th(t) * dt
    cth = np.concatenate([[0], np.cumsum((fth[1:] + fth[:-1]) / 2 * h)])
    Ssp, Psp, T = CubicSpline(phi, N * cw), CubicSpline(phi, N * cth), N * cw[-1]
    thL = float(np.round(th(np.array([tl]))[0] / np.pi) * np.pi)
    bL = np.pi / 4 if thL == 0 else -np.pi / 4
    def data(sites):
        tt = sites / N; ph = np.arccos(np.clip(1 - 2 * (tt - tl) / (tr - tl), -1, 1))
        return Ssp(ph) / T, 1 / np.sqrt(D(tt)) / T, bL - Psp(ph) - thL * N * tl
    return tl, tr, data


def kernel(tau, c, al, I, J):
    return 0.5 * np.sqrt(c[I] * c[J]) * (-np.sin(al[I] - al[J]) / np.sin(np.pi * (tau[J] - tau[I]) / 2)
                                          + np.sin(al[I] + al[J]) / np.sin(np.pi * (tau[J] + tau[I]) / 2))


def wrap_pi(x):
    return (x + np.pi / 2) % np.pi - np.pi / 2


def sec0():
    print("[0] Airy facts and the Racah row-edge bound")
    mp.mp.dps = 25
    for x in [-5, -1, 0.5, 3, 6]:
        x = mp.mpf(x); z = mp.mpf(2) / 3 * (-x + 0j) ** mp.mpf(1.5)
        A, B = mp.airyai(x), mp.airybi(x); M = mp.sqrt(A ** 2 + B ** 2)
        u1 = mp.sqrt((-x + 0j) / 3) * mp.exp(1j * mp.pi / 6) * mp.hankel1(mp.mpf(1) / 3, z)
        u2 = mp.sqrt((-x + 0j) / 3) * mp.exp(-1j * mp.pi / 6) * mp.hankel2(mp.mpf(1) / 3, z)
        print(f"  x={float(x):5.1f} |u1|/M={float(abs(u1)/M):.12f} |u2|/M={float(abs(u2)/M):.3e}" + (f" |u2|/(2Ai)={float(abs(u2)/(2*A)):.12f} M/Ai={float(M/A):.2e}" if x > 0 else ""))
    for X in [1, 5, 12]:
        X = mp.mpf(X)
        qd = mp.quad(lambda s: mp.airyai(-s) ** 2, [-mp.inf, -10, 0, X])
        print(f"  int_(-inf)^{float(X):.0f} Ai(-s)^2 - (X Ai^2+Ai'^2) = {float(qd-(X*mp.airyai(-X)**2+mp.airyai(-X,1)**2)):.1e}")
    mx = 0
    for X in [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]:
        X = mp.mpf(X); G = 2 * mp.pi * (X * mp.airyai(-X) ** 2 + mp.airyai(-X, 1) ** 2) - 2 * mp.sqrt(X)
        mx = max(mx, abs((G + mp.cos(mp.mpf(4) / 3 * X ** 1.5) / (2 * X)) * X ** 2.5))
    print(f"  max_(1<=X<=144) X^(5/2)|G(X)+cos(4X^(3/2)/3)/(2X)| = {float(mx):.3f}")
    for L in [20, 100, 1000]:
        Lam = L * (L + 1); q = np.arange(0, L + 1, 2).astype(float)
        tp = lambda q: 0.25 * np.sqrt(np.clip((Lam - q * (q + 1)) * (Lam - (q + 1) * (q + 2)), 0, None)) * ((q + 2) <= L) * (q >= 0)
        viol = 0.5 * (Lam - q ** 2) + tp(q - 2) + tp(q) - (Lam - q ** 2 - 0.5)
        print(f"  rowedge L={L}: rows violating {q[viol>0].astype(int).tolist()}, excess/L {viol.max()/L:.4f}; max excess over q<=L-2: {viol[:-1].max():+.3f}")


def seca():
    print("[a] transport: per shell d in [2^-j,2^-j+1), j=2..8: max L d^1.5|phase err| ; max L d^1.5|N_i/N_m-1|")
    for name in MODELS:
        for N in NS:
            ch = Chain(name, N); outs = []
            for E in [ch.mu, ch.E[ch.nF + 2]]:
                ts = ch.tstar(E); P = pruefer(ch, E, tmax=ts + 0.3); t = P['n'] / N
                m = np.argmin(np.abs(t - (ts + 0.25))); th = P['theta']
                vt = np.zeros_like(th); vt[1:] = 0.5 * (th[1:] + th[:-1]); cs = np.cumsum(vt)
                js = np.arange(P['lo'] + 1, m); d = t[js] - ts
                err = P['alpha'][js] - P['alpha'][m] - (cs[m] - cs[js]); amp = P['Namp'][js] / P['Namp'][m] - 1
                e1 = [np.max(N * np.abs(err[s]) * d[s] ** 1.5) for s in [(d >= 2.0**-j) & (d < 2.0**(-j+1)) for j in range(2, 9)] if s.any()]
                e2 = [np.max(N * np.abs(amp[s]) * d[s] ** 1.5) for s in [(d >= 2.0**-j) & (d < 2.0**(-j+1)) for j in range(2, 9)] if s.any()]
                outs.append((max(e1), max(e2)))
            o = np.array(outs).max(0)
            print(f"  {name:9s} N={N:5d}: phase {o[0]:.3f}  amplitude {o[1]:.3f}")
    ch = Chain('trap', 800); E = ch.mu; h = 1e-7
    P0, P1, Pm = pruefer(ch, E, tmax=0.6), pruefer(ch, E + h, tmax=0.6), pruefer(ch, E - h, tmax=0.6); rel = 0
    for j in [P0['lo'] + 3, P0['lo'] + 20, 300, 400]:
        fd = (P1['alpha'][j] - Pm['alpha'][j]) / (2 * h); th, al, n = P0['theta'][j], P0['alpha'][j], P0['n'][j]
        w = 1 / (2 * np.sqrt(ch.a[n - 1] * ch.a[n - 2]) * np.sin(th))
        pred = P0['mass'][j] / P0['Namp'][j] + w * np.cos(al) * np.sin(al - th) / np.sin(th); rel = max(rel, abs(fd - pred) / abs(pred))
    print(f"  dE formula vs finite differences (trap, N=800, 4 sites): max relative difference {rel:.1e}")


def secb():
    print("[b] mass defect: Delta = sum_{i<=m}u^2/N_m - S_m(E) (E=mu_F, levels |k|<=3, t_m=t*+0.25,0.30); full 1/N^phi - T(E) at the levels")
    for name in MODELS:
        for N in NS:
            ch = Chain(name, N); out = []; full = []
            for k in [None, -3, -2, -1, 0, 1, 2, 3]:
                E = ch.mu if k is None else ch.E[ch.nF - 1 - k]
                ts = ch.tstar(E); P = pruefer(ch, E, tmax=ts + 0.32); t = P['n'] / N
                for dm in [0.25, 0.30]:
                    m = np.argmin(np.abs(t - (ts + dm))); out.append(P['mass'][m] / P['Namp'][m] - ch.travel(E, t[m]))
                if k is not None:
                    Q = pruefer(ch, E, vec=ch.V[:, ch.nF - 1 - k])
                    full.append(1 / Q['Namp'][np.argmin(np.abs(Q['n'] - N // 2))] - ch.full_travel(E))
            print(f"  {name:9s} N={N:5d} L^(2/3)={N**(2/3):6.1f}: Delta in [{min(out):+.3f},{max(out):+.3f}]  max|full| {max(np.abs(full)):.3f}")


def secc():
    print("[c] dictionary: N(gamma_L-beta_L) mean/spread; N^2 max|P-K| with gamma_L and with the exact Pruefer phase (delta=0.1, kappa=0.2);"
          " shells max N d^1.5|eigvec err| (|k|<=3); max_k ||1_B(phi-approx)|| for delta=0.01")
    for name in MODELS:
        for N in NS:
            ch = Chain(name, N); tl, tr, data = orbit(ch)
            P = pruefer(ch, ch.mu, tmax=(tr - 0.02) if ch.endR == 'T' else None)
            alP = np.full(N + 1, np.nan); alP[P['n']] = P['alpha']
            sites = np.arange(1, N + 1); t = sites / N
            s = sites[(t >= tl + 0.1) & (t <= (tr - 0.1 if ch.endR == 'T' else 1)) & ~np.isnan(alP[np.minimum(sites, N)])]
            tau, c, al = data(s.astype(float)); off = N * wrap_pi(alP[s] - al)
            I, J = np.triu_indices(len(s), 1); keep = (s[J] - s[I]) >= 0.2 * N; I, J = I[keep], J[keep]
            Vs = ch.V[s - 1, :ch.nF]; Pv = (Vs @ Vs.T)[I, J]
            eg = N ** 2 * np.max(np.abs(Pv - kernel(tau, c, al + off.mean() / N, I, J)))
            ep = N ** 2 * np.max(np.abs(Pv - kernel(tau, c, alP[s], I, J)))
            sa = sites[(t - tl >= 2.0 ** -8) & ((tr - t >= 0.05) if ch.endR == 'T' else (t < 1)) & ~np.isnan(alP[np.minimum(sites, N)])]
            ta, ca, _ = data(sa.astype(float)); d = sa / N - tl; sh = 0; nb = 0
            for k in range(-3, 4):
                phi = ch.V[sa - 1, ch.nF - 1 - k]; app = np.cos(alP[sa] - np.pi * (k + 0.5) * ta)
                sg = np.sign(phi @ (np.sqrt(2 * ca) * app)); e = sg * phi / np.sqrt(2 * ca) - app
                sh = max(sh, np.max(N * d ** 1.5 * np.abs(e))); B = d >= 0.01
                nb = max(nb, np.linalg.norm(sg * phi[B] - np.sqrt(2 * ca[B]) * app[B]))
            print(f"  {name:9s} N={N:5d}: N(gamma-beta) {off.mean():+.3f} (spread {np.ptp(off):.2f}) | K^gamma {eg:.2f}, Pruefer {ep:.2f} | shells {sh:.2f} | bulk norm {nb:.4f}")


def secd():
    print("[d] Airy form of the physical solution: L max|r'|/M on the allowed corridor and on the forbidden side up to X0+1; max |r'|/Ai there")
    for name in MODELS:
        for N in NS:
            ch = Chain(name, N); E = ch.mu; L = N; ts = ch.tstar(E)
            sgn = -1.0 if ch.B(ts) > E else 1.0; Bp = lambda t: sgn * ch.B(t); Ep = sgn * E
            nmax = int((ts + 0.12) * N); u = np.zeros(N + 2); u[1] = 1.0
            for n in range(1, nmax):
                am1 = ch.a[n - 2] if n >= 2 else 0.0
                u[n + 1] = ((E - ch.b[n - 1]) * u[n] - am1 * u[n - 1]) / ch.a[n - 1]
                if abs(u[n + 1]) > 1e100: u[:n + 2] *= 1e-100
            n = np.arange(1, nmax + 1); v = u[n] * sgn ** n; t = n / N
            X0 = (0.75 * np.log(L)) ** (2 / 3); sel = np.abs(t - ts) <= 0.1; zeta = np.zeros(len(n)); Db = ch.Dbar(E)(t)
            for i in np.where(sel)[0]:
                if t[i] >= ts:
                    I, _ = quad(lambda s: 2 * s * np.arccos(np.clip((Ep - Bp(ts + s * s)) / (2 * ch.Abar(ts + s * s)), -1, 1)), 0, np.sqrt(t[i] - ts), epsabs=1e-14, epsrel=1e-13)
                    zeta[i] = (1.5 * I) ** (2 / 3)
                else:
                    I, _ = quad(lambda s: 2 * s * np.arccosh(np.maximum((Ep - Bp(ts - s * s)) / (2 * ch.Abar(ts - s * s)), 1)), 0, np.sqrt(ts - t[i]), epsabs=1e-14, epsrel=1e-13)
                    zeta[i] = -(1.5 * I) ** (2 / 3)
            x = -L ** (2 / 3) * zeta
            with np.errstate(divide='ignore', invalid='ignore'):
                g = (4 * np.abs(zeta) / np.abs(Db)) ** 0.25
            Ai, _, Bi, _ = airy(x); M = np.sqrt(Ai ** 2 + Bi ** 2)
            al = sel & (x < 0); fo = sel & (x >= 0) & (x <= X0 + 1)
            kap = np.sum(v[al] * g[al] * Ai[al]) / np.sum((g[al] * Ai[al]) ** 2)
            with np.errstate(divide='ignore', invalid='ignore'):
                r = v / (kap * g) - Ai
            print(f"  {name:9s} N={N:5d}: allowed {L*np.max(np.abs(r[al])/M[al]):.3f}, forbidden {L*np.max(np.abs(r[fo])/M[fo]):.3f}; |r'|/Ai {np.max(np.abs(r[fo])/Ai[fo]):.1e} (M/Ai up to {np.max(M[fo]/Ai[fo]):.0e})")


def sece():
    print("[e] corridor (K=4,8): max_corr W^2/(N L^1/3), max u^2/(N L^1/3) on corridor+forbidden, (corridor+forbidden mass)/(N L^2/3)")
    for name in MODELS:
        for N in NS:
            ch = Chain(name, N); L = N; res = []
            for K in [4.0, 8.0]:
                for E in [ch.mu, ch.E[ch.nF + 2]]:
                    ts = ch.tstar(E); P = pruefer(ch, E, tmax=ts + 0.3); n = P['n']; t = n / N
                    m = np.argmin(np.abs(t - (ts + 0.25))); Nu = P['Namp'][m]
                    sgn = -1.0 if ch.B(ts) > E else 1.0; u = P['u'] * sgn ** n
                    corr = np.where(np.abs(t - ts) <= K * L ** (-2 / 3))[0]; n0 = corr[-1]
                    D = ch.a[n - 1][:-1] * (u[1:] - u[:-1]); W = np.abs(u[1:]) + L ** (1 / 3) * np.abs(D)
                    res.append((np.max(W[corr[0]:n0 + 1]) ** 2 / (Nu * L ** (1 / 3)), np.max(u[:n0 + 1] ** 2) / (Nu * L ** (1 / 3)), P['mass'][n0] / (Nu * L ** (2 / 3))))
            r = np.array(res).max(0)
            print(f"  {name:9s} N={N:5d}: W^2 {r[0]:.2f}  u^2 {r[1]:.3f}  mass {r[2]:.3f}")


if __name__ == '__main__':
    for f in [sec0, seca, secb, secc, secd, sece]:
        f()
