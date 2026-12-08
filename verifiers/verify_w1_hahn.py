"""verify_w1_hahn.py -- numerical evidence for prop:bisp(ii) (a research note).

The Hahn chain a_n = sqrt(B(n)D(n+1))/N^2, b_n = (B(n)+D(n))/N^2, B(x)=(x+al+1)(N-x), D(x)=x(N+be+1-x), is in the global
class with two turning ends.  Checks: [1] the far-zone margin mu - b_n - a_n - a_{n-1} > 0 on t <= t_- - delta_0 and mirror;
[2] the variance of a prefix cut against Result res:constants, [log LF + 1 + gamma_E]/(2 pi^2), LF = (4/pi) sin q_F sin(pi tau_c) v_F L T_orb,
with the leading-order D_mu = mu(4t(1-t) - mu): residual small and decreasing in N.  Negative control: LF with T_orb
doubled (the scale of an orbit traversed twice) fails by log 2/(2 pi^2).
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.integrate import quad

G = np.euler_gamma
fails = 0


def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    fails += (not ok)


def hahn(N, al, be):
    x = np.arange(0, N + 1.0)
    B = (x + al + 1) * (N - x)
    D = x * (N + be + 1 - x)
    return (B + D) / N**2, np.sqrt(B[:-1] * D[1:]) / N**2


def predict(N, mu, n0, wrong=False):
    Dm = lambda t: mu * (4 * t * (1 - t) - mu)
    tm = (1 - np.sqrt(1 - mu)) / 2
    tp = 1 - tm
    T = quad(lambda t: 1 / np.sqrt(Dm(t)), tm, tp, limit=400)[0]
    xc = (n0 - 0.5) / N
    tc = quad(lambda t: 1 / np.sqrt(Dm(t)), tm, xc, limit=400)[0] / T
    v = np.sqrt(Dm(xc))
    sq = v / (2 * xc * (1 - xc))
    if wrong:
        T = 2 * T
    LF = 4 / np.pi * sq * np.sin(np.pi * tc) * v * N * T
    return (np.log(LF) + 1 + G) / (2 * np.pi**2)


for al, be in [(0, 0), (1, 2), (-0.5, 3)]:
    res, wrong, margins = [], [], []
    for N in [400, 800, 1600, 3200]:
        d, o = hahn(N, al, be)
        w, U = eigh_tridiagonal(d, o)
        nF = int(0.3 * (N + 1))
        mu = (w[nF - 1] + w[nF]) / 2
        P = U[:, :nF] @ U[:, :nF].T
        # [1] far-zone margin, delta_0 = 0.02
        tm = (1 - np.sqrt(1 - mu)) / 2
        t = np.arange(N + 1) / N
        a_left = np.concatenate([[0.0], o])
        a_right = np.concatenate([o, [0.0]])
        marg = mu - d - a_left - a_right
        far = (t <= tm - 0.02) | (t >= 1 - tm + 0.02)
        margins.append(marg[far].min())
        r = []
        for f in [0.35, 0.5, 0.62]:
            n0 = int(f * (N + 1))
            ev = np.linalg.eigvalsh(P[:n0, :n0])
            var = np.sum(ev * (1 - ev))
            r.append(var - predict(N, mu, n0))
            if f == 0.5:
                wrong.append(var - predict(N, mu, n0, wrong=True))
        res.append(max(abs(x) for x in r))
    print("  Hahn (%g,%g): max |residual| at N=400..3200: %s; min far-zone margin %s" %
          (al, be, ", ".join("%.1e" % x for x in res), ", ".join("%.3f" % m for m in margins)))
    check(min(margins) > 0.01, "[1] Hahn (%g,%g): far-zone margin of (O) positive" % (al, be))
    check(res[-1] < 1e-3 and res[-1] < res[0], "[2] Hahn (%g,%g): variance matches res:constants, residual < 1e-3 at N=3200 and below N=400" % (al, be))
    check(min(abs(x) for x in wrong) > 1e-2, "[3] Hahn (%g,%g): negative control (orbit time doubled) fails by > 1e-2" % (al, be))

print("RESULT:", "ALL PASS" if fails == 0 else "%d FAIL" % fails)
