"""Verifier for lem:turnmass (a research note): the mass of a solution through a simple turn,
sum_{i<=m} u_i^2 = N_u [h^{-1} int dt/sqrt(Dbar) + O(1)], by the discrete virial identity of part (d).

[1] exact identity J_i - J_{i-1} = c_i u_i^2 + (1/2) Delta^2 R_{i-1} u_i D_{i-1} for generic sequences (sympy);
[2] c_i = h [ (1/2) D0^{1/2} (D0^{1/2} q / a)' + O(h) ] and Delta^2 R = O(h^2) for smooth data (sympy series);
[3] numerics: (sum u^2 - N_m L I_m)/N_m stays O(1) for L = 1000..64000 on a chain with a band-bottom turn;
    negative control: dropping the corridor part of the integral (t in [t_*, t_*+h^{2/3}]) leaves an error ~ L^{2/3} (the corridor carries ~ L h^{1/3} of the integral).
"""
import numpy as np, sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

print("[1] exact discrete virial identity")
E, u, Dm = sp.symbols('E u Dm')
a = {k: sp.Symbol(f'a{k}', positive=True) for k in range(-3, 3)}
b = {k: sp.Symbol(f'b{k}') for k in range(-3, 3)}
q = {k: sp.Symbol(f'q{k}') for k in range(-3, 3)}
v = lambda k: E - b[k] - a[k] - a[k-1]
R = lambda k: (E - b[k]) / a[k] * q[k]
C = lambda k: -sp.Rational(1, 2) * (R(k) - R(k-1))
G = lambda k: a[k]*C(k) - a[k-1]*q[k] + a[k]**2/a[k+1]*q[k+1]
Di = Dm + v(0)*u; up = u + Di/a[0]; um = u - Dm/a[-1]
Ec = lambda k, uk, ukp: a[k]*ukp**2 + a[k-1]*uk**2 - (E - b[k])*ukp*uk
J0 = q[0]*Ec(0, u, up) + C(0)*u*Di + G(0)*u**2
Jm = q[-1]*Ec(-1, um, u) + C(-1)*um*Dm + G(-1)*um**2
P = sp.Poly(sp.expand(J0 - Jm), u, Dm)
r1 = sp.simplify(P.coeff_monomial(Dm**2))
r2 = sp.simplify(P.coeff_monomial(u*Dm) - sp.Rational(1, 2)*(R(0) - 2*R(-1) + R(-2)))
r3 = sp.simplify(P.coeff_monomial(u**2) - (C(0)*v(0) + G(0) - G(-1) + q[-1]*v(-1) - a[-1]/a[0]*q[0]*v(0)))
print("  D^2 coefficient:", r1, "| uD coefficient - Delta^2R/2:", r2, "| u^2 coefficient - c_i:", r3)
assert r1 == 0 and r2 == 0 and r3 == 0

print("[2] O(h) expansion of c_i and Delta^2 R")
h, t = sp.symbols('h t'); N = 4
A = sp.symbols('A0:%d' % N); B = sp.symbols('B0:%d' % N); Q = sp.symbols('Q0:%d' % N)
f = lambda c, k: sum(c[n]*(k*h)**n/sp.factorial(n) for n in range(N))
aa = lambda k: f(A, k); bb = lambda k: f(B, k); qq = lambda k: f(Q, k)
vv = lambda k: E - bb(k) - aa(k) - aa(k-1)
RR = lambda k: (E - bb(k))/aa(k)*qq(k)
CC = lambda k: -sp.Rational(1, 2)*(RR(k) - RR(k-1))
GG = lambda k: aa(k)*CC(k) - aa(k-1)*qq(k) + aa(k)**2/aa(k+1)*qq(k+1)
cu2 = CC(0)*vv(0) + GG(0) - GG(-1) + qq(-1)*vv(-1) - aa(-1)/aa(0)*qq(0)*vv(0)
ser = sp.series(cu2, h, 0, 2).removeO()
at, bt, qt = [sp.Function(n)(t) for n in 'abq']
v0 = E - bt - 2*at; D0 = -v0*(4*at + v0)
tg = (sp.sqrt(D0)/2*sp.diff(sp.sqrt(D0)*qt/at, t)).doit()
tg = tg.subs({sp.diff(at, t): A[1], sp.diff(bt, t): B[1], sp.diff(qt, t): Q[1]}).subs({at: A[0], bt: B[0], qt: Q[0]})
s0 = sp.simplify(ser.coeff(h, 0)); s1 = sp.simplify(ser.coeff(h, 1) - tg)
d2R = sp.simplify(sp.series(sp.Rational(1, 2)*(RR(0) - 2*RR(-1) + RR(-2)), h, 0, 2).removeO())
print("  h^0 coefficient:", s0, "| h^1 coefficient - target:", s1, "| Delta^2 R through O(h):", d2R)
assert s0 == 0 and s1 == 0 and d2R == 0

print("[3] mass through a band-bottom turn: (sum u^2 - N_m L I)/N_m, and the corridor-dropped control")
Af = lambda t: 1 + 0.3*t + 0.1*np.sin(3*t)
Bf = lambda t: 3 - 4*t + 0.2*t*t
En = 0.0
rows = []
for L in [1000, 4000, 16000, 64000]:
    hh = 1/L; m = int(0.8*L)
    i = np.arange(0, m + 3); a_ = Af(i*hh); b_ = Bf(i*hh)
    uu = np.zeros(m + 3); uu[1] = 1.0
    for k in range(1, m + 2):
        uu[k+1] = ((En - b_[k])*uu[k] - a_[k-1]*uu[k-1])/a_[k]
        if abs(uu[k+1]) > 1e150:
            uu /= 1e150
    Dbar = lambda s: 4*Af(s)*Af(s - hh) - (En - Bf(s))**2
    ts = brentq(Dbar, 0.05, 0.5)
    I = quad(lambda s: 1/np.sqrt(Dbar(s)), ts, m*hh, limit=400, points=[ts + 1e-6])[0]
    Ic = I - quad(lambda s: 1/np.sqrt(Dbar(s)), ts, ts + hh**(2/3), limit=200)[0]
    Em = a_[m-1]*(uu[m]**2 - uu[m+1]*uu[m-1])
    cth = (En - b_[m])/(2*np.sqrt(a_[m]*a_[m-1])); Nm = Em/np.sqrt(1 - cth**2)
    S = np.sum(uu[:m+1]**2)
    e1 = (S - Nm*L*I)/Nm; e2 = (S - Nm*L*Ic)/Nm
    rows.append((L, e1, e2))
    print(f"  L={L:6d}  sharp error/N = {e1:+.4f}   corridor dropped: error/N = {e2:+.2f}  (/L^(2/3) = {e2/L**(2/3):.3f})")
assert max(abs(r[1]) for r in rows) < 1.0
assert rows[-1][2] > 4*rows[0][2] > 0
print("all checks passed")
