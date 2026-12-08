#!/usr/bin/env python3
"""Generic symbolic reconstruction of the PR106 cubic Heun normal form.

This deterministic checker starts from the exact centered squared-spin Heun
recurrence and proves the recorded q1 and q2 normal-form polynomials on the
generic active filling surface.  No finite-spectrum fit or parameter
interpolation is used.

Write

    alpha^2 + beta^2 + Delta = 1,   delta = sqrt(Delta) > 0,

and expand the exact finite Heun in e=L^-1,

    J = J0 + e J1 + e^2 J2 + ...

at fixed inward corner index.  After the hyperbolic boost, the k=1/2 positive
discrete series is realized in the K1' spectral variable z by

    K1' = z,
    K0' + K2' = (z+i/2) T_+,
    K0' - K2' = (z-i/2) T_-,
    (T_s psi)(z) = psi(z+i s).

Shift zero is the resonant multiplication part.  With J0=-2 K1', solve

    [G1,J0] = J1 - q1(J0)

and extract q2 as the shift-zero coefficient of

    J2 + 1/2 [J1 + q1(J0), G1].

All identities are checked exactly in the quotient by
alpha^2+beta^2+delta^2-1.  The active assumptions alpha,beta,delta>0 make
the displayed rational denominators nonzero on the compact interior family.
"""

from __future__ import annotations

import sympy as sp


e, k, z, xi = sp.symbols("e k z xi")
alpha, beta, delta = sp.symbols(
    "alpha beta delta", positive=True, real=True
)
I = sp.I
REL = beta**2 + alpha**2 + delta**2 - 1


def reduce_rel(expr):
    """Reduce a rational identity modulo alpha^2+beta^2+delta^2-1.

    Equality is tested after clearing the current rational denominator and
    reducing its numerator as a polynomial in beta.  Denominators appearing
    below are nonzero on the active interior alpha,beta,delta>0.
    """
    numerator, denominator = sp.fraction(sp.together(expr))
    remainder = sp.rem(
        sp.Poly(sp.expand(numerator), beta),
        sp.Poly(REL, beta),
    ).as_expr()
    return sp.cancel(remainder / denominator)


def op_add(a, b):
    out = {}
    for shift in set(a) | set(b):
        value = reduce_rel(a.get(shift, 0) + b.get(shift, 0))
        if value != 0:
            out[shift] = value
    return out


def op_scale(a, scalar):
    out = {}
    for shift, coeff in a.items():
        value = reduce_rel(scalar * coeff)
        if value != 0:
            out[shift] = value
    return out


def op_mul(a, b):
    raw = {}
    for s, ac in a.items():
        for t, bc in b.items():
            term = ac * bc.subs(z, z + I * s)
            raw[s + t] = raw.get(s + t, 0) + term
    out = {}
    for shift, value in raw.items():
        value = reduce_rel(value)
        if value != 0:
            out[shift] = value
    return out


def op_power(a, n):
    out = {0: sp.Integer(1)}
    for _ in range(n):
        out = op_mul(out, a)
    return out


def op_poly(expr, operator):
    polynomial = sp.Poly(sp.expand(expr), k)
    out = {}
    for (degree,), coeff in polynomial.terms():
        out = op_add(
            out,
            op_scale(op_power(operator, degree), coeff),
        )
    return out


def shift_zero_product(a, b):
    terms = []
    for shift, ac in a.items():
        if -shift in b:
            terms.append(ac * b[-shift].subs(z, z + I * shift))
    return sp.Add(*terms)


# Spectral-shift realization of the boosted k=1/2 su(1,1) algebra.
B = {0: z}
A_PLUS = {1: z + I / 2}
A_MINUS = {-1: z - I / 2}
K0_PRIME = op_scale(
    op_add(A_PLUS, A_MINUS),
    sp.Rational(1, 2),
)
K2_PRIME = op_scale(
    op_add(A_PLUS, op_scale(A_MINUS, -1)),
    sp.Rational(1, 2),
)


def series_division(numerator, denominator, count):
    out = []
    for n in range(count):
        rhs = numerator[n] if n < len(numerator) else 0
        for j in range(1, n + 1):
            rhs -= denominator[j] * out[n - j]
        out.append(sp.cancel(rhs / denominator[0]))
    return out


def series_product(a, b, count):
    return [
        sp.expand(
            sum(
                (a[j] if j < len(a) else 0)
                * (b[n - j] if n - j < len(b) else 0)
                for j in range(n + 1)
            )
        )
        for n in range(count)
    ]


def exact_corner_series():
    """Return the exact recurrence coefficients F_j(k), G_j(k), j=0,1,2."""
    L = 1 / e
    Q = alpha / e
    R = beta / e
    n = k - sp.Rational(1, 2)
    q = Q - 2 * n
    Lambda = L * (L + 1)

    mu_q = Q**2 + 2 * Q + 2
    mu_r = R**2 + 2 * R + 2

    # Regularized exact normalization:
    # e^2( Lambda-mu_q-mu_r )
    # = delta^2 + (1-2 alpha-2 beta)e - 4e^2.
    mu_q_n = sp.expand(e**2 * mu_q)
    mu_r_n = sp.expand(e**2 * mu_r)
    delta_w_n = (
        delta**2
        + (1 - 2 * alpha - 2 * beta) * e
        - 4 * e**2
    )
    omega_n = 4 * sp.sqrt(mu_q_n * mu_r_n * delta_w_n)

    # The n -> n+1 Heun link uses the Y-link at q-2.
    site = q - 2
    a1_n = sp.expand(
        e**2 * (Lambda - site * (site + 1))
    )
    a2_n = sp.expand(
        e**2 * (Lambda - (site + 1) * (site + 2))
    )
    hopping_n = sp.Rational(1, 4) * sp.sqrt(a1_n * a2_n)

    # In the active region 0<alpha<1, so |alpha^2-1|=1-alpha^2.
    hopping_series = sp.series(hopping_n, e, 0, 3).removeO()
    hopping_series = sp.expand(
        hopping_series.xreplace(
            {sp.Abs(alpha**2 - 1): 1 - alpha**2}
        )
    )
    omega_series = sp.series(omega_n, e, 0, 3).removeO().expand()

    hopping_coeff = [
        sp.factor(hopping_series.coeff(e, j))
        for j in range(3)
    ]
    omega_coeff = [
        sp.factor(omega_series.coeff(e, j))
        for j in range(3)
    ]

    link_numerator = sp.expand(
        e
        * (
            (q**2 - mu_q)
            + ((q - 2) ** 2 - mu_q)
        )
    )
    link_num_coeff = [
        sp.expand(link_numerator.coeff(e, j))
        for j in range(3)
    ]
    link_product = series_product(
        link_num_coeff, hopping_coeff, 3
    )
    upper_coeff = series_division(
        link_product, omega_coeff, 3
    )

    y_diag = sp.Rational(1, 2) * (Lambda - q**2)
    first_diag = sp.expand(e * (q**2 - mu_q))
    second_diag = sp.expand(e**2 * (y_diag - mu_r))
    first_coeff = [
        sp.expand(first_diag.coeff(e, j))
        for j in range(3)
    ]
    second_coeff = [
        sp.expand(second_diag.coeff(e, j))
        for j in range(3)
    ]
    diag_product = [
        2 * item
        for item in series_product(first_coeff, second_coeff, 3)
    ]
    diag_coeff = series_division(
        diag_product, omega_coeff, 3
    )

    F = []
    G = []
    for j in range(3):
        f_j = reduce_rel(
            upper_coeff[j] / (k + sp.Rational(1, 2))
        )
        g_j = reduce_rel(diag_coeff[j])
        assert sp.Poly(sp.together(f_j).as_numer_denom()[0], k).degree() <= j
        assert sp.Poly(sp.together(g_j).as_numer_denom()[0], k).degree() <= j + 1
        F.append(f_j)
        G.append(g_j)
    return F, G


def boosted_generators():
    # Inverse hyperbolic boost after using beta^2=1-alpha^2-delta^2.
    c = (1 - alpha**2) / (2 * beta * delta)
    m = (1 - alpha**2 - 2 * delta**2) / (1 - alpha**2)

    K0 = op_scale(
        op_add(K0_PRIME, op_scale(B, m)),
        c,
    )
    K1 = op_scale(
        op_add(B, op_scale(K0_PRIME, m)),
        c,
    )
    K_plus = op_add(K1, op_scale(K2_PRIME, I))
    K_minus = op_add(K1, op_scale(K2_PRIME, -I))
    return K0, K_plus, K_minus


def build_j(f_j, g_j, K0, K_plus, K_minus):
    f_op = op_poly(f_j, K0)
    g_op = op_poly(g_j, K0)
    return op_add(
        op_add(op_mul(K_plus, f_op), op_mul(f_op, K_minus)),
        g_op,
    )


def recorded_q1():
    a0 = (
        delta**2
        + alpha**2 * beta**2
        - 2 * delta**4
    ) / (4 * alpha * beta * delta**3)
    a2 = (
        delta**2
        - 2 * delta**4
        - 3 * alpha**2 * beta**2
    ) / (4 * alpha * beta * delta**3)
    return a0 + a2 * xi**2


def recorded_q2():
    Delta = delta**2
    u = alpha + beta
    v = alpha * beta

    c0 = (
        4 * Delta**3 * u
        + 4 * Delta**2 * u * v
        - 2 * Delta**2 * u
        + 2 * Delta * u * v**2
        + 2 * Delta * u * v
        - Delta * v
        + 6 * u * v**3
        - 3 * v**3
    ) / (8 * v**2 * delta**5)

    c1 = (
        8 * Delta**4
        - 8 * Delta**3
        + 8 * Delta**2 * v**2
        + Delta**2
        + 6 * Delta * v**2
        + 19 * v**4
    ) / (16 * v**2 * Delta**3)

    c2 = (
        4 * Delta**3 * u
        + 4 * Delta**2 * u * v
        - 2 * Delta**2 * u
        - 6 * Delta * u * v**2
        + 2 * Delta * u * v
        - Delta * v
        - 18 * u * v**3
        + 9 * v**3
    ) / (8 * v**2 * delta**5)

    c3 = (
        16 * Delta**2 * v**2
        - Delta**2
        - 2 * Delta * v**2
        - 17 * v**4
    ) / (16 * v**2 * Delta**3)

    return c0 + c1 * xi + c2 * xi**2 + c3 * xi**3


def main() -> int:
    F, G = exact_corner_series()
    print("symbolic_exact_centered_heun_series=PASS")

    K0, K_plus, K_minus = boosted_generators()

    J0 = build_j(F[0], G[0], K0, K_plus, K_minus)
    assert set(J0) == {0}
    assert reduce_rel(J0[0] + 2 * z) == 0
    print("symbolic_boosted_principal_J0_minus_2K1=PASS")

    J1 = build_j(F[1], G[1], K0, K_plus, K_minus)
    q1_z = J1[0]
    assert reduce_rel(
        q1_z - recorded_q1().subs(xi, -2 * z)
    ) == 0
    print("symbolic_first_resonant_q1=PASS")

    # Solve [G1,-2z]=J1-q1.  For a shift-s coefficient,
    # [g_s T_s,-2z]=-2 i s g_s T_s.
    G1 = {
        shift: sp.cancel(coeff / (-2 * I * shift))
        for shift, coeff in J1.items()
        if shift != 0
    }
    for shift, coeff in J1.items():
        if shift == 0:
            continue
        assert reduce_rel(
            -2 * I * shift * G1[shift] - coeff
        ) == 0
    print("symbolic_first_homological_generator=PASS")

    # Only the resonant part of J2 is needed.  Avoid constructing irrelevant
    # nonzero shifts at this order.
    F2_op = op_poly(F[2], K0)
    G2_op = op_poly(G[2], K0)
    J2_zero = reduce_rel(
        shift_zero_product(K_plus, F2_op)
        + shift_zero_product(F2_op, K_minus)
        + G2_op.get(0, 0)
    )

    # The shift-zero part of [J1+q1,G1] is the same as that of [J1,G1]
    # because q1 has shift zero and G1 has no shift-zero component.
    comm_zero = reduce_rel(
        shift_zero_product(J1, G1)
        - shift_zero_product(G1, J1)
    )
    q2_z = sp.together(
        J2_zero + sp.Rational(1, 2) * comm_zero
    )

    q2_expected = recorded_q2().subs(xi, -2 * z)
    assert reduce_rel(q2_z - q2_expected) == 0
    print("symbolic_second_resonant_q2=PASS")
    print("symbolic_recorded_cubic_q2_identity=PASS")

    # The recorded answer is manifestly self-dual in
    # Delta, u=alpha+beta and v=alpha beta.
    swapped = recorded_q2().xreplace(
        {alpha: beta, beta: alpha}
    )
    assert sp.simplify(recorded_q2() - swapped) == 0
    print("symbolic_q2_cut_exchange_self_duality=PASS")

    # Natural midpoint variables remove the apparent parity mixing caused by
    # expanding at fixed Q/L,R/L in powers of 1/L.  Put
    #
    #   a=(Q+1)/(L+1/2), b=(R+1)/(L+1/2), s=(L+1/2)^-1.
    #
    # At fixed a,b,
    #   alpha = a + s(a/2-1) + O(s^2),
    #   beta  = b + s(b/2-1) + O(s^2),
    #   1/L   = s + s^2/2 + O(s^3).
    #
    # The surface derivatives below include the induced delta drift from
    # alpha^2+beta^2+delta^2=1.
    q1_expr = recorded_q1()
    q2_expr = recorded_q2()
    d_alpha = (
        sp.diff(q1_expr, alpha)
        - alpha / delta * sp.diff(q1_expr, delta)
    )
    d_beta = (
        sp.diff(q1_expr, beta)
        - beta / delta * sp.diff(q1_expr, delta)
    )
    q2_midpoint = (
        q2_expr
        + sp.Rational(1, 2) * q1_expr
        + (alpha / 2 - 1) * d_alpha
        + (beta / 2 - 1) * d_beta
    )
    q2_odd = sp.expand(
        (q2_expr - q2_expr.xreplace({xi: -xi})) / 2
    )
    assert reduce_rel(q2_midpoint - q2_odd) == 0
    assert reduce_rel(
        (q2_midpoint + q2_midpoint.xreplace({xi: -xi})) / 2
    ) == 0
    print("symbolic_midpoint_coordinate_q2_is_odd=PASS")
    print("symbolic_L_coordinate_even_q2_terms_are_coordinate_drift=PASS")

    print("quotient_relation=alpha^2+beta^2+Delta-1")
    print("scope=GENERIC_ACTIVE_FORMAL_ALGEBRA")
    print("RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
