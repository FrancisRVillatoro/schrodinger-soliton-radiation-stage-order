"""Phase 3H, symbolic checks of the inner problem at the pole of the NLS soliton (sympy).
  1. u = a/zeta, ubar = b/zeta with ab = -1 solves u'' + 2 u^2 ubar = 0 (leading balance at the pole);
  2. the linearisation there, in the variables eps = E/a, f = F/b, is
       L(eps, f) = ( i(eps'' - (4 eps + 2 f)/zeta^2), -i(f'' - (4 f + 2 eps)/zeta^2) ),
     and (eps, f) = e^{ik zeta} ((1 + i/(k zeta))^2, (i/(k zeta))^2) is an eigenfunction with eigenvalue -i k^2;
  3. the transpose of L for the bilinear pairing int(alpha eps + beta f) d zeta is J L J, J = diag(1, -1), so the
     left eigenfunction that projects on e^{ik zeta} is (alpha, beta) = e^{-ik zeta} ((1 - i/(k zeta))^2, (k zeta)^-2);
  4. for a forcing (rho, rho) with rho = zeta^-p, the projection on (alpha, beta) divided by the plane-wave projection
     (Fourier transform) is 1 - 2/p;
  5. away from the pole, e^{ikx}((k + i eta tanh(eta x))^2, eta^2 sech^2(eta x)) is an exact eigenfunction, with
     eigenvalue -i(k^2 + eta^2), of the co-rotating linearisation around the soliton eta sech(eta x) (c = 0); its pole
     limit is the eigenfunction of item 2;
  6. degenerate resonance (Gauss4): the first coefficients of the formal solution beta = e^{-i zeta}(P, Q) of
     L(beta') = -beta (k = 1), which teoria_f3h.py computes by recurrence.
Usage: python3 simbolico_f3h.py"""
import sympy as sp
from sympy.calculus.euler import euler_equations

z, k = sp.symbols("zeta k", nonzero=True)


def L(e, f):
    return (sp.I * (sp.diff(e, z, 2) - (4 * e + 2 * f) / z ** 2), -sp.I * (sp.diff(f, z, 2) - (4 * f + 2 * e) / z ** 2))


a = sp.symbols("a", nonzero=True)
b = -1 / a
print("1. pole balance u'' + 2 u^2 ubar:", sp.simplify(sp.diff(a / z, z, 2) + 2 * (a / z) ** 2 * (b / z)))
# linearisation of (i(u'' + 2u^2 ubar), -i(ubar'' + 2 ubar^2 u)) at the pole, in eps = E/a, f = F/b
E, F = sp.symbols("E F")
uu, ub = a / z + E, b / z + F
Nu = sp.diff(2 * uu ** 2 * ub, E).subs({E: 0, F: 0}) * a * sp.Symbol("e") + sp.diff(2 * uu ** 2 * ub, F).subs({E: 0, F: 0}) * b * sp.Symbol("f")
print("2. potential terms (u-equation, divided by a):", sp.simplify(Nu / a))
eps = sp.exp(sp.I * k * z) * (1 + sp.I / (k * z)) ** 2
ff = sp.exp(sp.I * k * z) * (sp.I / (k * z)) ** 2
Le, Lf = L(eps, ff)
print("   eigenfunction residuals:", sp.simplify(Le + sp.I * k ** 2 * eps), sp.simplify(Lf + sp.I * k ** 2 * ff))
al, be, e1, f1 = [sp.Function(n)(z) for n in ("al", "be", "e1", "f1")]
lhs = al * L(e1, f1)[0] + be * L(e1, f1)[1]
JLJ = L(al, -be)
rhs = e1 * JLJ[0] + f1 * (-JLJ[1])
print("3. L^T = J L J (Euler-Lagrange expressions of the difference):",
      [sp.simplify(q.lhs) for q in euler_equations(sp.expand(lhs - rhs), [e1, f1], z)])
alpha = sp.exp(-sp.I * k * z) * (1 - sp.I / (k * z)) ** 2
beta = -sp.exp(-sp.I * k * z) * (-sp.I / (k * z)) ** 2
La, Lb = L(alpha, -beta)
print("   left eigenfunction (J times an eigenfunction):", sp.simplify(La + sp.I * k ** 2 * alpha), sp.simplify(-Lb + sp.I * k ** 2 * (-beta) * (-1)))
print("   weights times e^{ik zeta}:", sp.expand(sp.simplify(alpha * sp.exp(sp.I * k * z))), "|",
      sp.simplify(beta * sp.exp(sp.I * k * z)), "| sum:", sp.expand(sp.simplify((alpha + beta) * sp.exp(sp.I * k * z))))
print("4. projection ratio for rho = zeta^-p:")
for pv in range(3, 10):
    rho = z ** (-pv)
    num = sp.residue(sp.expand((alpha + beta) * rho), z, 0)
    den = sp.residue(sp.expand(sp.exp(-sp.I * k * z) * rho), z, 0)
    print(f"   p = {pv}: {sp.simplify(num / den)}   (1 - 2/p = {sp.Rational(pv - 2, pv)})")
x, eta = sp.symbols("x eta", positive=True)
kk = sp.symbols("k", positive=True)
phi = eta * sp.sech(eta * x)


def Lg(e, f):
    return (sp.I * (sp.diff(e, x, 2) + 4 * phi ** 2 * e + 2 * phi ** 2 * f - eta ** 2 * e),
            -sp.I * (sp.diff(f, x, 2) + 4 * phi ** 2 * f + 2 * phi ** 2 * e - eta ** 2 * f))


eg = sp.exp(sp.I * kk * x) * (kk + sp.I * eta * sp.tanh(eta * x)) ** 2
fg = sp.exp(sp.I * kk * x) * (eta * sp.sech(eta * x)) ** 2
r1, r2 = Lg(eg, fg)
mu = -sp.I * (kk ** 2 + eta ** 2)
print("5. global eigenfunction residuals:", sp.simplify((r1 - mu * eg).rewrite(sp.exp)), sp.simplify((r2 - mu * fg).rewrite(sp.exp)))
J = 8
pc, qc = sp.symbols("p0:%d" % J), sp.symbols("q0:%d" % J)
P = sum(pc[j] * z ** (-j) for j in range(J))
Q = sum(qc[j] * z ** (-j) for j in range(J))
b1, b2 = sp.exp(-sp.I * z) * P, sp.exp(-sp.I * z) * Q
E1 = sp.expand(sp.simplify((L(sp.diff(b1, z), sp.diff(b2, z))[0] + b1) * sp.exp(sp.I * z)) * z ** (J + 3))
E2 = sp.expand(sp.simplify((L(sp.diff(b1, z), sp.diff(b2, z))[1] + b2) * sp.exp(sp.I * z)) * z ** (J + 3))
c1, c2 = sp.Poly(E1, z), sp.Poly(E2, z)
sol = {pc[0]: 1}
for m in range(J + 3, J - 4, -1):
    e1, e2 = c1.coeff_monomial(z ** m).subs(sol), c2.coeff_monomial(z ** m).subs(sol)
    fr = [s for s in (e1.free_symbols | e2.free_symbols) if s in set(pc[1:] + qc)]
    if fr:
        sol.update(sp.solve([e1, e2], fr, dict=True)[0])
print("6. degenerate series (k = 1): p_j =", [sol.get(pc[j]) for j in range(6)], " q_j =", [sol.get(qc[j]) for j in range(6)])
