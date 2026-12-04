"""Symbolic checks of the formulas printed in Section 4 and Appendices A to C of the article (SymPy): the equations for the
functional at a degenerate resonance and its first coefficients, the Born coefficients at w = infinity, the stability
functions, the problem near the pole, the projection of a displaced pole, and the coefficients of Lobatto IIIA-4.
Usage: python3 check_formulas.py"""
import sympy as sp
Z = sp.symbols("Z", nonzero=True)
J = 7
g = sp.symbols("g0:%d" % J); h = sp.symbols("h0:%d" % J)
G = sum(g[j] * Z**(-j) for j in range(J)); H = sum(h[j] * Z**(-j) for j in range(J))
Gt = sp.diff(G, Z) - sp.I * G; Ht = sp.diff(H, Z) - sp.I * H
e1 = sp.diff(G, Z, 3) - 3*sp.I*sp.diff(G, Z, 2) - 3*sp.diff(G, Z) - (4*Gt - 2*Ht)/Z**2
e2 = sp.diff(H, Z, 3) - 3*sp.I*sp.diff(H, Z, 2) - 3*sp.diff(H, Z) + 2*sp.I*H - (4*Ht - 2*Gt)/Z**2
# direct check against L^T alpha' = -alpha with alpha = e^{-iZ}(G, H)
def LT(e, f):
    return (sp.I*(sp.diff(e, Z, 2) - (4*e - 2*f)/Z**2), -sp.I*(sp.diff(f, Z, 2) - (4*f - 2*e)/Z**2))
a1, a2 = sp.exp(-sp.I*Z)*G, sp.exp(-sp.I*Z)*H
r1, r2 = LT(sp.diff(a1, Z), sp.diff(a2, Z))
d1 = sp.simplify(sp.expand((r1 + a1)*sp.exp(sp.I*Z)))
d2 = sp.simplify(sp.expand((r2 + a2)*sp.exp(sp.I*Z)))
print("ODE 1 equals L^T residual / const:", sp.simplify(d1 / e1), " ODE 2:", sp.simplify(d2 / e2))
E1 = sp.expand(e1 * Z**(J + 4)); E2 = sp.expand(e2 * Z**(J + 4))
c1, c2 = sp.Poly(E1, Z), sp.Poly(E2, Z)
sol = {g[0]: 1}
for m in range(J + 4, -1, -1):
    q1, q2 = c1.coeff_monomial(Z**m).subs(sol), c2.coeff_monomial(Z**m).subs(sol)
    fr = sorted([s for s in (q1.free_symbols | q2.free_symbols) if s in set(g[1:] + h)], key=str)
    if fr:
        s = sp.solve([q1, q2], fr, dict=True)
        if s: sol.update(s[0])
print("g_j:", [sp.nsimplify(sol.get(g[j], None)) if sol.get(g[j]) is not None else None for j in range(5)])
print("h_j:", [sp.nsimplify(sol.get(h[j], None)) if sol.get(h[j]) is not None else None for j in range(5)])
# beta_{s+1}(infinity) for Gauss methods: -prod(1-c_i)/(s+1)!
x = sp.symbols("x")
for s in (2, 3, 4, 5, 6):
    P = sp.legendre(s, 2*x - 1)
    roots = sp.Poly(P, x).nroots(n=30)
    prod = sp.prod([1 - r for r in roots])
    print(f"Gauss{2*s}: prod(1-c_i) = {sp.N(prod, 12)}, beta_(s+1)(inf) = {sp.N(-prod/sp.factorial(s+1), 12)}")
# Pade(s,s) asymptotics R(w) = 1 + Gamma/w for even s
w = sp.symbols("w")
for s in (2, 4, 6):
    Pn = sum(sp.factorial(2*s - j)*sp.factorial(s)/(sp.factorial(2*s)*sp.factorial(j)*sp.factorial(s - j))*w**j for j in range(s + 1))
    R = Pn / Pn.subs(w, -w)
    print(f"s={s}: R(w) at infinity:", sp.series(R.subs(w, 1/x), x, 0, 2))
# ---- the problem near the pole (Section 4.1 and Appendix B)
k, a, zeta, lam = sp.symbols("k a zeta lambda")
eta, xr = sp.symbols("eta x", positive=True)


def Lpole(e, f):
    return (sp.I*(sp.diff(e, zeta, 2) - (4*e + 2*f)/zeta**2), -sp.I*(sp.diff(f, zeta, 2) - (4*f + 2*e)/zeta**2))


def LTpole(e, f):
    return (sp.I*(sp.diff(e, zeta, 2) - (4*e - 2*f)/zeta**2), -sp.I*(sp.diff(f, zeta, 2) - (4*f - 2*e)/zeta**2))


ap, am = sp.symbols("a_p a_m")
print("pole balance phi'' + 2 phi^2 phibar with a_p a_m = -1:",
      sp.simplify((sp.diff(ap/zeta, zeta, 2) + 2*(ap/zeta)**2*(am/zeta)).subs(am, -1/ap)))
psi = (sp.exp(sp.I*k*zeta)*(1 + sp.I/(k*zeta))**2, sp.exp(sp.I*k*zeta)*(sp.I/(k*zeta))**2)
r = Lpole(*psi)
print("L psi_k + i k^2 psi_k:", sp.simplify(r[0] + sp.I*k**2*psi[0]), sp.simplify(r[1] + sp.I*k**2*psi[1]))
pd = (sp.exp(-sp.I*k*zeta)*(1 - sp.I/(k*zeta))**2, sp.exp(-sp.I*k*zeta)/(k*zeta)**2)
r = LTpole(*pd)
print("L^T psi_k^dagger + i k^2 psi_k^dagger:", sp.simplify(r[0] + sp.I*k**2*pd[0]), sp.simplify(r[1] + sp.I*k**2*pd[1]))
wsum = sp.simplify(pd[0] + pd[1])
print("sum of the components times e^{ik zeta}:", sp.simplify(wsum*sp.exp(sp.I*k*zeta)))
res = sp.residue(wsum/(zeta - a), zeta, a) + sp.residue(wsum/(zeta - a), zeta, 0)
print("displaced pole minus e^lam - 2(e^lam - 1)/lam:",
      sp.simplify(res.subs(a, sp.I*lam/k) - (sp.exp(lam) - 2*(sp.exp(lam) - 1)/lam)))
for pv in range(3, 10):
    num = sp.residue(sp.expand(wsum*zeta**(-pv)), zeta, 0)
    den = sp.residue(sp.exp(-sp.I*k*zeta)*zeta**(-pv), zeta, 0)
    print(f"pole of order {pv}: ratio {sp.simplify(num/den)}  (1 - 2/p = {sp.Rational(pv - 2, pv)})")
# squared eigenfunction around the soliton at rest, eigenvalue -i(k^2 + eta^2)
T, sc = sp.tanh(eta*xr), sp.sech(eta*xr)
eg = sp.exp(sp.I*k*xr)*(k + sp.I*eta*T)**2
fg = sp.exp(sp.I*k*xr)*eta**2*sc**2
r1 = sp.I*(sp.diff(eg, xr, 2) - eta**2*eg + 4*eta**2*sc**2*eg + 2*eta**2*sc**2*fg) + sp.I*(k**2 + eta**2)*eg
r2 = -sp.I*(sp.diff(fg, xr, 2) - eta**2*fg + 4*eta**2*sc**2*fg + 2*eta**2*sc**2*eg) + sp.I*(k**2 + eta**2)*fg
print("squared eigenfunction residuals:", sp.simplify(r1.rewrite(sp.exp)), sp.simplify(r2.rewrite(sp.exp)))
# Lobatto IIIA-4: B(n), C(n) and stability function
c4 = [sp.Integer(0), (5 - sp.sqrt(5))/10, (5 + sp.sqrt(5))/10, sp.Integer(1)]
V = sp.Matrix(4, 4, lambda i, j: c4[i]**j)
A4 = sp.simplify(sp.Matrix(4, 4, lambda i, j: c4[i]**(j + 1)/(j + 1))*V.inv())
b4 = sp.simplify((V.T).solve(sp.Matrix([sp.Rational(1, j + 1) for j in range(4)])))
print("Lobatto IIIA-4 weights:", list(b4))
print("B(n) holds for n <=", max(n for n in range(1, 9) if all(sp.simplify(sum(b4[i]*c4[i]**(kk - 1) for i in range(4)) - sp.Rational(1, kk)) == 0 for kk in range(1, n + 1))))
print("C(n) holds for n <=", max(n for n in range(1, 7) if all(sp.simplify(sum(A4[i, j]*c4[j]**(kk - 1) for j in range(4)) - c4[i]**kk/kk) == 0 for kk in range(1, n + 1) for i in range(4))))
w = sp.symbols("w")
Rl = sp.simplify(1 + w*(b4.T*(sp.eye(4) - w*A4).inv()*sp.ones(4, 1))[0])
P3 = 1 + w/2 + w**2/10 + w**3/120
print("R(Lobatto IIIA-4) - Pade(3,3):", sp.simplify(Rl - P3/P3.subs(w, -w)))
print("symplecticity matrix entry (1,1):", sp.simplify(b4[0]*A4[0, 0] + b4[0]*A4[0, 0] - b4[0]*b4[0]), " first row of A:", list(A4.row(0)), " last row minus b:", list(sp.simplify(A4.row(3) - b4.T)))
