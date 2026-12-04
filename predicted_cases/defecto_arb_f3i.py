"""Phase 3C in arbitrary precision (python-flint ball arithmetic).  (Phase 3G: defecto_arb_f3c.py with n_stages
accepting "g10".  Phase 3I: defecto_arb_f3g.py with the four-stage Lobatto IIIA method "l4" added.  Its matrix A is
singular (first row zero), so d^T = b^T A^{-1} does not exist; the method is stiffly accurate (c_4 = 1 and b^T = e_4^T A),
so d = e_4 satisfies d^T A = b^T, which is all the update u_{n+1} = u_n + d^T (U - 1 u_n) needs, and gives
u_{n+1} = U_4.  tableau_method returns the tableau of any method name; for the Gauss methods it returns tableau_arb(s)
unchanged.  direct_arb can also take the update u_{n+1} = u_n + tau b^T F(U) explicitly (update="bF"), to check the
shortcut.  Nothing else changes.)

defect_arb : the decomposition of defecto_f3c.py (U_i = u_s(c_i tau) + V_i, soliton parts in closed form), written
             independently of numpy, with the Gauss tableau computed in the working precision.  The returned balls
             bound the round-off; the truncation of the stage iteration is controlled by its last increment.
direct_arb : one step of the method on the sampled soliton, without any decomposition (stage equations by the same
             fixed-point iteration as p3.Scheme), and the trapezoidal transform at k_r of u_{n+1} - u_s(tau).
Both use the lab frame, the periodic box [-L/2, L/2) with N points, the FFT convention of numpy (acb.dft) and
f^(k) = int f exp(-i k x) dx for the continuous transform.
"""
import time
import numpy as np
import flint
from flint import arb, acb, arb_mat


def tableau_arb(s):
    """Nodes (Newton on the Legendre polynomial), weights (B(s)) and matrix (C(s)) of the s-stage Gauss method,
    and d^T = b^T A^{-1}, in the current precision."""
    xs = []
    for x0 in np.polynomial.legendre.leggauss(s)[0]:
        x = arb(repr(float(x0)))
        for _ in range(400):
            p0, p1 = arb(1), x
            for n in range(2, s + 1):
                p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
            dp = s * (x * p1 - p0) / (x * x - 1) if s > 1 else arb(1)
            dx = (p1 / dp).mid()
            x = (x - dx).mid()
            if dx == 0 or abs(float(dx)) < 2.0 ** (-flint.ctx.prec - 4):
                break
        xs.append(x)
    cn = sorted(((1 + x) / 2 for x in xs), key=float)
    VT = arb_mat([[cn[i] ** j for i in range(s)] for j in range(s)])
    b = VT.solve(arb_mat([[arb(1) / (j + 1)] for j in range(s)]))
    A = [[None] * s for _ in range(s)]
    for i in range(s):
        row = VT.solve(arb_mat([[cn[i] ** (j + 1) / (j + 1)] for j in range(s)]))
        for j in range(s):
            A[i][j] = row[j, 0]
    AT = arb_mat([[A[j][i] for j in range(s)] for i in range(s)])
    d = AT.solve(arb_mat([[b[i, 0]] for i in range(s)]))
    return A, [b[i, 0] for i in range(s)], cn, [d[i, 0] for i in range(s)]


def lobatto_iiia_arb(s):
    """Nodes 0, (5 -+ sqrt 5)/10, 1 (zeros of x (1 - x) P_3'(2x - 1)), weights (B(4)) and matrix (C(4), the collocation
    method) of the four-stage Lobatto IIIA method, and d = e_4, in the current precision.  The first row of A is zero and
    its last row equals b^T; both are checked to the working precision and then set exactly."""
    if s != 4:
        raise ValueError("only the four-stage Lobatto IIIA method is implemented")
    r5 = arb(5).sqrt()
    cn = [arb(0), (5 - r5) / 10, (5 + r5) / 10, arb(1)]
    pw = lambda x, j: arb(1) if j == 0 else x ** j
    VT = arb_mat([[pw(cn[i], j) for i in range(s)] for j in range(s)])
    bm = VT.solve(arb_mat([[arb(1) / (j + 1)] for j in range(s)]))
    b = [bm[i, 0] for i in range(s)]
    A = [[None] * s for _ in range(s)]
    for i in range(s):
        row = VT.solve(arb_mat([[pw(cn[i], j + 1) / (j + 1)] for j in range(s)]))
        for j in range(s):
            A[i][j] = row[j, 0]
    tol = 2.0 ** (-flint.ctx.prec + 16)
    if not all(abs(float(A[0][j])) < tol for j in range(s)):
        raise ArithmeticError("first row of the Lobatto IIIA matrix is not zero")
    if not all(abs(float(A[s - 1][j] - b[j])) < tol for j in range(s)):
        raise ArithmeticError("the Lobatto IIIA method is not stiffly accurate in this precision")
    A[0] = [arb(0)] * s
    A[s - 1] = list(b)
    d = [arb(0)] * (s - 1) + [arb(1)]
    return A, b, cn, d


def tableau_method(method):
    """(A, b, c, d) of a method name in the current precision, with d^T A = b^T."""
    if method == "l4":
        return lobatto_iiia_arb(4)
    return tableau_arb(n_stages(method))


def n_stages(method):
    return {"mid": 1, "g4": 2, "g6": 3, "g8": 4, "g10": 5, "l4": 4}[method]


def inv_small(Mrows):
    """Inverse of a small complex matrix given as rows of acb (Gauss-Jordan without pivoting is safe here:
    I - zA with z on the imaginary axis is close to the identity or dominated by -zA, both well conditioned)."""
    s = len(Mrows)
    W = [list(r) + [acb(1) if i == j else acb(0) for j in range(s)] for i, r in enumerate(Mrows)]
    for col in range(s):
        piv = max(range(col, s), key=lambda i: float(abs(W[i][col])))
        W[col], W[piv] = W[piv], W[col]
        p = W[col][col]
        W[col] = [v / p for v in W[col]]
        for r in range(s):
            if r != col:
                f = W[r][col]
                W[r] = [vr - f * vc for vr, vc in zip(W[r], W[col])]
    return [row[s:] for row in W]


def closed_forms(k, tau, c, eta, A, b, cn, d):
    """u_s^(k, 0), r_i^(k), e0^(k) at one wavenumber (arb or acb inputs)."""
    s = len(cn)
    nu = eta * eta + c * c / 4
    w = nu - c * k
    us = arb.pi() / (arb.pi() * (k - c / 2) / (2 * eta)).cosh()
    E = [acb(0, w * cn[i] * tau).exp() for i in range(s)]
    r = [us * (E[i] - 1 - tau * sum((A[i][j] * acb(0, w) * E[j] for j in range(s)), acb(0))) for i in range(s)]
    e0 = us * (1 + sum((d[i] * (E[i] - 1) for i in range(s)), acb(0)) - acb(0, w * tau).exp())
    return us, r, e0


def defect_arb(method, tau, c, eta, kr, L, N, prec=256, rel_tol=None, maxit=300, verbose=False):
    """S_D and the defects at kr (kr refined in the working precision by secant iteration)."""
    t0 = time.time()
    flint.ctx.prec = int(prec)
    s = n_stages(method)
    A, b, cn, d = tableau_method(method)
    tau, c, eta = arb(repr(float(tau))) if not isinstance(tau, str) else arb(tau), arb(repr(float(c))), arb(repr(float(eta)))
    nu = eta * eta + c * c / 4
    Omega = eta * eta - c * c / 4
    pi = arb.pi()

    def Rz_phase(k):
        z = acb(0, -tau * k * k)
        M = inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
        Rz = 1 + z * sum((b[i] * sum(M[i], acb(0)) for i in range(s)), acb(0))
        return (Rz * acb(0, -(nu - c * k) * tau).exp()).arg()

    k0, k1 = arb(repr(float(kr))), arb(repr(float(kr) * (1 + 1e-9)))
    f0, f1 = Rz_phase(k0), Rz_phase(k1)
    for _ in range(60):
        if abs(float(f1)) < 2.0 ** (-prec + 16) or float(f1 - f0) == 0:
            break
        k0, k1, f0 = k1, (k1 - f1 * (k1 - k0) / (f1 - f0)).mid(), f1
        f1 = Rz_phase(k1)
    krA = k1
    # grid
    Lb = arb(repr(float(L)))
    h = Lb / N
    xs = [-Lb / 2 + n * h for n in range(N)]
    js = list(range(0, N // 2)) + list(range(-(N // 2), 0))
    ks = [2 * pi * j / Lb for j in js]
    # closed forms on the grid (FFT convention) and stage matrices
    rg = [[None] * N for _ in range(s)]
    Mg = []
    for jj, k in enumerate(ks):
        us, r, _ = closed_forms(k, tau, c, eta, A, b, cn, d)
        sg = 1 if jj % 2 == 0 else -1
        for i in range(s):
            rg[i][jj] = r[i] * sg / h
        z = acb(0, -tau * k * k)
        Mg.append(inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)]))
    # soliton at the stage times
    ux = [[eta / (eta * (x - c * cn[i] * tau)).cosh() * acb(0, c * x / 2 + Omega * cn[i] * tau).exp() for x in xs]
          for i in range(s)]
    ab2 = [[u.real * u.real + u.imag * u.imag for u in ux[i]] for i in range(s)]
    usq = [[u * u for u in ux[i]] for i in range(s)]
    nyq = N // 2

    def apply_M(rhs):
        return [[sum((Mg[jj][i][l] * rhs[l][jj] for l in range(s)), acb(0)) for jj in range(N)] for i in range(s)]

    def dN(i, V):
        out = []
        u_, a2_, uq_ = ux[i], ab2[i], usq[i]
        for n in range(N):
            v = V[n]
            av = v.real * v.real + v.imag * v.imag
            u = u_[n]
            out.append(acb(0, 2) * (2 * a2_[n] * v + uq_[n] * v.conjugate() + 2 * u * av + u.conjugate() * v * v + av * v))
        return out

    Vh = apply_M([[-q for q in rg[i]] for i in range(s)])
    hist = []
    rel_tol = rel_tol if rel_tol is not None else 2.0 ** (-prec + 24)
    for it in range(1, maxit + 1):
        V = [acb.dft(Vh[i], inverse=True) for i in range(s)]
        Gh = [acb.dft(dN(i, V[i])) for i in range(s)]
        for q in Gh:
            q[nyq] = acb(0)
        rhs = [[tau * sum((A[l][m] * Gh[m][jj] for m in range(s)), acb(0)) - rg[l][jj] for jj in range(N)] for l in range(s)]
        new = apply_M(rhs)
        inc = max(float(abs(a - bb).mid()) for i in range(s) for a, bb in zip(new[i], Vh[i]))
        vmax = max(float(abs(a).mid()) for i in range(s) for a in new[i])
        Vh = new
        hist.append(inc / vmax)
        if verbose:
            print(it, inc / vmax, flush=True)
        if inc / vmax < rel_tol or (it > 6 and hist[-1] >= 0.7 * hist[-4]):
            break
    V = [acb.dft(Vh[i], inverse=True) for i in range(s)]
    G = [dN(i, V[i]) for i in range(s)]
    Gk = []
    for i in range(s):
        acc = acb(0)
        for n in range(N):
            acc += G[i][n] * acb(0, -krA * xs[n]).exp()
        Gk.append(acc * h)
    us, rk, e0k = closed_forms(krA, tau, c, eta, A, b, cn, d)
    z = acb(0, -tau * krA * krA)
    Mk = inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
    dB = e0k - sum((d[i] * sum((Mk[i][l] * rk[l] for l in range(s)), acb(0)) for i in range(s)), acb(0))
    wv = [tau * sum((b[i] * Mk[i][l] for i in range(s)), acb(0)) for l in range(s)]
    corr = sum((wv[l] * Gk[l] for l in range(s)), acb(0))
    dfull = dB + corr
    SD = abs(dfull) / abs(dB)
    vmax = max(float(abs(a).mid()) for i in range(s) for a in V[i])
    return dict(method=method, tau=float(tau), c=float(c), eta=float(eta), kr=float(krA), kr_str=krA.str(30, radius=False),
                L=float(L), N=int(N), prec=int(prec), iters=len(hist), inc_last=hist[-1], inc_hist=hist[:80],
                dB_abs=float(abs(dB).mid()), d_abs=float(abs(dfull).mid()), d_abs_rad=float(abs(dfull).rad()),
                S_D=float(SD.mid()), S_D_rad=float(SD.rad()), S_D_str=SD.str(20, radius=True),
                corr_re=float((corr / dB).real.mid()), corr_im=float((corr / dB).imag.mid()),
                V_max=vmax, cpu=time.time() - t0)


def direct_arb(method, tau, c, eta, kr, L, N, prec=256, rel_tol=None, maxit=600, update="d"):
    """One step on the sampled soliton without decomposition; |transform at kr of u_{n+1} - u_s(tau)| and the
    first-order defect |delta_B| (closed form) for the ratio.  update="d": u_{n+1} = u_n + d^T (U - 1 u_n);
    update="bF": u_{n+1} = u_n + tau b^T F(U), F(U)^ = -i k^2 U^ + N(U)^ (the definition of the method)."""
    t0 = time.time()
    flint.ctx.prec = int(prec)
    s = n_stages(method)
    A, b, cn, d = tableau_method(method)
    tau, c, eta = arb(repr(float(tau))), arb(repr(float(c))), arb(repr(float(eta)))
    Omega = eta * eta - c * c / 4
    nu = eta * eta + c * c / 4
    pi = arb.pi()
    Lb = arb(repr(float(L)))
    h = Lb / N
    xs = [-Lb / 2 + n * h for n in range(N)]
    js = list(range(0, N // 2)) + list(range(-(N // 2), 0))
    ks = [2 * pi * j / Lb for j in js]
    nyq = N // 2
    Mg = []
    for k in ks:
        z = acb(0, -tau * k * k)
        Mg.append(inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)]))
    u0 = [eta / (eta * x).cosh() * acb(0, c * x / 2).exp() for x in xs]
    u0h = acb.dft(u0)
    u0h[nyq] = acb(0)
    u0 = acb.dft(u0h, inverse=True)

    def nl_hat(Uh):
        U = acb.dft(Uh, inverse=True)
        w = acb.dft([acb(0, 2) * (q.real * q.real + q.imag * q.imag) * q for q in U])
        w[nyq] = acb(0)
        return w

    st = [list(u0h) for _ in range(s)]
    hist = []
    rel_tol = rel_tol if rel_tol is not None else 2.0 ** (-prec + 24)
    for it in range(1, maxit + 1):
        Nh = [nl_hat(q) for q in st]
        rr = [[u0h[jj] + tau * sum((A[i][j] * Nh[j][jj] for j in range(s)), acb(0)) for jj in range(N)] for i in range(s)]
        new = [[sum((Mg[jj][i][l] * rr[l][jj] for l in range(s)), acb(0)) for jj in range(N)] for i in range(s)]
        inc = max(float(abs(a - bb).mid()) for i in range(s) for a, bb in zip(new[i], st[i]))
        st = new
        hist.append(inc)
        if inc < rel_tol or (it > 6 and inc >= 0.7 * hist[-4]):
            break
    if update == "d":
        u1h = [u0h[jj] + sum((d[i] * (st[i][jj] - u0h[jj]) for i in range(s)), acb(0)) for jj in range(N)]
    elif update == "bF":
        Nh = [nl_hat(q) for q in st]
        u1h = [u0h[jj] + sum((b[i] * (acb(0, -tau * ks[jj] * ks[jj]) * st[i][jj] + tau * Nh[i][jj]) for i in range(s)), acb(0))
               for jj in range(N)]
        u1h[nyq] = acb(0)
    else:
        raise ValueError(update)
    u1 = acb.dft(u1h, inverse=True)
    krA = arb(repr(float(kr)))
    acc = acb(0)
    for n, x in enumerate(xs):
        ue = eta / (eta * (x - c * tau)).cosh() * acb(0, c * x / 2 + Omega * tau).exp()
        acc += (u1[n] - ue) * acb(0, -krA * x).exp()
    dk = acc * h
    _, rk, e0k = closed_forms(krA, tau, c, eta, A, b, cn, d)
    z = acb(0, -tau * krA * krA)
    Mk = inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
    dB = e0k - sum((d[i] * sum((Mk[i][l] * rk[l] for l in range(s)), acb(0)) for i in range(s)), acb(0))
    return dict(method=method, tau=float(tau), kr=float(kr), L=float(L), N=int(N), prec=int(prec), iters=len(hist),
                inc_last=hist[-1], d_abs=float(abs(dk).mid()), d_abs_rad=float(abs(dk).rad()),
                S_direct=float((abs(dk) / abs(dB)).mid()), cpu=time.time() - t0)
