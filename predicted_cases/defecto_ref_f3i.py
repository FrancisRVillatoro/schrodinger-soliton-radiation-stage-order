"""Phase 3I, repair of check A1 (reparacion_A1_f3i.txt): the one-step defect of defecto_arb_f3i.defect_arb with the stage
iteration on midpoints.  defect_arb iterates on balls; the radii grow with every transform of the iteration, and when the
tolerance lies below the level the radii reach, the midpoints degrade after the increments stop decreasing (Gauss8 m = 2
at tau = 2^-9 and 2^-11 in the first job of phase 3I: ball radius of S_D 3.1e-4 and 7.6e106).  defect_arb_mid is
defect_arb with Vh replaced by its midpoints after every iteration, as relax_arb does with all its arrays, so that the
iteration is ordinary floating-point arithmetic in the working precision; the root k_r, the grid, the closed forms, the
stopping rule and the final evaluation are those of defect_arb, unchanged."""
import time
import flint
from flint import arb, acb
from defecto_arb_f3i import tableau_method, n_stages, inv_small, closed_forms


def mids(X):
    return [[q.mid() for q in row] for row in X]


def defect_arb_mid(method, tau, c, eta, kr, L, N, prec=256, rel_tol=None, maxit=300):
    """S_D and the defects at kr (kr refined in the working precision by secant iteration); stage iteration on midpoints."""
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

    Vh = mids(apply_M([[-q for q in rg[i]] for i in range(s)]))
    hist = []
    rel_tol = rel_tol if rel_tol is not None else 2.0 ** (-prec + 24)
    for it in range(1, maxit + 1):
        V = [acb.dft(Vh[i], inverse=True) for i in range(s)]
        Gh = [acb.dft(dN(i, V[i])) for i in range(s)]
        for q in Gh:
            q[nyq] = acb(0)
        rhs = [[tau * sum((A[l][m] * Gh[m][jj] for m in range(s)), acb(0)) - rg[l][jj] for jj in range(N)] for l in range(s)]
        new = mids(apply_M(rhs))
        inc = max(float(abs(a - bb).mid()) for i in range(s) for a, bb in zip(new[i], Vh[i]))
        vmax = max(float(abs(a).mid()) for i in range(s) for a in new[i])
        Vh = new
        hist.append(inc / vmax)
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
                L=float(L), N=int(N), prec=int(prec), iters=len(hist), inc_last=hist[-1], inc_min=min(hist), inc_hist=hist[:120],
                reached_tol=bool(min(hist) < rel_tol), rel_tol=rel_tol,
                dB_abs=float(abs(dB).mid()), d_abs=float(abs(dfull).mid()), d_abs_rad=float(abs(dfull).rad()),
                S_D=float(SD.mid()), S_D_rad=float(SD.rad()), S_D_str=SD.str(20, radius=True),
                corr_re=float((corr / dB).real.mid()), corr_im=float((corr / dB).imag.mid()),
                V_max=vmax, cpu=time.time() - t0)
