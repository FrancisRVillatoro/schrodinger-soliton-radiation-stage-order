"""Phases 3D-3I: relaxation of an s-stage Gauss method from the continuous NLS soliton in arbitrary precision.
(Phase 3E: relax_arb_f3d.py of phase 3D with explicit loops for s = 3 alongside those for s = 2.  Phase 3F: explicit
loops for s = 4, and resonant roots ahead of the soliton (k_r > 0) as well as behind it (k_r < 0).  Phase 3G: explicit
loops for s = 5, and the helpers taken from defecto_arb_f3g, which accepts "g10".  general=True forces the generic
loops, which compute the same sums.  Phase 3I: relax_arb_f3g.py with the tableau taken from
defecto_arb_f3i.tableau_method, which also returns the four-stage Lobatto IIIA method "l4" with d = e_4 (stiffly
accurate, so the update below gives w_{n+1} = S V_4 and e0 = 0), and with the linear phase of "l4" taken from "g6",
whose stability function it shares; the explicit loops for s = 4 serve both "g8" and "l4".  Nothing else changes.)

This is the algorithm of defecto_f3c.relax (phase 3C, long double) written with python-flint, so that the radiation
produced per step at the resonant wavenumber k_r can be followed when |delta_B(k_r)| lies far below double and
extended round-off.  Frame moving with speed c and rotating with frequency nu (soliton at rest at x = 0); deviation
w_n = u_n - u_s from w_0 = 0;
    V = M [1 w_n + tau A G - r],   M(k) = (I - z A)^{-1},  z = -i tau k^2,
    G_i = N(u_s(c_i tau) + V_i) - N(u_s(c_i tau)),   N(u) = 2i |u|^2 u,
    w_{n+1} = S [e0 + w_n + sum_i d_i (V_i - w_n)],   S(k) = exp(i k c tau - i nu tau),
with r, e0 and the soliton at the stage times in closed form (defecto_arb_f3c.closed_forms).  At exact resonance the
linear propagator is the identity at k_r, so Delta_n = w_{n+1}^(k_r) - w_n^(k_r) is the radiation produced in step n.
The box is lengthened by less than 2 pi / |k_r| so that k_r = -+2 pi m / L is a grid wavenumber, and w^(k_r) is the
coefficient of that mode, h (-1)^m W_{N-m} for k_r < 0 and h (-1)^m W_m for k_r > 0: by Poisson summation it is the
transform on the line of the deviation, whatever its tails at the edges of the box.  (The version frozen first in
phase 3D took the trapezoidal sum at a non-grid k_r; that sum picks up the tails, of order exp(-eta L / 2), which
exceed the signal at tau <= 0.002 with these boxes.)

Stage equations: fixed-point iteration warm-started from the previous step.  Two stopping criteria:
  crit="kr"   the k_r projection of the stage increment is below eps |delta_B(k_r)| in two consecutive iterations,
              after at least min_it iterations, and the largest Fourier increment is below eps_bulk times the largest
              coefficient (the bulk is then converged far beyond what the projection needs);
  crit="sup"  every Fourier increment is below eps |delta_B(k_r)| / h (FFT convention), i.e. every mode converged to
              the scale of the signal at k_r (as in defecto_arb_f3c, much more expensive).
Ball radii are discarded after every iteration (midpoints are kept); the precision is checked by repeating runs with
more bits.  The instantaneous width (2 amp^2 / core mass, amp from a parabola through the three largest samples) is
recorded at every step in the working precision, as a deviation from its value at n = 0.
"""
import time, math
import numpy as np
import flint
from flint import arb, acb
import p3
from defecto_arb_f3i import tableau_method, n_stages, inv_small, closed_forms

THETA = {"l4": "g6"}          # method whose linear phase theta(y) is that of the key (same stability function)


def resonant_k(method, tau, c, eta, kr0, A, b, s):
    """Secant iteration on arg[R(-i tau k^2) exp(-i w tau)] = 0 in the working precision (as defect_arb)."""
    nu = eta * eta + c * c / 4

    def phase(k):
        z = acb(0, -tau * k * k)
        M = inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
        Rz = 1 + z * sum((b[i] * sum(M[i], acb(0)) for i in range(s)), acb(0))
        return (Rz * acb(0, -(nu - c * k) * tau).exp()).arg()

    prec = flint.ctx.prec
    k0, k1 = arb(repr(float(kr0))), arb(repr(float(kr0) * (1 + 1e-9)))
    f0, f1 = phase(k0), phase(k1)
    for _ in range(60):
        if abs(float(f1)) < 2.0 ** (-prec + 16) or float(f1 - f0) == 0:
            break
        k0, k1, f0 = k1, (k1 - f1 * (k1 - k0) / (f1 - f0)).mid(), f1
        f1 = phase(k1)
    return k1, float(abs(f1))


def vmax_grid(method, tau, c, L, N):
    """Largest |2 k theta'(tau k^2) - c| over the grid wavenumbers (fastest linear wave in the soliton frame)."""
    kk = 2 * np.pi * np.concatenate([np.arange(0, N // 2), np.arange(-(N // 2), 0)]) / L
    return float(np.max(np.abs(2 * kk * p3.dtheta(tau * kk ** 2, THETA.get(method, method)) - c)))


def relax_arb(method, tau, c, eta, kr, L, N, prec, nsteps, crit="kr", eps=1e-13, eps_bulk=1e-16, min_it=4, maxit=200,
              frac=0.9, log_every=0, tag="", general=False):
    t0 = time.time()
    flint.ctx.prec = int(prec)
    s = n_stages(method)
    A, b, cn, d = tableau_method(method)
    tau_f, c_f, eta_f = float(tau), float(c), float(eta)
    tau, c, eta = arb(repr(tau_f)), arb(repr(c_f)), arb(repr(eta_f))
    nu = eta * eta + c * c / 4
    Omega = eta * eta - c * c / 4
    pi = arb.pi()
    krA, kres = resonant_k(method, tau, c, eta, kr, A, b, s)
    if float(krA) == 0:
        raise ValueError("k_r = 0")
    # box lengthened (by less than 2 pi / |k_r|) so that k_r = -+2 pi m / L is a grid wavenumber
    m_r = int(math.ceil(abs(float(krA)) * float(L) / (2 * math.pi)))
    Lb = 2 * pi * m_r / abs(krA)
    L_eff = float(Lb)
    vmax = vmax_grid(method, tau_f, c_f, L_eff, int(N))
    n_box = int(frac * (L_eff / 2) / (vmax * tau_f))
    if nsteps > n_box:
        raise ValueError(f"nsteps={nsteps} exceeds the box limit {n_box} (L={L_eff}, vmax={vmax:.2f})")
    if not m_r < N // 2:
        raise ValueError("k_r is not resolved by the grid")
    # grid
    h = Lb / N
    xs = [-Lb / 2 + n * h for n in range(N)]
    js = list(range(0, N // 2)) + list(range(-(N // 2), 0))
    ks = [2 * pi * j / Lb for j in js]
    nyq = N // 2
    j_r = N - m_r if float(krA) < 0 else m_r                # index of k_r in the FFT layout
    k_mismatch = float(abs(ks[j_r] - krA))
    proj_factor = h * (1 if m_r % 2 == 0 else -1)           # f^(k_j) = h (-1)^j F_j, (-1)^(N - m) = (-1)^m (N even)
    # per-mode data (FFT convention: coefficient = (-1)^j f^(k_j) / h)
    Mw = [[None] * N for _ in range(s)]                     # sum_l M_il
    Mr = [[None] * N for _ in range(s)]                     # -sum_l M_il r_l
    K = [[[None] * N for _ in range(s)] for _ in range(s)]  # tau sum_l M_il A_lm
    e0g, Sh = [None] * N, [None] * N
    for jj, k in enumerate(ks):
        us, r, e0 = closed_forms(k, tau, c, eta, A, b, cn, d)
        sg = 1 if jj % 2 == 0 else -1
        rgj = [r[i] * sg / h for i in range(s)]
        e0g[jj] = (e0 * sg / h).mid()
        z = acb(0, -tau * k * k)
        M = inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
        for i in range(s):
            Mw[i][jj] = sum(M[i], acb(0)).mid()
            Mr[i][jj] = (-sum((M[i][l] * rgj[l] for l in range(s)), acb(0))).mid()
            for m in range(s):
                K[i][m][jj] = (tau * sum((M[i][l] * A[l][m] for l in range(s)), acb(0))).mid()
        Sh[jj] = acb(0, k * c * tau - nu * tau).exp().mid()
    dsum = 1 - sum(d, arb(0))
    # soliton at the stage times: coefficients of G_i = C1 V + C2 conj(V) + C3 |V|^2 + V (C4 V + 2i |V|^2)
    C1, C2, C3, C4 = [], [], [], []
    for i in range(s):
        ui = [eta / (eta * (x - c * cn[i] * tau)).cosh() * acb(0, c * x / 2 + Omega * cn[i] * tau).exp() for x in xs]
        C1.append([(acb(0, 4) * (u.real * u.real + u.imag * u.imag)).mid() for u in ui])
        C2.append([(acb(0, 2) * u * u).mid() for u in ui])
        C3.append([(acb(0, 4) * u).mid() for u in ui])
        C4.append([(acb(0, 2) * u.conjugate()).mid() for u in ui])
    two_i = acb(0, 2)
    us0 = [(eta / (eta * x).cosh() * acb(0, c * x / 2).exp()).mid() for x in xs]
    # first-order defect at k_r (closed form)
    _, rk, e0k = closed_forms(krA, tau, c, eta, A, b, cn, d)
    z = acb(0, -tau * krA * krA)
    Mk = inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
    dB = e0k - sum((d[i] * sum((Mk[i][l] * rk[l] for l in range(s)), acb(0)) for i in range(s)), acb(0))
    dBabs = abs(dB).mid()
    tol_kr = arb(repr(eps)) * dBabs
    tol_sup = float(arb(repr(eps)) * dBabs / h)
    qr = float(krA) - c_f / 2
    E = math.pi * abs(qr) / (2 * eta_f)

    def dN(i, V):
        return [a1 * v + a2 * v.conjugate() + a3 * av + v * (a4 * v + two_i * av)
                for v, a1, a2, a3, a4, av in zip(V, C1[i], C2[i], C3[i], C4[i], [q.real * q.real + q.imag * q.imag for q in V])]

    def proj(F):
        """Transform at k_r on the line of the function with Fourier coefficients F (FFT convention)."""
        return F[j_r] * proj_factor

    core = [n for n in range(N) if abs(float(xs[n])) < 15.0]
    i_mid = N // 2

    def width(wx):
        """2 amp^2 / core mass of u = u_s(., 0) + w, amp from a parabola through the three largest samples."""
        i0 = max(range(i_mid - 6, i_mid + 7), key=lambda n: float(abs(us0[n] + wx[n])))
        y0, y1, y2 = (abs(us0[n] + wx[n]) for n in (i0 - 1, i0, i0 + 1))
        den = y0 - 2 * y1 + y2
        dy = y0 - y2                                         # (arb ** 2 of a ball around zero gives nan)
        amp = y1 - dy * dy / (8 * den)
        mass = arb(0)
        for n in core:
            u = us0[n] + wx[n]
            mass += u.real * u.real + u.imag * u.imag
        return (2 * amp * amp / (mass * h)).mid()

    wh = [acb(0)] * N
    Vh = [list(Mr[i]) for i in range(s)]                     # Born guess (w = 0, G = 0)
    wk_prev = acb(0)
    eta0 = width([acb(0)] * N)
    D, eta_dev, its, inc_kr, inc_sup = [], [0.0], [], [], []
    for n in range(nsteps):
        small, hist = 0, []
        for it in range(1, maxit + 1):
            V = [acb.dft(Vh[i], inverse=True) for i in range(s)]
            G = [acb.dft(dN(i, V[i])) for i in range(s)]
            for q in G:
                q[nyq] = acb(0)
            new = []
            for i in range(s):
                if s == 2 and not general:
                    row = [(mw * w + k0 * g0 + k1 * g1 + mr).mid()
                           for mw, w, k0, g0, k1, g1, mr in zip(Mw[i], wh, K[i][0], G[0], K[i][1], G[1], Mr[i])]
                elif s == 3 and not general:
                    row = [(mw * w + k0 * g0 + k1 * g1 + k2 * g2 + mr).mid()
                           for mw, w, k0, g0, k1, g1, k2, g2, mr in zip(Mw[i], wh, K[i][0], G[0], K[i][1], G[1], K[i][2], G[2], Mr[i])]
                elif s == 4 and not general:
                    row = [(mw * w + k0 * g0 + k1 * g1 + k2 * g2 + k3 * g3 + mr).mid()
                           for mw, w, k0, g0, k1, g1, k2, g2, k3, g3, mr in zip(Mw[i], wh, K[i][0], G[0], K[i][1], G[1], K[i][2], G[2],
                                                                               K[i][3], G[3], Mr[i])]
                elif s == 5 and not general:
                    row = [(mw * w + k0 * g0 + k1 * g1 + k2 * g2 + k3 * g3 + k4 * g4 + mr).mid()
                           for mw, w, k0, g0, k1, g1, k2, g2, k3, g3, k4, g4, mr in zip(Mw[i], wh, K[i][0], G[0], K[i][1], G[1], K[i][2],
                                                                                       G[2], K[i][3], G[3], K[i][4], G[4], Mr[i])]
                else:
                    row = [(Mw[i][jj] * wh[jj] + sum((K[i][m][jj] * G[m][jj] for m in range(s)), acb(0)) + Mr[i][jj]).mid()
                           for jj in range(N)]
                new.append(row)
            dif = [[a - q for a, q in zip(new[i], Vh[i])] for i in range(s)]
            dk_ = max(abs(proj(dif[i])).mid() for i in range(s))
            ds_ = max(max(abs(float(q.real)) + abs(float(q.imag)) for q in dif[i]) for i in range(s))
            vm_ = max(max(abs(float(q.real)) + abs(float(q.imag)) for q in new[i]) for i in range(s))
            Vh = new
            hist.append((float(dk_ / dBabs), ds_ / vm_))
            if crit == "kr":
                small = small + 1 if dk_ < tol_kr else 0
                if it >= min_it and small >= 2 and ds_ < eps_bulk * vm_:
                    break
            elif crit == "sup":
                if ds_ < tol_sup:
                    break
            else:
                raise ValueError(crit)
        else:
            raise RuntimeError(f"stage iteration did not converge at step {n}: {hist[-4:]}")
        its.append(it)
        inc_kr.append(hist[-1][0])
        inc_sup.append(hist[-1][1])
        if s == 2 and not general:
            wh = [((e0 + w * dsum + d[0] * v0 + d[1] * v1) * sh).mid() for e0, w, v0, v1, sh in zip(e0g, wh, Vh[0], Vh[1], Sh)]
        elif s == 3 and not general:
            wh = [((e0 + w * dsum + d[0] * v0 + d[1] * v1 + d[2] * v2) * sh).mid()
                  for e0, w, v0, v1, v2, sh in zip(e0g, wh, Vh[0], Vh[1], Vh[2], Sh)]
        elif s == 4 and not general:
            wh = [((e0 + w * dsum + d[0] * v0 + d[1] * v1 + d[2] * v2 + d[3] * v3) * sh).mid()
                  for e0, w, v0, v1, v2, v3, sh in zip(e0g, wh, Vh[0], Vh[1], Vh[2], Vh[3], Sh)]
        elif s == 5 and not general:
            wh = [((e0 + w * dsum + d[0] * v0 + d[1] * v1 + d[2] * v2 + d[3] * v3 + d[4] * v4) * sh).mid()
                  for e0, w, v0, v1, v2, v3, v4, sh in zip(e0g, wh, Vh[0], Vh[1], Vh[2], Vh[3], Vh[4], Sh)]
        else:
            wh = [((e0g[jj] + wh[jj] * dsum + sum((d[i] * Vh[i][jj] for i in range(s)), acb(0))) * Sh[jj]).mid() for jj in range(N)]
        wh[nyq] = acb(0)
        wk = proj(wh).mid()
        D.append((wk - wk_prev) / dB)
        wk_prev = wk
        wx = acb.dft(wh, inverse=True)
        eta_dev.append(float(width(wx) - eta0))
        if log_every and (n % log_every == 0 or n == nsteps - 1):
            print(f"{tag} step {n} it={it} t={time.time() - t0:.0f}s", flush=True)
    Sn = [float(abs(q).mid()) for q in D]
    return dict(method=method, tau=tau_f, c=c_f, eta=eta_f, kr=float(krA), kr_str=krA.str(30, radius=False), kr_res=kres, E=E,
                L=L_eff, L_target=float(L), m_r=m_r, k_mismatch=k_mismatch, N=int(N), prec=int(prec), nsteps=int(nsteps),
                vmax=vmax, n_box=n_box, crit=crit, eps=eps,
                eps_bulk=eps_bulk, dB_abs=float(dBabs), dB_str=dBabs.str(15, radius=False),
                S_n=Sn, phase_n=[float(q.arg().mid()) for q in D], S0_str=abs(D[0]).mid().str(25, radius=False),
                eta0=float(eta0), eta_dev=eta_dev, its=its, inc_kr=inc_kr, inc_sup=inc_sup,
                wk_end=[float(wk_prev.real.mid() / dBabs), float(wk_prev.imag.mid() / dBabs)], cpu=time.time() - t0)
