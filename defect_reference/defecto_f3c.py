"""Phase 3C: complete local defect of one nonlinear step of an s-stage Gauss method applied to the continuous NLS
soliton, projected on the resonant wavenumber k_r, and its ratio to the first-order (Born) estimate of phases 2-3B.

Lab frame (the comoving shift of the scheme is an exact translation and does not change |defect^(k)|):
    i u_t + u_xx + 2|u|^2 u = 0,   u_t = F(u) = L u + N(u),   L = i d_xx (symbol -i k^2),   N(u) = 2i|u|^2 u,
    u_s(x, t) = eta sech(eta (x - c t)) exp(i (c x / 2 + Omega t)),   Omega = eta^2 - c^2/4,
    u_s^(k, t) = pi sech(pi q / (2 eta)) exp(i w t),   q = k - c/2,   w = w(k) = nu - c k,   nu = eta^2 + c^2/4,
with the Fourier transform f^(k) = int f(x) exp(-i k x) dx.  One step from u_n = u_s(., 0):
    U_i = u_n + tau sum_j a_ij F(U_j),   u_{n+1} = u_n + sum_i d_i (U_i - u_n),   d^T = b^T A^{-1}.
Writing U_i = u_s(., c_i tau) + V_i and using F(u_s) = d_t u_s,
    V = M [tau A G - r],   M(k) = (I - z A)^{-1},  z = -i tau k^2,   G_i = N(u_s(c_i tau) + V_i) - N(u_s(c_i tau)),
    r_i^(k) = u_s^(k, 0) [exp(i w c_i tau) - 1 - tau sum_j a_ij i w exp(i w c_j tau)],
and the defect delta = u_{n+1} - u_s(., tau) has the transform
    delta^(k) = delta_B^(k) + tau b^T (I - z A)^{-1} G^(k),
    delta_B^(k) = e0^(k) - d^T M(k) r^(k),   e0^(k) = u_s^(k, 0) [1 + sum_i d_i (exp(i w c_i tau) - 1) - exp(i w tau)].
delta_B is the defect with the nonlinear term frozen at u_s(c_i tau) (Born); at exact resonance it equals W N_s^ with
W = tau b^T (I - zA)^{-1} exp(i w tau c) and N_s^ = i (eta^2 + q^2) u_s^(k, 0).  The soliton parts are evaluated in
closed form in Fourier space, so that only the stage corrections V_i carry round-off; G^(k_r) is the trapezoidal sum
of G_i on the grid.  Working precision: numpy longdouble (x87 extended, eps = 1.08e-19) or double.

S_D = |delta^(k_r)| / |delta_B^(k_r)| is the factor by which the complete defect differs from the first-order estimate.

Usage: python3 defecto_f3c.py '<json>'   with keys method, tau, c, eta, branch (dict m, side) or kr, L, N, prec, tol.
"""
import sys, json, time, math
import numpy as np
import p3


def soliton_hat(k, c, eta, R):
    """u_s^(k, 0) = pi sech(pi q / (2 eta)) in the working precision."""
    pi = np.arccos(R(-1))
    q = (k - R(c) / 2) * pi / (2 * R(eta))
    return pi / np.cosh(q)


def brackets(k, method, tau, c, eta, R, C):
    """Closed-form Fourier transforms at the wavenumbers k (array): r_i^(k) (s, n), e0^(k) (n), u_s^(k, 0) (n),
    and the stage data (A, b, nodes, d) in the working precision."""
    A, b, cn, d = p3.tableau(method, R)
    s = A.shape[0]
    tau = R(tau)
    nu = R(eta) ** 2 + R(c) ** 2 / 4
    w = nu - R(c) * k
    E = np.array([np.exp(C(1j) * w * cn[i] * tau) for i in range(s)])            # (s, n)
    us = soliton_hat(k, c, eta, R)
    r = np.array([E[i] - 1 - tau * sum(A[i, j] * C(1j) * w * E[j] for j in range(s)) for i in range(s)]) * us
    e0 = (1 + sum(d[i] * (E[i] - 1) for i in range(s)) - np.exp(C(1j) * w * tau)) * us
    return r, e0, us, (A, b, cn, d)


def stage_inverse(k, A, tau, C):
    """M(k) = (I - z A)^{-1}, z = -i tau k^2, for an array of wavenumbers: stack (n, s, s)."""
    s = A.shape[0]
    z = -C(1j) * tau * k ** 2
    Mt = np.empty((k.size, s, s), dtype=C)
    for i in range(s):
        for j in range(s):
            Mt[:, i, j] = (1 if i == j else 0) - z * A[i, j]
    return p3.batched_inv(Mt)


def refine_kr(method, tau, c, eta, k0, R, C, iters=8):
    """Resonant wavenumber in the working precision: arg[R(-i tau k^2) exp(i w tau)] = 0 (mod 2 pi), by secant
    iteration from the double-precision root k0."""
    A, b, cn, d = p3.tableau(method, R)
    s = A.shape[0]
    tau_, c_ = R(tau), R(c)
    nu = R(eta) ** 2 + c_ ** 2 / 4
    one = np.ones(s, dtype=C)

    def f(k):
        k = R(k)
        z = -C(1j) * tau_ * k * k
        Mi = p3.batched_inv((np.eye(s, dtype=C) - z * A.astype(C))[None])[0]
        Rz = 1 + z * (b.astype(C) @ (Mi @ one))
        return np.angle(Rz * np.exp(-C(1j) * (nu - c_ * k) * tau_))          # R(z) = exp(i w tau) at resonance

    x0, x1 = R(k0), R(k0) * (1 + R(1e-9))
    f0, f1 = f(x0), f(x1)
    for _ in range(iters):
        if f1 == f0:
            break
        x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
        f1 = f(x1)
    return x1, float(abs(f1))


def defect(method, tau, c, eta, kr, L=240.0, N=6144, prec="long", tol=None, maxit=400, x_shift=0.0, verbose=False):
    """Complete and first-order defects of one step on the continuous soliton, projected on kr (refined in the
    working precision).  x_shift moves the soliton (invariance check).  Returns a dict."""
    t0 = time.time()
    g = p3.Grid(L, N, False, prec)
    R, C = g.R, g.C
    tau_ = R(tau)
    tol = float(tol if tol is not None else (1e-24 if prec == "long" else 1e-20))
    krR, kres = refine_kr(method, tau, c, eta, kr, R, C)
    # grid quantities
    r, e0g, usg, (A, b, cn, d) = brackets(g.k, method, tau, c, eta, R, C)
    s = A.shape[0]
    sign = np.where(np.arange(N) % 2 == 0, R(1), R(-1))
    phase_x0 = np.exp(-C(1j) * (g.k - R(c) / 2) * R(x_shift))             # translation of the soliton
    rg = r * phase_x0 * sign / g.h                                          # FFT-convention coefficients
    Mg = stage_inverse(g.k, A, tau_, C)
    Omega = R(eta) ** 2 - R(c) ** 2 / 4
    us_x = [R(eta) / np.cosh(R(eta) * (g.x - R(x_shift) - R(c) * cn[i] * tau_))
            * np.exp(C(1j) * (R(c) * g.x / 2 + Omega * cn[i] * tau_)) for i in range(s)]
    ab2 = [u.real ** 2 + u.imag ** 2 for u in us_x]
    usq = [u * u for u in us_x]
    Vh = [-sum(Mg[:, i, l] * rg[l] for l in range(s)) for i in range(s)]    # Born stage corrections
    VhB = [v.copy() for v in Vh]

    def dN(i, V):
        aV = V.real ** 2 + V.imag ** 2
        u = us_x[i]
        return 2j * (2 * ab2[i] * V + usq[i] * np.conj(V) + 2 * u * aV + np.conj(u) * V * V + aV * V)

    hist = []
    for it in range(1, maxit + 1):
        V = [np.fft.ifft(v) for v in Vh]
        Gh = [np.fft.fft(dN(i, V[i])) for i in range(s)]
        for q in Gh:
            q[g.nyq] = 0
        new = [sum(Mg[:, i, l] * (tau_ * sum(A[l, m] * Gh[m] for m in range(s)) - rg[l]) for l in range(s))
               for i in range(s)]
        inc = max(float(np.max(np.abs(np.fft.ifft(a - bb)))) for a, bb in zip(new, Vh))
        Vh = new
        hist.append(inc)
        if verbose:
            print(it, inc, flush=True)
        if inc < tol or (it > 6 and inc >= 0.7 * hist[-4]):
            break
    V = [np.fft.ifft(v) for v in Vh]
    G = [dN(i, V[i]) for i in range(s)]
    ekx = np.exp(-C(1j) * krR * g.x)
    Gk = np.array([g.h * np.sum(q * ekx) for q in G])                      # G_i^(k_r), trapezoidal rule
    # closed-form parts at k_r
    karr = np.array([krR], dtype=R)
    rk, e0k, usk, _ = brackets(karr, method, tau, c, eta, R, C)
    ph_k = np.exp(-C(1j) * (krR - R(c) / 2) * R(x_shift))
    rk = rk[:, 0] * ph_k
    e0k = e0k[0] * ph_k
    Mk = stage_inverse(karr, A, tau_, C)[0]
    dB = e0k - d.astype(C) @ (Mk @ rk)
    wv = tau_ * (b.astype(C) @ Mk)                                          # tau b^T (I - zA)^{-1}
    corr = wv @ Gk
    dfull = dB + corr
    # linearised correction: G linear in the Born stage corrections
    VB = [np.fft.ifft(v) for v in VhB]
    GL = [2j * (2 * ab2[i] * VB[i] + usq[i] * np.conj(VB[i])) for i in range(s)]
    corr_lin = wv @ np.array([g.h * np.sum(q * ekx) for q in GL])
    # first-order estimate of p3 (double precision, exact-resonance formula)
    nu = eta ** 2 + c ** 2 / 4
    AB, Wabs, vrel = p3.born(method, float(tau), float(c), nu, float(krR), float(eta))
    q = float(krR) - c / 2
    WNs = Wabs * math.pi * (eta ** 2 + q ** 2) / math.cosh(min(700.0, abs(math.pi * q / (2 * eta))))
    out = dict(method=method, tau=float(tau), c=float(c), eta=float(eta), kr=float(krR), kr_res=kres, L=float(L), N=int(N),
               prec=prec, x_shift=float(x_shift), iters=len(hist), inc_last=hist[-1], inc_hist=hist[:60],
               dB_abs=float(abs(dB)), WNs=WNs, born_rel=float(abs(dB)) / WNs - 1,
               d_abs=float(abs(dfull)), S_D=float(abs(dfull) / abs(dB)),
               corr_re=float((corr / dB).real), corr_im=float((corr / dB).imag),
               corr_lin_re=float((corr_lin / dB).real), corr_lin_im=float((corr_lin / dB).imag),
               S_lin=float(abs(dB + corr_lin) / abs(dB)),
               V_max=max(float(np.max(np.abs(v))) for v in V), A_B=AB, vrel=vrel, A_D=float(abs(dfull)) / (float(tau) * abs(vrel)),
               cpu=time.time() - t0)
    return out


def relax(method, tau, c, eta, kr, nsteps=None, L=240.0, N=6144, prec="long", tol=None, maxit=200, frac=0.9):
    """Exploratory diagnostic (a posteriori, not part of the frozen criteria).  Evolve the deviation w_n = u_n - u_s(t_n)
    from w_0 = 0 in the frame moving with speed c and rotating with frequency nu (soliton at rest), with the same
    decomposition as defect(): V = M [1 w_n + tau A G - r],  w_{n+1} = S [e0 + w_n + sum_i d_i (V_i - w_n)],
    S = exp(i k c tau - i nu tau).  At exact resonance the linear propagator is the identity at k_r, so the increment
    Delta_n = w_{n+1}^(k_r) - w_n^(k_r) is the radiation produced in step n; Delta_0 is the one-step defect, and once
    the core has settled |Delta_n| / (tau |v_rel|) is the radiated amplitude.  The transform at the non-grid wavenumber
    k_r is a sum over the box, which changes when a wave crosses its edge, so the run stops before the fastest linear
    wave (largest |2 k theta'(tau k^2) - c| on the grid) can travel a fraction frac of the half box.  Returns the
    increments relative to delta_B, S_n, and relative to the first-order estimate with the instantaneous width of the
    soliton (2 amp^2 / core mass, amp from a parabola through the three largest samples), S_inst_n, which is comparable
    with the measured A/A_B when the soliton started from the continuous profile keeps breathing; plateaus are means
    over the second half of the run."""
    t0 = time.time()
    g = p3.Grid(L, N, False, prec)
    R, C = g.R, g.C
    tau_ = R(tau)
    tol = float(tol if tol is not None else (1e-24 if prec == "long" else 1e-20))
    krR, kres = refine_kr(method, tau, c, eta, kr, R, C)
    r, e0, us, (A, b, cn, d) = brackets(g.k, method, tau, c, eta, R, C)
    s = A.shape[0]
    sign = np.where(np.arange(N) % 2 == 0, R(1), R(-1))
    rg, e0g = r * sign / g.h, e0 * sign / g.h
    Mg = stage_inverse(g.k, A, tau_, C)
    Omega = R(eta) ** 2 - R(c) ** 2 / 4
    nu = R(eta) ** 2 + R(c) ** 2 / 4
    us_x = [R(eta) / np.cosh(R(eta) * (g.x - R(c) * cn[i] * tau_)) * np.exp(C(1j) * (R(c) * g.x / 2 + Omega * cn[i] * tau_))
            for i in range(s)]
    ab2 = [u.real ** 2 + u.imag ** 2 for u in us_x]
    usq = [u * u for u in us_x]
    Sh = np.exp(C(1j) * (g.k * R(c) * tau_ - nu * tau_))
    ekx = np.exp(-C(1j) * krR * g.x)
    karr = np.array([krR], dtype=R)
    rk, e0k, usk, _ = brackets(karr, method, tau, c, eta, R, C)
    Mk = stage_inverse(karr, A, tau_, C)[0]
    dB = e0k[0] - d.astype(C) @ (Mk @ rk[:, 0])
    vrel = float(2 * float(krR) * p3.dtheta(tau * float(krR) ** 2, method) - c)
    kk = np.asarray(g.k, dtype=float)
    vmax = float(np.max(np.abs(2 * kk * p3.dtheta(tau * kk ** 2, method) - c)))
    if nsteps is None:
        nsteps = int(frac * (L / 2) / (vmax * tau))

    def dN(i, V):
        aV = V.real ** 2 + V.imag ** 2
        u = us_x[i]
        return 2j * (2 * ab2[i] * V + usq[i] * np.conj(V) + 2 * u * aV + np.conj(u) * V * V + aV * V)

    wh = np.zeros(N, dtype=C)
    Vh = [-sum(Mg[:, i, l] * rg[l] for l in range(s)) for i in range(s)]
    wk = [C(0)]
    its = []
    us0 = R(eta) / np.cosh(R(eta) * g.x) * np.exp(C(1j) * R(c) * g.x / 2)

    def eta_interp(u):
        """2 amp^2 / core mass with the peak amplitude interpolated by a parabola through the three largest samples."""
        a = np.abs(u)
        i = int(np.argmax(a))
        y0, y1, y2 = float(a[i - 1]), float(a[i]), float(a[i + 1])
        den = y0 - 2 * y1 + y2
        amp = y1 - (y0 - y2) ** 2 / (8 * den) if den != 0 else y1
        xp = float(g.x[i]) + ((y0 - y2) / (2 * den) if den != 0 else 0.0) * float(g.h)
        core = np.abs(g.x - R(xp)) < 15.0
        return 2 * amp ** 2 / float(g.h * np.sum(u.real[core] ** 2 + u.imag[core] ** 2))

    etas = [eta_interp(us0)]
    wh_mid = None
    for n in range(nsteps):
        if n == nsteps // 2:
            wh_mid = wh.copy()
        hist = []
        for it in range(1, maxit + 1):
            V = [np.fft.ifft(v) for v in Vh]
            Gh = [np.fft.fft(dN(i, V[i])) for i in range(s)]
            for q in Gh:
                q[g.nyq] = 0
            new = [sum(Mg[:, i, l] * (wh + tau_ * sum(A[l, m] * Gh[m] for m in range(s)) - rg[l]) for l in range(s))
                   for i in range(s)]
            inc = max(float(np.max(np.abs(np.fft.ifft(a - bb)))) for a, bb in zip(new, Vh))
            Vh = new
            hist.append(inc)
            if inc < tol or (it > 6 and inc >= 0.7 * hist[-4]):
                break
        its.append(it)
        wh = (e0g + wh + sum(d[i] * (Vh[i] - wh) for i in range(s))) * Sh
        wh[g.nyq] = 0
        wx = np.fft.ifft(wh)
        wk.append(g.h * np.sum(wx * ekx))
        etas.append(eta_interp(us0 + wx))
    wk = np.array(wk)
    D = np.diff(wk) / dB
    Sn = np.abs(D)
    # effective width of the settled soliton with the estimator of phases 2 and 3B (peak and core mass), so that the
    # plateau can be referred to the first-order estimate of the soliton actually radiating, as S_meas is; and the
    # increments referred step by step to the estimate with the instantaneous width (interpolated peak)
    qr = float(krR) - c / 2
    fB = lambda e_: (e_ ** 2 + qr ** 2) / math.cosh(min(700.0, math.pi * abs(qr) / (2 * e_)))
    et = np.array(etas)
    f_n = np.array([fB(0.5 * (et[n] + et[n + 1])) / fB(float(eta)) for n in range(nsteps)])
    Sn_inst = Sn / f_n
    h2i = Sn_inst[nsteps // 2:]

    def eta_eff(u):
        xp, amp, _ = p3.peak(g, u)
        core = np.abs(g.x - xp) < 15.0
        return 2 * float(amp) ** 2 / float(g.h * np.sum(u.real[core] ** 2 + u.imag[core] ** 2))

    eta_x = eta_eff(us0 + np.fft.ifft(wh))
    eta_x_mid = eta_eff(us0 + np.fft.ifft(wh_mid)) if wh_mid is not None else None
    eta_x0 = eta_eff(us0)
    nu_f = float(eta ** 2 + c ** 2 / 4)
    AB_ratio_relax = p3.born(method, float(tau), float(c), nu_f, float(krR), eta_x)[0] / \
        p3.born(method, float(tau), float(c), nu_f, float(krR), float(eta))[0]
    h2 = Sn[nsteps // 2:]
    q3, q4 = Sn[nsteps // 2:3 * nsteps // 4], Sn[3 * nsteps // 4:]
    return dict(method=method, tau=float(tau), c=float(c), eta=float(eta), kr=float(krR), vrel=vrel, vmax=vmax, nsteps=int(nsteps),
                L=float(L), N=int(N), S_n=[float(q) for q in Sn], phase_n=[float(np.angle(q)) for q in D],
                S_plateau=float(h2.mean()), S_plateau_std=float(h2.std()), S_q3=float(q3.mean()), S_q4=float(q4.mean()),
                S_mean_increment=float(abs(wk[-1] - wk[nsteps // 2]) / (nsteps - nsteps // 2) / abs(dB)),
                eta_x=eta_x, eta_x_mid=eta_x_mid, eta_x0=eta_x0, AB_ratio_relax=AB_ratio_relax,
                S_rel=float(h2.mean()) / AB_ratio_relax, S_inst_plateau=float(h2i.mean()), S_inst_std=float(h2i.std()),
                S_inst_q3=float(Sn_inst[nsteps // 2:3 * nsteps // 4].mean()), S_inst_q4=float(Sn_inst[3 * nsteps // 4:].mean()),
                eta_interp_end=float(et[-1]), eta_interp_range=[float(et[nsteps // 2:].min()), float(et[nsteps // 2:].max())],
                S_inst_n=[float(q) for q in Sn_inst],
                it_max=int(max(its)), dB_abs=float(abs(dB)), wmax=float(np.max(np.abs(np.fft.ifft(wh)))), cpu=time.time() - t0)


def direct_step(method, tau, c, eta, kr, L=240.0, N=6144, prec="long", tol=2e-18, maxit=400):
    """Independent check: one step of p3.Scheme on the sampled soliton and the trapezoidal transform at kr of
    u_{n+1} - u_s(., tau) (no decomposition)."""
    g = p3.Grid(L, N, False, prec)
    R, C = g.R, g.C
    tau_ = R(tau)
    sch = p3.Scheme(method, g, tau, tol, maxit)
    Omega = R(eta) ** 2 - R(c) ** 2 / 4
    u0 = R(eta) / np.cosh(R(eta) * g.x) * np.exp(C(1j) * R(c) * g.x / 2)
    uh = np.fft.fft(u0)
    uh[g.nyq] = 0
    vh, st, it, dd = sch.step(uh, sch.guess(uh, None))
    u1 = np.fft.ifft(vh)
    ue = R(eta) / np.cosh(R(eta) * (g.x - R(c) * tau_)) * np.exp(C(1j) * (R(c) * g.x / 2 + Omega * tau_))
    krR, _ = refine_kr(method, tau, c, eta, kr, R, C)
    dk = g.h * np.sum((u1 - ue) * np.exp(-C(1j) * krR * g.x))
    # round-off floor: the same sum at wavenumbers where the defect is far below round-off (|k| near k_max)
    floor = max(float(abs(g.h * np.sum((u1 - ue) * np.exp(-C(1j) * kk * g.x)))) for kk in
                (R(0.8) * g.k.max(), -R(0.8) * g.k.max(), R(0.7) * g.k.max()))
    return dict(d_abs=float(abs(dk)), floor=floor, iters=it, inc=dd, d_complex=(float(dk.real), float(dk.imag)))


if __name__ == "__main__":
    P = json.loads(sys.argv[1])
    print(json.dumps(defect(**P), default=float))
