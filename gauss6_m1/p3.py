"""Phase 3A: time-step-induced resonant radiation of NLS solitons with s-stage Gauss-Legendre methods.
Generalisation of p2.py (phases 1 and 2), which it reproduces bit for bit for "mid" and "g4".

Methods: "mid" (implicit midpoint, s = 1) and "g4" (s = 2) keep the hand-coded paths of p2.py; "g6", "g8",
"g10", "g12" are the Gauss methods with s = 3..6 stages; "gauss<s>" forces the general path for any s and is
used to check it against the hand-coded ones. The tableau is computed with 60-digit decimal arithmetic and
rounded to the working precision; the stage matrices (I - tau L A)^{-1} are inverted mode by mode by
Gauss-Jordan elimination with partial pivoting in the working precision.

Equation  i u_t + u_xx + 2|u|^2 u = 0  on the periodic box [-L/2, L/2), Fourier pseudospectral in space,
optionally with exact dealiasing of the cubic term (zero padding to 2N). The stage equations are solved by
fixed-point iteration with the linear part inverted exactly; a step whose iteration does not reach the
tolerance (max-norm of the stage increment in physical space) within maxit iterations raises StageFailure.
Working precision: IEEE double ("double") or x87 extended ("long", numpy longdouble, eps = 1.08e-19).

Initial data
  sech  : continuous soliton eta sech(eta (x - x0)) exp(i c x / 2);
  nre   : regularised relative equilibrium of the one-step map in the comoving, co-rotating frame,
          D exp(-i nu tau) S_c Phi_tau(phi) = phi, with a spectral damping D localised at the resonant
          wavenumbers (outgoing wake decaying over ell_w), computed by Newton-GMRES (nre_solve);
  exact : for c = 0, the exact stationary state of the scheme, u_n = rho R(i lam tau)^n psi,
          psi = sqrt(lam) sech(sqrt(lam) x), |rho| = 1/|s_j|, s = (I - z A)^{-1} 1 at z = i lam tau
          (only for s <= 2, where all stage factors have the same modulus);
  packet: small-amplitude Gaussian wave packet (linear diagnostics of the sponges).

Resonance: a linear mode exp(ikx) gains per step the phase -theta(tau k^2), with R(-iy) = exp(-i theta(y)).
With soliton lab speed c_s and centre phase rate nu, phase locking requires
F(k) = theta(tau k^2) - c_s tau k + nu tau  in  2 pi Z.

Run output: one JSON line (parameters, solver statistics, conservation) and an npz file with the tracking
series (centre, amplitude, unwrapped centre phase, core mass, mass absorbed by the sponges, in total and
separately by the sponge ahead of the soliton, x > 0, and the one behind it, x < 0), snapshots, and the
phase-locked average of the field in the soliton frame (Hann-weighted over [t1, T]), from which amplitudes
can be measured on either side of the soliton.

Usage: python3 p3.py run '<json>'   |   python3 p3.py nre '<json>'
"""
import sys, json, time, math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, gmres


class StageFailure(RuntimeError):
    """The stage fixed-point iteration did not reach the requested tolerance."""


def dtypes(prec):
    if prec == "double":
        return np.float64, np.complex128
    if prec == "long":
        if np.finfo(np.longdouble).eps > 1e-18:
            raise RuntimeError("numpy longdouble is not an extended format on this platform")
        return np.longdouble, np.clongdouble
    raise ValueError(prec)


# ---------------------------------------------------------------- Gauss-Legendre methods
SPECIAL = ("mid", "g4")                                   # hand-coded paths, identical to p2.py


def n_stages(method):
    """Number of stages of a method name: "mid" 1, "g4" 2, "g6" 3, "g8" 4, ..., "gauss<s>" s."""
    if method == "mid":
        return 1
    if method == "g4":
        return 2
    if method.startswith("gauss") and method[5:].isdigit():
        s = int(method[5:])
    elif method.startswith("g") and method[1:].isdigit() and int(method[1:]) % 2 == 0 and int(method[1:]) >= 6:
        s = int(method[1:]) // 2
    else:
        raise ValueError(f"unknown method {method!r}")
    if not 1 <= s <= 8:
        raise ValueError(f"unsupported number of stages in {method!r}")
    return s


def _dec_solve(M, rhs):
    """Solutions x of M x = r for each r in rhs, by Gauss-Jordan elimination with partial pivoting (Decimal)."""
    n = len(M)
    W = [list(M[i]) + [r[i] for r in rhs] for i in range(n)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(W[i][k]))
        W[k], W[p] = W[p], W[k]
        piv = W[k][k]
        W[k] = [v / piv for v in W[k]]
        for i in range(n):
            if i != k and W[i][k] != 0:
                f = W[i][k]
                W[i] = [vi - f * vk for vi, vk in zip(W[i], W[k])]
    return [[W[i][n + j] for i in range(n)] for j in range(len(rhs))]


@lru_cache(maxsize=None)
def gauss_tableau(s):
    """Butcher tableau of the s-stage Gauss-Legendre method and the row b^T A^{-1}, as decimal strings with
    40 significant digits: nodes by Newton iteration on the Legendre polynomial P_s (60-digit arithmetic),
    b from the quadrature conditions B(s) and A from the simplifying conditions C(s), A V = C with
    V_ij = c_i^j and C_ij = c_i^(j+1)/(j+1), j = 0..s-1."""
    with localcontext() as ctx:
        ctx.prec = 60
        xs = []
        for x0 in np.polynomial.legendre.leggauss(s)[0]:
            x = Decimal(repr(float(x0)))
            for _ in range(100):
                p0, p1 = Decimal(1), x
                for n in range(2, s + 1):
                    p0, p1 = p1, ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
                dp = s * (x * p1 - p0) / (x * x - 1) if s > 1 else Decimal(1)
                dx = p1 / dp
                x -= dx
                if abs(dx) < Decimal(10) ** -55:
                    break
            xs.append(x)
        c = sorted((1 + x) / 2 for x in xs)
        VT = [[c[i] ** j for i in range(s)] for j in range(s)]           # transpose of V_ij = c_i^j
        b = _dec_solve(VT, [[Decimal(1) / (j + 1) for j in range(s)]])[0]
        A = _dec_solve(VT, [[c[i] ** (j + 1) / (j + 1) for j in range(s)] for i in range(s)])   # rows of A
        AT = [[A[j][i] for j in range(s)] for i in range(s)]
        w = _dec_solve(AT, [b])[0]                                        # A^T w = b, w^T = b^T A^{-1}
        f = lambda v: format(v, ".40e")
        return dict(A=tuple(tuple(f(v) for v in row) for row in A), b=tuple(f(v) for v in b),
                    c=tuple(f(v) for v in c), bainv=tuple(f(v) for v in w))


def tableau(method, dtype=float):
    """(A, b, c, b^T A^{-1}) of a method as numpy arrays of the requested real dtype."""
    t = gauss_tableau(n_stages(method))
    cv = lambda v: dtype(v) if dtype is not float else float(Decimal(v))
    return (np.array([[cv(v) for v in row] for row in t["A"]], dtype=dtype), np.array([cv(v) for v in t["b"]], dtype=dtype),
            np.array([cv(v) for v in t["c"]], dtype=dtype), np.array([cv(v) for v in t["bainv"]], dtype=dtype))


def pade_coeffs(s):
    """Coefficients a_j of the numerator P_s(z) = sum_j a_j z^j of the diagonal Pade approximant of exp(z),
    R(z) = P_s(z)/P_s(-z), which is the stability function of the s-stage Gauss method."""
    f = math.factorial
    return [Fraction(f(2 * s - j) * f(s), f(2 * s) * f(j) * f(s - j)) for j in range(s + 1)]


@lru_cache(maxsize=None)
def pade_roots(s):
    """Roots of P_s (all in the open left half-plane), polished by Newton iteration."""
    a = [float(v) for v in pade_coeffs(s)]
    P = np.polynomial.Polynomial(a)
    dP = P.deriv()
    out = []
    for z in np.roots(a[::-1]):
        for _ in range(8):
            z = z - P(z) / dP(z)
        out.append(complex(z))
    return tuple(out)


def batched_inv(Mt):
    """Inverses of a stack (n, s, s) of small matrices by Gauss-Jordan elimination with partial pivoting,
    in the dtype of the input (numpy.linalg does not support long double)."""
    n, s, _ = Mt.shape
    W = np.concatenate([Mt, np.broadcast_to(np.eye(s, dtype=Mt.dtype), (n, s, s))], axis=2).copy()
    idx = np.arange(n)
    for col in range(s):
        piv = col + np.argmax(np.abs(W[:, col:, col]), axis=1)
        top = W[idx, col, :].copy()
        W[idx, col, :] = W[idx, piv, :]
        W[idx, piv, :] = top
        W[:, col, :] /= W[:, col, col].copy()[:, None]
        for r in range(s):
            if r != col:
                W[:, r, :] -= W[:, r, col].copy()[:, None] * W[:, col, :]
    return W[:, :, s:]


# ---------------------------------------------------------------- linear symbols (double precision)
def theta(y, method):
    """Continuous phase per step of a linear mode, y = tau k^2 >= 0; R(-iy) = exp(-i theta(y)).
    General case: theta(y) = 2 sum_j atan2(y - Im r_j, -Re r_j) over the roots r_j of P_s."""
    y = np.asarray(y, dtype=float)
    if method == "mid":                                   # R(z) = (1 + z/2)/(1 - z/2)
        return 2.0 * np.arctan2(y / 2.0, 1.0)
    if method == "g4":                                    # R(z) = (1 + z/2 + z^2/12)/(1 - z/2 + z^2/12)
        return 2.0 * np.arctan2(y / 2.0, 1.0 - y ** 2 / 12.0)
    return 2.0 * sum(np.arctan2(y - r.imag, -r.real) for r in pade_roots(n_stages(method)))


def dtheta(y, method):
    y = np.asarray(y, dtype=float)
    if method == "mid":
        return 1.0 / (1.0 + y ** 2 / 4.0)
    if method == "g4":
        return (1.0 + y ** 2 / 12.0) / ((1.0 - y ** 2 / 12.0) ** 2 + y ** 2 / 4.0)
    return 2.0 * sum(-r.real / (r.real ** 2 + (y - r.imag) ** 2) for r in pade_roots(n_stages(method)))


def theta_crossings(method, j=1, ymax=1e4):
    """Finite values y* with theta(y*) = 2 pi j (R(-iy*) = 1), if any."""
    ys = np.concatenate([np.linspace(0.0, 50.0, 50001)[1:], np.geomspace(50.0, ymax, 20001)[1:]])
    F = theta(ys, method) - 2 * np.pi * j
    out = []
    for i in np.where(np.sign(F[:-1]) * np.sign(F[1:]) < 0)[0]:
        out.append(brentq(lambda y: float(theta(y, method)) - 2 * np.pi * j, ys[i], ys[i + 1], xtol=1e-14))
    return out


def roots_all(method, tau, cs, nu, kmax, npts=400001):
    """All k with |k| < kmax and theta(tau k^2) - cs tau k + nu tau = 2 pi m; relative group velocity."""
    kk = np.linspace(-kmax, kmax, npts)
    F = theta(tau * kk ** 2, method) - cs * tau * kk + nu * tau
    out = []
    for m in range(int(np.floor(F.min() / (2 * np.pi))), int(np.ceil(F.max() / (2 * np.pi))) + 1):
        gg = F - 2 * np.pi * m
        for j in np.where(np.sign(gg[:-1]) * np.sign(gg[1:]) < 0)[0]:
            f = lambda q: float(theta(tau * q * q, method)) - cs * tau * q + nu * tau - 2 * np.pi * m
            kr = brentq(f, kk[j], kk[j + 1], xtol=1e-13)
            out.append(dict(m=m, k=kr, vrel=float(2 * kr * dtheta(tau * kr ** 2, method)) - cs))
    return out


# ---------------------------------------------------------------- grid and nonlinearity
class Grid:
    def __init__(self, L, N, dealias=False, prec="double"):
        R, C = dtypes(prec)
        self.R, self.C, self.prec, self.dealias = R, C, prec, bool(dealias)
        self.L, self.N = float(L), int(N)
        self.pi = np.arccos(R(-1))
        self.h = R(L) / R(N)
        self.x = (np.arange(N).astype(R) - R(N // 2)) * self.h
        j = np.concatenate([np.arange(0, N // 2), np.arange(-(N // 2), 0)]).astype(R)
        self.k = (2 * self.pi / R(L)) * j
        self.k2 = self.k ** 2
        self.nyq = N // 2

    def maxabs(self, vh):
        return float(np.max(np.abs(np.fft.ifft(vh))))

    def nl_hat(self, uh):
        """FFT of 2i|u|^2 u with the Nyquist mode set to zero (exactly dealiased if requested)."""
        if not self.dealias:
            u = np.fft.ifft(uh)
            w = np.fft.fft(2j * (u.real ** 2 + u.imag ** 2) * u)
            w[self.nyq] = 0
            return w
        N, M, hh = self.N, 2 * self.N, self.N // 2
        up = np.zeros(M, self.C)
        up[:hh] = uh[:hh]
        up[M - (hh - 1):] = uh[N - (hh - 1):]
        u = np.fft.ifft(up) * 2
        w = np.fft.fft(2j * (u.real ** 2 + u.imag ** 2) * u) / 2
        out = np.zeros(N, self.C)
        out[:hh] = w[:hh]
        out[N - (hh - 1):] = w[M - (hh - 1):]
        return out


# ---------------------------------------------------------------- integrators
class Scheme:
    """s-stage Gauss method; stage equations by fixed-point iteration with the linear part inverted exactly.
    "mid" and "g4" use the hand-coded formulas of p2.py; the general path stores, for every Fourier mode,
    M(k) = (I - tau L(k) A)^{-1}, L(k) = -i k^2, iterates U_i = sum_l M_il (u + tau sum_j a_lj N(U_j)) and
    updates u + sum_i (b^T A^{-1})_i (U_i - u)."""

    def __init__(self, method, g, tau, tol, maxit):
        R = g.R
        self.method, self.g, self.tol, self.maxit = method, g, float(tol), int(maxit)
        self.s = n_stages(method)
        self.tau = tau = R(tau)
        Lk = -1j * g.k2
        if method not in SPECIAL:
            s = self.s
            A, b, c, bai = tableau(method, R)
            self.A = [[A[i, j] for j in range(s)] for i in range(s)]
            self.cst = tuple(c)
            self.bainv = tuple(bai)
            Mt = np.empty((g.N, s, s), dtype=g.C)
            for i in range(s):
                for j in range(s):
                    Mt[:, i, j] = (R(1) if i == j else R(0)) - tau * A[i, j] * Lk
            Mi = batched_inv(Mt)
            self.M = [[Mi[:, i, j].copy() for j in range(s)] for i in range(s)]
        elif method == "mid":
            self.den_inv = 1 / (1 - tau * Lk / 2)
            self.num = 1 + tau * Lk / 2
            self.cst = (R(1),)                               # the unknown is the new state
        elif method == "g4":
            s3 = np.sqrt(R(3))
            a11 = a22 = R(1) / 4
            a12, a21 = R(1) / 4 - s3 / 6, R(1) / 4 + s3 / 6
            self.a = (a11, a12, a21, a22)
            self.cst = (R(1) / 2 - s3 / 6, R(1) / 2 + s3 / 6)
            self.bainv = (-s3, s3)                           # b^T A^{-1}
            D = (1 - tau * a11 * Lk) * (1 - tau * a22 * Lk) - tau ** 2 * a12 * a21 * Lk ** 2
            Di = 1 / D
            self.m11, self.m12 = (1 - tau * a22 * Lk) * Di, tau * a12 * Lk * Di
            self.m21, self.m22 = tau * a21 * Lk * Di, (1 - tau * a11 * Lk) * Di
        else:
            raise ValueError(method)

    def guess(self, uh, uh_prev):
        if uh_prev is None:
            return tuple(uh for _ in self.cst)
        return tuple(uh + cj * (uh - uh_prev) for cj in self.cst)

    def _map(self, uh, st):
        g, tau = self.g, self.tau
        if self.method == "mid":
            return ((self.num * uh + tau * g.nl_hat((uh + st[0]) / 2)) * self.den_inv,)
        if self.method == "g4":
            a11, a12, a21, a22 = self.a
            N1, N2 = g.nl_hat(st[0]), g.nl_hat(st[1])
            r1 = uh + tau * (a11 * N1 + a12 * N2)
            r2 = uh + tau * (a21 * N1 + a22 * N2)
            return (self.m11 * r1 + self.m12 * r2, self.m21 * r1 + self.m22 * r2)
        s, A, M = self.s, self.A, self.M
        Nh = [g.nl_hat(q) for q in st]
        r = [uh + tau * sum(A[i][j] * Nh[j] for j in range(s)) for i in range(s)]
        return tuple(sum(M[i][l] * r[l] for l in range(s)) for i in range(s))

    def update(self, uh, st):
        if self.method == "mid":
            return st[0]
        if self.method == "g4":
            return uh + self.bainv[0] * (st[0] - uh) + self.bainv[1] * (st[1] - uh)
        return uh + sum(bi * (q - uh) for bi, q in zip(self.bainv, st))

    def step(self, uh, guess):
        st, d = guess, float("inf")
        for it in range(1, self.maxit + 1):
            new = self._map(uh, st)
            d = max(self.g.maxabs(a - b) for a, b in zip(new, st))
            st = new
            if d < self.tol:
                return self.update(uh, st), st, it, d
        raise StageFailure(f"{self.method}: stage iteration did not reach tol={self.tol:.1e} in "
                           f"{self.maxit} iterations (last increment {d:.3e})")

    def residual(self, uh, st):
        """Fixed-point residual of converged stages (max-norm of one further increment)."""
        new = self._map(uh, st)
        return max(self.g.maxabs(a - b) for a, b in zip(new, st))


def stability_and_stages(method, z):
    """R(z) and the stage vector s = (I - zA)^{-1} 1 (scalar complex z, any precision)."""
    if method == "mid":
        return (1 + z / 2) / (1 - z / 2), [1 / (1 - z / 2)]
    if method == "g4":
        s3 = np.sqrt(z.real.dtype.type(3)) if hasattr(z, "real") else np.sqrt(3.0)
        det = 1 - z / 2 + z * z / 12
        return (1 + z / 2 + z * z / 12) / det, [(1 - z * s3 / 6) / det, (1 + z * s3 / 6) / det]
    z = np.asarray(z)
    C = z.dtype if np.iscomplexobj(z) else np.result_type(z.dtype, np.complex64)
    Rt = np.finfo(C).dtype.type
    A, b, c, _ = tableau(method, Rt)
    s = A.shape[0]
    Mi = batched_inv((np.eye(s, dtype=C) - z * A.astype(C))[None, :, :])[0]
    sv = Mi @ np.ones(s, dtype=C)
    return 1 + z * (b.astype(C) @ sv), list(sv)


def born(method, tau, c, nu, kr, eta):
    """First-order estimate of the radiated amplitude at the resonant root k_r (double precision): the local
    error of one step applied to the continuous soliton, projected on k_r (the linear parts cancel at
    resonance), |W(k_r) N_s(k_r)| / (tau |v_rel|), W = tau b^T (I - zA)^{-1} exp(i w tau c_nodes),
    z = -i tau k_r^2, w = nu - c k_r, |N_s(k)| = pi (eta^2 + q^2) sech(pi q / (2 eta)), q = k - c/2.
    Returns (A_B, |W|, v_rel)."""
    A, b, cn, _ = tableau(method, float)
    s = A.shape[0]
    z = -1j * tau * kr ** 2
    W = tau * b @ np.linalg.solve(np.eye(s) - z * A, np.exp(1j * (nu - c * kr) * tau * cn))
    q = kr - c / 2
    Ns = math.pi * (eta ** 2 + q ** 2) / math.cosh(min(700.0, abs(math.pi * q / (2 * eta))))
    vrel = 2 * kr * float(dtheta(tau * kr ** 2, method)) - c
    return abs(W) * Ns / (tau * abs(vrel)), abs(W), vrel


def peak(g, u):
    a = np.abs(u)
    i = int(np.argmax(a))
    n = g.N
    y0, y1, y2 = a[(i - 1) % n], a[i], a[(i + 1) % n]
    den = y0 - 2 * y1 + y2
    dx = (y0 - y2) / (2 * den) if den != 0 else 0
    return g.x[i] + dx * g.h, y1, i


def band_rms(g, u, kc, xa, xb, dk=0.4, taper=3.0):
    """RMS over [xa + 2 taper, xb - 2 taper] of u windowed on [xa, xb] and band-passed around kc;
    also the modulus of the windowed spectrum."""
    R = g.R
    w = (np.tanh((g.x - R(xa)) / R(taper)) - np.tanh((g.x - R(xb)) / R(taper))) / 2
    uw = np.fft.fft(w * u)
    ub = np.fft.ifft(uw * np.exp(-((g.k - R(kc)) / R(dk)) ** 2))
    inside = (g.x > R(xa + 2 * taper)) & (g.x < R(xb - 2 * taper))
    return float(np.sqrt(np.mean(ub.real[inside] ** 2 + ub.imag[inside] ** 2))), np.abs(uw)


def kpeak(g, spec, kc, half=1.0):
    sel = (g.k > kc - half) & (g.k < kc + half)
    return float(g.k[sel][np.argmax(spec[sel])])


# ---------------------------------------------------------------- regularised relative equilibrium
def nre_solve(Q):
    """Steady radiating state of the one-step map in the comoving, co-rotating frame, regularised by a
    spectral damping D(k) = exp(-tau gamma(k)) localised at the resonant wavenumbers:
        H(phi) = D exp(-i nu tau) S_c Phi_tau(phi) - phi = 0,
    gamma(k) = sum_r (|v_rel,r| / ell_w) exp(-((k - k_r)/delta)^2), so that the outgoing wake decays over
    the length ell_w behind the soliton (limiting-absorption selection of the outgoing solution; no spectral
    hole is cut in the soliton). Newton-GMRES on the 2N real unknowns, Jacobian by central differences,
    preconditioner 1/(D exp(-i nu tau) S_c R(-i tau k^2) - 1). Because the step conserves mass and momentum,
    the residual cannot vanish while the damped wake carries them away; the right-hand side is therefore
    projected off span{phi, k phi} (approximate left null vectors) and the update off span{i phi, i k phi}
    (phase and translation). Newton stops at stagnation; the remaining residual is reported, split into
    its part along those directions and the rest. Returns (phi in physical space, info)."""
    t0 = time.time()
    method, tau = Q["method"], float(Q["tau"])
    L, N, dealias = float(Q.get("L", 240.0)), int(Q.get("N", 6144)), bool(Q.get("dealias", False))
    c, nu, eta = float(Q["c"]), float(Q["nu"]), float(Q.get("eta", 1.0))
    x0, delta, ellw = float(Q.get("x0", L / 2 - 70.0)), float(Q.get("delta", 0.5)), float(Q.get("ellw", 20.0))
    g = Grid(L, N, dealias, "double")
    sch = Scheme(method, g, tau, float(Q.get("tol", 1e-14)), int(Q.get("maxit", 300)))
    k = g.k
    S, rot = np.exp(1j * k * c * tau), np.exp(1j * nu * tau)
    roots = roots_all(method, tau, c, nu, np.pi / float(g.h))
    gam = np.zeros(N)
    for r_ in roots:
        gam += abs(r_["vrel"]) / ellw * np.exp(-((k - r_["k"]) / delta) ** 2)
    E = np.exp(-tau * gam) * np.conj(rot) * S
    Mlin = E * np.exp(-1j * theta(tau * k ** 2, method)) - 1
    U = np.where(np.arange(N) != g.nyq)[0]
    nU = U.size
    ks = c / 2
    ph = np.fft.fft(eta / np.cosh(eta * (g.x - x0)) * np.exp(1j * ks * g.x))
    ph[g.nyq] = 0

    def re_guess(p):
        if method == "mid":
            return (rot * np.conj(S) * p,)
        return tuple(np.exp(1j * nu * tau * float(cj)) * np.exp(-1j * k * c * tau * float(cj)) * p
                     for cj in sch.cst)

    def H(p, guess=None):
        vh, st, it, d = sch.step(p, guess if guess is not None else re_guess(p))
        return E * vh - p, st

    def pack(v):
        return np.concatenate([v[U].real, v[U].imag])

    def unpack(z):
        v = np.zeros(N, complex)
        v[U] = z[:nU] + 1j * z[nU:]
        return v

    def basis(vs):
        out = []
        for v in vs:
            for e in out:
                v = v - (v @ e) * e
            out.append(v / np.linalg.norm(v))
        return out

    hist, ngm = [], 0
    for itn in range(int(Q.get("max_newton", 14))):
        Hh, st = H(ph)
        b = -pack(Hh)
        Yl = basis([pack(ph), pack(k * ph)])
        bp = b - sum((b @ y) * y for y in Yl)
        hist.append(dict(newton=itn, res=g.maxabs(Hh), res_perp=g.maxabs(unpack(bp))))
        if hist[-1]["res_perp"] < float(Q.get("newton_tol", 1e-14)):
            break
        if itn > 2 and hist[-1]["res_perp"] > 0.5 * hist[-2]["res_perp"]:
            break

        def mv(z):
            v = unpack(z)
            nv = g.maxabs(v)
            if nv == 0:
                return np.zeros_like(z)
            s = 1e-4 / nv
            Hp, _ = H(ph + s * v, st)
            Hm, _ = H(ph - s * v, st)
            return pack((Hp - Hm) / (2 * s))

        cnt = [0]
        Aop = LinearOperator((2 * nU, 2 * nU), matvec=mv, dtype=float)
        Mop = LinearOperator((2 * nU, 2 * nU), matvec=lambda z: pack(unpack(z) / np.where(Mlin == 0, 1, Mlin)),
                             dtype=float)
        z, info = gmres(Aop, bp, rtol=float(Q.get("gmres_rtol", 1e-8)), restart=150, maxiter=4, M=Mop,
                        callback=lambda r: cnt.__setitem__(0, cnt[0] + 1), callback_type="pr_norm")
        ngm += cnt[0]
        for e in basis([pack(1j * ph), pack(1j * k * ph)]):
            z = z - (z @ e) * e
        ph = ph + unpack(z)
        hist[-1].update(gmres_info=int(info), gmres_it=cnt[0])
    Hh, st = H(ph)
    phi = np.fft.ifft(ph)
    xp, amp, _ = peak(g, phi)
    mass = float(g.h * np.sum(np.abs(phi) ** 2))
    core = np.abs(g.x - xp) < 15.0
    Ncore = float(g.h * np.sum(np.abs(phi[core]) ** 2))
    eta_x = 2 * float(amp) ** 2 / Ncore
    for r_ in roots:
        r_["expo"] = np.pi * abs(r_["k"] - ks) / (2 * eta_x)
    roots.sort(key=lambda r_: r_["expo"])
    dom = roots[0]

    # amplitude of the damped wake on the side of each root (behind if v_rel < 0, ahead if v_rel > 0),
    # extrapolated to the centre with exp(-d / ell_w); the dominant root keeps the p2.py key "wake"
    def wake_of(r_):
        side = -1.0 if r_["vrel"] < 0 else 1.0
        out = []
        for d1, d2 in ((6.0, 26.0), (26.0, 46.0), (46.0, 66.0)):
            xa, xb = (xp - d2, xp - d1) if side < 0 else (xp + d1, xp + d2)
            A, _ = band_rms(g, phi, r_["k"], xa, xb, taper=2.0)
            dd = np.linspace(d1 + 4.0, d2 - 4.0, 201)
            fac = np.sqrt(np.mean(np.exp(-2 * dd / ellw)))
            out.append(dict(d1=d1, d2=d2, A=A, A0=A / fac))
        return out

    wake = wake_of(dom)
    wakes = [dict(m=r_["m"], k=r_["k"], vrel=r_["vrel"], expo=r_["expo"], wake=wake_of(r_)) for r_ in roots[:3]]
    b = -pack(Hh)
    Yl = basis([pack(ph), pack(k * ph)])
    bp = b - sum((b @ y) * y for y in Yl)
    info = dict(Q=Q, hist=hist, gmres_total=ngm, roots=roots[:6], res=g.maxabs(Hh), res_perp=g.maxabs(unpack(bp)),
                xp=float(xp), amp=float(amp), mass=mass, Ncore=Ncore, eta_x=eta_x, wake=wake, wakes=wakes,
                gamma_dom=abs(dom["vrel"]) / ellw, cpu=time.time() - t0)
    return phi, info


# ---------------------------------------------------------------- time stepping
def run(P):
    t_start = time.time()
    method, prec = P["method"], P.get("prec", "double")
    c, eta, tau, T = float(P.get("c", 4.0)), float(P.get("eta", 1.0)), float(P["tau"]), float(P["T"])
    L, N, dealias = float(P.get("L", 240.0)), int(P.get("N", 6144)), bool(P.get("dealias", False))
    tol, maxit = float(P.get("tol", 1e-14)), int(P.get("maxit", 300))
    init = P.get("init", "sech")
    sig0, ell = float(P.get("sigma0", 5.0)), float(P.get("ell", 30.0))
    x0 = float(P.get("x0", L / 2 - 70.0 if c != 0 else 0.0))
    nrec, t1 = int(P.get("nrec", 16)), float(P.get("t1", 0.5)) * T
    res_every = int(P.get("res_every", 25))
    g = Grid(L, N, dealias, prec)
    R, C = g.R, g.C
    sch = Scheme(method, g, tau, tol, maxit)
    ks = c / 2
    cf = float(P["cf"]) if "cf" in P else (float(2 * ks * dtheta(tau * ks ** 2, method)) if c != 0 else 0.0)
    shift = np.exp(1j * g.k * (R(cf) * sch.tau)) if cf != 0 else None
    r = np.clip((np.abs(g.x) - (R(L) / 2 - R(ell))) / R(ell), 0, 1)
    if P.get("sponge_profile", "quad") == "quad":            # sigma = sigma0 r^2 (C^1 at r = 0, kink at |x| = L/2)
        prof = r ** 2
    else:                                                     # C-infinity step, flat at r = 0 and r = 1
        f0 = np.where(r > 0, np.exp(-1 / np.where(r > 0, r, 1)), 0)
        f1 = np.where(r < 1, np.exp(-1 / np.where(r < 1, 1 - r, 1)), 0)
        prof = f0 / (f0 + f1)
    mask = np.exp(-sch.tau * R(sig0) * prof)
    aw = 1 - mask ** 2
    extra = {}
    if init == "sech":
        u0 = R(eta) / np.cosh(R(eta) * (g.x - R(x0))) * np.exp(1j * R(ks) * g.x)
    elif init == "exact":
        if c != 0:
            raise ValueError("exact stationary state requires c = 0")
        if sch.s > 2:
            raise ValueError("the exact stationary state exists only for s <= 2 (equal stage moduli)")
        lam = R(eta) ** 2
        Rz, s = stability_and_stages(method, C(1j) * lam * sch.tau)
        rho = 1 / np.abs(s[0])
        extra.update(rho=float(rho), stage_moduli=[float(np.abs(q)) for q in s])
        psi = np.sqrt(lam) / np.cosh(np.sqrt(lam) * (g.x - R(x0)))
        u0 = (rho * psi).astype(C)
    elif init == "nre":
        u0 = np.load(P["nre_file"])["phi"].astype(C)
        if u0.size != N:
            raise ValueError("NRE grid mismatch")
    elif init == "packet":
        a0, xs_, w0, k0 = (R(P.get("packet_amp", 1e-8)), R(P.get("packet_x", 0.0)), R(P.get("packet_w", 5.0)),
                           R(P["packet_k"]))
        u0 = a0 * np.exp(-((g.x - xs_) / w0) ** 2) * np.exp(1j * k0 * g.x)
    else:
        raise ValueError(init)
    uh = np.fft.fft(u0.astype(C))
    uh[g.nyq] = 0
    u = np.fft.ifft(uh)
    mass0 = g.h * np.sum(u.real ** 2 + u.imag ** 2)
    nsteps, n1 = int(round(T / tau)), int(round(t1 / tau))
    rec = sorted({int(round(nsteps * (j + 1) / nrec)) for j in range(nrec)})
    i_ref = int(np.argmin(np.abs(g.x - R(x0))))
    x_ref = g.x[i_ref]
    core_w = R(P.get("core", 15.0))
    tt = np.arange(nsteps + 1) * tau
    xp_a, amp_a, ph_a = np.zeros(nsteps + 1), np.zeros(nsteps + 1), np.zeros(nsteps + 1)
    nc_a, ab_a = np.zeros(nsteps + 1, R), np.zeros(nsteps + 1, R)
    abf_a, abb_a = np.zeros(nsteps + 1, R), np.zeros(nsteps + 1, R)
    front = g.x > 0                                           # sponge ahead of the soliton (c > 0)
    lock, wsum = np.zeros(N, C), 0.0
    snaps, snap_t = [], []
    state = dict(raw=None, unw=0.0)

    def track(n, uh, u):
        xp, amp, _ = peak(g, u)
        us = np.fft.ifft(uh * np.exp(1j * g.k * (xp - x_ref)))
        raw = float(np.angle(us[i_ref]))
        if state["raw"] is None:
            state["unw"] = raw
        else:
            state["unw"] += float(np.angle(np.exp(1j * (raw - state["raw"]))))
        state["raw"] = raw
        core = np.abs(g.x - xp) < core_w
        xp_a[n], amp_a[n], ph_a[n] = float(xp), float(amp), state["unw"]
        nc_a[n] = g.h * np.sum(u.real[core] ** 2 + u.imag[core] ** 2)
        return us, raw

    track(0, uh, u)
    uh_prev, its = None, np.zeros(nsteps, int)
    dmax, rmax, nres, absorbed = 0.0, 0.0, 0, R(0)
    ab_front, ab_back = R(0), R(0)
    for n in range(1, nsteps + 1):
        vh, st, it, d = sch.step(uh, sch.guess(uh, uh_prev))
        its[n - 1], dmax = it, max(dmax, d)
        if n % res_every == 0:
            rmax, nres = max(rmax, sch.residual(uh, st)), nres + 1
        if shift is not None:
            vh = vh * shift
        v = np.fft.ifft(vh)
        dab = (v.real ** 2 + v.imag ** 2) * aw
        absorbed += g.h * np.sum(dab)
        ab_front += g.h * np.sum(dab[front])
        ab_back += g.h * np.sum(dab[~front])
        vh = np.fft.fft(v * mask)
        vh[g.nyq] = 0
        uh_prev = uh * shift if shift is not None else uh
        uh = vh
        u = np.fft.ifft(uh)
        ab_a[n] = absorbed
        abf_a[n], abb_a[n] = ab_front, ab_back
        us, raw = track(n, uh, u)
        if n >= n1:
            w = float(np.sin(np.pi * (n - n1) / max(1, nsteps - n1)) ** 2)
            lock += w * us * np.exp(-1j * R(raw))
            wsum += w
        if n in rec:
            snaps.append(u.copy())
            snap_t.append(n * tau)
    lock /= wsum
    massN = g.h * np.sum(u.real ** 2 + u.imag ** 2)
    if init == "exact":
        lam = R(eta) ** 2
        Rz, s = stability_and_stages(method, C(1j) * lam * sch.tau)
        rho = 1 / np.abs(s[0])
        uex = rho * Rz ** nsteps * np.sqrt(lam) / np.cosh(np.sqrt(lam) * (g.x - R(x0)))
        core = np.abs(g.x - R(x0)) < 20
        extra["dev_exact"] = float(np.max(np.abs(u[core] - uex[core])))
    npz = P.get("npz")
    if npz:
        np.savez(npz, t=tt, xp=xp_a, amp=amp_a, phase=ph_a, Ncore=nc_a, absorbed=ab_a, ab_front=abf_a, ab_back=abb_a,
                 snap_t=np.array(snap_t), snaps=np.array(snaps), lock=lock, x_ref=np.array(float(x_ref)),
                 wsum=np.array(wsum))
    return dict(P=P, cf=cf, nsteps=nsteps, n1=n1, x_ref=float(x_ref), cpu=time.time() - t_start,
                it_mean=float(its.mean()), it_max=int(its.max()), it_p99=float(np.percentile(its, 99)),
                incr_max=dmax, res_max=rmax, nres=nres, mass0=float(mass0), massN=float(massN),
                absorbed=float(absorbed), absorbed_front=float(ab_front), absorbed_back=float(ab_back),
                mass_defect=float(massN + absorbed - mass0), npz=npz, **extra)


if __name__ == "__main__":
    mode, P = sys.argv[1], json.loads(sys.argv[2])
    if mode == "run":
        print(json.dumps(run(P), default=float), flush=True)
    else:
        phi, info = nre_solve(P)
        if P.get("out"):
            np.savez(P["out"], phi=phi)
        print(json.dumps(info, default=float), flush=True)
