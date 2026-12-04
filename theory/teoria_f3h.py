"""Phase 3H: numbers of the inner theory of the factor S = A/A_B (mpmath; about two minutes of computing).
  1. Non-degenerate resonances (finite y*, theta'(y*) > 0): S_inf = 1 - 2/p with p = q + 2, q the stage order; checks that
     beta_n(w*) = 0 for n <= q and beta_{q+1}(w*) != 0 at the resonance point, for Gauss6, Gauss8, Gauss10 (roots m = 1
     and m = 2) and Lobatto IIIA with four stages.  At finite tau, the residual series alone gives
        A_rel(w, chi) = sum_n beta_n(w) chi^n (n - 1)/(n + 1) = delta_B(w, chi) - (2/chi) int_0^chi delta_B(w, x) dx,
        delta_B(w, chi) = sum_n beta_n(w) chi^n,  beta_n(w) = [-1 + n b^T M c^(n-1) - w b^T M c^n] / n!,  M = (I - w A)^-1,
        w = -i tau k_r^2,  chi = i (nu - c k_r) tau,
     which is evaluated at the roots of phases 3D-3G (it neglects the displacement of the soliton within a step).
  2. Degenerate resonances (y_r -> infinity, theta'(y_r) -> 0): the resonant left vector solves L^T alpha' = lambda alpha
     at the pole; in units of |k_r| its asymptotic series is universal, e^{-i zeta} (sum p_j zeta^-j, -sum q_j zeta^-j),
     and the factor for a pole forcing of order p is D(p) = sum_j (p_j - q_j) (-i)^j (p - 1)!/(p - 1 + j)!, summed term by
     term (the terms decay as j^-p).
  3. At every root of phases 3D-3G: the Born estimate of the code (dB_abs) against |delta_B(w, chi)| pi / cosh(pi q/(2 eta)),
     and the ratio kappa = |chi| / (2 y theta'(y)) of the displacement per step to the slope of the phase mismatch.
  4. The measured limits of phases 3D-3G (Aitken limits of each root and of the mean of the two roots), for the tables.
Usage: python3 teoria_f3h.py <f3d_results.json> <f3e_results.json> <f3f_results.json> <f3g_results.json>
Writes f3h_teoria.json."""
import sys, json
import numpy as np
import mpmath as mp

mp.mp.dps = 60
NMAX = 140
SOL = {"A": (4.0, 1.0), "B": (3.0, 1.25)}
I = mp.mpc(0, 1)


def collocation(c):
    """Collocation tableau (A, b) on the nodes c (conditions C(s) and B(s))."""
    s = len(c)
    W, Q = mp.matrix(s, s), mp.matrix(s, s)
    for j in range(s):
        for q in range(s):
            W[j, q] = c[j] ** q
            Q[j, q] = c[j] ** (q + 1) / (q + 1)
    Winv = W ** -1
    bq = mp.matrix(1, s)
    for q in range(s):
        bq[0, q] = mp.mpf(1) / (q + 1)
    return Q * Winv, bq * Winv


def gauss_nodes(s):
    x0 = (np.polynomial.legendre.leggauss(s)[0] + 1) / 2
    return sorted(mp.findroot(lambda x: mp.legendre(s, 2 * x - 1), mp.mpf(float(xi))) for xi in x0)


def lobatto_nodes(s):
    """0, 1 and the roots of P'_{s-1}(2x - 1)."""
    dP = lambda x: mp.diff(lambda t: mp.legendre(s - 1, t), 2 * x - 1)
    x0 = np.real((np.polynomial.legendre.Legendre.basis(s - 1).deriv().roots() + 1) / 2)
    return [mp.mpf(0)] + sorted(mp.findroot(dP, mp.mpf(float(xi))) for xi in x0) + [mp.mpf(1)]


TAB = {}
for name, s in (("g4", 2), ("g6", 3), ("g8", 4), ("g10", 5)):
    cn = gauss_nodes(s)
    TAB[name] = collocation(cn) + (cn,)
cn = lobatto_nodes(4)
TAB["l4"] = collocation(cn) + (cn,)
STAGE_ORDER = {"g4": 2, "g6": 3, "g8": 4, "g10": 5, "l4": 4}


def stab(m, w):
    A, b, c = TAB[m]
    s = len(c)
    M = (mp.eye(s) - w * A) ** -1
    return 1 + w * sum((b * M)[0, i] for i in range(s))


def betas(m, w, nmax=NMAX):
    A, b, c = TAB[m]
    s = len(c)
    bM = b * (mp.eye(s) - w * A) ** -1
    out = [mp.mpc(0)]
    for n in range(1, nmax + 1):
        t1 = sum(bM[0, i] * c[i] ** (n - 1) for i in range(s))
        t2 = sum(bM[0, i] * c[i] ** n for i in range(s))
        out.append((-1 + n * t1 - w * t2) / mp.factorial(n))
    return out


def dtheta(m, y):
    w = mp.mpc(0, -y)
    return mp.re(mp.diff(lambda v: stab(m, v), w) / stab(m, w))


def ystar(m, target, guess):
    def th(y):   # phase per step, unwrapped by continuation in y
        n = 200
        t, prev = mp.mpf(0), mp.mpc(1)
        for j in range(1, n + 1):
            R = stab(m, mp.mpc(0, -y * j / n))
            t -= mp.arg(R / prev)
            prev = R
        return t
    return mp.findroot(lambda y: th(y) - target, mp.mpf(guess))


def at_root(m, tau, c, eta, kr):
    tau, kr = mp.mpf(tau), mp.mpf(kr)
    nu = mp.mpf(eta) ** 2 + mp.mpf(c) ** 2 / 4
    w = mp.mpc(0, -tau * kr ** 2)
    chi = mp.mpc(0, (nu - c * kr) * tau)
    be = betas(m, w)
    dB = sum(be[n] * chi ** n for n in range(len(be)))
    Ar = sum(be[n] * chi ** n * mp.mpf(n - 1) / (n + 1) for n in range(len(be)))
    us = mp.pi / mp.cosh(mp.pi * (kr - mp.mpf(c) / 2) / (2 * mp.mpf(eta)))
    return dict(S_formula=float(abs(Ar) / abs(dB)), dB=float(abs(dB) * us), res=float(abs(stab(m, w) - mp.exp(chi))),
                y=float(-w.imag), chi=float(chi.imag))


def degenerate_coeffs(J):
    """p_j, q_j of beta = e^{-i zeta}(P, Q) with L(beta') = -beta, k = 1; the left vector is alpha = (beta_1, -beta_2)."""
    p, q = [mp.mpc(0)] * (J + 3), [mp.mpc(0)] * (J + 3)
    p[0] = mp.mpc(1)
    Pt = lambda j: (-I * p[j] - (j - 1) * p[j - 1]) if j >= 1 else -I * p[0]
    Qt = lambda j: (-I * q[j] - (j - 1) * q[j - 1]) if j >= 1 else -I * q[0]
    for j in range(1, J + 2):
        Qtm2 = Qt(j - 2) if j >= 2 else 0
        Ptm2 = Pt(j - 2) if j >= 2 else 0
        q[j] = (I * (((j - 1) * (j - 2) - 4) * Qtm2 + 2 * I * (j - 1) * Qt(j - 1) - 2 * Ptm2) + I * (j - 1) * q[j - 1]) / 2
        if j >= 2:
            p[j - 1] = -(((j - 1) * (j - 2) - 4) * Pt(j - 2) - 2 * Qt(j - 2) - 2 * I * (j - 1) * (j - 2) * p[j - 2]) / (3 * (j - 1))
    return p[:J], q[:J]


def degenerate_value(a, pord, J):
    s, wgt = mp.mpc(0), mp.mpf(1)
    for j in range(J):
        if j > 0:
            wgt = wgt / (pord - 1 + j)
        s += a[j] * (-I) ** j * wgt
    return s


def measured(files):
    """Aitken limits (value, delta) of phases 3D-3G: each root, and the mean of the two roots where both exist."""
    M = {}
    for m, fn in files.items():
        R = json.load(open(fn))
        H = R["hyp"]
        for key, h in H.items():
            if isinstance(h, dict) and h.get("S_inf") is not None:
                sol = key[0]
                br = {"": "b", "b": "b", "a": "a", "mean": "m"}[key[1:]]
                M[f"{m} {sol} {br}"] = (h["S_inf"], h["delta"])
        P = R.get("a_posteriori", {})
        for sol in ("A", "B"):
            if f"{sol}mean" in P and "aitken" in P[f"{sol}mean"]:
                a = P[f"{sol}mean"]["aitken"]
                M[f"{m} {sol} m"] = (a[-1], abs(a[-1] - a[-2]))
    return M


if __name__ == "__main__":
    files = dict(zip(("g4", "g6", "g8", "g10"), sys.argv[1:5]))
    out = dict(nondegenerate={}, degenerate={}, runs=[], measured=measured(files))
    for m, target, guess in (("g6", 2 * mp.pi, 7.7), ("g8", 2 * mp.pi, 6.5), ("g10", 2 * mp.pi, 6.3), ("g10", 4 * mp.pi, 19.5),
                             ("l4", 2 * mp.pi, 7.7)):
        ys = ystar(m, target, guess)
        q = STAGE_ORDER[m]
        be = betas(m, mp.mpc(0, -ys), nmax=q + 2)
        key = f"{m} m={int(target / (2 * mp.pi))}"
        out["nondegenerate"][key] = dict(ystar=float(ys), dtheta=float(dtheta(m, ys)), stage_order=q,
                                         abs_beta=[float(abs(x)) for x in be[1:]], S_inf=q / (q + 2))
        print(f"{key}: y* = {mp.nstr(ys, 10)}, theta'(y*) = {mp.nstr(dtheta(m, ys), 8)}, |beta_n(w*)|, n = 1..{q + 2}: "
              f"{[mp.nstr(abs(x), 3) for x in be[1:]]}  ->  S_inf = {q}/{q + 2} = {q / (q + 2):.6f}")
    p, q = degenerate_coeffs(6000)
    a = [p[j] - q[j] for j in range(len(p))]
    out["degenerate"]["p_j"] = [str(mp.nstr(x, 12)) for x in p[:8]]
    out["degenerate"]["q_j"] = [str(mp.nstr(x, 12)) for x in q[:8]]
    for pord in (4, 5, 6, 7, 8):
        vals = [degenerate_value(a, pord, J) for J in (1500, 3000, 6000)]
        out["degenerate"][str(pord)] = dict(value=float((4 * vals[2].real - vals[1].real) / 3), partial=[float(v.real) for v in vals],
                                            imag=float(max(abs(v.imag) for v in vals)))
        print(f"degenerate, pole order {pord}: D = {mp.nstr((4 * vals[2].real - vals[1].real) / 3, 12)}  "
              f"(partial sums with 1500, 3000, 6000 terms {[mp.nstr(v.real, 12) for v in vals]})")
    for m, fn in files.items():
        R = json.load(open(fn))
        for r in R["runs"]:
            c, eta = SOL[r["sol"]]
            x = at_root(m, r["tau"], c, eta, r["kr"])
            kappa = abs(x["chi"]) / (2 * x["y"] * float(dtheta(m, mp.mpf(x["y"]))))
            br = r["name"][1] if r["name"][1] in "ab" else "b"
            out["runs"].append(dict(method=m, name=r["name"], sol=r["sol"], br=br, tau=r["tau"], kr=r["kr"], S=r["S"], S0=r["S0"],
                                    S_formula=x["S_formula"], y=x["y"], chi=x["chi"], kappa=kappa, resonance_residual=x["res"],
                                    born_rel=x["dB"] / r["dB_abs"] - 1))
        rr = [r for r in out["runs"] if r["method"] == m]
        print(f"{m}: kappa from {max(r['kappa'] for r in rr):.3f} to {min(r['kappa'] for r in rr):.3f}; largest |Born/code - 1| "
              f"{max(abs(r['born_rel']) for r in rr):.1e}; largest resonance residual {max(r['resonance_residual'] for r in rr):.0e}")
    json.dump(out, open("f3h_teoria.json", "w"), indent=1)
    print("measured:", {k: (round(v[0], 7), float(f'{v[1]:.2g}')) for k, v in out["measured"].items()})
