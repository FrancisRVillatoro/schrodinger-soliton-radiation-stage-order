"""Phase 3I: checks of the new code done before freezing (no value of S below tau = 1/64, no plateau at any tau).
Usage: python3 prevalidacion_f3i.py <rows_f3f_main.jsonl> <rows_f3g_main.jsonl>
  1  tableau of Lobatto IIIA-4 (256 bits): B(6), C(4), first row zero, last row = b, d^T A = b^T, and its stability
     function against that of Gauss6 on the imaginary axis;
  2  the Gauss path is unchanged: relax_arb_f3i reproduces, in two steps, the stored increments of the runs Bb2^-12 of
     phase 3F (Gauss8) and phase 3G (Gauss10) on their grids (exact equality in double precision); the cpu time of the
     two steps calibrates the timing of the new runs against the Picasso times of those runs;
  3  tau = 1/64, soliton B, on the grid of the phase-3C rule, one step of relax_arb_f3i: S_0 against the one-step
     defect of defecto_arb_f3i.defect_arb on the same grid, for the roots m = 2 of Gauss8 (behind) and Gauss10 (behind;
     there is no root m = 2 ahead at this tau) and the two roots m = 1 of Lobatto IIIA-4;
  4  Lobatto IIIA-4 at tau = 1/64, both roots: one step on the sampled soliton without decomposition
     (defecto_arb_f3i.direct_arb) with the update u_{n+1} = u_n + tau b^T F(U), which does not use d, against the same
     step with u_{n+1} = U_4 and against the defect of defect_arb;
  5  the first-order defect |delta_B| of the code (e0 - d^T M r) against phi^(k_r) |F(w, chi)|,
     F = R(w) - e^chi + (chi - w) b^T (I - w A)^{-1} e^{c chi} (phase 3H), which uses b and not d, at the largest and the
     smallest tau of every series;
  6  max_y 2 sqrt(y) theta'(y), the group-velocity constant of the box rule, for Gauss6 (and Lobatto IIIA-4), Gauss8 and
     Gauss10.
Only ratios, differences and times are printed for the new series, except S_0 at tau = 1/64 (check 3)."""
import sys, json, math, time
import numpy as np
import flint
from flint import arb, acb
import p3
import defecto_arb_f3i as B
import relax_arb_f3i as RA
import calc_f3i as C


def stab(A, b, z):
    s = len(b)
    M = B.inv_small([[(acb(1) if i == j else acb(0)) - z * A[i][j] for j in range(s)] for i in range(s)])
    return 1 + z * sum((b[i] * sum(M[i], acb(0)) for i in range(s)), acb(0)), M


def check1():
    flint.ctx.prec = 256
    A, b, cn, d = B.tableau_method("l4")
    s = 4
    pw = lambda x, j: arb(1) if j == 0 else x ** j
    Bres = [abs(float(sum((b[j] * pw(cn[j], k - 1) for j in range(s)), arb(0)) - arb(1) / k)) for k in range(1, 8)]
    Cres = [max(abs(float(sum((A[i][j] * pw(cn[j], k - 1) for j in range(s)), arb(0)) - pw(cn[i], k) / k)) for i in range(s))
            for k in range(1, 6)]
    dA = max(abs(float(sum((d[i] * A[i][j] for i in range(s)), arb(0)) - b[j])) for j in range(s))
    print(f"1  l4 nodes {[float(x) for x in cn]}  b {[float(x) for x in b]}")
    print(f"   B(k) residuals k=1..7: {['%.1e' % x for x in Bres]}")
    print(f"   C(k) residuals k=1..5: {['%.1e' % x for x in Cres]}")
    print(f"   first row {[float(x) for x in A[0]]}, max|A_4j - b_j| = {max(abs(float(A[3][j] - b[j])) for j in range(s)):.1e}, "
          f"max|d^T A - b^T| = {dA:.1e}")
    A6, b6, _, _ = B.tableau_method("g6")
    diffs = []
    for y in (0.5, 2.0, math.sqrt(60.0), 20.0, 100.0, 1e4):
        z = acb(0, -arb(repr(y)))
        R4, _ = stab(A, b, z)
        R6, _ = stab(A6, b6, z)
        diffs.append((y, float(abs(R4 - R6)), float(abs(R4))))
    print("   |R_l4(-iy) - R_g6(-iy)|, |R_l4|: " + ", ".join(f"y={y:g}: {dd:.1e}, {aa:.15f}" for y, dd, aa in diffs))


def check2(f3f, f3g):
    out = {}
    for fn, nm in ((f3f, "Bb2^-12"), (f3g, "Bb2^-12")):
        row = next(r for r in map(json.loads, open(fn)) if r["name"] == nm)
        x = row["relax"]
        c, eta = C.SOL["B"]
        t0 = time.time()
        r = RA.relax_arb(x["method"], row["tau"], c, eta, row["k"], x["L_target"], x["N"], x["prec"], 2, crit=x["crit"],
                         eps=x["eps"], eps_bulk=x["eps_bulk"], frac=C.FRAC, log_every=1, tag=f"2 {x['method']} {nm}")
        dt = time.time() - t0
        same = [a == bb for a, bb in zip(r["S_n"], x["S_n"][:2])]
        same_ph = [a == bb for a, bb in zip(r["phase_n"], x["phase_n"][:2])]
        print(f"2  {x['method']} {nm} (L={x['L_target']}, N={x['N']}, {x['prec']} bits): S_n[0:2] identical: {same}, "
              f"phases identical: {same_ph}, kr identical: {r['kr_str'] == x['kr_str']}, its {r['its']} (stored {x['its'][:2]}), "
              f"cpu {dt:.1f} s; Picasso run: {x['cpu']:.0f} s for {x['nsteps']} steps, {sum(x['its'])} iterations")
        out[x["method"]] = dict(local=dt, its=r["its"], picasso=x["cpu"], its_total=sum(x["its"]), N=x["N"], prec=x["prec"])
    return out


def check3():
    c, eta = C.SOL["B"]
    nu = eta ** 2 + c ** 2 / 4
    tau = 2.0 ** -6
    cases = []
    for method, th, m, br in (("g8", "g8", 2, "b"), ("g10", "g10", 2, "b"), ("l4", "g6", 1, "b"), ("l4", "g6", 1, "a")):
        rr = [r for r in p3.roots_all(th, tau, c, nu, 200.0, npts=400001) if r["m"] == m and r["k"] * (-1 if br == "b" else 1) > 0]
        k = min(rr, key=lambda r: abs(r["k"] - c / 2))["k"]
        cases.append((method, m, br, k))
    for method, m, br, k in cases:
        L3, N3, prec3, E3 = C.grid_f3c(tau, c, eta, k)
        t0 = time.time()
        r = RA.relax_arb(method, tau, c, eta, k, L3, N3, prec3, 1, frac=C.FRAC)
        dd = B.defect_arb(method, tau, c, eta, k, L3, N3, prec=prec3, rel_tol=max(2.0 ** (-prec3 + 24), math.exp(-E3) * 1e-15))
        print(f"3  {method} m={m} {br} tau=1/64 k_r={r['kr']:+.6f} (L={L3:.0f}, N={N3}, {prec3} bits): S_0 = {r['S_n'][0]:.14f}, "
              f"S_D = {dd['S_D']:.14f}, S_0/S_D - 1 = {r['S_n'][0] / dd['S_D'] - 1:.1e}, its {r['its']} / {dd['iters']}, "
              f"cpu {time.time() - t0:.1f} s")
    return cases


def check4(cases):
    c, eta = C.SOL["B"]
    tau = 2.0 ** -6
    for method, m, br, k in cases:
        if method != "l4":
            continue
        L3, N3, prec3, E3 = C.grid_f3c(tau, c, eta, k)
        t0 = time.time()
        rd = B.direct_arb(method, tau, c, eta, k, L3, N3, prec=prec3, update="d")
        rb = B.direct_arb(method, tau, c, eta, k, L3, N3, prec=prec3, update="bF")
        dd = B.defect_arb(method, tau, c, eta, k, L3, N3, prec=prec3, rel_tol=max(2.0 ** (-prec3 + 24), math.exp(-E3) * 1e-15))
        print(f"4  l4 {br} tau=1/64 (L={L3:.0f}, N={N3}, {prec3} bits): |d|(b^T F) / |d|(U_4) - 1 = {rb['d_abs'] / rd['d_abs'] - 1:.1e}, "
              f"|d|(b^T F) / |d|(defect_arb) - 1 = {rb['d_abs'] / dd['d_abs'] - 1:.1e} (iterations {rd['iters']}, {rb['iters']}), "
              f"cpu {time.time() - t0:.1f} s")


def born_pair(method, tau, c, eta, kr, prec):
    """|delta_B| of the code and phi^(k_r) |F(w, chi)| at the resonant root refined in the working precision."""
    flint.ctx.prec = prec
    A, b, cn, d = B.tableau_method(method)
    s = len(b)
    taua, ca, etaa = arb(repr(tau)), arb(repr(c)), arb(repr(eta))
    krA, _ = RA.resonant_k(method, taua, ca, etaa, kr, A, b, s)
    _, rk, e0k = B.closed_forms(krA, taua, ca, etaa, A, b, cn, d)
    z = acb(0, -taua * krA * krA)
    R, M = stab(A, b, z)
    dB = e0k - sum((d[i] * sum((M[i][l] * rk[l] for l in range(s)), acb(0)) for i in range(s)), acb(0))
    nu = etaa * etaa + ca * ca / 4
    chi = acb(0, (nu - ca * krA) * taua)
    F = R - chi.exp() + (chi - z) * sum((b[i] * sum((M[i][l] * (chi * cn[l]).exp() for l in range(s)), acb(0)) for i in range(s)), acb(0))
    phi = arb.pi() / (arb.pi() * (krA - ca / 2) / (2 * etaa)).cosh()
    return float(abs(dB) / (phi * abs(F)) - 1), float(krA)


def check5():
    c, eta = C.SOL["B"]
    R = {q["name"]: q for q in C.roots()}
    for ser, P in C.SERIES.items():
        for k in (P["ks"][0], P["ks"][-1]):
            for br in P["branches"]:
                q = R[f"{ser} B{br}2^-{k}"]
                _, _, prec, _ = C.grid_f3i(q["method"], q["tau"], c, eta, q["k"])
                rel, kr = born_pair(q["method"], q["tau"], c, eta, q["k"], prec)
                print(f"5  {q['name']}: |delta_B| / (phi^ |F|) - 1 = {rel:.1e}  ({prec} bits)")


def check6():
    y = np.linspace(1e-6, 400.0, 4000001)
    for m in ("g6", "g8", "g10"):
        g = 2 * np.sqrt(y) * p3.dtheta(y, m)
        i = int(np.argmax(g))
        print(f"6  {m}: max 2 sqrt(y) theta'(y) = {g[i]:.4f} at y = {y[i]:.3f}")


if __name__ == "__main__":
    t0 = time.time()
    check1()
    check2(sys.argv[1], sys.argv[2])
    cases = check3()
    check4(cases)
    check5()
    check6()
    print(f"total {time.time() - t0:.0f} s")
