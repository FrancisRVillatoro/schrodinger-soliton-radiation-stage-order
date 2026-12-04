"""Phase 3I analysis (soliton B): acceptance A1, A3-A6 per series and the hypotheses of predicciones_f3i.txt (frozen
before computing): T1 (g8m2: D6, ND, LAW1), T2 (g10m2: M57, M57r, BR2, OS2, LAW2, K2), T3 (l4: L23, L23r, BR3, NG6 and
the laws reported without a criterion), plus descriptive results marked as a posteriori.
Reads rows_f3i_main.jsonl and rows_f3i_checks.jsonl from the directory given as first argument and, if a second
directory is given, rows_A1_f3i.jsonl from it: the repaired reference of check A1 (reparacion_A1_f3i.txt), with which
A1' replaces A1 in the acceptance (A1 as frozen is reported as well).  Writes f3i_results.json and f3i_tables.txt in the
current directory.
Usage: python3 veredicto_f3i.py <directory with the rows> [<directory with rows_A1_f3i.jsonl>]"""
import os, sys, json, math
import numpy as np

SOL = {"B": (3.0, 1.25)}
D6 = 0.7362970987                                   # D(6), phase 3H
SERIES = {  # name: exponents k of tau = 2^-k, branches, smallest k entering the criteria
    "g8m2": dict(ks=tuple(range(6, 12)), branches=("b",), kdec=8),
    "g10m2": dict(ks=tuple(range(9, 13)), branches=("b", "a"), kdec=9),
    "l4": dict(ks=tuple(range(6, 13)), branches=("b", "a"), kdec=9),
}
TOL = dict(A1=1e-8, flat=2e-4, breathing=0.01, A4=1e-6, A5=1e-6, A6=1e-8, LAW=0.15)
AH_M1 = 0.1581                                      # H_6 / tau_6^(1/2) of the roots m = 1 of Gauss10 (phase 3G)
AH_KAPPA, AH_KIN = 0.519, 0.090                     # K2: the two scalings
G6_B = {10: 0.598907, 11: 0.599440, 12: 0.599717}   # phase 3E, Gauss6, soliton B, root behind
NAME = lambda ser, b, k: f"{ser} B{b}2^-{k}"


def load(fn):
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


def fB(e, q):
    return (e * e + q * q) / math.cosh(min(700.0, math.pi * abs(q) / (2 * e)))


def series(r):
    """Per-step increments relative to delta_B (raw and with the change of the instantaneous width), plateau and
    flatness as defined in phase 3D (veredicto_f3g.series)."""
    x = r["relax"]
    c, eta = SOL[r["sol"]]
    q = x["kr"] - c / 2
    Sn = np.array(x["S_n"])
    dev = np.array(x["eta_dev"])
    eb = eta + 0.5 * (dev[:-1] + dev[1:])
    f = np.array([fB(e, q) for e in eb]) / fB(eta, q)
    Si = Sn / f
    n = len(Sn)
    h = Si[n // 2:]
    P = float(np.median(h))
    spread = float((np.percentile(h, 75) - np.percentile(h, 25)) / 2 / P)
    drift = float((np.median(Si[3 * n // 4:]) - np.median(Si[n // 2:3 * n // 4])) / P)
    eh = eb[n // 2:]
    breathing = fB(eh.max(), q) / fB(eh.min(), q) - 1
    settle = {str(lev): next((m for m in range(n) if np.all(np.abs(Si[m:] / P - 1) <= lev)), None) for lev in (1e-2, 1e-3, 1e-4, 1e-6)}
    return dict(Sn=Sn, Si=Si, S=P, S_raw=float(np.median(Sn[n // 2:])), spread=spread, drift=drift, u=max(spread, abs(drift)) * P,
                breathing=float(breathing), eta_dev_range=[float(dev.min()), float(dev.max())], settle=settle, S0=float(Sn[0]),
                dev2=float(np.max(np.abs(h / P - 1))))


def aitken(X):
    X = np.asarray(X, dtype=float)
    out = []
    for j in range(2, len(X)):
        den = (X[j] - X[j - 1]) - (X[j - 1] - X[j - 2])
        out.append(float(X[j] - (X[j] - X[j - 1]) ** 2 / den) if den != 0 else None)
    return out


def estimator(S):
    """D_j, r_j, p_j and the Aitken limit of the frozen estimator (defined if 0 < r_J < 1; delta = |S_inf^(J) - S_inf^(J-1)|)."""
    S = np.asarray(S, dtype=float)
    D = np.diff(S)
    r = D[1:] / D[:-1]
    p = [float(-math.log2(x)) if x > 0 else None for x in r]
    ait = aitken(S)
    defined = bool(0 < r[-1] < 1 and ait[-1] is not None)
    Sinf = ait[-1] if defined else None
    delta = abs(ait[-1] - ait[-2]) if defined and ait[-2] is not None else None
    return dict(S=S.tolist(), D=D.tolist(), r=r.tolist(), p=p, aitken=ait, S_inf=Sinf, delta=delta, defined=defined)


def near(h, target, floor):
    if h["S_inf"] is None or h["delta"] is None:
        return dict(verdict="undecided", diff=None, tol=None)
    t = max(2 * h["delta"], floor)
    d = h["S_inf"] - target
    return dict(verdict="holds" if abs(d) <= t else "fails", diff=d, tol=t)


def same_limit(hb, ha, floor):
    if hb["S_inf"] is None or ha["S_inf"] is None or hb["delta"] is None or ha["delta"] is None:
        return dict(verdict="undecided", diff=None, tol=None)
    t = max(2 * math.hypot(hb["delta"], ha["delta"]), floor)
    d = hb["S_inf"] - ha["S_inf"]
    return dict(verdict="holds" if abs(d) <= t else "fails", diff=d, tol=t)


def law(h, p0):
    rJ, pJ = h["r"][-1], h["p"][-1]
    ok = bool(0 < rJ < 1 and pJ is not None and abs(pJ - p0) <= TOL["LAW"])
    return dict(ok=ok, r=rJ, p=pJ, target=p0)


def main(d, d1=None):
    main_rows = {r["name"]: r for r in load(os.path.join(d, "rows_f3i_main.jsonl"))}
    chk = {r["name"]: r for r in load(os.path.join(d, "rows_f3i_checks.jsonl"))}
    errs = load(os.path.join(d, "rows_f3i_errors.jsonl"))
    rep = {r["name"]: r for r in load(os.path.join(d1, "rows_A1_f3i.jsonl"))} if d1 else {}
    use_rep = bool(rep)
    res, out = {}, []
    pr = out.append

    # ---- per-run quantities
    runs = {}
    for nm, r in main_rows.items():
        s = series(r)
        x = r["relax"]
        c, eta = SOL[r["sol"]]
        nu = eta ** 2 + c ** 2 / 4
        k = x["kr"]
        kappa = abs(nu - c * k) / (k * (r["vrel"] + c))            # |chi| / (2 y theta'(y)), with 2 k theta' = v_rel + c
        runs[nm] = dict(name=nm, series=r["series"], method=r["method"], m=r["m"], br=r["branch"][0], kexp=r["kexp"], tau=r["tau"],
                        kr=k, y=r["tau"] * k * k, vrel=r["vrel"], kappa=kappa, E=x["E"], L=x["L"], N=x["N"], prec=x["prec"],
                        nsteps=x["nsteps"], n_box=x["n_box"], it_mean=float(np.mean(x["its"])), it_max=int(max(x["its"])),
                        cpu=x["cpu"], dB_abs=x["dB_abs"], S0=s["S0"], S0_str=x["S0_str"], S=s["S"], S_raw=s["S_raw"],
                        spread=s["spread"], drift=s["drift"], u=s["u"], breathing=s["breathing"], settle=s["settle"],
                        dev2=s["dev2"], eta_dev_range=s["eta_dev_range"], S_inst_n=s["Si"].tolist(), S_n=s["Sn"].tolist())
        d_ = chk.get(f"defect {nm}")
        runs[nm]["S_D"] = d_["defect"]["S_D"] if d_ else None
        runs[nm]["A1_rel"] = runs[nm]["S0"] / runs[nm]["S_D"] - 1 if d_ else None
        q = runs[nm]
        q["A1_ok"] = q["A1_rel"] is not None and abs(q["A1_rel"]) <= TOL["A1"]
        q["S_D_rad"] = d_["defect"]["S_D_rad"] if d_ else None
        e_ = rep.get(f"defect {nm}")                                # repaired reference (A1')
        q["S_Dp"] = e_["defect"]["S_D"] if e_ else None
        q["S_Dp_rad"] = e_["defect"]["S_D_rad"] if e_ else None
        q["A1p_reached"] = bool(e_["defect"]["reached_tol"]) if e_ else None
        q["A1p_rel"] = q["S0"] / q["S_Dp"] - 1 if e_ else None
        q["A1p_ok"] = bool(e_ and q["A1p_reached"] and abs(q["A1p_rel"]) <= TOL["A1"])
        q["A3_ok"] = q["breathing"] < TOL["breathing"] and q["spread"] <= TOL["flat"] and abs(q["drift"]) <= TOL["flat"]

    def cmp(cname, mname):
        c_, m_ = chk.get(cname), main_rows.get(mname)
        if not c_ or not m_:
            return None
        a, b = np.array(c_["relax"]["S_n"]), np.array(m_["relax"]["S_n"][:len(c_["relax"]["S_n"])])
        return dict(check=cname, steps=len(a), max_rel=float(np.max(np.abs(a / b - 1))), L=c_["L"], N=c_["N"], prec=c_["prec"],
                    it_mean=float(np.mean(c_["relax"]["its"])), it_main=float(np.mean(m_["relax"]["its"][:len(a)])),
                    cpu=c_["relax"]["cpu"])
    ok = lambda L, t: all(q is not None for q in L) and all(q["max_rel"] <= t for q in L)

    # ---- acceptance per series
    acc, hyp = {}, {}
    for ser, P in SERIES.items():
        ks, kmin, k2 = P["ks"], P["ks"][-1], P["ks"][-2]
        names = [NAME(ser, b, k) for b in P["branches"] for k in ks]
        dec = [NAME(ser, b, k) for b in P["branches"] for k in ks if k >= P["kdec"]]
        missing = [nm for nm in names if nm not in runs]
        a4 = [cmp(f"A4 {NAME(ser, b, kmin)}", NAME(ser, b, kmin)) for b in P["branches"]]
        a5 = [cmp(f"A5{v} {NAME(ser, b, k2)}", NAME(ser, b, k2)) for b in P["branches"] for v in ("L", "N")]
        a6 = [cmp(f"A6 {NAME(ser, b, k)}", NAME(ser, b, k)) for b in P["branches"] for k in (9, kmin)]
        A1d = all(runs[nm]["A1p_ok" if use_rep else "A1_ok"] for nm in dec if nm in runs)
        A3d = all(runs[nm]["A3_ok"] for nm in dec if nm in runs)
        acc[ser] = dict(missing=missing, A1_max=max(abs(runs[nm]["A1_rel"]) for nm in names if nm in runs and runs[nm]["A1_rel"] is not None),
                        A1_used="A1'" if use_rep else "A1", A1_decisive=A1d,
                        A1_failed=[nm for nm in names if nm in runs and not runs[nm]["A1_ok"]],
                        A1p_max=max((abs(runs[nm]["A1p_rel"]) for nm in names if nm in runs and runs[nm]["A1p_rel"] is not None), default=None),
                        A1p_failed=[nm for nm in names if nm in runs and use_rep and not runs[nm]["A1p_ok"]],
                        A3_decisive=A3d, A3_failed=[nm for nm in names if nm in runs and not runs[nm]["A3_ok"]],
                        A4=dict(rows=a4, passed=ok(a4, TOL["A4"])), A5=dict(rows=a5, passed=ok(a5, TOL["A5"])),
                        A6=dict(rows=a6, passed=ok(a6, TOL["A6"])))
        a = acc[ser]
        a["accepted"] = bool(not [nm for nm in dec if nm not in runs] and A1d and A3d and a["A4"]["passed"] and a["A5"]["passed"]
                             and a["A6"]["passed"])
        for b in P["branches"]:
            R = [runs.get(NAME(ser, b, k)) for k in ks]
            if any(q is None for q in R):
                hyp[f"{ser} {b}"] = dict(complete=False)
                continue
            e = estimator([q["S"] for q in R])
            hyp[f"{ser} {b}"] = dict(complete=True, taus=[q["tau"] for q in R], u=[q["u"] for q in R], kr=[q["kr"] for q in R],
                                     kappa=[q["kappa"] for q in R], y=[q["y"] for q in R], S_D=[q["S0"] for q in R], **e)
        if len(P["branches"]) == 2 and all(hyp[f"{ser} {b}"].get("complete") for b in ("b", "a")):
            hb, ha = hyp[f"{ser} b"], hyp[f"{ser} a"]
            hm = estimator(0.5 * (np.array(hb["S"]) + np.array(ha["S"])))
            hm["half_diff"] = (0.5 * (np.array(ha["S"]) - np.array(hb["S"]))).tolist()
            hm["half_diff_over_sqrt_tau"] = (np.array(hm["half_diff"]) / np.sqrt(np.array(hb["taus"]))).tolist()
            hyp[f"{ser} mean"] = hm
    res["acceptance"] = acc

    # ---- verdicts (a series that is not accepted gets none)
    V = {}
    if acc["g8m2"]["accepted"]:
        h = hyp["g8m2 b"]
        if h["S_inf"] is not None and h["delta"] is not None and 2 * h["delta"] <= 0.01:
            t = max(2 * h["delta"], 5e-4)
            dd = h["S_inf"] - D6
            v = dict(verdict="holds" if abs(dd) <= t else "fails", diff=dd, tol=t)
        else:
            v = dict(verdict="undecided", diff=None if h["S_inf"] is None else h["S_inf"] - D6, tol=None)
        V["D6"] = v
        S5, u5 = h["S"][5], h["u"][5]
        V["ND"] = dict(verdict="holds" if (S5 - 2 / 3 >= 0.02 and S5 - 2 / 3 > 2 * u5) else "fails", S5=S5, u5=u5, margin=S5 - 2 / 3)
        lw = law(h, 2 / 3)
        V["LAW1"] = dict(verdict="holds" if lw["ok"] else "fails", **lw)
    else:
        V["T1"] = "not accepted"
    if acc["g10m2"]["accepted"] and "g10m2 mean" in hyp:
        hb, ha, hm = hyp["g10m2 b"], hyp["g10m2 a"], hyp["g10m2 mean"]
        V["M57"] = near(hm, 5 / 7, 2e-4)
        V["M57r"] = {b: near(hyp[f"g10m2 {b}"], 5 / 7, 2e-3) for b in ("b", "a")}
        V["BR2"] = same_limit(hb, ha, 2e-3)
        osj = {j: bool(hb["D"][j - 1] > 0 > ha["D"][j - 1]) for j in (1, 2, 3)}
        V["OS2"] = dict(verdict="holds" if all(osj.values()) else "fails", by_j=osj)
        lw = dict(b=law(hb, 0.5), a=law(ha, 0.5), mean=law(hm, 1.0))
        V["LAW2"] = dict(verdict="holds" if all(v["ok"] for v in lw.values()) else "fails", **lw)
        aH = hm["half_diff"][3] / math.sqrt(hb["taus"][3])
        k2v = "kappa" if abs(aH / AH_KAPPA - 1) <= 0.25 else ("kinematic" if abs(aH / AH_KIN - 1) <= 0.25 else "neither")
        V["K2"] = dict(verdict=k2v, a_H=aH, ratio_to_m1=aH / AH_M1, kappa_pred=AH_KAPPA, kin_pred=AH_KIN)
    else:
        V["T2"] = "not accepted"
    if acc["l4"]["accepted"] and "l4 mean" in hyp:
        hb, ha, hm = hyp["l4 b"], hyp["l4 a"], hyp["l4 mean"]
        V["L23"] = near(hm, 2 / 3, 1e-4)
        V["L23r"] = {b: near(hyp[f"l4 {b}"], 2 / 3, 1e-3) for b in ("b", "a")}
        V["BR3"] = same_limit(hb, ha, 1e-3)
        ng = {k: hb["S"][k - 6] - G6_B[k] for k in (10, 11, 12)}
        V["NG6"] = dict(verdict="holds" if all(v >= 1 / 30 for v in ng.values()) else "fails", diff=ng, threshold=1 / 30)
        V["l4 reported"] = dict(b=dict(r6=hb["r"][-1], p6=hb["p"][-1]), a=dict(r6=ha["r"][-1], p6=ha["p"][-1]),
                                mean=dict(r6=hm["r"][-1], p6=hm["p"][-1]), half_diff=hm["half_diff"],
                                half_diff_over_sqrt_tau=hm["half_diff_over_sqrt_tau"])
    else:
        V["T3"] = "not accepted"
    res["verdicts"] = V
    res["hyp"] = hyp

    # ---- descriptive, a posteriori: fits with fixed exponents over the smallest tau
    post = {}
    for key, h in hyp.items():
        if not (h.get("complete") or key.endswith("mean")):
            continue
        S = np.array(h["S"])
        ser = key.split()[0]
        t = 2.0 ** -np.array(SERIES[ser]["ks"], dtype=float)
        fits = {}
        pw = (2 / 3, 4 / 3) if ser == "g8m2" else (0.5, 1.0)
        for nlast in (3, 4):
            X = np.vstack([np.ones(nlast), t[-nlast:] ** pw[0], t[-nlast:] ** pw[1]]).T if nlast == 4 else \
                np.vstack([np.ones(nlast), t[-nlast:] ** pw[0]]).T
            cf, *_ = np.linalg.lstsq(X, S[-nlast:], rcond=None)
            fits[f"p={pw[0]:.3f}" + (f"+{pw[1]:.3f}" if nlast == 4 else "") + f" last{nlast}"] = dict(
                S_inf=float(cf[0]), a=float(cf[1]), resid=float(np.max(np.abs(X @ cf - S[-nlast:]))))
        best = None
        for pp in np.linspace(0.05, 2.5, 4901):
            X = np.vstack([np.ones(3), t[-3:] ** pp]).T
            cf, *_ = np.linalg.lstsq(X, S[-3:], rcond=None)
            rr = float(np.sum((X @ cf - S[-3:]) ** 2))
            if best is None or rr < best[0]:
                best = (rr, pp, cf)
        fits["free p last3"] = dict(S_inf=float(best[2][0]), p=float(best[1]), a=float(best[2][1]))
        post[key] = fits
    res["a_posteriori"] = post
    res["runs"] = [{k: v for k, v in q.items() if k not in ("S_inst_n", "S_n")} for q in runs.values()]
    res["series_n"] = {nm: dict(S_inst_n=q["S_inst_n"]) for nm, q in runs.items()}
    res["errors"] = [dict(name=e_["name"], error=e_["error"].strip().splitlines()[-1]) for e_ in errs]

    # ---- text
    fmt = lambda v, d=6: "--" if v is None else f"{v:.{d}f}"
    pr(f"errors: {res['errors']}")
    pr("runs:")
    for q in sorted(runs.values(), key=lambda q: (q["series"], q["br"], q["kexp"])):
        pr(f"   {q['name']:16s} k_r={q['kr']:+9.3f} y={q['y']:7.3f} kappa={q['kappa']:.4f} L={q['L']:.2f} N={q['N']} prec={q['prec']} "
           f"it={q['it_mean']:.2f}/{q['it_max']} cpu={q['cpu']:.0f}s S0={q['S0']:.6f} S={q['S']:.6f} raw={q['S_raw']:.6f} "
           f"u={q['u']:.1e} spread={q['spread']:.1e} drift={q['drift']:+.1e} breathing={q['breathing']:.1e} A1={q['A1_rel']:+.1e} "
           f"settle={q['settle']}")
    for ser, a in acc.items():
        pr(f"{ser}: missing {a['missing']}; A1 max {a['A1_max']:.1e}, failed {a['A1_failed']}; "
           + (f"A1' max {a['A1p_max']:.1e}, failed {a['A1p_failed']}; " if a["A1p_max"] is not None else "")
           + f"A3 failed {a['A3_failed']}; {a['A1_used']}/A3 in the decisive runs {a['A1_decisive']}/{a['A3_decisive']}")
        for nm in ("A4", "A5", "A6"):
            pr(f"   {nm} " + "; ".join(f"{q['check']}: {q['max_rel']:.1e} ({q['steps']} steps, N {q['N']}, prec {q['prec']}, "
                                         f"it {q['it_mean']:.1f} vs {q['it_main']:.1f})" if q else "missing" for q in a[nm]["rows"])
               + f" passed={a[nm]['passed']}")
        pr(f"   accepted: {a['accepted']}")
    for key, h in hyp.items():
        if not (h.get("complete") or key.endswith("mean")):
            pr(f"{key}: incomplete")
            continue
        ks = SERIES[key.split()[0]]["ks"]
        pr(f"{key}: S = " + ", ".join(f"2^-{k}:{v:.6f}" for k, v in zip(ks, h["S"])))
        pr(f"   D = {np.round(h['D'], 7).tolist()} r = {np.round(h['r'], 4).tolist()} p = {[None if x is None else round(x, 3) for x in h['p']]}")
        pr(f"   Aitken = {[None if x is None else round(x, 7) for x in h['aitken']]}  S_inf = {fmt(h['S_inf'], 7)} delta = {fmt(h['delta'], 7)}")
        if "half_diff" in h:
            pr(f"   half difference (a - b)/2 = {np.round(h['half_diff'], 6).tolist()}; over tau^(1/2) = {np.round(h['half_diff_over_sqrt_tau'], 4).tolist()}")
        if "kappa" in h:
            pr(f"   kappa = {np.round(h['kappa'], 4).tolist()}, u = {np.array(h['u']).round(9).tolist()}, S_D = {np.round(h['S_D'], 5).tolist()}")
        if key in post:
            pr("   a posteriori fits: " + "; ".join(f"{k}: {v['S_inf']:.6f}" + (f" (p={v['p']:.3f})" if "p" in v else "")
                                                   + (f" (a={v['a']:+.4f})" if "a" in v else "")
                                                   + (f" [res {v['resid']:.1e}]" if "resid" in v else "") for k, v in post[key].items()))
    pr("verdicts: " + json.dumps(V, default=float))
    json.dump(res, open("f3i_results.json", "w"), indent=1, default=float)
    open("f3i_tables.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
