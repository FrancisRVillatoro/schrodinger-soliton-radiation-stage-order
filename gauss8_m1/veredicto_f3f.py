"""Phase 3F analysis (Gauss8, roots behind and ahead): acceptance A1-A6 and hypotheses M, DI, BR, U, P, R3B of
predicciones_f3f.txt (frozen before computing), plus descriptive results marked as a posteriori.  Reads
rows_f3f_main.jsonl, rows_f3f_checks.jsonl and the phase-3C relaxation rows (directory given as argument, default
../fase3c_defecto_local); writes f3f_results.json and f3f_tables.txt.  Usage: python3 veredicto_f3f.py [phase3c_dir]"""
import sys, os, json, math
import numpy as np

SOL = {"A": (4.0, 1.0), "B": (3.0, 1.25)}
BR = {"b": "behind", "a": "ahead"}
SERIES = [(s, b) for s in ("A", "B") for b in ("b", "a")]
KS = tuple(range(6, 13))
TAUS = tuple(2.0 ** -k for k in KS)
NAME = lambda s, b, k: f"{s}{b}2^-{k}"
G6_LIMIT, G4_LIMIT = 0.6000, 0.5750
RANGE3B = {"b": (0.503, 0.668), "a": (0.704, 0.745)}            # phase-3B extrapolations, soliton A
YSTAR = math.sqrt(42.0)
TOL = dict(A1=1e-8, A2=2e-4, flat=2e-4, breathing=0.01, A4=1e-6, A5=1e-6, A6=1e-8, BR=0.01, U=0.01, P=0.15)
D3C = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "fase3c_defecto_local")


def load(fn):
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


def fB(e, q):
    return (e * e + q * q) / math.cosh(min(700.0, math.pi * abs(q) / (2 * e)))


def series(r):
    """Per-step increments relative to delta_B (raw and with the change of the instantaneous width), plateau and
    flatness as defined in phase 3D."""
    x = r["relax"]
    c, eta = SOL[r["sol"]]
    q = x["kr"] - c / 2
    Sn = np.array(x["S_n"])
    dev = np.array(x["eta_dev"])                                      # dev[0] = 0 (continuous soliton), dev[n+1] after step n
    eb = eta + 0.5 * (dev[:-1] + dev[1:])                              # width over increment n: mean of the states n and n+1
    f = np.array([fB(e, q) for e in eb]) / fB(eta, q)
    Si = Sn / f
    n = len(Sn)
    h = Si[n // 2:]
    P = float(np.median(h))
    spread = float((np.percentile(h, 75) - np.percentile(h, 25)) / 2 / P)
    drift = float((np.median(Si[3 * n // 4:]) - np.median(Si[n // 2:3 * n // 4])) / P)
    eh = eb[n // 2:]
    breathing = fB(eh.max(), q) / fB(eh.min(), q) - 1                  # f increases with the width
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


def main():
    main_rows = {r["name"]: r for r in load("rows_f3f_main.jsonl")}
    chk = {r["name"]: r for r in load("rows_f3f_checks.jsonl")}
    rel3c = load(os.path.join(D3C, "rows_f3c_relajacion.jsonl"))
    res, out = {}, []
    pr = out.append
    J = len(KS) - 1                                                    # index of the smallest tau
    nrun = len(SERIES) * len(KS)

    # ---- per-run quantities
    runs = {}
    for nm, r in sorted(main_rows.items(), key=lambda kv: (kv[1]["sol"], kv[1]["name"][1], -kv[1]["tau"])):
        s = series(r)
        x = r["relax"]
        runs[nm] = dict(name=nm, sol=r["sol"], br=nm[1], kexp=r["kexp"], tau=r["tau"], kr=x["kr"], E=x["E"], L=x["L"], N=x["N"],
                        prec=x["prec"], nsteps=x["nsteps"], n_box=x["n_box"], vmax=x["vmax"], it_mean=float(np.mean(x["its"])),
                        it_max=int(max(x["its"])), cpu=x["cpu"], dB_abs=x["dB_abs"], S0=s["S0"], S0_str=x["S0_str"], S=s["S"],
                        S_raw=s["S_raw"], spread=s["spread"], drift=s["drift"], u=s["u"], breathing=s["breathing"], settle=s["settle"],
                        dev2=s["dev2"], eta_dev_range=s["eta_dev_range"], S_inst_n=s["Si"].tolist(), S_n=s["Sn"].tolist())

    # ---- A1: first increment = one-step defect (defect_arb, grid rule of phase 3C)
    a1 = []
    for nm, q in runs.items():
        d = chk.get(f"defect {nm}")
        if d:
            a1.append(dict(name=nm, S0=q["S0"], S_D=d["defect"]["S_D"], rel=q["S0"] / d["defect"]["S_D"] - 1))
    A1 = dict(rows=a1, max=max(abs(q["rel"]) for q in a1) if a1 else None, n=len(a1),
              passed=len(a1) == len(runs) == nrun and all(abs(q["rel"]) <= TOL["A1"] for q in a1))

    # ---- A2: tau = 1/64, soliton A, against the long-double relaxation of phase 3C (median of the second half of S_n)
    a2 = []
    for r in rel3c:
        if r["method"] == "g8" and r["sol"] == "A" and abs(r["tau"] - TAUS[0]) < 1e-12:
            b = "b" if r["k"] < 0 else "a"
            Sn = np.array(r["relax"]["S_n"])
            m3c = float(np.median(Sn[len(Sn) // 2:]))
            q = runs.get(NAME("A", b, KS[0]))
            if q:
                a2.append(dict(series="A" + b, S_raw_3F=q["S_raw"], S_raw_3C=m3c, rel=q["S_raw"] / m3c - 1, S_3F=q["S"], n3c=len(Sn)))
    A2 = dict(rows=a2, passed=len(a2) == 2 and all(abs(q["rel"]) <= TOL["A2"] for q in a2))

    # ---- A3: clean and flat
    a3 = [dict(name=nm, spread=q["spread"], drift=q["drift"], breathing=q["breathing"],
               ok=q["breathing"] < TOL["breathing"] and q["spread"] <= TOL["flat"] and abs(q["drift"]) <= TOL["flat"])
          for nm, q in runs.items()]
    A3 = dict(rows=a3, passed=len(a3) == nrun and all(q["ok"] for q in a3), failed=[q["name"] for q in a3 if not q["ok"]])

    # ---- A4-A6: step-by-step comparisons over the first steps
    def cmp(cname, mname):
        c_, m_ = chk.get(cname), main_rows.get(mname)
        if not c_ or not m_:
            return None
        a, b = np.array(c_["relax"]["S_n"]), np.array(m_["relax"]["S_n"][:len(c_["relax"]["S_n"])])
        return dict(check=cname, steps=len(a), max_rel=float(np.max(np.abs(a / b - 1))), L=c_["L"], N=c_["N"], prec=c_["prec"],
                    it_mean=float(np.mean(c_["relax"]["its"])), it_main=float(np.mean(m_["relax"]["its"][:len(a)])),
                    cpu=c_["relax"]["cpu"], S0_str=c_["relax"]["S0_str"], S0_main=m_["relax"]["S0_str"])
    kmin, k2 = KS[-1], KS[-2]
    a4 = [cmp(f"A4 {s}{b}2^-{kmin}", NAME(s, b, kmin)) for s, b in SERIES]
    a5 = [cmp(f"A5{v} A{b}2^-{k2}", NAME("A", b, k2)) for b in ("b", "a") for v in ("L", "N")]
    a6 = [cmp(f"A6 A{b}2^-{k}", NAME("A", b, k)) for b in ("b", "a") for k in (9, kmin)]
    ok = lambda L, t: all(q is not None for q in L) and all(q["max_rel"] <= t for q in L)
    A4 = dict(rows=a4, passed=ok(a4, TOL["A4"]))
    A5 = dict(rows=a5, passed=ok(a5, TOL["A5"]))
    A6 = dict(rows=a6, passed=ok(a6, TOL["A6"]))
    accepted = A1["passed"] and A2["passed"] and A3["passed"] and A4["passed"] and A5["passed"] and A6["passed"]
    res["acceptance"] = dict(A1=A1, A2=A2, A3=A3, A4=A4, A5=A5, A6=A6, all=accepted)

    # ---- hypotheses
    hyp = {}
    for s, b in SERIES:
        key = s + b
        R = [runs.get(NAME(s, b, k)) for k in KS]
        if any(q is None for q in R):
            hyp[key] = dict(complete=False)
            continue
        S = np.array([q["S"] for q in R])
        u = np.array([q["u"] for q in R])
        kr = np.array([q["kr"] for q in R])
        D = np.diff(S)
        r = D[1:] / D[:-1]
        p = [float(-math.log2(x)) if x > 0 else None for x in r]
        ait = aitken(S)
        defined = 0 < r[-1] < 1 and ait[-1] is not None
        Sinf = ait[-1] if defined else None
        delta = abs(ait[-1] - ait[-2]) if defined and ait[-2] is not None else None
        hyp[key] = dict(complete=True, sol=s, br=b, taus=list(TAUS), S=S.tolist(), u=u.tolist(), kr=kr.tolist(), D=D.tolist(),
                        r=r.tolist(), p=p, aitken=ait, S_inf=Sinf, delta=delta, monotone_up=bool(np.all(D > 0)),
                        monotone_down=bool(np.all(D < 0)), S_D=[q["S0"] for q in R], ratio_S_SD=(S / np.array([q["S0"] for q in R])).tolist(),
                        P=bool(0 < r[-1] < 1 and p[-1] is not None and abs(p[-1] - 1) <= TOL["P"]))
    V = dict(accepted=accepted)
    if all(hyp[s + b].get("complete") for s, b in SERIES):
        V["M"] = {s: hyp[s + "b"]["monotone_up"] for s in ("A", "B")}
        DI = {}
        for s in ("A", "B"):
            h = hyp[s + "b"]
            if h["monotone_up"] and h["S"][J] - G6_LIMIT > 2 * h["u"][J]:
                DI[s] = "holds"
            elif h["S"][J] + 2 * h["u"][J] < G6_LIMIT:
                DI[s] = "not reached"
            else:
                DI[s] = "undecided"
        V["DI"] = DI

        def same(h1, h2, tol):
            if h1["S_inf"] is None or h2["S_inf"] is None or h1["delta"] is None or h2["delta"] is None:
                return dict(verdict="undecided", diff=None, tol=None)
            t = max(2 * math.hypot(h1["delta"], h2["delta"]), tol)
            d = h1["S_inf"] - h2["S_inf"]
            return dict(verdict="holds" if abs(d) <= t else "fails", diff=d, tol=t)
        V["BR"] = {s: same(hyp[s + "b"], hyp[s + "a"], TOL["BR"]) for s in ("A", "B")}
        V["U"] = {b: same(hyp["A" + b], hyp["B" + b], TOL["U"]) for b in ("b", "a")}
        V["P"] = {s + b: hyp[s + b]["P"] for s, b in SERIES}
        V["R3B"] = {b: (None if hyp["A" + b]["S_inf"] is None else RANGE3B[b][0] <= hyp["A" + b]["S_inf"] <= RANGE3B[b][1]) for b in ("b", "a")}
    res["verdicts"] = V
    res["hyp"] = hyp

    # ---- descriptive, a posteriori
    post = {}
    t = np.array(TAUS)

    def fits_of(S):
        fits = {}
        for nlast in (3, 4):
            for pfix in (1 / 2, 1.0):
                cf = np.polyfit(t[-nlast:] ** pfix, S[-nlast:], 1)
                fits[f"lin p={pfix:.3f} last{nlast}"] = dict(S_inf=float(np.polyval(cf, 0)),
                                                              resid=float(np.max(np.abs(np.polyval(cf, t[-nlast:] ** pfix) - S[-nlast:]))))
        for nlast in (4, 5):
            X = np.vstack([np.ones(nlast), t[-nlast:] ** 0.5, t[-nlast:]]).T
            cf, *_ = np.linalg.lstsq(X, S[-nlast:], rcond=None)
            fits[f"t12+t last{nlast}"] = dict(S_inf=float(cf[0]), a=float(cf[1]), resid=float(np.max(np.abs(X @ cf - S[-nlast:]))))
        for nlast in (5, 6, 7):
            X = np.vstack([np.ones(nlast), t[-nlast:] ** 0.5, t[-nlast:], t[-nlast:] ** 1.5]).T
            cf, *_ = np.linalg.lstsq(X, S[-nlast:], rcond=None)
            fits[f"t12+t+t32 last{nlast}"] = dict(S_inf=float(cf[0]), a=float(cf[1]), resid=float(np.max(np.abs(X @ cf - S[-nlast:]))))
        for nlast in (3, 4):
            X = np.vstack([np.ones(nlast), t[-nlast:], t[-nlast:] ** 1.5]).T
            cf, *_ = np.linalg.lstsq(X, S[-nlast:], rcond=None)
            fits[f"t+t32 last{nlast}"] = dict(S_inf=float(cf[0]), resid=float(np.max(np.abs(X @ cf - S[-nlast:]))))
        best = None
        for pp in np.linspace(0.05, 2.5, 4901):
            X = np.vstack([np.ones(4), t[-4:] ** pp]).T
            cf, *_ = np.linalg.lstsq(X, S[-4:], rcond=None)
            rr = float(np.sum((X @ cf - S[-4:]) ** 2))
            if best is None or rr < best[0]:
                best = (rr, pp, cf)
        fits["free p last4"] = dict(S_inf=float(best[2][0]), p=float(best[1]), rss=best[0], at_bound=bool(best[1] in (0.05, 2.5)))
        return fits

    for s, b in SERIES:
        key = s + b
        h = hyp[key]
        if not h.get("complete"):
            continue
        S = np.array(h["S"])
        c = SOL[s][0]
        kr = np.array(h["kr"])
        sgn = -1 if b == "b" else 1
        Sref = h["S_inf"] if h["S_inf"] is not None else S[-1]
        SD = np.array(h["S_D"])
        DD = np.diff(SD)
        ser = {k: np.array(runs[NAME(s, b, k)]["S_inst_n"]) for k in KS}
        est = dict(min_second_half=[ser[k][len(ser[k]) // 2:].min() for k in KS],
                   median_last_quarter=[np.median(ser[k][3 * len(ser[k]) // 4:]) for k in KS],
                   mean_last_50=[ser[k][-50:].mean() for k in KS])
        y = t * kr ** 2
        post[key] = dict(fits=fits_of(S), a_kin=sgn * Sref * (c / 2) / math.sqrt(YSTAR),
                         robust={k: dict(S=[float(v) for v in X], aitken=aitken(X)) for k, X in est.items()},
                         S_D=dict(S_D=SD.tolist(), D=DD.tolist(), r=(DD[1:] / DD[:-1]).tolist(), aitken=aitken(SD)),
                         kinematic=dict(S_q_over_kr=(S * np.abs(kr - c / 2) / np.abs(kr)).tolist(),
                                        aitken=aitken(S * np.abs(kr - c / 2) / np.abs(kr))),
                         y_r=y.tolist(), ystar_minus_y=(YSTAR - y).tolist(), absk=np.abs(kr).tolist())
    # mean of the two roots, per soliton (their tau^(1/2) terms would cancel if they were opposite)
    for s in ("A", "B"):
        if hyp[s + "b"].get("complete") and hyp[s + "a"].get("complete"):
            Sm = 0.5 * (np.array(hyp[s + "b"]["S"]) + np.array(hyp[s + "a"]["S"]))
            Dm = np.diff(Sm)
            post[s + "mean"] = dict(S=Sm.tolist(), D=Dm.tolist(), r=(Dm[1:] / Dm[:-1]).tolist(), aitken=aitken(Sm), fits=fits_of(Sm),
                                    half_diff=(0.5 * (np.array(hyp[s + "a"]["S"]) - np.array(hyp[s + "b"]["S"]))).tolist())
    # joint fit with a common limit for the two roots of each soliton, separate tau^(1/2) and tau terms
    for s in ("A", "B"):
        if hyp[s + "b"].get("complete") and hyp[s + "a"].get("complete"):
            Sb, Sa = np.array(hyp[s + "b"]["S"]), np.array(hyp[s + "a"]["S"])
            jf = {}
            for nlast in (4, 5):
                tt = t[-nlast:]
                Z = np.zeros(nlast)
                X = np.vstack([np.concatenate([np.ones(nlast), np.ones(nlast)]), np.concatenate([tt ** 0.5, Z]),
                               np.concatenate([tt, Z]), np.concatenate([Z, tt ** 0.5]), np.concatenate([Z, tt])]).T
                yv = np.concatenate([Sb[-nlast:], Sa[-nlast:]])
                cf, *_ = np.linalg.lstsq(X, yv, rcond=None)
                jf[f"last{nlast}"] = dict(S_inf=float(cf[0]), a_b=float(cf[1]), b_b=float(cf[2]), a_a=float(cf[3]), b_a=float(cf[4]),
                                          resid=float(np.max(np.abs(X @ cf - yv))))
            post[s + "joint"] = jf
    res["a_posteriori"] = post
    res["runs"] = [{k: v for k, v in q.items() if k not in ("S_inst_n", "S_n")} for q in runs.values()]
    res["series_n"] = {nm: dict(S_inst_n=q["S_inst_n"]) for nm, q in runs.items()}

    # ---- text
    fmt = lambda v, d=5: "--" if v is None else f"{v:.{d}f}"
    pr("runs:")
    for q in runs.values():
        pr(f"   {q['name']:8s} k_r={q['kr']:+.3f} L={q['L']:.2f} N={q['N']} prec={q['prec']} E={q['E']:.1f} it={q['it_mean']:.1f}/{q['it_max']} "
           f"cpu={q['cpu']:.0f}s S0={q['S0']:.6f} S={q['S']:.6f} raw={q['S_raw']:.6f} u={q['u']:.1e} spread={q['spread']:.1e} "
           f"drift={q['drift']:+.1e} breathing={q['breathing']:.1e} dev2={q['dev2']:.1e} settle={q['settle']}")
    pr(f"A1 max {A1['max']} passed={A1['passed']} ({A1['n']} runs)")
    pr(f"A2 {[(q['series'], round(q['rel'], 8)) for q in a2]} passed={A2['passed']}")
    pr(f"A3 passed={A3['passed']} failed={A3['failed']}")
    for nm, A in (("A4", A4), ("A5", A5), ("A6", A6)):
        pr(f"{nm} " + "; ".join(f"{q['check']}: {q['max_rel']:.1e} ({q['steps']} steps, it {q['it_mean']:.1f} vs {q['it_main']:.1f})"
                                if q else "missing" for q in A["rows"]) + f" passed={A['passed']}")
    pr(f"accepted: {accepted}")
    for s, b in SERIES:
        key = s + b
        h = hyp[key]
        if not h.get("complete"):
            pr(f"{key}: incomplete")
            continue
        pr(f"{key} ({BR[b]}): S = " + ", ".join(f"2^-{k}:{v:.6f}" for k, v in zip(KS, h["S"])))
        pr(f"   D = {np.round(h['D'], 6).tolist()} r = {np.round(h['r'], 4).tolist()} p = {[None if x is None else round(x, 3) for x in h['p']]}")
        pr(f"   Aitken = {[None if x is None else round(x, 5) for x in h['aitken']]}  S_inf = {fmt(h['S_inf'])} delta = {fmt(h['delta'])}  P={h['P']}")
        pr(f"   S_D = {np.round(h['S_D'], 5).tolist()}  S/S_D = {np.round(h['ratio_S_SD'], 4).tolist()}")
        if key in post:
            P_ = post[key]
            pr("   a posteriori fits: " + "; ".join(f"{k}: {v['S_inf']:.5f}" + (f" (p={v['p']:.3f})" if "p" in v else "")
                                                   + (f" (a={v['a']:+.4f})" if "a" in v else "")
                                                   + (f" [res {v['resid']:.1e}]" if "resid" in v else "") for k, v in P_["fits"].items()))
            pr(f"   a posteriori kinematic tau^(1/2) coefficient {P_['a_kin']:+.4f}; S_D Aitken {[None if x is None else round(x, 5) for x in P_['S_D']['aitken']]}, "
               f"S_D ratios {np.round(P_['S_D']['r'], 4).tolist()}")
            pr("   a posteriori Aitken with other plateau estimators: " + "; ".join(
                f"{k}: {[None if x is None else round(x, 5) for x in v['aitken']]}" for k, v in P_["robust"].items()))
            pr(f"   a posteriori y_r = {np.round(P_['y_r'], 4).tolist()}, y* - y_r = {np.round(P_['ystar_minus_y'], 4).tolist()}")
    for s in ("A", "B"):
        if s + "mean" in post:
            m = post[s + "mean"]
            pr(f"{s} mean of the two roots: S = {np.round(m['S'], 6).tolist()} r = {np.round(m['r'], 4).tolist()} Aitken = "
               f"{[None if x is None else round(x, 5) for x in m['aitken']]}; half difference = {np.round(m['half_diff'], 5).tolist()}")
            pr("   fits: " + "; ".join(f"{k}: {v['S_inf']:.5f}" + (f" (p={v['p']:.3f})" if "p" in v else "") + (f" (a={v['a']:+.4f})" if "a" in v else "")
                                       for k, v in m["fits"].items()))
            pr(f"   joint fits (common limit): {json.dumps(post[s + 'joint'], default=lambda x: round(x, 5))}")
    pr("verdicts: " + json.dumps(V, default=float))
    json.dump(res, open("f3f_results.json", "w"), indent=1, default=float)
    open("f3f_tables.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
