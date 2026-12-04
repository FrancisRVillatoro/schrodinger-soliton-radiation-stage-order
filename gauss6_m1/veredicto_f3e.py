"""Phase 3E analysis (Gauss6): acceptance A1-A6 and hypotheses M, DI, I, U, R3B, P, K of predicciones_f3e.txt (frozen
before computing), plus descriptive results marked as a posteriori.  Reads rows_f3e_main.jsonl, rows_f3e_checks.jsonl
and the phase-3C relaxation rows (directory given as argument, default ../fase3c_defecto_local); writes
f3e_results.json and f3e_tables.txt.  Usage: python3 veredicto_f3e.py [phase3c_dir]"""
import sys, os, json, math
import numpy as np

SOL = {"A": (4.0, 1.0), "B": (3.0, 1.25)}
KS = tuple(range(6, 13))
TAUS = tuple(2.0 ** -k for k in KS)
NAME = lambda s, k: f"{s}2^-{k}"
G4_LIMIT, RANGE3B = 0.5750, (0.5995, 0.6236)
TOL = dict(A1=1e-8, A2=2e-4, flat=2e-4, breathing=0.01, A4=1e-6, A5=1e-6, A6=1e-8, I=0.005, U=0.01, P=0.1, K=(0.8, 1.2))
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
    settle = {str(lev): next((m for m in range(n) if np.all(np.abs(Si[m:] / P - 1) <= lev)), None) for lev in (1e-2, 1e-3, 1e-4)}
    return dict(Sn=Sn, Si=Si, S=P, S_raw=float(np.median(Sn[n // 2:])), spread=spread, drift=drift, u=max(spread, abs(drift)) * P,
                breathing=float(breathing), eta_dev_range=[float(dev.min()), float(dev.max())], settle=settle, S0=float(Sn[0]))


def aitken(X):
    X = np.asarray(X, dtype=float)
    return [float(X[j] - (X[j] - X[j - 1]) ** 2 / ((X[j] - X[j - 1]) - (X[j - 1] - X[j - 2]))) for j in range(2, len(X))]


def main():
    main_rows = {r["name"]: r for r in load("rows_f3e_main.jsonl")}
    chk = {r["name"]: r for r in load("rows_f3e_checks.jsonl")}
    rel3c = load(os.path.join(D3C, "rows_f3c_relajacion.jsonl"))
    res, out = {}, []
    pr = out.append
    J = len(KS) - 1                                                    # index of the smallest tau

    # ---- per-run quantities
    runs = {}
    for nm, r in sorted(main_rows.items(), key=lambda kv: (kv[1]["sol"], -kv[1]["tau"])):
        s = series(r)
        x = r["relax"]
        runs[nm] = dict(name=nm, sol=r["sol"], kexp=r["kexp"], tau=r["tau"], kr=x["kr"], E=x["E"], L=x["L"], N=x["N"], prec=x["prec"],
                        nsteps=x["nsteps"], n_box=x["n_box"], vmax=x["vmax"], it_mean=float(np.mean(x["its"])), it_max=int(max(x["its"])),
                        cpu=x["cpu"], dB_abs=x["dB_abs"], S0=s["S0"], S0_str=x["S0_str"], S=s["S"], S_raw=s["S_raw"], spread=s["spread"],
                        drift=s["drift"], u=s["u"], breathing=s["breathing"], settle=s["settle"], eta_dev_range=s["eta_dev_range"],
                        S_inst_n=s["Si"].tolist(), S_n=s["Sn"].tolist())

    # ---- A1: first increment = one-step defect (defect_arb, grid rule of phase 3C)
    a1 = []
    for nm, q in runs.items():
        d = chk.get(f"defect {nm}")
        if d:
            a1.append(dict(name=nm, S0=q["S0"], S_D=d["defect"]["S_D"], rel=q["S0"] / d["defect"]["S_D"] - 1))
    A1 = dict(rows=a1, max=max(abs(q["rel"]) for q in a1) if a1 else None, n=len(a1),
              passed=len(a1) == len(runs) == 2 * len(KS) and all(abs(q["rel"]) <= TOL["A1"] for q in a1))

    # ---- A2: tau = 1/64 against the long-double relaxation of phase 3C (median of the second half of S_n)
    a2 = []
    for r in rel3c:
        if r["method"] == "g6" and abs(r["tau"] - TAUS[0]) < 1e-12 and "m=0" not in r["series"]:
            Sn = np.array(r["relax"]["S_n"])
            m3c = float(np.median(Sn[len(Sn) // 2:]))
            q = runs.get(NAME(r["sol"], KS[0]))
            if q:
                a2.append(dict(sol=r["sol"], S_raw_3E=q["S_raw"], S_raw_3C=m3c, rel=q["S_raw"] / m3c - 1, S_meas=r.get("S_meas"), S_3E=q["S"]))
    A2 = dict(rows=a2, passed=len(a2) == 2 and all(abs(q["rel"]) <= TOL["A2"] for q in a2))

    # ---- A3: clean and flat
    a3 = [dict(name=nm, spread=q["spread"], drift=q["drift"], breathing=q["breathing"],
               ok=q["breathing"] < TOL["breathing"] and q["spread"] <= TOL["flat"] and abs(q["drift"]) <= TOL["flat"])
          for nm, q in runs.items()]
    A3 = dict(rows=a3, passed=len(a3) == 2 * len(KS) and all(q["ok"] for q in a3), failed=[q["name"] for q in a3 if not q["ok"]])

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
    a4 = [cmp(f"A4 {s}2^-{kmin}", NAME(s, kmin)) for s in ("A", "B")]
    a5 = [cmp(f"A5L A2^-{k2}", NAME("A", k2)), cmp(f"A5N A2^-{k2}", NAME("A", k2))]
    a6 = [cmp("A6 A2^-9", NAME("A", 9)), cmp(f"A6 A2^-{kmin}", NAME("A", kmin))]
    ok = lambda L, t: all(q is not None for q in L) and all(q["max_rel"] <= t for q in L)
    A4 = dict(rows=a4, passed=ok(a4, TOL["A4"]))
    A5 = dict(rows=a5, passed=ok(a5, TOL["A5"]))
    A6 = dict(rows=a6, passed=ok(a6, TOL["A6"]))
    accepted = A1["passed"] and A2["passed"] and A3["passed"] and A4["passed"] and A5["passed"] and A6["passed"]
    res["acceptance"] = dict(A1=A1, A2=A2, A3=A3, A4=A4, A5=A5, A6=A6, all=accepted)

    # ---- hypotheses
    hyp = {}
    for s in ("A", "B"):
        R = [runs.get(NAME(s, k)) for k in KS]
        if any(q is None for q in R):
            hyp[s] = dict(complete=False)
            continue
        c = SOL[s][0]
        S = np.array([q["S"] for q in R])
        u = np.array([q["u"] for q in R])
        kr = np.array([q["kr"] for q in R])
        D = np.diff(S)
        r = D[1:] / D[:-1]
        p = -np.log2(r) if np.all(r > 0) else np.full_like(r, np.nan)
        ait = aitken(S)
        Sinf, delta = ait[-1], abs(ait[-1] - ait[-2])
        M = bool(np.all(D > 0))
        if M and S[J] - G4_LIMIT > 2 * u[J]:
            DIv = "holds"
        elif S[J] + 2 * u[J] < G4_LIMIT:
            DIv = "not reached"
        else:
            DIv = "undecided"
        kin_share = float((Sinf * (c / 2) / abs(kr[J] - c / 2)) / (Sinf - S[J]))
        hyp[s] = dict(complete=True, taus=list(TAUS), S=S.tolist(), u=u.tolist(), kr=kr.tolist(), D=D.tolist(), r=r.tolist(),
                      p=p.tolist(), aitken=ait, S_inf=Sinf, delta=delta, M=M, DI_verdict=DIv,
                      I=abs(Sinf - G4_LIMIT) <= max(2 * delta, TOL["I"]), I_tol=max(2 * delta, TOL["I"]),
                      R3B=RANGE3B[0] <= Sinf <= RANGE3B[1], P=bool(abs(p[-1] - 0.5) <= TOL["P"]),
                      K_share=kin_share, K=TOL["K"][0] <= kin_share <= TOL["K"][1],
                      S_D=[q["S0"] for q in R], ratio_S_SD=(S / np.array([q["S0"] for q in R])).tolist())
    if all(hyp[s].get("complete") for s in ("A", "B")):
        hA, hB = hyp["A"], hyp["B"]
        Utol = max(2 * math.hypot(hA["delta"], hB["delta"]), TOL["U"])
        res["verdicts"] = dict(accepted=accepted, M=hA["M"] and hB["M"], DI={s: hyp[s]["DI_verdict"] for s in ("A", "B")},
                               I=hA["I"] and hB["I"], U=abs(hA["S_inf"] - hB["S_inf"]) <= Utol, U_diff=hA["S_inf"] - hB["S_inf"],
                               U_tol=Utol, R3B=hA["R3B"] and hB["R3B"], P=hA["P"] and hB["P"], K=hA["K"] and hB["K"])
    res["hyp"] = hyp

    # ---- descriptive, a posteriori
    post = {}
    for s in ("A", "B"):
        if not hyp[s].get("complete"):
            continue
        t = np.array(TAUS)
        S = np.array(hyp[s]["S"])
        fits = {}
        for nlast in (3, 4):
            for pfix in (1 / 3, 1 / 2, 2 / 3, 1.0):
                cf = np.polyfit(t[-nlast:] ** pfix, S[-nlast:], 1)
                fits[f"lin p={pfix:.3f} last{nlast}"] = dict(S_inf=float(np.polyval(cf, 0)),
                                                              resid=float(np.max(np.abs(np.polyval(cf, t[-nlast:] ** pfix) - S[-nlast:]))))
        for pfix in (1 / 4, 1 / 2):
            cf = np.polyfit(t[-4:] ** pfix, S[-4:], 2)
            fits[f"quad p={pfix:.3f} last4"] = dict(S_inf=float(np.polyval(cf, 0)),
                                                     resid=float(np.max(np.abs(np.polyval(cf, t[-4:] ** pfix) - S[-4:]))))
        best = None
        for pp in np.linspace(0.05, 2.0, 3901):
            X = np.vstack([np.ones(4), t[-4:] ** pp]).T
            cf, *_ = np.linalg.lstsq(X, S[-4:], rcond=None)
            rr = float(np.sum((X @ cf - S[-4:]) ** 2))
            if best is None or rr < best[0]:
                best = (rr, pp, cf)
        fits["free p last4"] = dict(S_inf=float(best[2][0]), p=float(best[1]), rss=best[0])
        # added after seeing the data: corrections in powers of tau^(1/2) without and with the tau^(1/2) term
        for nlast in (3, 4):
            X = np.vstack([np.ones(nlast), t[-nlast:], t[-nlast:] ** 1.5]).T
            cf, *_ = np.linalg.lstsq(X, S[-nlast:], rcond=None)
            fits[f"t+t32 last{nlast}"] = dict(S_inf=float(cf[0]), b=float(cf[1]), resid=float(np.max(np.abs(X @ cf - S[-nlast:]))))
        for nlast in (5, 6, 7):
            X = np.vstack([np.ones(nlast), t[-nlast:] ** 0.5, t[-nlast:], t[-nlast:] ** 1.5]).T
            cf, *_ = np.linalg.lstsq(X, S[-nlast:], rcond=None)
            fits[f"t12+t+t32 last{nlast}"] = dict(S_inf=float(cf[0]), a=float(cf[1]), resid=float(np.max(np.abs(X @ cf - S[-nlast:]))))
        a_kin = -hyp[s]["S_inf"] * (SOL[s][0] / 2) / 60.0 ** 0.25           # tau^(1/2) coefficient implied by |k_r|/|q|, |k_r| ~ (y*/tau)^(1/2)
        SD = np.array(hyp[s]["S_D"])
        DD = np.diff(SD)
        sd_post = dict(S_D=SD.tolist(), D=DD.tolist(), r=(DD[1:] / DD[:-1]).tolist(), aitken=aitken(SD))
        ser = {k: np.array(runs[NAME(s, k)]["S_inst_n"]) for k in KS}
        est = dict(min_second_half=[ser[k][len(ser[k]) // 2:].min() for k in KS],
                   median_last_quarter=[np.median(ser[k][3 * len(ser[k]) // 4:]) for k in KS],
                   mean_last_50=[ser[k][-50:].mean() for k in KS])
        robust = {k: dict(S=[float(v) for v in X], aitken=aitken(X)) for k, X in est.items()}
        c = SOL[s][0]
        kr = np.array(hyp[s]["kr"])
        kin = S * np.abs(kr - c / 2) / np.abs(kr)
        Sinf = hyp[s]["S_inf"]
        y = t * kr ** 2
        post[s] = dict(fits=fits, robust=robust, a_kin=a_kin, S_D=sd_post,
                       kinematic=dict(S_q_over_kr=kin.tolist(), aitken=aitken(kin),
                                      share=((Sinf * (c / 2) / np.abs(kr - c / 2)) / (Sinf - S)).tolist()),
                       y_r=y.tolist(), ystar_minus_y=(math.sqrt(60.0) - y).tolist(),
                       coef_tau_p=((Sinf - S) / t ** hyp[s]["p"][-1]).tolist())
    res["a_posteriori"] = post
    res["runs"] = [{k: v for k, v in q.items() if k not in ("S_inst_n", "S_n")} for q in runs.values()]
    res["series_n"] = {nm: dict(S_inst_n=q["S_inst_n"]) for nm, q in runs.items()}

    # ---- text
    pr("runs:")
    for q in runs.values():
        pr(f"   {q['name']:8s} L={q['L']:.2f} N={q['N']} prec={q['prec']} E={q['E']:.1f} it={q['it_mean']:.1f}/{q['it_max']} "
           f"cpu={q['cpu']:.0f}s S0={q['S0']:.6f} S={q['S']:.6f} raw={q['S_raw']:.6f} u={q['u']:.1e} spread={q['spread']:.1e} "
           f"drift={q['drift']:+.1e} breathing={q['breathing']:.1e} settle={q['settle']}")
    pr(f"A1 max {A1['max']} passed={A1['passed']} ({A1['n']} runs)")
    pr(f"A2 {[(q['sol'], round(q['rel'], 8)) for q in a2]} passed={A2['passed']}")
    pr(f"A3 passed={A3['passed']} failed={A3['failed']}")
    for nm, A in (("A4", A4), ("A5", A5), ("A6", A6)):
        pr(f"{nm} " + "; ".join(f"{q['check']}: {q['max_rel']:.1e} ({q['steps']} steps, it {q['it_mean']:.1f} vs {q['it_main']:.1f})"
                                if q else "missing" for q in A["rows"]) + f" passed={A['passed']}")
    pr(f"accepted: {accepted}")
    for s in ("A", "B"):
        h_ = hyp[s]
        if not h_.get("complete"):
            pr(f"{s}: incomplete")
            continue
        pr(f"{s}: S = " + ", ".join(f"2^-{k}:{v:.6f}" for k, v in zip(KS, h_["S"])))
        pr(f"   D = {np.round(h_['D'], 6).tolist()} r = {np.round(h_['r'], 4).tolist()} p = {np.round(h_['p'], 3).tolist()}")
        pr(f"   Aitken = {np.round(h_['aitken'], 5).tolist()}  S_inf = {h_['S_inf']:.5f} delta = {h_['delta']:.5f}")
        pr(f"   M={h_['M']} DI={h_['DI_verdict']} I={h_['I']} R3B={h_['R3B']} P={h_['P']} K={h_['K']} (share {h_['K_share']:.3f})")
        pr(f"   S/S_D = {np.round(h_['ratio_S_SD'], 4).tolist()}")
        if s in post:
            P_ = post[s]
            pr("   a posteriori fits: " + "; ".join(f"{k}: {v['S_inf']:.6f}" + (f" (p={v['p']:.3f})" if "p" in v else "")
                                                   + (f" (a={v['a']:+.4f})" if "a" in v else "")
                                                   + (f" [res {v['resid']:.1e}]" if "resid" in v else "") for k, v in P_["fits"].items()))
            pr(f"   a posteriori tau^(1/2) coefficient implied by the kinematic factor: {P_['a_kin']:+.4f}")
            pr(f"   a posteriori S_D: differences {np.round(P_['S_D']['D'], 6).tolist()}, ratios {np.round(P_['S_D']['r'], 4).tolist()}, "
               f"Aitken {np.round(P_['S_D']['aitken'], 5).tolist()}")
            pr("   a posteriori Aitken with other plateau estimators: " + "; ".join(f"{k}: {np.round(v['aitken'], 5).tolist()}" for k, v in P_["robust"].items()))
            pr(f"   a posteriori S|q|/|k_r| = {np.round(P_['kinematic']['S_q_over_kr'], 5).tolist()}, Aitken {np.round(P_['kinematic']['aitken'], 5).tolist()}, "
               f"share {np.round(P_['kinematic']['share'], 3).tolist()}")
            pr(f"   a posteriori y_r = {np.round(P_['y_r'], 4).tolist()}, y* - y_r = {np.round(P_['ystar_minus_y'], 4).tolist()}")
    if "verdicts" in res:
        pr("verdicts: " + json.dumps(res["verdicts"], default=float))
    json.dump(res, open("f3e_results.json", "w"), indent=1, default=float)
    open("f3e_tables.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
