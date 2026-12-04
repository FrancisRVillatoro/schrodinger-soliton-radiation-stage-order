"""Phase 3D analysis: acceptance A1-A6 and hypotheses M, D, H, U, R3B, P of predicciones_f3d.txt (frozen before
computing), plus descriptive results marked as a posteriori.  Reads rows_f3d_main.jsonl, rows_f3d_checks.jsonl and the
phase-3C rows (directory given as argument, default ../fase3c_defecto_local); writes f3d_results.json, f3d_tables.txt.
Usage: python3 veredicto_f3d.py [phase3c_dir]"""
import sys, os, json, math
import numpy as np

SOL = {"A": (4.0, 1.0), "B": (3.0, 1.25)}
TAUS = (0.016, 0.008, 0.004, 0.002, 0.001, 0.0005)
TARGET, RANGE3B = 0.575, (0.576, 0.603)
TOL = dict(A1=1e-8, A2=2e-4, flat=2e-4, breathing=0.01, A4=1e-6, A5=1e-6, A6=1e-8, H=0.01, U=0.01, P=0.1)
D3C = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "fase3c_defecto_local")


def load(fn):
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


def fB(e, q):
    return (e * e + q * q) / math.cosh(min(700.0, math.pi * abs(q) / (2 * e)))


def series(r):
    """Per-step increments relative to delta_B (raw and with the change of the instantaneous width), plateau and
    flatness as defined in predicciones_f3d.txt."""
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
    settle = {}
    for lev in (1e-2, 1e-3, 1e-4):
        settle[str(lev)] = next((m for m in range(n) if np.all(np.abs(Si[m:] / P - 1) <= lev)), None)
    ph = np.unwrap(np.array(x["phase_n"]))
    return dict(Sn=Sn, Si=Si, S=P, S_raw=float(np.median(Sn[n // 2:])), spread=spread, drift=drift, u=max(spread, abs(drift)) * P,
                breathing=float(breathing), eta_dev_range=[float(dev.min()), float(dev.max())], settle=settle,
                phase_std2=float(np.std(ph[n // 2:])), S0=float(Sn[0]))


def main():
    main_rows = {r["name"]: r for r in load("rows_f3d_main.jsonl")}
    chk = {r["name"]: r for r in load("rows_f3d_checks.jsonl")}
    p3c = load(os.path.join(D3C, "rows_f3c_pequenos.jsonl"))
    rel3c = load(os.path.join(D3C, "rows_f3c_relajacion.jsonl"))
    res, out = {}, []
    pr = out.append

    # ---- per-run quantities
    runs = {}
    for nm, r in sorted(main_rows.items(), key=lambda kv: (kv[1]["sol"], -kv[1]["tau"])):
        s = series(r)
        x = r["relax"]
        runs[nm] = dict(name=nm, sol=r["sol"], tau=r["tau"], kr=x["kr"], E=x["E"], L=x["L"], N=x["N"], prec=x["prec"],
                        nsteps=x["nsteps"], n_box=x["n_box"], vmax=x["vmax"], it_mean=float(np.mean(x["its"])), it_max=int(max(x["its"])),
                        cpu=x["cpu"], dB_abs=x["dB_abs"], S0=s["S0"], S=s["S"], S_raw=s["S_raw"], spread=s["spread"], drift=s["drift"],
                        u=s["u"], breathing=s["breathing"], settle=s["settle"], phase_std2=s["phase_std2"],
                        eta_dev_range=s["eta_dev_range"], S_inst_n=s["Si"].tolist(), S_n=s["Sn"].tolist())

    # ---- A1: first increment = one-step defect
    ref = {}
    for r in p3c:
        if r.get("Lfac", 1.0) == 1.0:
            ref[f"{r['sol']}{r['tau']}"] = (r["arb"]["S_D"], "3C")
    for s in ("A", "B"):
        d = chk.get(f"defect {s}0.0005")
        if d:
            ref[f"{s}0.0005"] = (d["defect"]["S_D"], "3D, defect_arb")
    a1 = []
    for nm, q in runs.items():
        if nm in ref:
            a1.append(dict(name=nm, S0=q["S0"], S_D=ref[nm][0], src=ref[nm][1], rel=q["S0"] / ref[nm][0] - 1))
    A1 = dict(rows=a1, max=max(abs(q["rel"]) for q in a1) if a1 else None, n=len(a1),
              passed=bool(a1) and len(a1) == len(runs) == 12 and all(abs(q["rel"]) <= TOL["A1"] for q in a1))

    # ---- A2: tau = 0.016 against the long-double relaxation of phase 3C (median of the second half of S_n)
    a2 = []
    for r in rel3c:
        if r["method"] == "g4" and r["tau"] == 0.016:
            Sn = np.array(r["relax"]["S_n"])
            m3c = float(np.median(Sn[len(Sn) // 2:]))
            q = runs.get(f"{r['sol']}0.016")
            if q:
                a2.append(dict(sol=r["sol"], S_raw_3D=q["S_raw"], S_raw_3C=m3c, rel=q["S_raw"] / m3c - 1,
                               S_inst_3C=float(np.median(np.array(r["relax"]["S_inst_n"])[len(Sn) // 2:])), S_3D=q["S"]))
    A2 = dict(rows=a2, passed=len(a2) == 2 and all(abs(q["rel"]) <= TOL["A2"] for q in a2))

    # ---- A3: clean and flat
    a3 = [dict(name=nm, spread=q["spread"], drift=q["drift"], breathing=q["breathing"],
               ok=q["breathing"] < TOL["breathing"] and q["spread"] <= TOL["flat"] and abs(q["drift"]) <= TOL["flat"])
          for nm, q in runs.items()]
    A3 = dict(rows=a3, passed=len(a3) == 12 and all(q["ok"] for q in a3), failed=[q["name"] for q in a3 if not q["ok"]])

    # ---- A4-A6: step-by-step comparisons over the first steps
    def cmp(cname, mname):
        c_, m_ = chk.get(cname), main_rows.get(mname)
        if not c_ or not m_:
            return None
        a, b = np.array(c_["relax"]["S_n"]), np.array(m_["relax"]["S_n"][:len(c_["relax"]["S_n"])])
        return dict(check=cname, steps=len(a), max_rel=float(np.max(np.abs(a / b - 1))), L=c_["L"], N=c_["N"], prec=c_["prec"],
                    it_mean=float(np.mean(c_["relax"]["its"])), cpu=c_["relax"]["cpu"])
    a4 = [cmp(f"A4 {s}0.0005", f"{s}0.0005") for s in ("A", "B")]
    a5 = [cmp("A5L A0.001", "A0.001"), cmp("A5N A0.001", "A0.001")]
    a6 = [cmp("A6 A0.002", "A0.002"), cmp("A6 A0.0005", "A0.0005")]
    ok = lambda L, t: all(q is not None for q in L) and all(q["max_rel"] <= t for q in L)
    A4 = dict(rows=a4, passed=ok(a4, TOL["A4"]))
    A5 = dict(rows=a5, passed=ok(a5, TOL["A5"]))
    A6 = dict(rows=a6, passed=ok(a6, TOL["A6"]))
    accepted = A1["passed"] and A2["passed"] and A3["passed"] and A4["passed"] and A5["passed"] and A6["passed"]
    res["acceptance"] = dict(A1=A1, A2=A2, A3=A3, A4=A4, A5=A5, A6=A6, all=accepted)

    # ---- hypotheses
    hyp = {}
    for s in ("A", "B"):
        R = [runs.get(f"{s}{t}") for t in TAUS]
        if any(q is None for q in R):
            hyp[s] = dict(complete=False)
            continue
        S = np.array([q["S"] for q in R])
        u = np.array([q["u"] for q in R])
        D = np.diff(S)                                     # D[j-1] = S_j - S_{j-1}
        r = D[1:] / D[:-1]                                 # r[j-2] = D_j / D_{j-1}
        p = -np.log2(r) if np.all(r > 0) else np.full_like(r, np.nan)
        ait = [float(S[j] - D[j - 1] ** 2 / (D[j - 1] - D[j - 2])) for j in range(2, 6)]   # S_inf^(j), j = 2..5
        Sinf, delta = ait[-1], abs(ait[-1] - ait[-2])
        M = bool(np.all(D > 0))
        if M and S[5] - TARGET > 2 * u[5]:
            Dv = "holds"
        elif S[5] + 2 * u[5] < TARGET:
            Dv = "not reached"
        else:
            Dv = "undecided"
        hyp[s] = dict(complete=True, taus=list(TAUS), S=S.tolist(), u=u.tolist(), D=D.tolist(), r=r.tolist(), p=p.tolist(),
                      aitken=ait, S_inf=Sinf, delta=delta, M=M, D_verdict=Dv,
                      H=abs(Sinf - TARGET) <= max(2 * delta, TOL["H"]), H_tol=max(2 * delta, TOL["H"]),
                      R3B=RANGE3B[0] <= Sinf <= RANGE3B[1], P=bool(abs(p[-1] - 0.5) <= TOL["P"]),
                      S_D=[q["S0"] for q in R], ratio_S_SD=(S / np.array([q["S0"] for q in R])).tolist())
    if all(hyp[s].get("complete") for s in ("A", "B")):
        dA, dB = hyp["A"], hyp["B"]
        Utol = max(2 * math.hypot(dA["delta"], dB["delta"]), TOL["U"])
        res["verdicts"] = dict(
            accepted=accepted, M=dA["M"] and dB["M"], D={s: hyp[s]["D_verdict"] for s in ("A", "B")},
            H=dA["H"] and dB["H"], U=abs(dA["S_inf"] - dB["S_inf"]) <= Utol, U_diff=dA["S_inf"] - dB["S_inf"], U_tol=Utol,
            R3B=dA["R3B"] and dB["R3B"], P=dA["P"] and dB["P"])
    res["hyp"] = hyp

    # ---- descriptive, a posteriori: fits of S(tau) at the smallest tau, and local exponents
    post = {}
    for s in ("A", "B"):
        if not hyp[s].get("complete"):
            continue
        t = np.array(TAUS)
        S = np.array(hyp[s]["S"])
        fits = {}
        for nlast in (3, 4):
            tt, SS = t[-nlast:], S[-nlast:]
            for pfix in (1 / 4, 1 / 3, 1 / 2):
                cf = np.polyfit(tt ** pfix, SS, 1)
                fits[f"lin p={pfix:.3f} last{nlast}"] = dict(S_inf=float(np.polyval(cf, 0)),
                                                              resid=float(np.max(np.abs(np.polyval(cf, tt ** pfix) - SS))))
        for pfix in (1 / 4, 1 / 3, 1 / 2):
            cf = np.polyfit(t[-4:] ** pfix, S[-4:], 2)
            fits[f"quad p={pfix:.3f} last4"] = dict(S_inf=float(np.polyval(cf, 0)),
                                                     resid=float(np.max(np.abs(np.polyval(cf, t[-4:] ** pfix) - S[-4:]))))
        for nlast in (3, 4):                       # the exponent found in the data (p = 2/3), added after seeing them
            cf = np.polyfit(t[-nlast:] ** (2 / 3), S[-nlast:], 1)
            fits[f"lin p=0.667 last{nlast}"] = dict(S_inf=float(np.polyval(cf, 0)), a=float(cf[0]),
                                                     resid=float(np.max(np.abs(np.polyval(cf, t[-nlast:] ** (2 / 3)) - S[-nlast:]))))
        # free exponent on the last four (least squares over p on a fine grid)
        best = None
        for pp in np.linspace(0.05, 1.5, 2901):
            X = np.vstack([np.ones(4), t[-4:] ** pp]).T
            cf, *_ = np.linalg.lstsq(X, S[-4:], rcond=None)
            rr = float(np.sum((X @ cf - S[-4:]) ** 2))
            if best is None or rr < best[0]:
                best = (rr, pp, cf)
        fits["free p last4"] = dict(S_inf=float(best[2][0]), p=float(best[1]), rss=best[0])
        # Aitken limit with other estimators of the plateau (robustness of the frozen median)
        ser = {t: np.array(runs[f"{s}{t}"]["S_inst_n"]) for t in TAUS}
        ait = lambda X: [float(X[j] - (X[j] - X[j - 1]) ** 2 / ((X[j] - X[j - 1]) - (X[j - 1] - X[j - 2]))) for j in range(2, 6)]
        est = dict(min_second_half=[ser[t][len(ser[t]) // 2:].min() for t in TAUS],
                   median_last_quarter=[np.median(ser[t][3 * len(ser[t]) // 4:]) for t in TAUS],
                   mean_last_50=[ser[t][-50:].mean() for t in TAUS])
        robust = {k: dict(S=[float(v) for v in X], aitken=ait(np.array(X))) for k, X in est.items()}
        # kinematic factor |k_r| / |q|, q = k_r - c/2: S |q| / |k_r| and the part of the deviation it accounts for
        c = SOL[s][0]
        kr = np.array([runs[f"{s}{t}"]["kr"] for t in TAUS])
        kin = S * np.abs(kr - c / 2) / np.abs(kr)
        Sinf = hyp[s]["S_inf"]
        post[s] = dict(fits=fits, robust=robust, kinematic=dict(S_q_over_kr=kin.tolist(), aitken=ait(kin),
                       share=((Sinf * (c / 2) / np.abs(kr - c / 2)) / (Sinf - S)).tolist()),
                       coef_tau23=((Sinf - S) / t ** (2 / 3)).tolist(), coef_c_kr=((Sinf - S) * np.abs(kr) / c).tolist())
    res["a_posteriori"] = post
    res["runs"] = [{k: v for k, v in q.items() if k not in ("S_inst_n", "S_n")} for q in runs.values()]
    res["series_n"] = {nm: dict(S_inst_n=q["S_inst_n"]) for nm, q in runs.items()}

    # ---- text
    pr("runs:")
    for q in runs.values():
        pr(f"   {q['name']:8s} L={q['L']:.0f} N={q['N']} prec={q['prec']} E={q['E']:.1f} it={q['it_mean']:.1f}/{q['it_max']} "
           f"cpu={q['cpu']:.0f}s S0={q['S0']:.6f} S={q['S']:.6f} raw={q['S_raw']:.6f} u={q['u']:.1e} spread={q['spread']:.1e} "
           f"drift={q['drift']:+.1e} breathing={q['breathing']:.1e} settle={q['settle']} phase_std={q['phase_std2']:.1e}")
    pr(f"A1 max {A1['max']} passed={A1['passed']} ({A1['n']} runs)")
    pr(f"A2 {[(q['sol'], round(q['rel'], 7)) for q in a2]} passed={A2['passed']}")
    pr(f"A3 passed={A3['passed']} failed={A3['failed']}")
    for nm, A in (("A4", A4), ("A5", A5), ("A6", A6)):
        pr(f"{nm} " + "; ".join(f"{q['check']}: {q['max_rel']:.1e} ({q['steps']} steps)" if q else "missing" for q in A["rows"]) + f" passed={A['passed']}")
    pr(f"accepted: {accepted}")
    for s in ("A", "B"):
        h_ = hyp[s]
        if not h_.get("complete"):
            pr(f"{s}: incomplete")
            continue
        pr(f"{s}: S = " + ", ".join(f"{t}:{v:.6f}" for t, v in zip(TAUS, h_["S"])))
        pr(f"   D = {np.round(h_['D'], 6).tolist()} r = {np.round(h_['r'], 4).tolist()} p = {np.round(h_['p'], 3).tolist()}")
        pr(f"   Aitken S_inf^(2..5) = {np.round(h_['aitken'], 5).tolist()}  S_inf = {h_['S_inf']:.5f} delta = {h_['delta']:.5f}")
        pr(f"   M={h_['M']} D={h_['D_verdict']} H={h_['H']} (tol {h_['H_tol']:.4f}) R3B={h_['R3B']} P={h_['P']}")
        pr(f"   S/S_D = {np.round(h_['ratio_S_SD'], 4).tolist()}")
        if s in post:
            P_ = post[s]
            pr("   a posteriori fits: " + "; ".join(f"{k}: {v['S_inf']:.4f}" + (f" (p={v['p']:.3f})" if "p" in v else "") for k, v in P_["fits"].items()))
            pr("   a posteriori Aitken with other plateau estimators: " + "; ".join(f"{k}: {np.round(v['aitken'], 5).tolist()}" for k, v in P_["robust"].items()))
            pr(f"   a posteriori S|q|/|k_r| = {np.round(P_['kinematic']['S_q_over_kr'], 5).tolist()}, Aitken {np.round(P_['kinematic']['aitken'], 5).tolist()}, "
               f"share of S_inf - S explained by |k_r|/|q|: {np.round(P_['kinematic']['share'], 3).tolist()}")
            pr(f"   a posteriori (S_inf - S)/tau^(2/3) = {np.round(P_['coef_tau23'], 4).tolist()}; (S_inf - S)|k_r|/c = {np.round(P_['coef_c_kr'], 4).tolist()}")
    if "verdicts" in res:
        pr("verdicts: " + json.dumps(res["verdicts"], default=float))
    json.dump(res, open("f3d_results.json", "w"), indent=1, default=float)
    open("f3d_tables.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
