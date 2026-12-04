"""Phase 3C computations.  Usage: python3 calc_f3c.py <stage> [phase2_results.json phase3b_results.json]
Stages (each writes rows_f3c_<stage>.jsonl, one JSON line per computation):
  medidos      S_D in long double at every measured point of phases 2 (Gauss4 tau < 0.15, midpoint) and 3B (Gauss6 and
               Gauss8 main series, Gauss6 root m = 0), with variants for the checks of C3: direct step of p3.Scheme,
               double precision, N doubled, L enlarged by half (same spacing), tolerance 1e-26;
  arb_medidos  the same in arbitrary precision (python-flint) at the largest and smallest tau of every series;
  pequenos     Gauss4, solitons A and B, tau = 0.016 ... 0.001 (C2), in arbitrary precision, with grid and precision
               chosen from the exponent of the root; long double where it applies; check with L x 1.5 at 0.002;
  directo_arb  direct step in arbitrary precision (no decomposition) at tau = 0.008 and 0.016, soliton A;
  relajacion   exploratory diagnostic decided after seeing the results of C1 (not part of the frozen criteria): the
               scheme is iterated from the continuous soliton and the radiation produced per step at k_r is followed
               until the fastest linear wave could reach the edge of the box (defecto_f3c.relax), at every measured
               point and at Gauss4 tau = 0.016 and 0.008 (long double; at 0.008 near its round-off limit).
"""
import sys, os, json, math, time
from multiprocessing import Pool
import numpy as np
import p3
import defecto_f3c as D

SOL = {"A": (4.0, 1.0), "B": (3.0, 1.25)}
HERE = os.path.dirname(os.path.abspath(__file__))
F2 = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "fase2_radiacion_temporal", "f2_results.json")
F3B = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "fase3b_gauss6_gauss8", "f3b_results.json")
TAU_SMALL = (0.016, 0.008, 0.004, 0.002, 0.001)


def measured_points():
    """(series, sol, method, tau, k, S_meas, A_B/A_B_nom, x) of every measured point used in the comparison."""
    out = []
    for q in json.load(open(F2))["points"]:
        if q["method"] == "g4" and q["tau"] < 0.15:
            out.append(dict(series=f"g4 {q['sol']} detras", sol=q["sol"], method="g4", tau=q["tau"], k=q["kr"], S_meas=q["S"],
                            AB_ratio=q["A_B"] / q["A_B_nom"], x=None))
        elif q["method"] == "mid":
            out.append(dict(series=f"mid {q['sol']} detras", sol=q["sol"], method="mid", tau=q["tau"], k=q["kr"], S_meas=q["S"],
                            AB_ratio=q["A_B"] / q["A_B_nom"], x=None))
    R = json.load(open(F3B))
    side = {"behind": "detras", "ahead": "delante"}

    def ab_nom(method, sol, tau, k):
        c, eta = SOL[sol]
        return p3.born(method, tau, c, eta ** 2 + c ** 2 / 4, k, eta)[0]

    for s in R["series"]:
        for p in s["points"]:
            out.append(dict(series=f"{s['method']} {s['sol']} {side[s['root']]}", sol=s["sol"], method=s["method"], tau=p["tau"],
                            k=p["k"], S_meas=p["S"], AB_ratio=p["A_B"] / ab_nom(s["method"], s["sol"], p["tau"], p["k"]), x=p["x"]))
    for a in R["points"]:
        if a["method"] != "g6":
            continue
        for b in a["branches"]:
            if b["m"] == 0 and b["k"] > 0 and b["vrel"] < 0 and b["usable"]:
                out.append(dict(series=f"g6 {a['sol']} m=0", sol=a["sol"], method="g6", tau=a["tau"], k=b["k"], S_meas=b["S"],
                                AB_ratio=b["A_B"] / ab_nom("g6", a["sol"], a["tau"], b["k"]), x=a["x"]))
    return out


def job_medido(p):
    c, eta = SOL[p["sol"]]
    m, tau, k = p["method"], p["tau"], p["k"]
    r = dict(p, kind="medido")
    base = D.defect(m, tau, c, eta, k, L=240.0, N=6144, prec="long")
    r["base"] = base
    var = {}
    var["N12288"] = D.defect(m, tau, c, eta, k, L=240.0, N=12288, prec="long")
    var["L360"] = D.defect(m, tau, c, eta, k, L=360.0, N=9216, prec="long")
    var["double"] = D.defect(m, tau, c, eta, k, L=240.0, N=6144, prec="double")
    var["tol26"] = D.defect(m, tau, c, eta, k, L=240.0, N=6144, prec="long", tol=1e-26)
    var["shift"] = D.defect(m, tau, c, eta, k, L=240.0, N=6144, prec="long", x_shift=3.7)
    r["var"] = {kk: dict(S_D=v["S_D"], d_abs=v["d_abs"], iters=v["iters"], inc_last=v["inc_last"]) for kk, v in var.items()}
    try:
        r["direct"] = D.direct_step(m, tau, c, eta, k, L=240.0, N=6144, prec="long")
    except p3.StageFailure as e:
        r["direct"] = dict(error=str(e))
    return r


def grid_for(tau, c, eta, kr):
    """Box, points and precision for the arbitrary-precision decomposition (see the report): box truncation
    exp(-3 eta L / 2) below the signal, spectrum resolved beyond |k_r| + c, and about 36 digits beyond exp(-E)."""
    E = math.pi * abs(kr - c / 2) / (2 * eta)
    L = max(120.0, math.ceil((2.0 / (3.0 * eta)) * (E + 40.0) / 10.0) * 10.0)
    kmax = abs(kr) + c + 10 * eta
    N = int(math.ceil(kmax * L / math.pi / 256.0)) * 256
    prec = int(math.ceil((E / math.log(2) + 130) / 32.0)) * 32
    return L, N, prec, E


def job_arb(p):
    import defecto_arb_f3c as B
    c, eta = SOL[p["sol"]]
    L, N, prec = p.get("L", 240.0), p.get("N", 6144), p.get("prec", 192)
    r = dict(p, kind="arb")
    r["arb"] = B.defect_arb(p["method"], p["tau"], c, eta, p["k"], L, N, prec=prec)
    return r


def job_small(p):
    import defecto_arb_f3c as B
    c, eta = SOL[p["sol"]]
    L, N, prec, E = grid_for(p["tau"], c, eta, p["k"])
    L, N = L * p.get("Lfac", 1.0), int(N * p.get("Lfac", 1.0) / 256) * 256 if p.get("Lfac", 1.0) != 1.0 else N
    r = dict(p, kind="pequeno", L=L, N=N, prec=prec, E=E)
    r["arb"] = B.defect_arb("g4", p["tau"], c, eta, p["k"], L, N, prec=prec, rel_tol=max(2.0 ** (-prec + 24), math.exp(-E) * 1e-15))
    if p["tau"] >= 0.008 and p.get("Lfac", 1.0) == 1.0:
        r["long"] = D.defect("g4", p["tau"], c, eta, p["k"], L=240.0, N=6144, prec="long")
    return r


def job_direct_arb(p):
    import defecto_arb_f3c as B
    c, eta = SOL[p["sol"]]
    r = dict(p, kind="directo_arb")
    r["direct"] = B.direct_arb("g4", p["tau"], c, eta, p["k"], p["L"], p["N"], prec=p["prec"])
    return r


def job_relax(p):
    c, eta = SOL[p["sol"]]
    r = dict(p, kind="relajacion")
    L, N = (240.0, 6144) if p["tau"] < 0.05 else (480.0, 12288)          # longer runs where relaxation is slower
    r["relax"] = D.relax(p["method"], p["tau"], c, eta, p["k"], L=L, N=N, prec="long")
    r["relax"].pop("phase_n")
    return r


def small_roots():
    out = []
    for sol, (c, eta) in SOL.items():
        nu = eta ** 2 + c ** 2 / 4
        for tau in TAU_SMALL:
            rr = [r for r in p3.roots_all("g4", tau, c, nu, 260.0, npts=2000001) if r["k"] < 0 and r["m"] == 1]
            r = min(rr, key=lambda r: abs(r["k"] - c / 2))
            out.append(dict(series=f"g4 {sol} detras", sol=sol, method="g4", tau=tau, k=r["k"], vrel=r["vrel"]))
    return out


def run(stage):
    if stage == "medidos":
        J, fn = measured_points(), job_medido
    elif stage == "arb_medidos":
        P = measured_points()
        J = []
        for s in sorted({p["series"] for p in P}):
            Q = sorted([p for p in P if p["series"] == s], key=lambda p: p["tau"])
            J += [Q[0]] + ([Q[-1]] if len(Q) > 1 else [])
        # also every point where the direct step of p3.Scheme misses the C3 tolerance (rows of the stage medidos)
        if os.path.exists("rows_f3c_medidos.jsonl"):
            have = {(p["series"], round(p["tau"], 12)) for p in J}
            for r in map(json.loads, open("rows_f3c_medidos.jsonl")):
                d = r["direct"]
                if "d_abs" in d and r["base"]["d_abs"] >= 1e3 * d["floor"] and abs(d["d_abs"] / r["base"]["d_abs"] - 1) > 1e-4 \
                        and (r["series"], round(r["tau"], 12)) not in have:
                    J.append({k: r[k] for k in ("series", "sol", "method", "tau", "k", "S_meas", "AB_ratio", "x")})
        fn = job_arb
    elif stage == "pequenos":
        J = small_roots()
        J += [dict(q, Lfac=1.5) for q in J if q["tau"] == 0.002]
        fn = job_small
    elif stage == "directo_arb":
        S = {(q["sol"], q["tau"]): q for q in small_roots()}
        J = [dict(S[("A", 0.016)], L=140.0, N=1792, prec=192), dict(S[("A", 0.008)], L=160.0, N=2560, prec=224)]
        fn = job_direct_arb
    elif stage == "relajacion":
        J = sorted(measured_points() + [q for q in small_roots() if q["tau"] >= 0.008], key=lambda p: p["tau"])
        fn = job_relax
    else:
        raise ValueError(stage)
    out = f"rows_f3c_{stage}.jsonl"
    with Pool(int(os.environ.get("NPROC", "2"))) as pool, open(out, "w") as fh:
        for r in pool.imap_unordered(fn, J):
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            core = r.get("base") or r.get("arb") or r.get("direct") or r.get("relax") or {}
            if "relax" in r:
                core = dict(core, S_D=core["S_inst_plateau"])
            print(stage, r["series"], f"tau={r['tau']:.6f}", f"S_D={core.get('S_D', core.get('S_direct', float('nan'))):.6f}",
                  f"S_meas={r.get('S_meas', float('nan')):.4f}", f"cpu={core.get('cpu', 0):.1f}s", flush=True)


if __name__ == "__main__":
    os.chdir(HERE)
    t0 = time.time()
    print(f"=== stage {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    run(sys.argv[1])
    print(f"=== end {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ({time.time() - t0:.0f} s)", flush=True)
