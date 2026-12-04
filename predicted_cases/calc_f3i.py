"""Phase 3I computations: a priori tests of the predictions of phase 3H (predicciones_teoria_f3h.txt) in soliton B.
Three series, each relaxed from the continuous soliton as in phases 3D-3G:
  g8m2   Gauss8, the degenerate root m = 2 behind the soliton (k_r < 0; R(w) = 1 + 40/w + ..., |k_r|^3 ~ 40/(c tau^2)),
         tau = 2^-k, k = 6 .. 11;
  g10m2  Gauss10, the two roots m = 2 (theta = 4 pi at y = 19.4996), behind (k_r < 0) and ahead (k_r > 0),
         tau = 2^-k, k = 9 .. 12 (at tau = 1/64 there is no root m = 2 ahead of the soliton, at 1/128 it lies at
         y = 40.8, next to the fold where it is born with the second root m = 2 ahead, and the estimator does not use
         larger tau);
  l4     Lobatto IIIA with four stages (stability function of Gauss6, stage order 4), the two roots m = 1, behind and
         ahead, tau = 2^-k, k = 6 .. 12.
Usage: python3 calc_f3i.py <stage> [job-name ...]
Stages:
  all      every job of the phase in one pool of NPROC processes, longest first: the relaxations (kind "main",
           rows_f3i_main.jsonl) and the checks A4, A5L, A5N, A6 and the one-step defects for A1 (rows_f3i_checks.jsonl).
           One JSON line per job; jobs already present in either file are skipped, so an interrupted run can be resumed.
           A job that raises is written with its traceback to rows_f3i_errors.jsonl and the others go on;
  timing   a few steps, printing only cpu time, iteration counts and peak memory (used before freezing);
  grids    the grids of the relaxations.
"""
import sys, os, json, math, time
from multiprocessing import Pool
import numpy as np
import p3
import relax_arb_f3i as RA

SOL = {"B": (3.0, 1.25)}
NSTEPS = 400
FRAC = 0.9
BRANCHES = {"b": "behind", "a": "ahead"}     # k_r < 0 (behind the soliton) and k_r > 0 (ahead)
C_G8 = 40.0                                  # R_g8(w) = 1 + 40/w + O(w^-2) as w -> infinity
Y2_G10 = math.sqrt(210.0 + math.sqrt(28980.0))   # theta_g10(y) = 4 pi (second crossing)
YSTAR_G6 = math.sqrt(60.0)                   # theta_g6(y) = 2 pi; also the root of l4, which has the same R
SERIES = {
    # name: method, root index m, branches, tau = 2^-k, rough |k_r| (only to bound the search for the roots)
    "g8m2": dict(method="g8", m=2, branches=("b",), ks=tuple(range(6, 12)),
                 kguess=lambda tau, c: (C_G8 / (c * tau * tau)) ** (1.0 / 3.0)),
    "g10m2": dict(method="g10", m=2, branches=("b", "a"), ks=tuple(range(9, 13)),
                  kguess=lambda tau, c: math.sqrt(Y2_G10 / tau)),
    "l4": dict(method="l4", m=1, branches=("b", "a"), ks=tuple(range(6, 13)),
               kguess=lambda tau, c: math.sqrt(YSTAR_G6 / tau)),
}
HERE = os.path.dirname(os.path.abspath(__file__))


def smooth256(n):
    """Smallest multiple of 256 that is >= n and has no prime factor other than 2, 3, 5 (fast acb.dft sizes)."""
    m = max(1, math.ceil(n / 256))
    while True:
        q = m
        for p in (2, 3, 5):
            while q % p == 0:
                q //= p
        if q == 1:
            return 256 * m
        m += 1


def grid_f3i(method, tau, c, eta, kr, nsteps=NSTEPS, Lfac=1.0, Nfac=1.0, extra_bits=0):
    """Rule of phase 3D (calc_f3d.grid_f3d) with the group velocity of the method (that of Gauss6 for l4): truncation,
    resolution and precision of phase 3C, box enlarged so that nsteps steps fit in the rule of the run, N a 5-smooth
    multiple of 256 (calc_f3g.grid_f3g with the method as an argument).  relax_arb then lengthens the box by less than
    2 pi / |k_r| so that k_r is a grid wavenumber."""
    E = math.pi * abs(kr - c / 2) / (2 * eta)
    L0 = max(120.0, math.ceil((2.0 / (3.0 * eta)) * (E + 40.0) / 10.0) * 10.0)
    kmax = abs(kr) + c + 10 * eta
    prec = int(math.ceil((E / math.log(2) + 130) / 32.0)) * 32 + extra_bits
    vmax = RA.vmax_grid(method, tau, c, L0, smooth256(kmax * L0 / math.pi))
    L = max(L0, math.ceil(2 * vmax * tau * nsteps / FRAC / 10.0) * 10.0) * Lfac
    N = smooth256(kmax * L / math.pi * Nfac)
    return L, N, prec, E


def grid_f3c(tau, c, eta, kr):
    """Grid of calc_f3c.grid_for (phase 3C), used for the reference one-step defect."""
    E = math.pi * abs(kr - c / 2) / (2 * eta)
    L = max(120.0, math.ceil((2.0 / (3.0 * eta)) * (E + 40.0) / 10.0) * 10.0)
    N = int(math.ceil((abs(kr) + c + 10 * eta) * L / math.pi / 256.0)) * 256
    prec = int(math.ceil((E / math.log(2) + 130) / 32.0)) * 32
    return L, N, prec, E


def roots():
    """The resonant roots of every series in double precision: among the roots with the index m of the series and the
    sign of the branch, the one closest to c/2 (for g8m2 and for the branch behind of g10m2 and l4 it is the only one
    in the search interval; ncand records how many there were).  Names: series, soliton, branch, tau; e.g.
    "g8m2 Bb2^-11"."""
    out = []
    for ser, P in SERIES.items():
        th = RA.THETA.get(P["method"], P["method"])
        for sol, (c, eta) in SOL.items():
            nu = eta ** 2 + c ** 2 / 4
            for k in P["ks"]:
                tau = 2.0 ** -k
                kmax = 1.5 * P["kguess"](tau, c) + 30
                rr = [r for r in p3.roots_all(th, tau, c, nu, kmax, npts=4000001) if r["m"] == P["m"]]
                for br in P["branches"]:
                    sgn = -1 if br == "b" else 1
                    cand = [r for r in rr if r["k"] * sgn > 0]
                    r = min(cand, key=lambda r: abs(r["k"] - c / 2))
                    out.append(dict(name=f"{ser} {sol}{br}2^-{k}", series=ser, method=P["method"], m=P["m"], sol=sol,
                                    branch=BRANCHES[br], kexp=k, tau=tau, k=r["k"], vrel=r["vrel"],
                                    y=tau * r["k"] ** 2, ncand=len(cand)))
    return out


def cost(p):
    """Rough relative cost of a job (only to start the longest ones first)."""
    c, eta = SOL[p["sol"]]
    s = RA.n_stages(p["method"])
    if p.get("kind") == "defect":
        L, N, prec, _ = grid_f3c(p["tau"], c, eta, p["k"])
        return 40 * N * math.log2(N) * (1 + prec / 256) * s * s * 1e-3
    L, N, prec, _ = grid_f3i(p["method"], p["tau"], c, eta, p["k"], nsteps=p.get("nsteps", NSTEPS), Lfac=p.get("Lfac", 1.0),
                             Nfac=p.get("Nfac", 1.0), extra_bits=p.get("extra_bits", 0))
    return p.get("nsteps", NSTEPS) * (5 if p.get("crit") == "sup" else 1) * N * math.log2(N) * (1 + prec / 256) * s * s * 1e-3


def job(p):
    c, eta = SOL[p["sol"]]
    method = p["method"]
    if p.get("kind") == "defect":
        import defecto_arb_f3i as B
        L3, N3, prec3, E3 = grid_f3c(p["tau"], c, eta, p["k"])
        r = dict(p, L=L3, N=N3, prec=prec3, E=E3)
        r["defect"] = B.defect_arb(method, p["tau"], c, eta, p["k"], L3, N3, prec=prec3,
                                   rel_tol=max(2.0 ** (-prec3 + 24), math.exp(-E3) * 1e-15))
        return r
    L, N, prec, E = grid_f3i(method, p["tau"], c, eta, p["k"], nsteps=p.get("nsteps", NSTEPS), Lfac=p.get("Lfac", 1.0),
                             Nfac=p.get("Nfac", 1.0), extra_bits=p.get("extra_bits", 0))
    r = dict(p, L=L, N=N, prec=prec, E=E)
    r["relax"] = RA.relax_arb(method, p["tau"], c, eta, p["k"], L, N, prec, p.get("nsteps", NSTEPS), crit=p.get("crit", "kr"),
                              eps=p.get("eps", 1e-13), eps_bulk=p.get("eps_bulk", 1e-16), frac=FRAC,
                              log_every=p.get("log_every", 0), tag=p["name"])
    r["L"] = r["relax"]["L"]                       # box lengthened so that k_r is a grid wavenumber
    return r


def safe_job(p):
    """job(p), or the job with the traceback if it raised, so that one failure does not stop the pool."""
    import traceback
    try:
        return job(p)
    except Exception:
        return dict(p, error=traceback.format_exc())


def jobs(stage):
    if stage != "all":
        raise ValueError(stage)
    R = {q["name"]: q for q in roots()}
    J = []
    for ser, P in SERIES.items():
        for k in P["ks"]:
            for br in P["branches"]:
                J.append(dict(R[f"{ser} B{br}2^-{k}"], kind="main", log_every=50))
    for ser, P in SERIES.items():
        kmin, k2 = P["ks"][-1], P["ks"][-2]
        for br in P["branches"]:
            nm = lambda k: f"{ser} B{br}2^-{k}"
            J.append(dict(R[nm(kmin)], name=f"A4 {nm(kmin)}", kind="A4", nsteps=60, extra_bits=64, eps=1e-16, eps_bulk=1e-19))
            J.append(dict(R[nm(k2)], name=f"A5L {nm(k2)}", kind="A5L", nsteps=60, Lfac=1.5))
            J.append(dict(R[nm(k2)], name=f"A5N {nm(k2)}", kind="A5N", nsteps=60, Nfac=1.5))
            J.append(dict(R[nm(kmin)], name=f"A6 {nm(kmin)}", kind="A6", nsteps=10, crit="sup"))
            J.append(dict(R[nm(9)], name=f"A6 {nm(9)}", kind="A6", nsteps=30, crit="sup"))
        for k in P["ks"]:
            for br in P["branches"]:
                J.append(dict(R[f"{ser} B{br}2^-{k}"], name=f"defect {ser} B{br}2^-{k}", kind="defect"))
    J.sort(key=cost, reverse=True)
    return J


def run(stage, only=None):
    J = jobs(stage)
    if only:
        J = [j for j in J if j["name"] in only]
    files = {"main": "rows_f3i_main.jsonl", "checks": "rows_f3i_checks.jsonl"}
    done = set()
    for fn in files.values():
        if os.path.exists(fn):
            done |= {json.loads(l)["name"] for l in open(fn)}
    J = [j for j in J if j["name"] not in done]
    print(f"{len(J)} jobs: " + ", ".join(j["name"] for j in J), flush=True)
    with Pool(int(os.environ.get("NPROC", "2"))) as pool, open(files["main"], "a") as fm, open(files["checks"], "a") as fc, \
            open("rows_f3i_errors.jsonl", "a") as fe:
        for r in pool.imap_unordered(safe_job, J):
            if "error" in r:                       # not counted as done: a later submission retries it
                fe.write(json.dumps(r, default=float) + "\n")
                fe.flush()
                print(f"ERROR {r['kind']} {r['name']}: {r['error'].strip().splitlines()[-1]}", flush=True)
                continue
            fh = fm if r["kind"] == "main" else fc
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            x = r.get("relax") or r.get("defect")
            print(f"{r['kind']} {r['name']} L={r['L']:.2f} N={r['N']} prec={r['prec']} cpu={x['cpu']:.0f}s", flush=True)


def timing(names, nsteps):
    """Blind timing before freezing: only cpu time, iteration counts and peak memory are printed (the time after
    each step comes from the log line of relax_arb, so that the set-up and the cost per step can be separated)."""
    import resource
    R = {q["name"]: q for q in roots()}
    for nm in names:
        p = R[nm]
        c, eta = SOL[p["sol"]]
        L, N, prec, E = grid_f3i(p["method"], p["tau"], c, eta, p["k"])
        t0 = time.time()
        r = RA.relax_arb(p["method"], p["tau"], c, eta, p["k"], L, N, prec, nsteps, log_every=1, tag=f"timing {nm}")
        print(f"timing {nm}: L={r['L']:.2f} N={N} prec={prec} E={E:.1f} vmax={r['vmax']:.1f} n_box={r['n_box']} "
              f"its={r['its']} cpu={time.time() - t0:.1f}s "
              f"peak_rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}MB", flush=True)


if __name__ == "__main__":
    os.chdir(HERE)
    if sys.argv[1] == "timing":
        timing(sys.argv[3:], int(sys.argv[2]))
        sys.exit()
    if sys.argv[1] == "grids":
        for q in roots():
            c, eta = SOL[q["sol"]]
            L, N, prec, E = grid_f3i(q["method"], q["tau"], c, eta, q["k"])
            L3, N3, prec3, _ = grid_f3c(q["tau"], c, eta, q["k"])
            print(q["name"], f"tau={q['tau']:.9g} k_r={q['k']:.4f} y_r={q['y']:.4f} vrel={q['vrel']:.3f} ncand={q['ncand']} "
                  f"E={E:.1f} L={L:.0f} N={N} prec={prec} | 3C grid L={L3:.0f} N={N3}")
        sys.exit()
    t0 = time.time()
    print(f"=== stage {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    run(sys.argv[1], sys.argv[2:] or None)
    print(f"=== end {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ({time.time() - t0:.0f} s)", flush=True)
