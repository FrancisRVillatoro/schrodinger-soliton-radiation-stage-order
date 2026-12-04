"""Phase 3G computations (Gauss10, two resonant branches, soliton B).  Usage: python3 calc_f3g.py <stage> [job-name ...]
Stages (each writes rows_f3g_<stage>.jsonl, one JSON line per job; jobs already present in the file are skipped,
so an interrupted stage can be resumed):
  main     relaxation of Gauss10 from the continuous soliton, soliton B, the two roots m = 1 (behind, k_r < 0, and
           ahead, k_r > 0), tau = 2^-k, k = 6 .. 12, NSTEPS steps, stopping criterion "kr" (relax_arb_f3g.relax_arb,
           the algorithm of phase 3D);
  checks   A4 (+64 bits and tolerances x 1e-3), A5 (L x 1.5 at equal spacing; N x 1.5), A6 (criterion "sup"), and the
           one-step defect (defecto_arb_f3g.defect_arb, grid rule of phase 3C) at every tau, for A1;
  timing   a few steps, printing only cpu time and iteration counts (used before freezing);
  grids    the grids of the stage main.
"""
import sys, os, json, math, time
from multiprocessing import Pool
import numpy as np
import p3
import relax_arb_f3g as RA

METHOD = "g10"
SOL = {"B": (3.0, 1.25)}
KS = tuple(range(6, 13))                     # tau = 2^-k
TAU = {k: 2.0 ** -k for k in KS}
NSTEPS = 400
FRAC = 0.9
BRANCHES = {"b": "behind", "a": "ahead"}     # root m = 1 with k_r < 0 (behind the soliton) and with k_r > 0 (ahead)
YSTAR = math.sqrt(210.0 - math.sqrt(28980.0))   # theta_g10(y*) = 2 pi (first crossing); |k_r| ~ sqrt(y*/tau) for both roots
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


def grid_f3g(tau, c, eta, kr, nsteps=NSTEPS, Lfac=1.0, Nfac=1.0, extra_bits=0):
    """Rule of phase 3D (calc_f3d.grid_f3d) with the group velocity of Gauss10: truncation, resolution and precision of
    phase 3C, box enlarged so that nsteps steps fit in the rule of the run, N a 5-smooth multiple of 256.  relax_arb
    then lengthens the box by less than 2 pi / |k_r| so that k_r is a grid wavenumber."""
    E = math.pi * abs(kr - c / 2) / (2 * eta)
    L0 = max(120.0, math.ceil((2.0 / (3.0 * eta)) * (E + 40.0) / 10.0) * 10.0)
    kmax = abs(kr) + c + 10 * eta
    prec = int(math.ceil((E / math.log(2) + 130) / 32.0)) * 32 + extra_bits
    vmax = RA.vmax_grid(METHOD, tau, c, L0, smooth256(kmax * L0 / math.pi))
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
    """The two resonant roots m = 1 of Gauss10 closest to c/2, behind (k < 0) and ahead of the soliton (k > 0), in double
    precision.  Names: soliton, branch (b behind, a ahead), tau; e.g. Bb2^-12."""
    out = []
    for sol, (c, eta) in SOL.items():
        nu = eta ** 2 + c ** 2 / 4
        for k in KS:
            tau = TAU[k]
            kmax = 1.5 * math.sqrt(YSTAR / tau) + 30
            rr = [r for r in p3.roots_all(METHOD, tau, c, nu, kmax, npts=4000001) if r["m"] == 1]
            for br, sgn in (("b", -1), ("a", 1)):
                r = min([r for r in rr if r["k"] * sgn > 0], key=lambda r: abs(r["k"] - c / 2))
                out.append(dict(name=f"{sol}{br}2^-{k}", sol=sol, branch=BRANCHES[br], kexp=k, tau=tau, k=r["k"], vrel=r["vrel"]))
    return out


def job(p):
    c, eta = SOL[p["sol"]]
    if p.get("kind") == "defect":
        import defecto_arb_f3g as B
        L3, N3, prec3, E3 = grid_f3c(p["tau"], c, eta, p["k"])
        r = dict(p, L=L3, N=N3, prec=prec3, E=E3)
        r["defect"] = B.defect_arb(METHOD, p["tau"], c, eta, p["k"], L3, N3, prec=prec3,
                                   rel_tol=max(2.0 ** (-prec3 + 24), math.exp(-E3) * 1e-15))
        return r
    L, N, prec, E = grid_f3g(p["tau"], c, eta, p["k"], nsteps=p.get("nsteps", NSTEPS), Lfac=p.get("Lfac", 1.0),
                             Nfac=p.get("Nfac", 1.0), extra_bits=p.get("extra_bits", 0))
    r = dict(p, L=L, N=N, prec=prec, E=E)
    r["relax"] = RA.relax_arb(METHOD, p["tau"], c, eta, p["k"], L, N, prec, p.get("nsteps", NSTEPS), crit=p.get("crit", "kr"),
                              eps=p.get("eps", 1e-13), eps_bulk=p.get("eps_bulk", 1e-16), frac=FRAC,
                              log_every=p.get("log_every", 0), tag=p["name"])
    r["L"] = r["relax"]["L"]                       # box lengthened so that k_r is a grid wavenumber
    return r


def jobs(stage):
    R = {q["name"]: q for q in roots()}
    kmin, k2 = KS[-1], KS[-2]
    if stage == "main":
        # longest first (the cost grows quickly as tau decreases)
        return [dict(R[f"B{br}2^-{k}"], kind="main", log_every=50) for k in reversed(KS) for br in BRANCHES]
    if stage == "checks":
        J = []
        for br in BRANCHES:
            J.append(dict(R[f"B{br}2^-{kmin}"], name=f"A4 B{br}2^-{kmin}", kind="A4", nsteps=60, extra_bits=64, eps=1e-16,
                          eps_bulk=1e-19))
            J.append(dict(R[f"B{br}2^-{k2}"], name=f"A5L B{br}2^-{k2}", kind="A5L", nsteps=60, Lfac=1.5))
            J.append(dict(R[f"B{br}2^-{k2}"], name=f"A5N B{br}2^-{k2}", kind="A5N", nsteps=60, Nfac=1.5))
            J.append(dict(R[f"B{br}2^-{kmin}"], name=f"A6 B{br}2^-{kmin}", kind="A6", nsteps=10, crit="sup"))
            J.append(dict(R[f"B{br}2^-9"], name=f"A6 B{br}2^-9", kind="A6", nsteps=30, crit="sup"))
        for k in reversed(KS):
            for br in BRANCHES:
                J.append(dict(R[f"B{br}2^-{k}"], name=f"defect B{br}2^-{k}", kind="defect"))
        return J
    raise ValueError(stage)


def run(stage, only=None):
    J = jobs(stage)
    if only:
        J = [j for j in J if j["name"] in only]
    out = f"rows_f3g_{stage}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["name"] for l in open(out)}
    J = [j for j in J if j["name"] not in done]
    print(f"{len(J)} jobs: " + ", ".join(j["name"] for j in J), flush=True)
    with Pool(int(os.environ.get("NPROC", "2"))) as pool, open(out, "a") as fh:
        for r in pool.imap_unordered(job, J):
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            x = r.get("relax") or r.get("defect")
            print(f"{stage} {r['name']} L={r['L']:.2f} N={r['N']} prec={r['prec']} cpu={x['cpu']:.0f}s", flush=True)


def timing(names, nsteps):
    """Blind timing before freezing: only cpu time, iteration counts and peak memory are printed (the time after
    each step comes from the log line of relax_arb, so that the set-up and the cost per step can be separated)."""
    import resource
    R = {q["name"]: q for q in roots()}
    for nm in names:
        p = R[nm]
        c, eta = SOL[p["sol"]]
        L, N, prec, E = grid_f3g(p["tau"], c, eta, p["k"])
        t0 = time.time()
        r = RA.relax_arb(METHOD, p["tau"], c, eta, p["k"], L, N, prec, nsteps, log_every=1, tag=f"timing {nm}")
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
            L, N, prec, E = grid_f3g(q["tau"], c, eta, q["k"])
            L3, N3, prec3, _ = grid_f3c(q["tau"], c, eta, q["k"])
            print(q["name"], f"tau={q['tau']:.9g} k_r={q['k']:.4f} E={E:.1f} L={L:.0f} N={N} prec={prec} | 3C grid L={L3:.0f} N={N3}")
        sys.exit()
    t0 = time.time()
    print(f"=== stage {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    run(sys.argv[1], sys.argv[2:] or None)
    print(f"=== end {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ({time.time() - t0:.0f} s)", flush=True)
