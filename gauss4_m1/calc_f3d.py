"""Phase 3D computations.  Usage: python3 calc_f3d.py <stage> [job-name ...]
Stages (each writes rows_f3d_<stage>.jsonl, one JSON line per job; jobs already present in the file are skipped,
so an interrupted stage can be resumed):
  main     relaxation of Gauss4 from the continuous soliton, solitons A and B, tau = 0.016 * 2^-j, j = 0..5,
           NSTEPS steps, stopping criterion "kr" (relax_arb_f3d.relax_arb);
  checks   A4 (+64 bits and tolerances x 1e-3), A5 (L x 1.5 at equal spacing; N x 1.5), A6 (criterion "sup"), and the
           one-step defect of phase 3C (defecto_arb_f3c.defect_arb) at tau = 0.0005, where phase 3C has no value;
  timing   a few steps at the smallest tau, printing only cpu time and iteration counts (used before freezing).
"""
import sys, os, json, math, time
from multiprocessing import Pool
import numpy as np
import p3
import relax_arb_f3d as RA

SOL = {"A": (4.0, 1.0), "B": (3.0, 1.25)}
TAUS = (0.016, 0.008, 0.004, 0.002, 0.001, 0.0005)
NSTEPS = 400
FRAC = 0.9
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


def grid_f3d(tau, c, eta, kr, nsteps=NSTEPS, Lfac=1.0, Nfac=1.0, extra_bits=0):
    """Box, points and precision.  Truncation, resolution and precision as in phase 3C (calc_f3c.grid_for: box
    truncation exp(-3 eta L / 2) below the signal, spectrum resolved beyond |k_r| + c + 10 eta, about 36 digits beyond
    exp(-E)); the box is enlarged when needed so that nsteps steps fit in the rule of the run (the fastest linear wave
    travels at most FRAC of half the box); N is a 5-smooth multiple of 256.  relax_arb then lengthens the box by less
    than 2 pi / |k_r| so that k_r is a grid wavenumber (amendment enmienda_f3d.txt)."""
    E = math.pi * abs(kr - c / 2) / (2 * eta)
    L0 = max(120.0, math.ceil((2.0 / (3.0 * eta)) * (E + 40.0) / 10.0) * 10.0)
    kmax = abs(kr) + c + 10 * eta
    prec = int(math.ceil((E / math.log(2) + 130) / 32.0)) * 32 + extra_bits
    vmax = RA.vmax_grid("g4", tau, c, L0, smooth256(kmax * L0 / math.pi))
    L = max(L0, math.ceil(2 * vmax * tau * nsteps / FRAC / 10.0) * 10.0) * Lfac
    N = smooth256(kmax * L / math.pi * Nfac)
    return L, N, prec, E


def roots():
    """Dominant resonant root (m = 1, behind the soliton) of Gauss4 for every soliton and tau, in double precision."""
    out = []
    for sol, (c, eta) in SOL.items():
        nu = eta ** 2 + c ** 2 / 4
        for tau in TAUS:
            kmax = 1.5 * (12.0 / c) ** (1.0 / 3.0) * tau ** (-2.0 / 3.0) + 30      # |k_r| ~ (12/c)^(1/3) tau^(-2/3)
            rr = [r for r in p3.roots_all("g4", tau, c, nu, kmax, npts=4000001) if r["k"] < 0 and r["m"] == 1]
            r = min(rr, key=lambda r: abs(r["k"] - c / 2))
            out.append(dict(name=f"{sol}{tau}", sol=sol, tau=tau, k=r["k"], vrel=r["vrel"]))
    return out


def job(p):
    c, eta = SOL[p["sol"]]
    L, N, prec, E = grid_f3d(p["tau"], c, eta, p["k"], nsteps=p.get("nsteps", NSTEPS), Lfac=p.get("Lfac", 1.0),
                             Nfac=p.get("Nfac", 1.0), extra_bits=p.get("extra_bits", 0))
    r = dict(p, L=L, N=N, prec=prec, E=E)
    if p.get("kind") == "defect":
        import defecto_arb_f3c as B
        L3, N3 = p["L3"], p["N3"]
        r.update(L=L3, N=N3)
        r["defect"] = B.defect_arb("g4", p["tau"], c, eta, p["k"], L3, N3, prec=prec,
                                   rel_tol=max(2.0 ** (-prec + 24), math.exp(-E) * 1e-15))
        return r
    r["relax"] = RA.relax_arb("g4", p["tau"], c, eta, p["k"], L, N, prec, p.get("nsteps", NSTEPS), crit=p.get("crit", "kr"),
                              eps=p.get("eps", 1e-13), eps_bulk=p.get("eps_bulk", 1e-16), frac=FRAC,
                              log_every=p.get("log_every", 0), tag=p["name"])
    r["L"] = r["relax"]["L"]                       # box lengthened so that k_r is a grid wavenumber
    return r


def jobs(stage):
    R = {q["name"]: q for q in roots()}
    if stage == "main":
        # longest first (the cost grows quickly as tau decreases)
        return [dict(R[f"{s}{t}"], kind="main", log_every=50) for t in sorted(TAUS) for s in ("A", "B")]
    if stage == "checks":
        J = []
        for s in ("A", "B"):
            J.append(dict(R[f"{s}0.0005"], name=f"A4 {s}0.0005", kind="A4", nsteps=60, extra_bits=64, eps=1e-16, eps_bulk=1e-19))
        J.append(dict(R["A0.001"], name="A5L A0.001", kind="A5L", nsteps=60, Lfac=1.5))
        J.append(dict(R["A0.001"], name="A5N A0.001", kind="A5N", nsteps=60, Nfac=1.5))
        J.append(dict(R["A0.0005"], name="A6 A0.0005", kind="A6", nsteps=10, crit="sup"))
        J.append(dict(R["A0.002"], name="A6 A0.002", kind="A6", nsteps=30, crit="sup"))
        for s in ("A", "B"):
            c, eta = SOL[s]
            q = R[f"{s}0.0005"]
            E = math.pi * abs(q["k"] - c / 2) / (2 * eta)
            L3 = max(120.0, math.ceil((2.0 / (3.0 * eta)) * (E + 40.0) / 10.0) * 10.0)   # grid of calc_f3c.grid_for
            N3 = int(math.ceil((abs(q["k"]) + c + 10 * eta) * L3 / math.pi / 256.0)) * 256
            J.append(dict(q, name=f"defect {s}0.0005", kind="defect", L3=L3, N3=N3))
        return J
    raise ValueError(stage)


def run(stage, only=None):
    J = jobs(stage)
    if only:
        J = [j for j in J if j["name"] in only]
    out = f"rows_f3d_{stage}.jsonl"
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
            print(f"{stage} {r['name']} L={r['L']:.0f} N={r['N']} prec={r['prec']} cpu={x['cpu']:.0f}s", flush=True)


def timing(names, nsteps):
    """Blind timing before freezing: only cpu time and iteration counts are printed."""
    R = {q["name"]: q for q in roots()}
    for nm in names:
        p = R[nm]
        c, eta = SOL[p["sol"]]
        L, N, prec, E = grid_f3d(p["tau"], c, eta, p["k"])
        t0 = time.time()
        r = RA.relax_arb("g4", p["tau"], c, eta, p["k"], L, N, prec, nsteps)
        print(f"timing {nm}: L={L:.0f} N={N} prec={prec} E={E:.1f} vmax={r['vmax']:.1f} n_box={r['n_box']} "
              f"its={r['its']} cpu={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    os.chdir(HERE)
    if sys.argv[1] == "timing":
        timing(sys.argv[3:], int(sys.argv[2]))
        sys.exit()
    if sys.argv[1] == "grids":
        for q in roots():
            c, eta = SOL[q["sol"]]
            L, N, prec, E = grid_f3d(q["tau"], c, eta, q["k"])
            print(q["name"], f"k_r={q['k']:.4f} E={E:.1f} L={L:.0f} N={N} prec={prec}")
        sys.exit()
    t0 = time.time()
    print(f"=== stage {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    run(sys.argv[1], sys.argv[2:] or None)
    print(f"=== end {sys.argv[1]} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ({time.time() - t0:.0f} s)", flush=True)
