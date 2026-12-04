"""Phase 3I, repair of check A1 (reparacion_A1_f3i.txt): the one-step defect of each of the 28 relaxations of the phase,
recomputed with defecto_ref_f3i.defect_arb_mid on the grid of the phase-3C rule, with the precision and tolerance of
calc_f3i.job (kind "defect").  One JSON line per run in rows_A1_f3i.jsonl (runs already present are skipped); a run that
raises is written with its traceback to rows_A1_f3i_errors.jsonl and the others go on.
Usage: NPROC=8 python3 calc_A1_f3i.py > calc_A1_f3i.log 2>&1"""
import os, json, math, time, traceback
from multiprocessing import Pool
import calc_f3i as C
import defecto_ref_f3i as R

HERE = os.path.dirname(os.path.abspath(__file__))


def job(p):
    c, eta = C.SOL[p["sol"]]
    L3, N3, prec3, E3 = C.grid_f3c(p["tau"], c, eta, p["k"])
    r = dict(p, L=L3, N=N3, prec=prec3, E=E3)
    try:
        r["defect"] = R.defect_arb_mid(p["method"], p["tau"], c, eta, p["k"], L3, N3, prec=prec3,
                                       rel_tol=max(2.0 ** (-prec3 + 24), math.exp(-E3) * 1e-15))
    except Exception:
        r["error"] = traceback.format_exc()
    return r


if __name__ == "__main__":
    os.chdir(HERE)
    t0 = time.time()
    print(f"=== A1 repair {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    J = [dict(q, name=f"defect {q['name']}", kind="defect") for q in C.roots()]
    J.sort(key=C.cost, reverse=True)
    fn = "rows_A1_f3i.jsonl"
    done = {json.loads(l)["name"] for l in open(fn)} if os.path.exists(fn) else set()
    J = [j for j in J if j["name"] not in done]
    print(f"{len(J)} jobs: " + ", ".join(j["name"] for j in J), flush=True)
    with Pool(int(os.environ.get("NPROC", "2"))) as pool, open(fn, "a") as fh, open("rows_A1_f3i_errors.jsonl", "a") as fe:
        for r in pool.imap_unordered(job, J):
            if "error" in r:
                fe.write(json.dumps(r, default=float) + "\n")
                fe.flush()
                print(f"ERROR {r['name']}: {r['error'].strip().splitlines()[-1]}", flush=True)
                continue
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            x = r["defect"]
            print(f"{r['name']} N={r['N']} prec={r['prec']} iters={x['iters']} reached_tol={x['reached_tol']} cpu={x['cpu']:.0f}s", flush=True)
    print(f"=== end ({time.time() - t0:.0f} s)", flush=True)
