"""Rows of the tables of the article and the derived numbers quoted in its text, from the results of the verdict scripts
and of the theory script (printed as LaTeX rows and comment lines).
Usage: python3 make_tables.py <f3d_results.json> <f3e_results.json> <f3f_results.json> <f3g_results.json>
                              <f3h_teoria.json> <f3i_results.json>"""
import sys, json, math
import numpy as np

D3, E3, F3, G3, H3, I3 = (json.load(open(f)) for f in sys.argv[1:7])
LAM = {int(k): v["value"] for k, v in H3["degenerate"].items() if k.isdigit()}
ND = H3["nondegenerate"]
MEAS = H3["measured"]
HY = I3["hyp"]


def sci(x, d=2):
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return rf"{m:.{d}f}\times10^{{{e}}}"


print("% ---- Table: methods and resonances")
rows = [("Gauss4", 2, 4, 2, "1", None, None, 1 / 36, "degenerate, $\\Gamma=12$", rf"$\Lambda_4={LAM[4]:.6f}$"),
        ("Gauss6", 3, 6, 3, "1", ND["g6 m=1"]["ystar"], ND["g6 m=1"]["dtheta"], ND["g6 m=1"]["abs_beta"][3], "nondegenerate", "$3/5$"),
        ("Gauss8", 4, 8, 4, "1", ND["g8 m=1"]["ystar"], ND["g8 m=1"]["dtheta"], ND["g8 m=1"]["abs_beta"][4], "nondegenerate", "$2/3$"),
        ("", None, None, None, "2", None, None, 1 / 8400, "degenerate, $\\Gamma=40$", rf"$\Lambda_6={LAM[6]:.6f}$"),
        ("Gauss10", 5, 10, 5, "1", ND["g10 m=1"]["ystar"], ND["g10 m=1"]["dtheta"], ND["g10 m=1"]["abs_beta"][5], "nondegenerate", "$5/7$"),
        ("", None, None, None, "2", ND["g10 m=2"]["ystar"], ND["g10 m=2"]["dtheta"], ND["g10 m=2"]["abs_beta"][5], "nondegenerate", "$5/7$"),
        ("Lobatto IIIA-4", 4, 6, 4, "1", ND["l4 m=1"]["ystar"], ND["l4 m=1"]["dtheta"], ND["l4 m=1"]["abs_beta"][4], "nondegenerate", "$2/3$")]
for name, s, order, q, m, ys, dth, beta, typ, pred in rows:
    c = [name, "" if s is None else str(s), "" if order is None else str(order), "" if q is None else str(q), m,
         r"$\infty$" if ys is None else f"{ys:.4f}", "" if dth is None else f"{dth:.4f}", f"${sci(beta, 3)}$", typ, pred]
    print(" & ".join(c) + r" \\")

print("% ---- Table: limits")


def lim_row(case, sol, taus, est, val, dl, th, thtxt, status):
    nd = abs(val - th) / dl
    return f"{case} & {sol} & {taus} & {est} & ${val:.7f}\\pm{dl:.7f}$ & {thtxt} & {nd:.1f} & {status} \\\\"


k612 = r"$2^{-6},\dots,2^{-12}$"
print(lim_row("Gauss4, $m=1$", "A", r"$0.016\cdot2^{-j}$, $j\le5$", "behind", *MEAS["g4 A b"], LAM[4], r"$\Lambda_4$", "formulation"))
print(lim_row("", "B", r"$0.016\cdot2^{-j}$, $j\le5$", "behind", *MEAS["g4 B b"], LAM[4], r"$\Lambda_4$", "formulation"))
print(lim_row("Gauss6, $m=1$", "A", k612, "behind", *MEAS["g6 A b"], 0.6, "$3/5$", "formulation"))
print(lim_row("", "B", k612, "behind", *MEAS["g6 B b"], 0.6, "$3/5$", "formulation"))
print(lim_row("Gauss8, $m=1$", "A", k612, "mean", *MEAS["g8 A m"], 2 / 3, "$2/3$", "formulation"))
print(lim_row("", "B", k612, "mean", *MEAS["g8 B m"], 2 / 3, "$2/3$", "formulation"))
print(lim_row("Gauss10, $m=1$", "B", k612, "mean", *MEAS["g10 B m"], 5 / 7, "$5/7$", "formulation"))
print(lim_row("Gauss8, $m=2$", "B", r"$2^{-6},\dots,2^{-11}$", "behind", HY["g8m2 b"]["S_inf"], HY["g8m2 b"]["delta"], LAM[6], r"$\Lambda_6$", "prediction"))
print(lim_row("Gauss10, $m=2$", "B", r"$2^{-9},\dots,2^{-12}$", "mean", HY["g10m2 mean"]["S_inf"], HY["g10m2 mean"]["delta"], 5 / 7, "$5/7$", "prediction"))
print(lim_row("Lobatto IIIA-4, $m=1$", "B", k612, "mean", HY["l4 mean"]["S_inf"], HY["l4 mean"]["delta"], 2 / 3, "$2/3$", "prediction"))
for key in ("g8m2 b", "g10m2 b", "g10m2 a", "l4 b", "l4 a"):
    h = HY[key]
    print(f"%   single root {key}: S_inf={h['S_inf']:.6f} delta={h['delta']:.2e} r_last={h['r'][-1]:.3f} p_last={h['p'][-1]:.3f}")
for key, h in (("g8 Ab", F3["hyp"]["Ab"]), ("g8 Aa", F3["hyp"]["Aa"]), ("g8 Bb", F3["hyp"]["Bb"]), ("g8 Ba", F3["hyp"]["Ba"]),
               ("g10 Bb", G3["hyp"]["Bb"]), ("g10 Ba", G3["hyp"]["Ba"])):
    print(f"%   single root {key}: S_inf={h['S_inf']:.6f} delta={h['delta']:.2e}")

print("% ---- Table: tau^(1/2) terms")
# a_1/2 = (S_ahead - S_behind)/(2 tau^1/2) at the smallest step, a_chi = S_inf v/(2 sqrt(y*)) with the predicted limit,
# kappa_1/2 = v/(2 sqrt(y*) theta'(y*)), and the local exponent of the mean of the two roots at the smallest step
PAIRS = [("Gauss8, $m=1$", "A", 4.0, F3["hyp"]["Ab"], F3["hyp"]["Aa"], ND["g8 m=1"], 2 / 3),
         ("Gauss8, $m=1$", "B", 3.0, F3["hyp"]["Bb"], F3["hyp"]["Ba"], ND["g8 m=1"], 2 / 3),
         ("Gauss10, $m=1$", "B", 3.0, G3["hyp"]["Bb"], G3["hyp"]["Ba"], ND["g10 m=1"], 5 / 7),
         ("Gauss10, $m=2$", "B", 3.0, HY["g10m2 b"], HY["g10m2 a"], ND["g10 m=2"], 5 / 7),
         ("Lobatto IIIA-4, $m=1$", "B", 3.0, HY["l4 b"], HY["l4 a"], ND["l4 m=1"], 2 / 3)]
for lab, sol, v, hb, ha, nd, Sinf in PAIRS:
    t = np.array(hb["taus"])
    Sb, Sa = np.array(hb["S"]), np.array(ha["S"])
    a12 = (Sa[-1] - Sb[-1]) / 2 / math.sqrt(t[-1])
    Dm = np.diff((Sa + Sb) / 2)
    mu = -math.log2(Dm[-1] / Dm[-2])
    y, th = nd["ystar"], nd["dtheta"]
    k12 = v / (2 * math.sqrt(y) * th)
    achi = Sinf * (v / 2) / math.sqrt(y)
    print(f"{lab} & {sol} & {y:.4f} & {th:.4f} & {k12:.3f} & ${a12:+.4f}$ & {achi:.4f} & ${a12 / achi:+.3f}$ & {mu:.3f} \\\\")

print("% ---- Table: computations")


def runs_of(R, pred):
    return [r for r in R["runs"] if pred(r)]


series = [("Gauss4, $m=1$", "A, B", D3["runs"]), ("Gauss6, $m=1$", "A, B", E3["runs"]),
          ("Gauss8, $m=1$", "A, B", F3["runs"]), ("Gauss10, $m=1$", "B", G3["runs"]),
          ("Gauss8, $m=2$", "B", runs_of(I3, lambda r: r["series"] == "g8m2")),
          ("Gauss10, $m=2$", "B", runs_of(I3, lambda r: r["series"] == "g10m2")),
          ("Lobatto IIIA-4, $m=1$", "B", runs_of(I3, lambda r: r["series"] == "l4"))]
tot_cpu, tot_runs = 0.0, 0
for name, sols, rr in series:
    kr = [abs(r["kr"]) for r in rr]
    E = [r["E"] for r in rr]
    N = [r["N"] for r in rr]
    P = [r["prec"] for r in rr]
    it = [r["it_mean"] for r in rr]
    cpu = sum(r["cpu"] for r in rr) / 3600
    tot_cpu += cpu
    tot_runs += len(rr)
    print(f"{name} & {sols} & {len(rr)} & {min(kr):.1f}--{max(kr):.1f} & {min(E):.0f}--{max(E):.0f} & {min(N)}--{max(N)} & {min(P)}--{max(P)} & {min(it):.1f}--{max(it):.1f} & {cpu:.1f} \\\\")
print(f"%   total relaxations {tot_runs}, CPU hours {tot_cpu:.1f}")

print("% ---- verification summary")
def acc_rows(R, keys=("A4", "A5", "A6")):
    out = {}
    for k in keys:
        if k in R["acceptance"]:
            out[k] = max(r["max_rel"] for r in R["acceptance"][k]["rows"])
    return out


for name, R in (("g4", D3), ("g6", E3), ("g8", F3), ("g10", G3)):
    A3 = R["acceptance"]["A3"]["rows"]
    print(f"%   {name}: A1 max {R['acceptance']['A1']['max']:.1e}; A3 max spread {max(abs(r['spread']) for r in A3):.1e} "
          f"drift {max(abs(r['drift']) for r in A3):.1e} breathing {max(abs(r['breathing']) for r in A3):.1e}; {acc_rows(R)}")
for ser in ("g8m2", "g10m2", "l4"):
    a = I3["acceptance"][ser]
    rr = runs_of(I3, lambda r: r["series"] == ser)
    m = {k: max(r["max_rel"] for r in a[k]["rows"]) for k in ("A4", "A5", "A6")}
    print(f"%   {ser}: A1 frozen max {a['A1_max']:.1e} (failed {a['A1_failed']}), A1' max {a['A1p_max']:.1e}; "
          f"A3 max spread {max(abs(r['spread']) for r in rr):.1e} drift {max(abs(r['drift']) for r in rr):.1e} "
          f"breathing {max(abs(r['breathing']) for r in rr):.1e}; {m}")
# relaxation: steps to settle and first-step factors
for name, R in (("g4", D3), ("g6", E3), ("g8", F3), ("g10", G3), ("f3i", I3)):
    st = [r["settle"] for r in R["runs"] if "settle" in r]
    keys = sorted(st[0].keys())
    print(f"%   settle {name}: " + ", ".join(f"{k}: {min(s[k] for s in st if s[k] is not None)}-{max(s[k] for s in st if s[k] is not None)}" for k in keys))
    print(f"%   S0 range {name}: {min(r['S0'] for r in R['runs']):.3f}-{max(r['S0'] for r in R['runs']):.3f}")
# Lobatto against Gauss6 at equal tau: Born and relaxed amplitudes
g6 = {round(math.log2(r["tau"])): r for r in E3["runs"] if r["sol"] == "B"}
l4 = {round(math.log2(r["tau"])): r for r in I3["runs"] if r["series"] == "l4" and r["br"] == "b"}
for k in sorted(l4):
    a, b = l4[k], g6.get(k)
    if b:
        print(f"%   tau=2^{k}: kr L4 {a['kr']:.4f} G6 {b['kr']:.4f}; Born ratio L4/G6 {a['dB_abs'] / b['dB_abs']:.4e}; "
              f"emission ratio {a['S'] * a['dB_abs'] / (b['S'] * b['dB_abs']):.4e}; S L4 {a['S']:.5f} G6 {b['S']:.5f} diff {a['S'] - b['S']:.4f}")
