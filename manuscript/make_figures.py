"""Figure panels of the article, one PDF file per panel, drawn from the results of the verdict scripts and of the theory script.
Usage: python3 make_figures.py <f3d_results.json> <f3e_results.json> <f3f_results.json> <f3g_results.json>
                               <f3h_teoria.json> <f3i_results.json> <output directory>"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

ORANGE, TEAL, BLUE, MAGENTA = "#eb6834", "#1f9e89", "#3b5bdb", "#b8326e"
INK, MUTED, GRID, LIGHT = "#0b0b0b", "#52514e", "#e4e3df", "#a9a8a3"
COL = {"g4": ORANGE, "g6": TEAL, "g8": BLUE, "g10": MAGENTA, "l4": INK}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.0, "pdf.fonttype": 42, "mathtext.fontset": "cm",
                     "font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True})
SIZE = (3.3, 2.45)
D3, E3, F3, G3, H3, I3 = (json.load(open(f)) for f in sys.argv[1:7])
OUT = sys.argv[7]
LAM = {int(k): v["value"] for k, v in H3["degenerate"].items() if k.isdigit()}
MEAS = H3["measured"]


def new():
    return plt.subplots(figsize=SIZE, constrained_layout=True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def star(ax, S_inf, delta, col, filled=True, ms=7):
    ax.errorbar([0], [S_inf], yerr=[delta], fmt="*", ms=ms, color=col, mfc=col if filled else "white", mew=0.8,
                capsize=2, lw=0.8, zorder=5)


DASH, DOT = (0, (5, 2.5)), (0, (1, 1.6))


def level(ax, val, text, x, va="bottom", ls="--", col=MUTED, dy=0.0):
    ax.axhline(val, color=col, lw=0.95, ls=DASH if ls == "--" else DOT, zorder=1)
    ax.text(x, val + dy, text, color=col, fontsize=7, ha="right", va=va)


# ---------------------------------------------------------------- Figure 1, left: phase of the stability function
def pade_P(s):
    from math import factorial
    return [factorial(2 * s - j) * factorial(s) / (factorial(2 * s) * factorial(j) * factorial(s - j)) for j in range(s + 1)]


fig, ax = new()
y = np.linspace(1e-3, 40, 4000)
LS1 = {"g4": "-", "g6": (0, (5, 2)), "g8": (0, (7, 2, 1.5, 2)), "g10": (0, (1.3, 1.3))}   # line style per method
MK1 = {"g4": "o", "g6": "s", "g8": "^", "g10": "D"}                                        # marker per method
for s, key, lab in ((2, "g4", "Gauss4"), (3, "g6", "Gauss6, Lobatto IIIA-4"), (4, "g8", "Gauss8"), (5, "g10", "Gauss10")):
    P = np.polyval(pade_P(s)[::-1], 1j * y)
    th = 2 * np.unwrap(np.angle(P))
    ax.plot(y, th / np.pi, color=COL[key], lw=1.3 if key == "g10" else 1.1, ls=LS1[key], label=lab)
for val in (2, 4):
    ax.axhline(val, color=MUTED, lw=0.6, zorder=1)
ND = H3["nondegenerate"]
for key, m in (("g6 m=1", 1), ("g10 m=1", 1), ("g10 m=2", 2), ("g8 m=1", 1)):   # Gauss8 last: its point nearly coincides with Gauss10
    ys = ND[key]["ystar"]
    meth = key.split()[0]
    filled = meth == "g8"
    ax.plot([ys], [2 * m], MK1[meth], ms=3.6 if filled else 4.5, color=COL[meth], mfc=COL[meth] if filled else "white", mew=1.0,
            zorder=6 if filled else 5)
ax.text(39.5, 2.06, r"$m=1$", color=MUTED, fontsize=7, ha="right", va="bottom")
ax.text(39.5, 4.06, r"$m=2$", color=MUTED, fontsize=7, ha="right", va="bottom")
ax.set_xlim(0, 40)
ax.set_ylim(0, 5.6)
ax.set_xlabel(r"$y=\tau k^2$")
ax.set_ylabel(r"$\theta(y)/\pi$")
ax.legend(fontsize=6.5, loc="upper left", handlelength=3.2)
save(fig, "fig_phase.pdf")

# ---------------------------------------------------------------- Figure 1, right: nondegeneracy parameter
fig, ax = new()
runs = H3["runs"]
def kappa_m1(meth, lab, ms):
    rr = sorted([r for r in runs if r["method"] == meth and r["sol"] == "B" and r["br"] == "b"], key=lambda r: r["tau"])
    ax.plot([r["tau"] for r in rr], [r["kappa"] for r in rr], MK1[meth] + "-", ms=ms, lw=0.9, color=COL[meth], label=lab, zorder=4)


for meth, lab in (("g6", "Gauss6, $m=1$"), ("g8", "Gauss8, $m=1$"), ("g10", "Gauss10, $m=1$")):
    kappa_m1(meth, lab, 3.5)
for ser, meth, lab in (("g8m2", "g8", "Gauss8, $m=2$"), ("g10m2", "g10", "Gauss10, $m=2$")):
    rr = sorted([r for r in I3["runs"] if r["series"] == ser and r["br"] == "b"], key=lambda r: r["tau"])
    ax.plot([r["tau"] for r in rr], [r["kappa"] for r in rr], MK1[meth] + "--", ms=4.2, lw=0.9, color=COL[meth], mfc="white",
            mew=0.9, label=lab, zorder=3)
kappa_m1("g4", "Gauss4, $m=1$", 2.8)
tt = np.array([2e-4, 2e-2])
ax.plot(tt, 0.35 * np.sqrt(tt / 2e-2), ":", color=MUTED, lw=0.9)
ax.text(6.5e-3, 0.185, r"$\propto\tau^{1/2}$", color=MUTED, fontsize=7, ha="left", va="top")
ax.axhline(0.5, color=MUTED, lw=0.95, ls=DASH, zorder=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(2e-4, 2.2e-2)
ax.set_ylim(3e-3, 1.0)
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$\varkappa$")
ax.xaxis.set_minor_formatter(mt.NullFormatter())
ax.legend(fontsize=6.0, loc="lower right", ncol=2, columnspacing=0.6, handlelength=2.0)
save(fig, "fig_kappa.pdf")

# ---------------------------------------------------------------- Figure 2: relaxation of the per-step increment
fig, ax = new()
ks = list(range(6, 13))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("teal", ["#9fd8cd", "#0d4a40"])
for i, k in enumerate(ks):
    s = np.array(E3["series_n"][f"B2^-{k}"]["S_inst_n"])
    n = np.arange(1, len(s) + 1)
    ax.plot(n, s, color=cmap(i / (len(ks) - 1)), lw=1.0, label=rf"$2^{{-{k}}}$")
level(ax, 0.6, r"$3/5$", 380, va="bottom", dy=0.002)
ax.set_xscale("log")
ax.set_xlim(1, 400)
ax.set_ylim(0.57, 0.76)
ax.set_xlabel(r"step $n+1$")
ax.set_ylabel(r"$S_n$")
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}"))
ax.legend(title=r"$\tau$", title_fontsize=6.5, fontsize=6.2, ncol=2, loc="upper right", columnspacing=0.8)
save(fig, "fig_relax_g6.pdf")

fig, ax = new()
for k, ls in ((6, "-"), (9, "--"), (12, ":")):
    sg = np.array(E3["series_n"][f"B2^-{k}"]["S_inst_n"])
    sl = np.array(I3["series_n"][f"l4 Bb2^-{k}"]["S_inst_n"])
    n = np.arange(1, len(sg) + 1)
    ax.plot(n, sl, ls, color=COL["l4"], lw=1.1, label=rf"Lobatto IIIA-4, $\tau=2^{{-{k}}}$")
    ax.plot(n, sg, ls, color=COL["g6"], lw=1.1, label=rf"Gauss6, $\tau=2^{{-{k}}}$")
level(ax, 2 / 3, r"$2/3$", 380, va="bottom", dy=0.002)
level(ax, 0.6, r"$3/5$", 380, va="bottom", dy=0.002)
ax.set_xscale("log")
ax.set_xlim(1, 400)
ax.set_ylim(0.57, 0.89)
ax.set_xlabel(r"step $n+1$")
ax.set_ylabel(r"$S_n$")
ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}"))
ax.legend(fontsize=6.0, ncol=1, loc="upper right", handlelength=2.4)
save(fig, "fig_relax_l4.pdf")

# ---------------------------------------------------------------- Figure 3: the m = 1 roots of the Gauss methods
# Gauss4, against tau^(2/3)
fig, ax = new()
for sol, mfc in (("A", None), ("B", "white")):
    h = D3["hyp"][sol]
    x = np.array(h["taus"]) ** (2 / 3)
    ax.plot(x, h["S"], "s-", ms=3.8, lw=0.9, color=COL["g4"], mfc=mfc or COL["g4"], mew=0.9, label=f"soliton {sol}")
    star(ax, h["S_inf"], h["delta"], COL["g4"], filled=(sol == "A"))
level(ax, LAM[4], r"$\Lambda_4=0.57491$", 0.064, va="bottom", dy=0.0012)
level(ax, 0.5, r"$q/(q+2)=1/2$", 0.064, va="bottom", ls=":", dy=0.0012)
ax.set_xlim(-0.002, 0.066)
ax.set_ylim(0.49, 0.585)
ax.set_xlabel(r"$\tau^{2/3}$")
ax.set_ylabel(r"$S$")
ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.18))
save(fig, "fig_limit_g4.pdf")


def pair_panel(name, meth, entries, lim, limtxt, ylim, xmax, legloc, lab_va="bottom"):
    fig, ax = new()
    for lab, taus, S, mk, mfc, Sinf, dl in entries:
        x = np.sqrt(np.array(taus))
        ax.plot(x, S, mk + "-", ms=3.6, lw=0.9, color=COL[meth], mfc=mfc, mew=0.9, label=lab)
        if Sinf is not None:
            star(ax, Sinf, dl, COL[meth], filled=(mfc != "white"))
    level(ax, lim, limtxt, 0.98 * xmax, va=lab_va, dy=0.0008 if lab_va == "bottom" else -0.0008)
    ax.set_xlim(-0.003, xmax)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"$\tau^{1/2}$")
    ax.set_ylabel(r"$S$")
    ax.legend(fontsize=6.2, **legloc)
    save(fig, name)


ent = []
for sol, mfc in (("A", COL["g6"]), ("B", "white")):
    h = E3["hyp"][sol]
    ent.append((f"soliton {sol}, behind", h["taus"], h["S"], "s", mfc, h["S_inf"], h["delta"]))
pair_panel("fig_limit_g6.pdf", "g6", ent, 0.6, r"$3/5$", (0.565, 0.607), 0.13, dict(loc="lower right"))

ent = []
for sol, mfc in (("A", COL["g8"]), ("B", "white")):
    hb, ha = F3["hyp"][f"{sol}b"], F3["hyp"][f"{sol}a"]
    Mv, Md = MEAS[f"g8 {sol} m"]
    mean = 0.5 * (np.array(hb["S"]) + np.array(ha["S"]))
    ent.append((f"{sol}, behind", hb["taus"], hb["S"], "s", mfc, None, None))
    ent.append((f"{sol}, ahead", ha["taus"], ha["S"], "^", mfc, None, None))
    ent.append((f"{sol}, mean", hb["taus"], mean, "D", mfc, Mv, Md))
pair_panel("fig_limit_g8.pdf", "g8", ent, 2 / 3, r"$2/3$", (0.628, 0.688), 0.13,
           dict(loc="lower left", ncol=2, columnspacing=0.8))

hb, ha = G3["hyp"]["Bb"], G3["hyp"]["Ba"]
Mv, Md = MEAS["g10 B m"]
mean = 0.5 * (np.array(hb["S"]) + np.array(ha["S"]))
ent = [("B, behind", hb["taus"], hb["S"], "s", "white", None, None), ("B, ahead", ha["taus"], ha["S"], "^", "white", None, None),
       ("B, mean", hb["taus"], mean, "D", "white", Mv, Md)]
pair_panel("fig_limit_g10.pdf", "g10", ent, 5 / 7, r"$5/7$", (0.69, 0.745), 0.13, dict(loc="lower left"), lab_va="top")

# ---------------------------------------------------------------- Figure 4: the three tests and the law
HY = I3["hyp"]
fig, ax = new()
h = HY["g8m2 b"]
x = np.array(h["taus"]) ** (2 / 3)
ax.plot(x, h["S"], "s-", ms=3.8, lw=0.9, color=COL["g8"], mfc="white", mew=0.9, label=r"Gauss8, $m=2$, behind")
star(ax, h["S_inf"], h["delta"], COL["g8"], filled=False)
level(ax, LAM[6], r"$\Lambda_6=0.73630$", 0.064, va="bottom", dy=0.0004)
ax.text(0.064, 0.7166, r"$q/(q+2)=2/3$ lies $0.07$ below", color=MUTED, fontsize=6.8, ha="right", va="bottom")
ax.set_xlim(-0.002, 0.066)
ax.set_ylim(0.716, 0.739)
ax.set_xlabel(r"$\tau^{2/3}$")
ax.set_ylabel(r"$S$")
ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.08))
save(fig, "fig_test_g8m2.pdf")

fig, ax = new()
x = np.sqrt(np.array(HY["g10m2 b"]["taus"]))
for key, mk, lab in (("b", "s", "behind"), ("a", "^", "ahead"), ("mean", "D", "mean")):
    ax.plot(x, HY[f"g10m2 {key}"]["S"], mk + "-", ms=3.8, lw=0.9, color=COL["g10"], mfc="white", mew=0.9,
            label=f"$m=2$, {lab}")
star(ax, HY["g10m2 mean"]["S_inf"], HY["g10m2 mean"]["delta"], COL["g10"], filled=False)
g = {"b": np.array(G3["hyp"]["Bb"]["S"])[3:], "a": np.array(G3["hyp"]["Ba"]["S"])[3:]}
g["mean"] = 0.5 * (g["b"] + g["a"])
for key, mk in (("b", "s"), ("a", "^"), ("mean", "D")):
    ax.plot(x, g[key], mk + ":", ms=3.2, lw=0.7, color=LIGHT, mfc="white", label="$m=1$" if key == "b" else None)
level(ax, 5 / 7, r"$5/7$", 0.046, va="bottom", dy=0.0005)
ax.set_xlim(-0.0015, 0.047)
ax.set_ylim(0.693, 0.7225)
ax.set_xlabel(r"$\tau^{1/2}$")
ax.set_ylabel(r"$S$")
ax.legend(fontsize=6.2, loc="lower left", ncol=2, columnspacing=0.8)
save(fig, "fig_test_g10m2.pdf")

fig, ax = new()
x = np.sqrt(np.array(HY["l4 b"]["taus"]))
for key, mk, lab in (("b", "s", "behind"), ("a", "^", "ahead"), ("mean", "D", "mean")):
    ax.plot(x, HY[f"l4 {key}"]["S"], mk + "-", ms=3.8, lw=0.9, color=COL["l4"], mfc="white", mew=0.9,
            label=f"Lobatto, {lab}")
star(ax, HY["l4 mean"]["S_inf"], HY["l4 mean"]["delta"], COL["l4"], filled=False)
ax.plot(x, E3["hyp"]["B"]["S"], "o-", ms=3.8, lw=0.9, color=COL["g6"], mfc="white", mew=0.9, label="Gauss6, behind")
level(ax, 2 / 3, r"$2/3$", 0.128, va="bottom", dy=0.0012)
level(ax, 3 / 5, r"$3/5$", 0.128, va="bottom", ls=":", dy=0.0012)
ax.set_xlim(-0.003, 0.13)
ax.set_ylim(0.55, 0.685)
ax.set_xlabel(r"$\tau^{1/2}$")
ax.set_ylabel(r"$S$")
ax.legend(fontsize=6.2, loc="lower left", ncol=2, columnspacing=0.8)
save(fig, "fig_test_l4.pdf")

fig, ax = new()
qq = np.linspace(1.6, 6.4, 200)
ax.plot(qq, qq / (qq + 2), color=MUTED, lw=1.0, label=r"$q/(q+2)$, nondegenerate")
pl = np.array(sorted(LAM))
ax.plot(pl - 2, [LAM[p] for p in pl], "--", color=MUTED, lw=0.9, label=r"$\Lambda_{q+2}$, degenerate")
ax.plot(pl - 2, [LAM[p] for p in pl], "o", ms=2.5, color=MUTED)
pts = [(2, MEAS["g4 B b"][0], "g4", False), (3, MEAS["g6 B b"][0], "g6", False), (4, MEAS["g8 B m"][0], "g8", False),
       (5, MEAS["g10 B m"][0], "g10", False), (4, HY["g8m2 b"]["S_inf"], "g8", True), (5, HY["g10m2 mean"]["S_inf"], "g10", True),
       (4, HY["l4 mean"]["S_inf"], "l4", True)]
off = {("g8", False): -0.09, ("l4", True): 0.09, ("g10", False): -0.09, ("g10", True): 0.09}
for q, val, meth, apri in pts:
    xo = q + off.get((meth, apri), 0.0)
    if apri:
        ax.plot([xo], [val], "*", ms=8, color=COL[meth], mew=0.6)
    else:
        ax.plot([xo], [val], "o", ms=4.5, color=COL[meth], mfc="white", mew=1.0)
ax.plot([], [], "o", ms=4.5, color=MUTED, mfc="white", mew=1.0, label="used to formulate the theory")
ax.plot([], [], "*", ms=8, color=MUTED, label="predicted before computation")
ax.set_xlim(1.6, 6.4)
ax.set_ylim(0.47, 0.83)
ax.set_xlabel(r"stage order $q$")
ax.set_ylabel(r"$S_\infty$")
ax.xaxis.set_major_locator(mt.MultipleLocator(1))
ax.legend(fontsize=6.2, loc="lower right")
save(fig, "fig_law.pdf")

# ---------------------------------------------------------------- Figure 5: closed formula against the measured factor
fig, ax = new()
for br, mk, lab in (("b", "s", "behind"), ("a", "^", "ahead")):
    rr = sorted([r for r in runs if r["method"] == "g10" and r["br"] == br], key=lambda r: -r["tau"])
    x = np.sqrt([r["tau"] for r in rr])
    ax.plot(x, [r["S"] for r in rr], mk, ms=4.0, color=COL["g10"], mfc="white", mew=0.9, label=f"measured, {lab}")
    ax.plot(x, [r["S_formula"] for r in rr], "-" if br == "b" else "--", color=COL["g10"], lw=0.9, label=f"formula, {lab}")
ax.axhline(5 / 7, color=MUTED, lw=0.95, ls=DASH, zorder=1)
ax.text(0.001, 5 / 7 + 0.0006, r"$5/7$", color=MUTED, fontsize=7, ha="left", va="bottom")
ax.set_xlim(-0.003, 0.13)
ax.set_ylim(0.69, 0.745)
ax.set_xlabel(r"$\tau^{1/2}$")
ax.set_ylabel(r"$S$")
ax.legend(fontsize=6.2, loc="upper left", ncol=2, columnspacing=0.8)
save(fig, "fig_formula_g10.pdf")

fig, ax = new()
for sol, mfc, ls in (("A", COL["g4"], "-"), ("B", "white", "--")):
    rr = sorted([r for r in runs if r["method"] == "g4" and r["sol"] == sol], key=lambda r: -r["tau"])
    x = np.array([r["tau"] for r in rr]) ** (2 / 3)
    ax.plot(x, [r["S"] for r in rr], "s", ms=4.0, color=COL["g4"], mfc=mfc, mew=0.9, label=f"measured, {sol}")
    ax.plot(x, [r["S_formula"] for r in rr], ls, color=COL["g4"], lw=0.9, label=f"formula, {sol}")
level(ax, LAM[4], r"$\Lambda_4$", 0.064, va="bottom", dy=0.0012)
level(ax, 0.5, r"$1/2$", 0.064, va="bottom", ls=":", dy=0.0012)
ax.set_xlim(-0.002, 0.066)
ax.set_ylim(0.49, 0.585)
ax.set_xlabel(r"$\tau^{2/3}$")
ax.set_ylabel(r"$S$")
ax.legend(fontsize=6.2, loc="lower left", ncol=2, columnspacing=0.8, bbox_to_anchor=(0.0, 0.22))
save(fig, "fig_formula_g4.pdf")

# ---------------------------------------------------------------- Figure 6: the tau^(1/2) terms in the five pairs of roots
PAIRS = [("Gauss8, $m=1$, A", F3["hyp"]["Ab"], F3["hyp"]["Aa"], "o", COL["g8"], True),
         ("Gauss8, $m=1$, B", F3["hyp"]["Bb"], F3["hyp"]["Ba"], "o", COL["g8"], False),
         ("Gauss10, $m=1$, B", G3["hyp"]["Bb"], G3["hyp"]["Ba"], "^", COL["g10"], False),
         ("Gauss10, $m=2$, B", HY["g10m2 b"], HY["g10m2 a"], "D", COL["g10"], False),
         ("Lobatto IIIA-4, B", HY["l4 b"], HY["l4 a"], "s", COL["l4"], False)]
def pow2_ticks(ax, ks):
    ax.set_xticks([2.0 ** -k for k in ks])
    ax.set_xticklabels([rf"$2^{{-{k}}}$" for k in ks])
    ax.xaxis.set_minor_locator(mt.NullLocator())


figA, axA = new()
figB, axB = new()
for lab, hb, ha, mk, col, filled in PAIRS:
    t = np.array(hb["taus"])
    Sb, Sa = np.array(hb["S"]), np.array(ha["S"])
    axA.plot(t, 0.5 * (Sa - Sb) / np.sqrt(t), mk + "-", ms=3.6, lw=0.8, color=col, mfc=col if filled else "white", mew=0.9,
             label=lab)
    Mn = 0.5 * (Sa + Sb)
    Dm = np.diff(Mn)
    axB.plot(t[2:], -np.log2(Dm[1:] / Dm[:-1]), mk + "-", ms=3.6, lw=0.8, color=col, mfc=col if filled else "white",
             mew=0.9, label=lab)
axA.axhline(0, color=MUTED, lw=0.8)
axA.set_xscale("log")
axA.set_xlabel(r"$\tau$")
axA.set_ylabel(r"$(S_{\rm ahead}-S_{\rm behind})/(2\tau^{1/2})$")
axA.set_ylim(-0.32, 0.22)
pow2_ticks(axA, (12, 10, 8, 6))
axA.legend(fontsize=6.0, loc="lower center", bbox_to_anchor=(0.5, 0.60), ncol=2, columnspacing=0.8, borderaxespad=0.0, labelspacing=0.25,
           borderpad=0.2)
save(figA, "fig_tau12_coef.pdf")
axB.axhline(1, color=MUTED, lw=0.95, ls=DASH)
axB.set_xscale("log")
pow2_ticks(axB, (12, 11, 10, 9, 8))
axB.set_xlabel(r"$\tau$")
axB.set_ylabel(r"local exponent of the mean, $\mu_j$")
axB.set_ylim(0.85, 2.0)
save(figB, "fig_tau12_exp.pdf")
print("ok")
