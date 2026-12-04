# Code and data for "Stage order and the small-step limit of time-step-induced radiation from Schrödinger solitons"

Francisco R. Villatoro, Escuela de Ingenierías Industriales, Universidad de Málaga, Spain ([ORCID 0000-0003-4314-6213](https://orcid.org/0000-0003-4314-6213)).

This archive accompanies the article

> F. R. Villatoro, *Stage order and the small-step limit of time-step-induced radiation from Schrödinger solitons*, manuscript submitted for publication (2026).

The article studies the radiation that implicit Runge–Kutta methods make a moving soliton of the cubic nonlinear Schrödinger equation emit at the resonant wavenumbers of the time-step map, and the limit, as the step tends to zero, of the factor S, the ratio between the radiation emitted per step by the relaxed numerical soliton and its Born estimate. The archive contains:

- the codes of all the computations of the article and of their acceptance checks, and the job scripts with which they were run;
- the result rows of every computation, from which all the figures and tables are drawn;
- the files with the predictions and acceptance criteria fixed before each series was computed, with their SHA-256 hashes and freezing times;
- the scripts of the theory of Section 4 and their symbolic checks;
- the scripts that draw the 16 figure panels of the article and print the rows of its tables and the derived numbers quoted in the text.

Files that the scripts regenerate in seconds (the verdict summaries, the theory values, the tables and the figure panels) are not included.

## Contents

Solitons A and B have velocity and amplitude $(v,\eta)=(4,1)$ and $(3,1.25)$. The time steps are $\tau=0.016\cdot2^{-j}$ for Gauss4 and powers of two otherwise.

| Directory | Computations | Article |
|---|---|---|
| `defect_reference/` | One-step defect of Gauss4 at $\tau\ge0.001$ (reference of check A1 of `gauss4_m1`) and relaxations in extended double precision (reference of check A2 of `gauss4_m1`, `gauss6_m1` and `gauss8_m1`) | Section 5.2 |
| `gauss4_m1/` | Gauss4, degenerate root $m=1$, solitons A and B, $\tau=0.016\cdot2^{-j}$, $j=0,\dots,5$ | Figs. 1, 3, 4 and 5, Tables 2 and 4 |
| `gauss6_m1/` | Gauss6, root $m=1$ behind the soliton, solitons A and B, $\tau=2^{-6},\dots,2^{-12}$ | Figs. 1 to 4, Tables 2 and 4 |
| `gauss8_m1/` | Gauss8, roots $m=1$ behind and ahead of the soliton, solitons A and B, $\tau=2^{-6},\dots,2^{-12}$ | Figs. 1, 3, 4 and 6, Tables 2 to 4 |
| `gauss10_m1/` | Gauss10, roots $m=1$ behind and ahead, soliton B, $\tau=2^{-6},\dots,2^{-12}$ | Figs. 1, 3, 4, 5 and 6, Tables 2 to 4 |
| `theory/` | Resonance points, coefficients of the Born estimate, closed formula of Section 4.2 at the computed roots, degenerate limits $\Lambda_p$, symbolic checks | Section 4, Figs. 1, 3, 4 and 5, Tables 1 to 3 |
| `predicted_cases/` | The three cases predicted before computation, soliton B: degenerate root $m=2$ of Gauss8 ($\tau=2^{-6},\dots,2^{-11}$), roots $m=2$ of Gauss10 ($\tau=2^{-9},\dots,2^{-12}$) and roots $m=1$ of Lobatto IIIA-4 ($\tau=2^{-6},\dots,2^{-12}$) | Section 6.3, Figs. 1, 2, 4 and 6, Tables 2 to 4 |
| `manuscript/` | Figure panels, table rows and derived numbers, and checks of the formulas of Section 4 and Appendices A to C | all figures and tables |

The figure panels drawn by `manuscript/make_figures.py` are `fig_phase.pdf` and `fig_kappa.pdf` (Figure 1), `fig_relax_g6.pdf` and `fig_relax_l4.pdf` (Figure 2), `fig_limit_g4.pdf`, `fig_limit_g6.pdf`, `fig_limit_g8.pdf` and `fig_limit_g10.pdf` (Figure 3), `fig_test_g8m2.pdf`, `fig_test_g10m2.pdf`, `fig_test_l4.pdf` and `fig_law.pdf` (Figure 4), `fig_formula_g10.pdf` and `fig_formula_g4.pdf` (Figure 5), and `fig_tau12_coef.pdf` and `fig_tau12_exp.pdf` (Figure 6). `manuscript/make_tables.py` prints the rows of Tables 1 to 4 and, as comment lines, the derived numbers quoted in the text.

### File names

The files of each campaign keep the names they had when they were frozen. The suffixes `f3c` to `f3i` identify the campaigns, which the frozen files call phases 3C to 3I, and some names are Spanish words.

- `predicciones_*.txt`: predictions and acceptance criteria fixed before the computations of the campaign (written in English).
- `CONGELADO_*.sha256`: SHA-256 hashes of the frozen files; the last line, a comment, gives the freezing time (UTC).
- `enmienda_f3d.txt` and `ENMIENDA_f3d.sha256`: amendment of the Gauss4 campaign, frozen before its computations were repeated, and its hashes.
- `descartado_rejilla_no_resonante/`: the frozen versions, before the amendment, of the two Gauss4 files that the amendment changed. The output of the discarded run is not included.
- `reparacion_A1_f3i.txt` and `CONGELADO_A1_f3i.sha256`: repair of the reference of check A1 in the predicted cases, frozen before it was computed, and its hashes.
- `prevalidacion_f3i.py`, `prevalidacion_f3i.out` and `timing_f3i.out`: checks and timing done before the predicted cases were frozen.
- `calc_*.py`: computation drivers; `run_*.sh`: the scripts that run all the jobs of a campaign; `job_*.sh`: the Slurm scripts used on the Picasso supercomputer.
- `relax_arb_*.py`: relaxation of the numerical soliton from the exact soliton in ball arithmetic.
- `defecto_*.py`: one-step defect, in extended double precision (`defecto_f3c.py`) or in ball arithmetic (`defecto_arb_*.py`, `defecto_ref_f3i.py`).
- `p3.py`: phase of the methods, resonant roots and Born estimate in double precision; the copies in all directories are identical.
- `veredicto_*.py`: acceptance checks and hypotheses of a campaign; each writes `<campaign>_results.json` and a text summary `<campaign>_tables.txt`.
- `teoria_f3h.py` and `simbolico_f3h.py`: the numbers of the theory and the symbolic checks of its identities.
- `rows_*.jsonl`: one JSON line per job, with the run data and the increment of the resonant Fourier coefficient in every step.

## Requirements

Python 3 with python-flint 0.9.0 (ball arithmetic of FLINT/Arb), NumPy, SciPy, mpmath, SymPy and Matplotlib (`requirements.txt`). Only the computations need python-flint.

- `defect_reference`, `gauss4_m1` and `gauss6_m1` were computed with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and python-flint 0.9.0 on x86-64.
- `gauss8_m1`, `gauss10_m1` and `predicted_cases` were computed on the Picasso supercomputer (SCBI, Universidad de Málaga) with its module `python/3.11.4` (Python 3.11.4, NumPy 1.24.3, SciPy 1.10.1) and the wheel `python_flint-0.9.0-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` from PyPI.
- The analysis used Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, mpmath 1.3.0, SymPy 1.14.0 and Matplotlib 3.11.2.

## Figures and tables from the included rows

The verdict scripts read the rows, evaluate the acceptance checks and the hypotheses fixed for each campaign and write its results; the theory script adds the closed formula and the degenerate limits; the scripts in `manuscript/` draw the panels and print the tables. None of these steps repeats the computations in ball arithmetic. From the root of the archive:

```
cd gauss4_m1 && python3 veredicto_f3d.py ../defect_reference && cd ..
cd gauss6_m1 && python3 veredicto_f3e.py ../defect_reference && cd ..
cd gauss8_m1 && python3 veredicto_f3f.py ../defect_reference && cd ..
cd gauss10_m1 && python3 veredicto_f3g.py && cd ..
cd predicted_cases && python3 veredicto_f3i.py . . && cd ..
cd theory && python3 teoria_f3h.py ../gauss4_m1/f3d_results.json ../gauss6_m1/f3e_results.json ../gauss8_m1/f3f_results.json ../gauss10_m1/f3g_results.json && python3 simbolico_f3h.py && cd ..
cd manuscript && mkdir -p figures
R="../gauss4_m1/f3d_results.json ../gauss6_m1/f3e_results.json ../gauss8_m1/f3f_results.json ../gauss10_m1/f3g_results.json ../theory/f3h_teoria.json ../predicted_cases/f3i_results.json"
python3 make_figures.py $R figures
python3 make_tables.py $R > tables.txt
python3 check_formulas.py
python3 check_series.py ../theory
```

`veredicto_f3i.py` takes the directory of the rows of the predicted cases and the directory of the repaired reference of check A1; it reports check A1 both as frozen and as repaired.

## Verifying the frozen files

```
cd gauss4_m1
sha256sum -c ENMIENDA_f3d.sha256
grep -v -e ' relax_arb_f3d.py$' -e ' calc_f3d.py$' CONGELADO_f3d.sha256 | sha256sum -c
sed -n 's/  \(relax_arb_f3d\|calc_f3d\)\.py$/  descartado_rejilla_no_resonante\/\1_congelado.py/p' CONGELADO_f3d.sha256 | sha256sum -c
cd ../gauss6_m1 && sha256sum -c CONGELADO_f3e.sha256
cd ../gauss8_m1 && sha256sum -c CONGELADO_f3f.sha256
cd ../gauss10_m1 && sha256sum -c CONGELADO_f3g.sha256
cd ../theory && sha256sum -c CONGELADO_f3h.sha256
cd ../predicted_cases && sha256sum -c CONGELADO_f3i.sha256 && sha256sum -c CONGELADO_A1_f3i.sha256
```

The three commands for `gauss4_m1` check the amendment and the amended files, the files that the amendment left unchanged, and the frozen versions of the two files it changed. The theory (`theory/`, frozen at 2026-11-28T13:57:14Z) was fixed before the predicted cases (frozen at 2026-11-28T14:50:52Z), and its predictions for them are stated in `theory/predicciones_teoria_f3h.txt`.

## Repeating the computations

The drivers append one JSON line per job to the rows files and skip the jobs already present, so the included rows must be moved to another folder before a computation is repeated. Repeating a computation with python-flint 0.9.0 should reproduce the factors within the tolerances of the acceptance checks; the CPU times will differ.

| Directory | Command | Cost of the runs reported in the article |
|---|---|---|
| `defect_reference` | `NPROC=2 python3 calc_f3c.py pequenos` | about two minutes with two processes |
| `gauss4_m1` | `NPROC=2 ./run_f3d.sh > calc_f3d.log 2>&1` | 2 h 21 min with two processes |
| `gauss6_m1` | `NPROC=2 ./run_f3e.sh > calc_f3e.log 2>&1` | 1 h 36 min with two processes |
| `gauss8_m1` | `NPROC=40 ./run_f3f.sh > calc_f3f.log 2>&1` (Slurm: `job_f3f.sh`) | 10.4 CPU hours; the relaxations took 43 min with 40 processes |
| `gauss10_m1` | `NPROC=24 ./run_f3g.sh > calc_f3g.log 2>&1` (Slurm: `job_f3g.sh`) | 55 min with 24 processes |
| `predicted_cases` | `NPROC=16 ./run_f3i.sh > calc_f3i.log 2>&1` (Slurm: `job_f3i.sh`), then `NPROC=8 python3 calc_A1_f3i.py > calc_A1_f3i.log 2>&1` (Slurm: `job_A1_f3i.sh`) | 4 h 3 min with 16 processes (32.8 CPU hours), and 16 min with 8 processes |

The Slurm scripts assume the layout `$FSCRATCH/radiacion_temporal/<campaign>/{code,pylib,out}` of the Picasso supercomputer, with the codes of the campaign in `code` and python-flint installed in `pylib`; they need adapting on other clusters.

The rows `defect_reference/rows_f3c_relajacion.jsonl` come from the stage `relajacion` of `calc_f3c.py`, which builds its list of jobs from long-time simulations that are not part of this archive. Check A2 uses only the rows at the largest step of Gauss4, Gauss6 and Gauss8, where the relaxation in ball arithmetic must agree to $2\times10^{-4}$ with this independent implementation in extended double precision.

## Deviations from the frozen plans

Two deviations occurred, and both were fixed in writing, with hashes, before the computations they affect.

- Gauss4 (`gauss4_m1/enmienda_f3d.txt`). The first run failed check A1 because the projection on a resonant wavenumber that was not a wavenumber of the grid collected the tails of the fields at the edges of the box. The box was lengthened by less than $2\pi/|k_r|$ so that $k_r$ is a wavenumber of the grid, and all the computations of the campaign were repeated.
- Predicted cases (`predicted_cases/reparacion_A1_f3i.txt`). In two runs of the degenerate root of Gauss8, the independent reference of check A1, which iterated the stages in ball arithmetic, lost its accuracy through the growth of the radii. The reference of the 28 runs was recomputed with the iteration on midpoints used by the relaxation (`calc_A1_f3i.py`, `defecto_ref_f3i.py`). The repair does not affect the factor S.

The verdict scripts also evaluate hypotheses and descriptive fits of each campaign that the article does not use. The article reports the limits, the acceptance checks and the criteria fixed for the three predicted cases.

## License and citation

The codes and the text files are distributed under the MIT License (`LICENSE`). If you use them, please cite the article and this archive (`CITATION.cff`).

This work was supported by the Universidad de Málaga through project PRO-B4-2026-011 of the Plan Propio de Investigación, Transferencia y Divulgación Científica. The computations of `gauss8_m1`, `gauss10_m1` and `predicted_cases` used the computer resources of the Picasso Supercomputer of the SCBI (Supercomputing and Bioinformatics) center of the University of Malaga.
