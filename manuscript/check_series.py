"""Growth of the coefficients of the degenerate series and decay of the terms of Lambda_p (seconds).
Usage: python3 check_series.py <directory with teoria_f3h.py>"""
import sys
sys.path.insert(0, sys.argv[1])
import mpmath as mp
import teoria_f3h as T
mp.mp.dps = 60
J = 1200
p, q = T.degenerate_coeffs(J)
a = [p[j] - q[j] for j in range(J)]          # g_j + h_j in the notation of the article
I = mp.mpc(0, 1)
print("j, a_j (-i)^j / (j-1)!, ratio |a_{j+1}/a_j|/j")
for j in (10, 20, 50, 100, 200, 400, 800, 1100):
    r = (a[j] * (-I) ** j) / mp.factorial(j - 1)
    print(j, mp.nstr(r.real, 8), mp.nstr(r.imag, 3), mp.nstr(abs(a[j + 1] / a[j]) / j, 8))
for pord in (4, 6):
    print("pole order", pord, ": term_j * j^pord and term_j * j^(pord-1) ...")
    for j in (50, 100, 200, 400, 800, 1100):
        w = mp.factorial(pord - 1) / mp.factorial(pord - 1 + j)
        t = (a[j] * (-I) ** j * w).real
        print("   ", j, mp.nstr(t, 6), mp.nstr(t * mp.mpf(j) ** pord, 8), mp.nstr(t * mp.mpf(j) ** (pord + 1), 8))
