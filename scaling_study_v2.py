#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scaling computationnel du solveur O4 CN-ADI.
Avec cooldown, 3 répétitions (médiane), ordre mélangé.
"""

import numpy as np
from numba import njit, prange
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, time, random

# ============================================================
# Solveurs Numba O4
# ============================================================

@njit
def penta_precompute(n, e_val, a_val, b_val, c_val, f_val):
    b_mod = np.empty(n, dtype=np.complex128)
    c_mod = np.empty(n, dtype=np.complex128)
    f_mod = np.empty(n, dtype=np.complex128)
    alpha = np.zeros(n, dtype=np.complex128)
    beta  = np.zeros(n, dtype=np.complex128)
    b_mod[0] = b_val
    c_mod[0] = c_val
    f_mod[0] = f_val if n > 2 else 0.0 + 0j
    if n > 1:
        beta[1]  = a_val / b_mod[0]
        b_mod[1] = b_val - beta[1] * c_mod[0]
        c_mod[1] = c_val - beta[1] * f_mod[0]
        f_mod[1] = f_val if n > 3 else 0.0 + 0j
    for i in range(2, n):
        e_i = e_val
        c_i = c_val if i <= n - 2 else 0.0 + 0j
        f_i = f_val if i <= n - 3 else 0.0 + 0j
        alpha[i] = e_i / b_mod[i - 2]
        a_temp   = a_val - alpha[i] * c_mod[i - 2]
        b_temp   = b_val - alpha[i] * f_mod[i - 2]
        beta[i]  = a_temp / b_mod[i - 1]
        b_mod[i] = b_temp - beta[i] * c_mod[i - 1]
        c_mod[i] = c_i    - beta[i] * f_mod[i - 1]
        f_mod[i] = f_i
    return b_mod, c_mod, f_mod, alpha, beta

@njit
def penta_solve(n, alpha, beta, b_mod, c_mod, f_mod, rhs):
    d = rhs.copy()
    if n > 1:
        d[1] -= beta[1] * d[0]
    for i in range(2, n):
        d[i] -= alpha[i] * d[i - 2]
        d[i] -= beta[i]  * d[i - 1]
    x = np.empty(n, dtype=np.complex128)
    x[n - 1] = d[n - 1] / b_mod[n - 1]
    if n > 1:
        x[n - 2] = (d[n - 2] - c_mod[n - 2] * x[n - 1]) / b_mod[n - 2]
    for i in range(n - 3, -1, -1):
        x[i] = (d[i] - c_mod[i] * x[i + 1] - f_mod[i] * x[i + 2]) / b_mod[i]
    return x

@njit(parallel=True)
def adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                bm_x, cm_x, fm_x, alpha_x, beta_x,
                bm_y, cm_y, fm_y, alpha_y, beta_y):
    psi_star = np.empty((Ni_y, Ni_x), dtype=np.complex128)
    psi_new  = np.empty((Ni_y, Ni_x), dtype=np.complex128)
    diag_y = 1.0 - 30.0 * sy
    diag_x = 1.0 - 30.0 * sx
    c16y = 16.0 * sy
    c16x = 16.0 * sx
    for i in prange(Ni_y):
        rhs = np.empty(Ni_x, dtype=np.complex128)
        for j in range(Ni_x):
            val = diag_y * psi[i, j]
            if i >= 1:      val += c16y * psi[i - 1, j]
            if i >= 2:      val -= sy   * psi[i - 2, j]
            if i <= Ni_y-2: val += c16y * psi[i + 1, j]
            if i <= Ni_y-3: val -= sy   * psi[i + 2, j]
            rhs[j] = val
        row = penta_solve(Ni_x, alpha_x, beta_x, bm_x, cm_x, fm_x, rhs)
        for j in range(Ni_x):
            psi_star[i, j] = row[j]
    for j in prange(Ni_x):
        rhs2 = np.empty(Ni_y, dtype=np.complex128)
        for i in range(Ni_y):
            val = diag_x * psi_star[i, j]
            if j >= 1:      val += c16x * psi_star[i, j - 1]
            if j >= 2:      val -= sx   * psi_star[i, j - 2]
            if j <= Ni_x-2: val += c16x * psi_star[i, j + 1]
            if j <= Ni_x-3: val -= sx   * psi_star[i, j + 2]
            rhs2[i] = val
        col = penta_solve(Ni_y, alpha_y, beta_y, bm_y, cm_y, fm_y, rhs2)
        for i in range(Ni_y):
            psi_new[i, j] = col[i]
    return psi_new

# ============================================================
# JIT warmup
# ============================================================
print("Compilation Numba...", flush=True)
t_jit = time.time()
_p = np.zeros((10, 10), dtype=np.complex128); _p[5, 5] = 1.0
_bm, _cm, _fm, _al, _be = penta_precompute(10, 0.01+0j, -0.16+0j, 1.3+0j, -0.16+0j, 0.01+0j)
_ = adi_step_o4(_p, 0.01+0j, 0.01+0j, 10, 10,
                _bm, _cm, _fm, _al, _be, _bm, _cm, _fm, _al, _be)
print(f"  JIT OK en {time.time()-t_jit:.1f}s\n")

output_dir = "resultats_scaling"
os.makedirs(output_dir, exist_ok=True)

COOLDOWN = 5       # secondes entre chaque run
N_REPEATS = 3      # prendre la médiane

# ============================================================
# Helpers
# ============================================================
def setup_grid(Ni_x, Ni_y, Dy, Dt):
    rx = -Dt / (2j * Dy**2)
    sx = rx / 12.0
    sy = sx
    psi = np.random.randn(Ni_y, Ni_x) + 1j * np.random.randn(Ni_y, Ni_x)
    psi /= np.sqrt(np.sum(np.abs(psi)**2) * Dy**2)
    bm_x, cm_x, fm_x, al_x, be_x = penta_precompute(
        Ni_x, sx, -16.0*sx, 1.0+30.0*sx, -16.0*sx, sx)
    bm_y, cm_y, fm_y, al_y, be_y = penta_precompute(
        Ni_y, sy, -16.0*sy, 1.0+30.0*sy, -16.0*sy, sy)
    return psi, sx, sy, bm_x, cm_x, fm_x, al_x, be_x, bm_y, cm_y, fm_y, al_y, be_y

def run_steps(Nt, psi, sx, sy, Ni_y, Ni_x,
              bm_x, cm_x, fm_x, al_x, be_x,
              bm_y, cm_y, fm_y, al_y, be_y):
    t0 = time.time()
    for _ in range(Nt):
        psi = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                          bm_x, cm_x, fm_x, al_x, be_x,
                          bm_y, cm_y, fm_y, al_y, be_y)
    return time.time() - t0

def measure_median(Nt, psi, sx, sy, Ni_y, Ni_x,
                   bm_x, cm_x, fm_x, al_x, be_x,
                   bm_y, cm_y, fm_y, al_y, be_y):
    """Répète N_REPEATS fois avec cooldown, retourne la médiane."""
    times = []
    for r in range(N_REPEATS):
        time.sleep(COOLDOWN)
        t = run_steps(Nt, psi.copy(), sx, sy, Ni_y, Ni_x,
                      bm_x, cm_x, fm_x, al_x, be_x,
                      bm_y, cm_y, fm_y, al_y, be_y)
        times.append(t)
    return np.median(times), times

# ============================================================
# TEST 1 : Temps vs Nt (grille fixée)
# ============================================================
print("=" * 60)
print("  TEST 1 : Temps vs Nt (grille fixée 500×500)")
print("  3 répétitions par point, cooldown 5s entre chaque")
print("=" * 60)

Ni_fix = 500
Dy_fix = 1.0
Dt_fix = 0.25
Nt_list = [100, 200, 500, 1000, 2000, 4000]

psi_base, sx, sy, bm_x, cm_x, fm_x, al_x, be_x, bm_y, cm_y, fm_y, al_y, be_y = \
    setup_grid(Ni_fix, Ni_fix, Dy_fix, Dt_fix)

# Warmup
_ = run_steps(5, psi_base.copy(), sx, sy, Ni_fix, Ni_fix,
              bm_x, cm_x, fm_x, al_x, be_x,
              bm_y, cm_y, fm_y, al_y, be_y)

# Mélanger l'ordre des runs
run_order_1 = list(range(len(Nt_list)))
random.shuffle(run_order_1)

times_vs_nt = [0.0] * len(Nt_list)
all_times_1 = [None] * len(Nt_list)

for idx in run_order_1:
    Nt = Nt_list[idx]
    med, raw = measure_median(Nt, psi_base, sx, sy, Ni_fix, Ni_fix,
                               bm_x, cm_x, fm_x, al_x, be_x,
                               bm_y, cm_y, fm_y, al_y, be_y)
    times_vs_nt[idx] = med
    all_times_1[idx] = raw
    print(f"  Nt = {Nt:5d} → médiane {med:.3f}s  (runs: {[f'{t:.3f}' for t in raw]})")

Nt_arr = np.array(Nt_list, dtype=float)
t_nt_arr = np.array(times_vs_nt)

p_nt, log_A_nt = np.polyfit(np.log(Nt_arr), np.log(t_nt_arr), 1)
print(f"\n  Pente log-log : {p_nt:.3f} (attendu : 1.0)\n")

# ============================================================
# TEST 2 : Temps vs N_grille (Nt fixé)
# ============================================================
print("=" * 60)
print("  TEST 2 : Temps vs N_grille (Nt = 200 fixé)")
print("  3 répétitions par point, cooldown 5s entre chaque")
print("=" * 60)

Nt_fix = 200
Ni_list = [400, 600, 800, 1000, 1200, 1500]

run_order_2 = list(range(len(Ni_list)))
random.shuffle(run_order_2)

times_vs_n = [0.0] * len(Ni_list)
all_times_2 = [None] * len(Ni_list)
ngrid_arr = [0] * len(Ni_list)

for idx in run_order_2:
    Ni = Ni_list[idx]
    psi, sx2, sy2, bm_x2, cm_x2, fm_x2, al_x2, be_x2, bm_y2, cm_y2, fm_y2, al_y2, be_y2 = \
        setup_grid(Ni, Ni, Dy_fix, Dt_fix)

    # Warmup pour cette taille
    _ = run_steps(2, psi.copy(), sx2, sy2, Ni, Ni,
                  bm_x2, cm_x2, fm_x2, al_x2, be_x2,
                  bm_y2, cm_y2, fm_y2, al_y2, be_y2)

    med, raw = measure_median(Nt_fix, psi, sx2, sy2, Ni, Ni,
                               bm_x2, cm_x2, fm_x2, al_x2, be_x2,
                               bm_y2, cm_y2, fm_y2, al_y2, be_y2)
    N_total = Ni * Ni
    ngrid_arr[idx] = N_total
    times_vs_n[idx] = med
    all_times_2[idx] = raw
    print(f"  N = {Ni:5d}×{Ni} = {N_total:>8d} → médiane {med:.3f}s  "
          f"(runs: {[f'{t:.3f}' for t in raw]})")

ngrid_arr = np.array(ngrid_arr, dtype=float)
t_n_arr = np.array(times_vs_n)

p_n, log_A_n = np.polyfit(np.log(ngrid_arr), np.log(t_n_arr), 1)
print(f"\n  Pente log-log : {p_n:.3f} (attendu : 1.0)\n")

# ============================================================
# Figures
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# --- Temps vs Nt ---
ax1.loglog(Nt_arr, t_nt_arr, "bo-", ms=8, label="Mesuré (médiane)")
# Barres d'erreur (min-max)
for i, Nt in enumerate(Nt_list):
    raw = all_times_1[i]
    ax1.plot([Nt, Nt], [min(raw), max(raw)], "b-", lw=1, alpha=0.4)
fit_nt = np.exp(log_A_nt) * Nt_arr**p_nt
ax1.loglog(Nt_arr, fit_nt, "r--", lw=2, label=rf"Fit : pente = {p_nt:.2f}")
ax1.set_xlabel("Nombre de pas $N_t$")
ax1.set_ylabel("Temps (s)")
ax1.set_title(f"Temps vs $N_t$ (grille fixée {Ni_fix}×{Ni_fix})")
ax1.legend()
ax1.grid(True, which="both", alpha=0.3)

# --- Temps vs N_grille ---
# Trier pour le plot
sort_idx = np.argsort(ngrid_arr)
ax2.loglog(ngrid_arr[sort_idx], t_n_arr[sort_idx], "bo-", ms=8,
           label="Mesuré (médiane)")
for i in range(len(Ni_list)):
    raw = all_times_2[i]
    ax2.plot([ngrid_arr[i], ngrid_arr[i]], [min(raw), max(raw)],
             "b-", lw=1, alpha=0.4)
fit_n = np.exp(log_A_n) * ngrid_arr[sort_idx]**p_n
ax2.loglog(ngrid_arr[sort_idx], fit_n, "r--", lw=2,
           label=rf"Fit : pente = {p_n:.2f}")
ax2.set_xlabel("Taille de grille $N_x \\times N_y$")
ax2.set_ylabel("Temps (s)")
ax2.set_title(f"Temps vs taille de grille ($N_t$ = {Nt_fix} fixé)")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

fig.suptitle("Scaling computationnel — O4 CN-ADI (médiane de 3 runs)",
             fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(output_dir, "scaling.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Figure : scaling.png")

# ============================================================
# Tableau
# ============================================================
print(f"\n{'='*60}")
print("  TABLEAU RÉCAPITULATIF")
print(f"{'='*60}")
print(f"\n  Test 1 — Temps vs Nt (grille {Ni_fix}×{Ni_fix})")
print(f"  {'Nt':>6} {'Médiane (s)':>12} {'t/Nt (ms)':>10} {'Min':>8} {'Max':>8}")
for i, Nt in enumerate(Nt_list):
    raw = all_times_1[i]
    print(f"  {Nt:6d} {t_nt_arr[i]:12.3f} {t_nt_arr[i]/Nt*1000:10.3f} "
          f"{min(raw):8.3f} {max(raw):8.3f}")
print(f"  Pente : {p_nt:.3f}")

print(f"\n  Test 2 — Temps vs N_grille (Nt = {Nt_fix})")
print(f"  {'Ni':>6} {'N_total':>10} {'Médiane (s)':>12} {'t/N (μs)':>10} "
      f"{'Min':>8} {'Max':>8}")
for i, Ni in enumerate(Ni_list):
    N = Ni * Ni
    raw = all_times_2[i]
    print(f"  {Ni:6d} {N:10d} {t_n_arr[i]:12.3f} {t_n_arr[i]/N*1e6:10.3f} "
          f"{min(raw):8.3f} {max(raw):8.3f}")
print(f"  Pente : {p_n:.3f}")

print(f"\n{'='*60}")
print("=== TERMINÉ ===")
