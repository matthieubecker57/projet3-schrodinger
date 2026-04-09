#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convergence spatiale O4 — méthode de Richardson.
Compare ||ψ(Δy) − ψ(Δy/2)||₂ en sous-échantillonnant la grille fine.
Δt fixe et très petit pour tous les runs → erreur temporelle identique,
s'annule dans la différence.
"""

import numpy as np
from numba import njit, prange
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, time

# ============================================================
# Paramètres
# ============================================================
k0     = 0.2
sigma0 = 30.0
sigma_prob = sigma0 / np.sqrt(2)
tau    = sigma_prob**2
v_group = 2 * k0

T_phys = 100.0          # plus court pour que Δy=0.25 soit faisable
Ly     = 600.0

output_dir = "resultats_richardson_spatial"
os.makedirs(output_dir, exist_ok=True)

# Grilles à tester (chaque paire consécutive donne un point Richardson)
Dy_list = [ 2.0, 1.0, 0.5, 0.25, 0.125]

# Δt fixe : basé sur le plus fin Δy, avec un ratio confortable
# Δt = 0.5² / 16 = 0.015625  (assez petit pour que l'erreur temporelle
# soit négligeable vs l'erreur spatiale)
Dt_fixed = 0.5**2 / 16.0

# Domaine fixe (doit être multiple de TOUS les Δy)
# LCM de 4, 2, 1, 0.5 → multiple de 4
sigma_final = sigma_prob * np.sqrt(1 + (T_phys / tau)**2)
marge = 6 * sigma_final
x0_paq = marge + 6 * sigma_prob
x_final = x0_paq + v_group * T_phys
Lx_raw = x_final + marge
Lx = np.ceil(Lx_raw / 4.0) * 4.0  # multiple de 4
# Ly déjà multiple de 4

print(f"Domaine : Lx = {Lx}, Ly = {Ly}")
print(f"Δt fixe = {Dt_fixed}")
print(f"Nt = {int(T_phys / Dt_fixed)}")
print(f"Δy testés : {Dy_list}\n")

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
_p = np.zeros((10, 10), dtype=np.complex128); _p[5,5] = 1.0
_bm,_cm,_fm,_al,_be = penta_precompute(10, 0.01+0j, -0.16+0j, 1.3+0j, -0.16+0j, 0.01+0j)
_ = adi_step_o4(_p, 0.01+0j, 0.01+0j, 10, 10,
                _bm,_cm,_fm,_al,_be, _bm,_cm,_fm,_al,_be)
print(f"  JIT OK en {time.time()-t_jit:.1f}s\n")

# ============================================================
# Lancer toutes les simulations
# ============================================================
Nt = int(T_phys / Dt_fixed)
y0_paq = Ly / 2

psi_finals = {}

for Dy in Dy_list:
    Ni_x = int(Lx / Dy) - 1
    Ni_y = int(Ly / Dy) - 1
    xarr = np.linspace(Dy, Lx - Dy, Ni_x)
    yarr = np.linspace(Dy, Ly - Dy, Ni_y)

    # CI
    X, Y = np.meshgrid(xarr, yarr)
    psi0 = (np.exp(-0.5 * ((X - x0_paq)**2 + (Y - y0_paq)**2) / sigma0**2)
            * np.exp(1j * k0 * (X - x0_paq)))
    psi0 /= np.sqrt(np.sum(np.abs(psi0)**2) * Dy**2)

    # Coefficients ADI pour ce Δy avec Δt fixe
    rx = -Dt_fixed / (2j * Dy**2)
    sx = rx / 12.0
    sy = sx

    bm_x, cm_x, fm_x, al_x, be_x = penta_precompute(
        Ni_x, sx, -16.0*sx, 1.0+30.0*sx, -16.0*sx, sx)
    bm_y, cm_y, fm_y, al_y, be_y = penta_precompute(
        Ni_y, sy, -16.0*sy, 1.0+30.0*sy, -16.0*sy, sy)

    print(f"  Δy={Dy}, k₀Δy={k0*Dy:.3f}, grille {Ni_x}×{Ni_y}, Nt={Nt}")

    psi = psi0.copy()
    t_start = time.time()
    for t in range(Nt):
        if t % 5000 == 0 and t > 0:
            el = time.time() - t_start
            eta = el / t * (Nt - t)
            print(f"      {t}/{Nt} [{el:.0f}s / ETA {eta:.0f}s]", flush=True)
        psi = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                          bm_x, cm_x, fm_x, al_x, be_x,
                          bm_y, cm_y, fm_y, al_y, be_y)
    elapsed = time.time() - t_start
    psi_finals[Dy] = psi
    print(f"    → {elapsed:.0f}s\n")

# ============================================================
# Erreurs Richardson : ||ψ(Δy) − ψ(Δy/2)||₂
# On sous-échantillonne la grille fine (::2, ::2) pour
# comparer aux mêmes points physiques que la grille grossière.
# ============================================================
print(f"\n{'='*60}")
print("  ERREURS RICHARDSON SPATIALES")
print(f"{'='*60}")

dy_arr = []
err_arr = []

for i in range(len(Dy_list) - 1):
    Dy_coarse = Dy_list[i]
    Dy_fine   = Dy_list[i + 1]

    psi_c = psi_finals[Dy_coarse]
    psi_f = psi_finals[Dy_fine]

    # Sous-échantillonner la grille fine : ratio = Dy_coarse / Dy_fine
    # Grille grossière : points à Dy_c, 2*Dy_c, 3*Dy_c, ...
    # Grille fine :      points à Dy_f, 2*Dy_f, 3*Dy_f, ...
    # Le point Dy_c correspond à l'indice (ratio-1) de la grille fine
    # car Dy_c = ratio * Dy_f, et xarr_fine[ratio-1] = ratio * Dy_f = Dy_c
    ratio = int(Dy_coarse / Dy_fine)
    psi_f_sub = psi_f[ratio-1::ratio, ratio-1::ratio]

    # Vérifier dimensions
    ny_c, nx_c = psi_c.shape
    ny_f, nx_f = psi_f_sub.shape

    # Prendre la taille minimale commune (bord peut différer d'1 pt)
    ny = min(ny_c, ny_f)
    nx = min(nx_c, nx_f)

    diff = psi_c[:ny, :nx] - psi_f_sub[:ny, :nx]
    err_L2 = np.sqrt(np.sum(np.abs(diff)**2) * Dy_coarse**2)

    dy_arr.append(Dy_coarse)
    err_arr.append(err_L2)
    print(f"  ||ψ(Δy={Dy_coarse}) − ψ(Δy={Dy_fine})||₂ = {err_L2:.6e}"
          f"   [grilles {psi_c.shape} vs {psi_f_sub.shape}→{ny}×{nx}]")

dy_arr = np.array(dy_arr)
err_arr = np.array(err_arr)

# Fit log-log
log_dy = np.log(dy_arr)
log_err = np.log(err_arr)
p_err, log_A = np.polyfit(log_dy, log_err, 1)
A_err = np.exp(log_A)

print(f"\n  *** Pente p = {p_err:.3f}  (attendu : 4.0 pour O4) ***")

# Ratios successifs
if len(err_arr) >= 2:
    print("\n  Ratios successifs :")
    for i in range(len(err_arr) - 1):
        r = err_arr[i] / err_arr[i + 1]
        print(f"    err(Δy={dy_arr[i]}) / err(Δy={dy_arr[i+1]:.1f}) = {r:.2f}"
              f"   (attendu 2^p = {2**p_err:.1f} pour p={p_err:.2f})")

# ============================================================
# Figure
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
ax.loglog(dy_arr, err_arr, "bo", ms=10, label="Données simulées")

dy_fit = np.linspace(dy_arr.min() * 0.7, dy_arr.max() * 1.3, 100)
ax.loglog(dy_fit, A_err * dy_fit**p_err, "r--", lw=2,
          label=rf"Fit : $p = {p_err:.2f}$")

# Pentes de référence
ax.loglog(dy_fit, A_err * dy_arr[0]**p_err / dy_arr[0]**4 * dy_fit**4,
          "k:", lw=1, alpha=0.5, label=r"$\propto \Delta y^4$")
ax.loglog(dy_fit, A_err * dy_arr[0]**p_err / dy_arr[0]**2 * dy_fit**2,
          "k--", lw=1, alpha=0.5, label=r"$\propto \Delta y^2$")

ax.set_xlabel(r"$\Delta y$")
ax.set_ylabel(r"$\|\psi(\Delta y) - \psi(\Delta y/2)\|_2$")
ax.set_title(rf"Convergence Richardson spatiale — O4 CN-ADI, $\Delta t = {Dt_fixed}$")
ax.legend(fontsize=11)
ax.grid(True, which="both", alpha=0.4)

fig.tight_layout()
fig.savefig(os.path.join(output_dir, "richardson_spatial.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nFigure : richardson_spatial.png")

print("\n=== TERMINÉ ===")
