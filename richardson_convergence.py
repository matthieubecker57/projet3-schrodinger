#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convergence temporelle CN-ADI O4 — méthode de Richardson.
Compare ||ψ(Δt) − ψ(Δt/2)||₂ pour Δt = Δy²/k, k = 2,4,8,16,32,64,128.
Même grille spatiale → l'erreur spatiale s'annule dans la différence.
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
k0     = 0.86
sigma0 = 30.0
sigma_prob = sigma0 / np.sqrt(2)
tau    = sigma_prob**2
v_group = 2 * k0

T_phys = 100
Ly     = 600.0

output_dir = "resultats_richardson"
os.makedirs(output_dir, exist_ok=True)

# Runs : (Δy, liste de diviseurs k avec Δt = Δy²/k)
runs_spec = {
    2.0: [32, 64, 128, 256, 512, 1024],
}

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
_ = adi_step_o4(_p, 0.01+0j, 0.01+0j, 10, 10, _bm,_cm,_fm,_al,_be, _bm,_cm,_fm,_al,_be)
print(f"  JIT OK en {time.time()-t_jit:.1f}s\n")

# ============================================================
# Run une simulation et retourner ψ(T)
# ============================================================
def run_sim(Dy, Dt, Ni_x, Ni_y, xarr, yarr, psi0,
            bm_x, cm_x, fm_x, al_x, be_x,
            bm_y, cm_y, fm_y, al_y, be_y):
    Nt = int(T_phys / Dt)
    rx = -Dt / (2j * Dy**2)
    sx = rx / 12.0
    sy = sx

    # Recalculer les matrices pour ce Dt
    bm_x, cm_x, fm_x, al_x, be_x = penta_precompute(
        Ni_x, sx, -16.0*sx, 1.0+30.0*sx, -16.0*sx, sx)
    bm_y, cm_y, fm_y, al_y, be_y = penta_precompute(
        Ni_y, sy, -16.0*sy, 1.0+30.0*sy, -16.0*sy, sy)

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
    return psi, elapsed

# ============================================================
# Boucle principale
# ============================================================

richardson_data = {}  # stocke (dt_arr, err_arr, pente) par Δy

for Dy in [2.0, 1.0, 0.5]:
    k_list = runs_spec[Dy]

    # Domaine (identique pour tous les Dt à ce Δy)
    sigma_final = sigma_prob * np.sqrt(1 + (T_phys / tau)**2)
    marge = 6 * sigma_final
    x0_paq = marge + 6 * sigma_prob
    x_final = x0_paq + v_group * T_phys
    Lx = np.ceil((x_final + marge) / Dy) * Dy

    Ni_x = int(Lx / Dy) - 1
    Ni_y = int(Ly / Dy) - 1
    xarr = np.linspace(Dy, Lx - Dy, Ni_x)
    yarr = np.linspace(Dy, Ly - Dy, Ni_y)
    y0_paq = Ly / 2

    # CI (même pour tous les runs à ce Δy)
    X, Y = np.meshgrid(xarr, yarr)
    psi0 = (np.exp(-0.5 * ((X - x0_paq)**2 + (Y - y0_paq)**2) / sigma0**2)
            * np.exp(1j * k0 * (X - x0_paq)))
    psi0 /= np.sqrt(np.sum(np.abs(psi0)**2) * Dy**2)

    # Dummy precompute (sera recalculé dans run_sim)
    _sx = 0.01 + 0j
    bm_x, cm_x, fm_x, al_x, be_x = penta_precompute(
        Ni_x, _sx, -16.0*_sx, 1.0+30.0*_sx, -16.0*_sx, _sx)
    bm_y, cm_y, fm_y, al_y, be_y = penta_precompute(
        Ni_y, _sx, -16.0*_sx, 1.0+30.0*_sx, -16.0*_sx, _sx)

    # Lancer tous les runs
    psi_finals = {}
    for k_div in k_list:
        Dt = Dy**2 / k_div
        Nt = int(T_phys / Dt)
        print(f"  Δy={Dy}, Δt=Δy²/{k_div}={Dt:.6f}, Nt={Nt}, "
              f"grille {Ni_x}×{Ni_y}")
        psi_f, elapsed = run_sim(Dy, Dt, Ni_x, Ni_y, xarr, yarr, psi0,
                                  bm_x, cm_x, fm_x, al_x, be_x,
                                  bm_y, cm_y, fm_y, al_y, be_y)
        psi_finals[k_div] = psi_f
        print(f"    → {elapsed:.0f}s")

    # Erreurs Richardson : ||ψ(Δt) − ψ(Δt/2)||
    dt_arr = []
    err_arr = []
    for i in range(len(k_list) - 1):
        k_coarse = k_list[i]
        k_fine   = k_list[i + 1]
        Dt_coarse = Dy**2 / k_coarse
        diff = psi_finals[k_coarse] - psi_finals[k_fine]
        err_L2 = np.sqrt(np.sum(np.abs(diff)**2) * Dy**2)
        dt_arr.append(Dt_coarse)
        err_arr.append(err_L2)
        print(f"    ||ψ(Δy²/{k_coarse}) − ψ(Δy²/{k_fine})||₂ = {err_L2:.6e}")

    dt_arr = np.array(dt_arr)
    err_arr = np.array(err_arr)

    # Fit log-log
    log_dt = np.log(dt_arr)
    log_err = np.log(err_arr)
    p_err, log_A = np.polyfit(log_dt, log_err, 1)
    A_err = np.exp(log_A)

    print(f"\n  *** Δy={Dy} : pente p = {p_err:.3f} (attendu : 2.0) ***\n")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(dt_arr, err_arr, "bo", ms=8, label="Données simulées")

    dt_fit = np.linspace(dt_arr.min() * 0.8, dt_arr.max() * 1.2, 100)
    ax.loglog(dt_fit, A_err * dt_fit**p_err, "r--", lw=2,
              label=rf"Fit : $p = {p_err:.2f}$")

    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"$\|\psi(\Delta t) - \psi(\Delta t/2)\|_2$")
    ax.set_title(rf"Convergence Richardson — $\Delta y = {Dy}$, O4 CN-ADI")
    ax.legend(fontsize=12)
    ax.grid(True, which="both", alpha=0.4)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"richardson_dy{Dy}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure : richardson_dy{Dy}.png\n")

    richardson_data[Dy] = (dt_arr, err_arr, p_err)

# ============================================================
# Figure combinée
# ============================================================
fig, ax = plt.subplots(figsize=(9, 6))

for Dy in [2.0, 1.0, 0.5]:
    dt_arr, err_arr, p_err = richardson_data[Dy]
    ax.loglog(dt_arr, err_arr, "o-", label=rf"$\Delta y = {Dy}$, $p={p_err:.2f}$")

# Pente de référence Δt²
dt_ref = np.array([dt_arr.min() * 0.5, dt_arr.max() * 1.5])
ax.loglog(dt_ref, 0.5 * err_arr[-1] / dt_arr[-1]**2 * dt_ref**2,
          "k--", lw=1, label=r"$\propto \Delta t^2$")

ax.set_xlabel(r"$\Delta t$")
ax.set_ylabel(r"$\|\psi(\Delta t) - \psi(\Delta t/2)\|_2$")
ax.set_title("Convergence Richardson — CN-ADI O4, tous Δy")
ax.legend()
ax.grid(True, which="both", alpha=0.4)
fig.tight_layout()
fig.savefig(os.path.join(output_dir, "richardson_combined.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure : richardson_combined.png")

print("=== TERMINÉ ===")
