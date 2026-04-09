#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conservation de la norme — CN-ADI O4.
Montre que |1 - ||ψ||²| reste au niveau de la précision machine (~10⁻¹⁴).
Compare avec ε_machine × √Nt (marche aléatoire d'arrondis).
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

T_phys = 500.0
Ly     = 600.0

output_dir = "resultats_unitarite"
os.makedirs(output_dir, exist_ok=True)

# Trois cas pour montrer la robustesse
cases = [
    {"Dy": 2.0, "Dt_div": 2,  "label": "Δy=2, Δt=Δy²/2"},
    {"Dy": 1.0, "Dt_div": 4,  "label": "Δy=1, Δt=Δy²/4"},
    {"Dy": 0.5, "Dt_div": 2,  "label": "Δy=0.5, Δt=Δy²/2"},
]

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

@njit
def compute_norm(psi, Dy):
    s = 0.0
    for i in range(psi.shape[0]):
        for j in range(psi.shape[1]):
            s += psi[i, j].real**2 + psi[i, j].imag**2
    return s * Dy * Dy

# ============================================================
# JIT warmup
# ============================================================
print("Compilation Numba...", flush=True)
t_jit = time.time()
_p = np.zeros((10, 10), dtype=np.complex128); _p[5, 5] = 1.0
_bm, _cm, _fm, _al, _be = penta_precompute(10, 0.01+0j, -0.16+0j, 1.3+0j, -0.16+0j, 0.01+0j)
_ = adi_step_o4(_p, 0.01+0j, 0.01+0j, 10, 10,
                _bm, _cm, _fm, _al, _be, _bm, _cm, _fm, _al, _be)
_ = compute_norm(_p, 1.0)
print(f"  JIT OK en {time.time()-t_jit:.1f}s\n")

# ============================================================
# Simulations
# ============================================================
eps_machine = np.finfo(np.float64).eps  # ~2.2e-16

results = []

for case in cases:
    Dy = case["Dy"]
    Dt = Dy**2 / case["Dt_div"]
    Nt = int(T_phys / Dt)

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

    X, Y = np.meshgrid(xarr, yarr)
    psi0 = (np.exp(-0.5 * ((X - x0_paq)**2 + (Y - y0_paq)**2) / sigma0**2)
            * np.exp(1j * k0 * (X - x0_paq)))
    psi0 /= np.sqrt(np.sum(np.abs(psi0)**2) * Dy**2)

    rx = -Dt / (2j * Dy**2)
    sx = rx / 12.0
    sy = sx

    bm_x, cm_x, fm_x, al_x, be_x = penta_precompute(
        Ni_x, sx, -16.0*sx, 1.0+30.0*sx, -16.0*sx, sx)
    bm_y, cm_y, fm_y, al_y, be_y = penta_precompute(
        Ni_y, sy, -16.0*sy, 1.0+30.0*sy, -16.0*sy, sy)

    print(f"  {case['label']}, grille {Ni_x}×{Ni_y}, Nt={Nt}")

    psi = psi0.copy()
    norm_t = []
    norm_v = []
    N_grid = Ni_x * Ni_y

    t_start = time.time()
    for t in range(Nt):
        # Mesurer norme à chaque pas
        n = compute_norm(psi, Dy)
        norm_t.append(t * Dt)
        norm_v.append(n)

        if t % 2000 == 0 and t > 0:
            el = time.time() - t_start
            eta = el / t * (Nt - t)
            print(f"      {t}/{Nt} [{el:.0f}s / ETA {eta:.0f}s]", flush=True)

        psi = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                          bm_x, cm_x, fm_x, al_x, be_x,
                          bm_y, cm_y, fm_y, al_y, be_y)

    # Norme finale
    n_final = compute_norm(psi, Dy)
    norm_t.append(Nt * Dt)
    norm_v.append(n_final)

    elapsed = time.time() - t_start
    norm_t = np.array(norm_t)
    norm_v = np.array(norm_v)
    drift = np.abs(norm_v - 1.0)

    results.append({
        "case": case,
        "Nt": Nt, "N_grid": N_grid,
        "norm_t": norm_t, "drift": drift,
        "drift_final": abs(n_final - 1.0),
        "drift_max": np.max(drift),
        "elapsed": elapsed,
    })
    print(f"    → {elapsed:.0f}s, |1-N| final = {abs(n_final-1.0):.2e}, "
          f"max = {np.max(drift):.2e}\n")

# ============================================================
# Figure
# ============================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# --- Panneau 1 : |1-N| vs temps ---
for r in results:
    ax1.semilogy(r["norm_t"], r["drift"], lw=0.8,
                 label=r["case"]["label"])

# Ligne ε_machine
ax1.axhline(y=eps_machine, color="red", ls=":", lw=2,
            label=rf"$\epsilon_{{machine}}$ = {eps_machine:.1e}")

ax1.set_xlabel("Temps (unités code)")
ax1.set_ylabel("|1 − ||ψ||²|")
ax1.set_title("Conservation de la norme — CN-ADI O4")
ax1.legend(fontsize=10)
ax1.grid(True, which="both", alpha=0.3)
ax1.set_xlim(0, T_phys)

# --- Panneau 2 : |1-N| vs √Nt (vérifier marche aléatoire) ---
for r in results:
    Nt = r["Nt"]
    steps = np.arange(len(r["drift"]))
    ax2.loglog(steps + 1, r["drift"], lw=0.5, alpha=0.7,
               label=r["case"]["label"])

# Modèle théorique : drift ~ ε_machine × √N_grid × √Nt
# (chaque pas accumule ~ε × √N_grid d'erreur d'arrondi sur la norme)
for r in results:
    Nt = r["Nt"]
    N_grid = r["N_grid"]
    steps = np.arange(1, Nt + 2)
    model = eps_machine * np.sqrt(N_grid) * np.sqrt(steps)
    ax2.loglog(steps, model, "k--", lw=1, alpha=0.3)

# Légende pour le modèle (une seule fois)
ax2.loglog([], [], "k--", lw=1, label=r"$\epsilon \sqrt{N_{grid}} \sqrt{N_t}$")

ax2.set_xlabel("Nombre de pas")
ax2.set_ylabel("|1 − ||ψ||²|")
ax2.set_title("Dérive de norme vs nombre de pas (modèle marche aléatoire)")
ax2.legend(fontsize=10)
ax2.grid(True, which="both", alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(output_dir, "unitarite.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure : unitarite.png")

# ============================================================
# Tableau
# ============================================================
print(f"\n{'='*80}")
print("  CONSERVATION DE LA NORME — TABLEAU")
print(f"{'='*80}")
print(f"  ε_machine (float64) = {eps_machine:.2e}")
print(f"  {'Cas':>25} {'Nt':>8} {'N_grid':>10} "
      f"{'|1-N| final':>14} {'|1-N| max':>14} {'ratio/ε':>10}")
print(f"  {'─'*75}")
for r in results:
    ratio = r["drift_max"] / eps_machine
    print(f"  {r['case']['label']:>25} {r['Nt']:8d} {r['N_grid']:10d} "
          f"{r['drift_final']:14.2e} {r['drift_max']:14.2e} {ratio:10.0f}")
print(f"  {'─'*75}")
print(f"  Interprétation : la dérive est de l'ordre de")
print(f"  ε_machine × √N_grid × √Nt ≈ arrondi flottant cumulé (marche aléatoire).")
print(f"  Le schéma CN-ADI est unitaire à la précision machine.")
print(f"{'='*80}")

print("\n=== TERMINÉ ===")
