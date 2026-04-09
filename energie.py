#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conservation de l'énergie ⟨H⟩ = ⟨ψ|(-∇²/2)|ψ⟩ — CN-ADI O4.
Calcul via le laplacien discret O4.
Pour un paquet libre, ⟨H⟩ doit être constant.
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

output_dir = "resultats_energie"
os.makedirs(output_dir, exist_ok=True)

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

@njit
def compute_energy_o4(psi, Dy):
    """
    ⟨H⟩ = -1/2 ⟨ψ|∇²|ψ⟩ = -1/2 Σ conj(ψ) × (∇²ψ) × Δy²
    Laplacien O4 :
      ∇²ψ ≈ 1/(12 Δy²) [-ψ_{i-2} + 16ψ_{i-1} - 30ψ_i + 16ψ_{i+1} - ψ_{i+2}]
    en x et y séparément.
    """
    Ni_y = psi.shape[0]
    Ni_x = psi.shape[1]
    h2 = Dy * Dy
    c = 1.0 / (12.0 * h2)

    energy = 0.0
    for i in range(Ni_y):
        for j in range(Ni_x):
            # Laplacien O4 en x (direction j)
            lap_x = -30.0 * psi[i, j]
            if j >= 1:      lap_x += 16.0 * psi[i, j - 1]
            if j >= 2:      lap_x -= psi[i, j - 2]
            if j <= Ni_x-2: lap_x += 16.0 * psi[i, j + 1]
            if j <= Ni_x-3: lap_x -= psi[i, j + 2]
            lap_x *= c

            # Laplacien O4 en y (direction i)
            lap_y = -30.0 * psi[i, j]
            if i >= 1:      lap_y += 16.0 * psi[i - 1, j]
            if i >= 2:      lap_y -= psi[i - 2, j]
            if i <= Ni_y-2: lap_y += 16.0 * psi[i + 1, j]
            if i <= Ni_y-3: lap_y -= psi[i + 2, j]
            lap_y *= c

            # ⟨ψ|H|ψ⟩ = -1/2 ⟨ψ|∇²ψ⟩
            lap = lap_x + lap_y
            psi_conj = psi[i, j].real - 1j * psi[i, j].imag
            energy += (psi_conj * lap).real

    # H = -∇²/2, donc ⟨H⟩ = -1/2 × Σ conj(ψ) ∇²ψ Δy²
    return -0.5 * energy * h2

# ============================================================
# Valeur théorique de ⟨H⟩
# ============================================================
# Paquet gaussien : ψ = exp(ik₀x) × exp(-r²/2σ₀²) / normalisation
# ⟨H⟩ = ⟨p²⟩/2 = (⟨p_x²⟩ + ⟨p_y²⟩)/2
# ⟨p_x²⟩ = k₀² + 1/(2σ₀²)   (dispersion + mouvement)
# ⟨p_y²⟩ = 1/(2σ₀²)           (dispersion seulement)
# ⟨H⟩ = k₀²/2 + 1/(2σ₀²)

E_theo = k0**2 / 2.0 + 1.0 / (2.0 * sigma0**2)
print(f"⟨H⟩ théorique = k₀²/2 + 1/(2σ₀²) = {E_theo:.10f}")
print(f"  k₀²/2   = {k0**2/2:.10f}")
print(f"  1/(2σ₀²) = {1/(2*sigma0**2):.10f}\n")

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
_ = compute_energy_o4(_p, 1.0)
print(f"  JIT OK en {time.time()-t_jit:.1f}s\n")

# ============================================================
# Simulations
# ============================================================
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

    # Énergie initiale
    E0 = compute_energy_o4(psi0, Dy)
    print(f"    ⟨H⟩₀ numérique = {E0:.10f}  (théo = {E_theo:.10f}, "
          f"err = {abs(E0-E_theo)/E_theo*100:.4f}%)")

    psi = psi0.copy()
    energy_t = [0.0]
    energy_v = [E0]

    # Sous-échantillonner les mesures d'énergie (coûteux)
    measure_every = max(1, Nt // 500)

    t_start = time.time()
    for t in range(1, Nt + 1):
        psi = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                          bm_x, cm_x, fm_x, al_x, be_x,
                          bm_y, cm_y, fm_y, al_y, be_y)

        if t % measure_every == 0:
            E = compute_energy_o4(psi, Dy)
            energy_t.append(t * Dt)
            energy_v.append(E)

        if t % 2000 == 0:
            el = time.time() - t_start
            eta = el / t * (Nt - t)
            print(f"      {t}/{Nt} [{el:.0f}s / ETA {eta:.0f}s]", flush=True)

    elapsed = time.time() - t_start
    energy_t = np.array(energy_t)
    energy_v = np.array(energy_v)

    E_final = energy_v[-1]
    drift_abs = np.abs(energy_v - E0)
    drift_rel = np.abs(energy_v - E0) / abs(E0)

    results.append({
        "case": case,
        "Nt": Nt,
        "E0": E0,
        "E_final": E_final,
        "energy_t": energy_t,
        "energy_v": energy_v,
        "drift_abs": drift_abs,
        "drift_rel": drift_rel,
        "elapsed": elapsed,
    })
    print(f"    → {elapsed:.0f}s, ⟨H⟩ final = {E_final:.10f}, "
          f"dérive relative = {abs(E_final-E0)/abs(E0):.2e}\n")

# ============================================================
# Figures
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# --- Panneau 1 : ⟨H⟩(t) ---
ax = axes[0, 0]
for r in results:
    ax.plot(r["energy_t"], r["energy_v"], lw=0.8, label=r["case"]["label"])
ax.axhline(y=E_theo, color="red", ls=":", lw=2, label=f"⟨H⟩ théo = {E_theo:.6f}")
ax.set_xlabel("Temps")
ax.set_ylabel("⟨H⟩")
ax.set_title("Énergie ⟨H⟩(t)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# --- Panneau 2 : ⟨H⟩(t) zoom relatif ---
ax = axes[0, 1]
for r in results:
    rel = (r["energy_v"] - r["E0"]) / abs(r["E0"])
    ax.plot(r["energy_t"], rel, lw=0.8, label=r["case"]["label"])
ax.axhline(y=0, color="gray", ls="-", lw=0.5)
ax.set_xlabel("Temps")
ax.set_ylabel("(⟨H⟩ − ⟨H⟩₀) / |⟨H⟩₀|")
ax.set_title("Dérive relative de ⟨H⟩")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# --- Panneau 3 : |⟨H⟩ − ⟨H⟩₀| vs temps (log) ---
ax = axes[1, 0]
for r in results:
    ax.semilogy(r["energy_t"], r["drift_abs"], lw=0.8, label=r["case"]["label"])
ax.set_xlabel("Temps")
ax.set_ylabel("|⟨H⟩(t) − ⟨H⟩₀|")
ax.set_title("Dérive absolue de ⟨H⟩")
ax.legend(fontsize=9)
ax.grid(True, which="both", alpha=0.3)

# --- Panneau 4 : ⟨H⟩₀ vs théorie pour chaque Δy ---
ax = axes[1, 1]
dy_vals = [c["Dy"] for c in cases]
E0_vals = [r["E0"] for r in results]
E0_err  = [abs(r["E0"] - E_theo) / E_theo * 100 for r in results]
ax.bar(range(len(cases)), E0_err, tick_label=[c["label"] for c in cases],
       color=["C0", "C1", "C2"])
ax.set_ylabel("Erreur ⟨H⟩₀ vs théorie (%)")
ax.set_title("Erreur initiale (discrétisation spatiale)")
ax.grid(alpha=0.3)

fig.suptitle("Conservation de l'énergie ⟨H⟩ = −½⟨ψ|∇²|ψ⟩ — CN-ADI O4",
             fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(output_dir, "energie.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure : energie.png")

# ============================================================
# Tableau
# ============================================================
print(f"\n{'='*85}")
print(f"  CONSERVATION DE ⟨H⟩ — TABLEAU")
print(f"{'='*85}")
print(f"  ⟨H⟩ théorique (continu) = {E_theo:.10f}")
print(f"  {'Cas':>25} {'⟨H⟩₀':>14} {'Err₀ (%)':>10} "
      f"{'⟨H⟩_final':>14} {'Dérive rel':>12}")
print(f"  {'─'*80}")
for r in results:
    err0 = abs(r["E0"] - E_theo) / E_theo * 100
    drift = abs(r["E_final"] - r["E0"]) / abs(r["E0"])
    print(f"  {r['case']['label']:>25} {r['E0']:14.10f} {err0:10.4f} "
          f"{r['E_final']:14.10f} {drift:12.2e}")
print(f"  {'─'*80}")
print(f"  Note : l'erreur initiale ⟨H⟩₀ vs théorie reflète la discrétisation")
print(f"  spatiale (le stencil O4 modifie ω(k) → ⟨H⟩ légèrement différent).")
print(f"  La dérive temporelle (⟨H⟩_final − ⟨H⟩₀) mesure la conservation")
print(f"  par le schéma CN-ADI, indépendamment de l'erreur spatiale.")
print(f"{'='*85}")

print("\n=== TERMINÉ ===")
