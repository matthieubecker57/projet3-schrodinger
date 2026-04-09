#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparaison de la dispersion numérique : stencil O2 vs O4, Δ = 2, 1, 0.5 nm.
Même durée physique (T = 1000 unités code) pour tous les cas.
Pas de GIF — seulement les fits gaussiens, graphiques et tableau d'erreurs.
"""

import numpy as np
from numba import njit, prange
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, time

# =============================================================================
# Paramètres communs
# =============================================================================

k0     = 0.86
sigma0 = 30.0
lam    = 2 * np.pi / k0

T_phys = 500.0          # durée physique en unités code (fixée pour tous)
Ly     = 600.0

# Δ à tester
Dy_list = [2.0, 1.0, 0.5]

# Fréquence des fits (en unités de temps code)
fit_dt = 5.0              # un fit toutes les ~5 unités de temps

output_dir = "resultats_comparaison"
os.makedirs(output_dir, exist_ok=True)

# =============================================================================
# Fonctions Numba — solveurs et pas ADI
# =============================================================================

# ---------- Tridiagonal (ordre 2) ----------

@njit
def thomas_precompute(n, a, b, c):
    cp = np.empty(n, dtype=np.complex128)
    inv_d = np.empty(n, dtype=np.complex128)
    cp[0] = c / b
    inv_d[0] = 1.0 / b
    for i in range(1, n):
        d = b - a * cp[i - 1]
        cp[i] = c / d
        inv_d[i] = 1.0 / d
    return cp, inv_d

@njit
def thomas_solve(n, a, cp, inv_d, rhs):
    dp = np.empty(n, dtype=np.complex128)
    dp[0] = rhs[0] * inv_d[0]
    for i in range(1, n):
        dp[i] = (rhs[i] - a * dp[i - 1]) * inv_d[i]
    x = np.empty(n, dtype=np.complex128)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x

@njit(parallel=True)
def adi_step_o2(psi, rx, ry, Ni_y, Ni_x, cp_x, inv_x, a_x, cp_y, inv_y, a_y):
    psi_star = np.empty((Ni_y, Ni_x), dtype=np.complex128)
    psi_new  = np.empty((Ni_y, Ni_x), dtype=np.complex128)
    diag_y = 1.0 - 2.0 * ry
    diag_x = 1.0 - 2.0 * rx
    for i in prange(Ni_y):
        rhs = np.empty(Ni_x, dtype=np.complex128)
        for j in range(Ni_x):
            val = diag_y * psi[i, j]
            if i > 0:        val += ry * psi[i - 1, j]
            if i < Ni_y - 1: val += ry * psi[i + 1, j]
            rhs[j] = val
        row = thomas_solve(Ni_x, a_x, cp_x, inv_x, rhs)
        for j in range(Ni_x):
            psi_star[i, j] = row[j]
    for j in prange(Ni_x):
        rhs2 = np.empty(Ni_y, dtype=np.complex128)
        for i in range(Ni_y):
            val = diag_x * psi_star[i, j]
            if j > 0:        val += rx * psi_star[i, j - 1]
            if j < Ni_x - 1: val += rx * psi_star[i, j + 1]
            rhs2[i] = val
        col = thomas_solve(Ni_y, a_y, cp_y, inv_y, rhs2)
        for i in range(Ni_y):
            psi_new[i, j] = col[i]
    return psi_new

# ---------- Pentadiagonal (ordre 4) ----------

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

# =============================================================================
# Fonction de fit
# =============================================================================

def gauss(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma)**2)

def fit_marginal(arr, marginal):
    """Fit gaussien, retourne sigma ou NaN."""
    try:
        A0 = np.max(marginal)
        mu0 = np.sum(arr * marginal) / np.sum(marginal)
        sig0 = np.sqrt(np.sum((arr - mu0)**2 * marginal) / np.sum(marginal))
        popt, _ = curve_fit(gauss, arr, marginal, p0=[A0, mu0, sig0], maxfev=5000)
        return abs(popt[2])
    except Exception:
        return np.nan

# =============================================================================
# Compilation JIT à chaud (petit cas bidon)
# =============================================================================

print("Compilation Numba...", flush=True)
t_jit = time.time()
_psi = np.zeros((10, 10), dtype=np.complex128)
_psi[5, 5] = 1.0
_cp, _inv = thomas_precompute(10, 0.1+0j, 1.0+0j, 0.1+0j)
_ = adi_step_o2(_psi, 0.1+0j, 0.1+0j, 10, 10, _cp, _inv, 0.1+0j, _cp, _inv, 0.1+0j)
_bm, _cm, _fm, _al, _be = penta_precompute(10, 0.01+0j, -0.16+0j, 1.3+0j, -0.16+0j, 0.01+0j)
_ = adi_step_o4(_psi, 0.01+0j, 0.01+0j, 10, 10,
                _bm, _cm, _fm, _al, _be, _bm, _cm, _fm, _al, _be)
_ = compute_norm(_psi, 1.0)
print(f"  Compilation terminée en {time.time() - t_jit:.1f}s\n")

# =============================================================================
# Boucle principale : pour chaque (Δ, ordre), lancer la simulation
# =============================================================================

# Stockage des résultats : clé = (Dy, order)
results = {}

sigma_prob = sigma0 / np.sqrt(2)
tau = sigma_prob**2                   # τ = σ₀²/2
v_group = 2 * k0

for Dy in Dy_list:
    Dt = Dy**2 / 4.0
    Nt = int(T_phys / Dt)
    frame_every = max(1, int(fit_dt / Dt))

    # Domaine auto
    sigma_final = sigma_prob * np.sqrt(1 + (T_phys / tau)**2)
    marge = 6 * sigma_final
    x0_paq = marge + 6 * sigma_prob
    x_final = x0_paq + v_group * T_phys
    Lx = np.ceil((x_final + marge) / Dy) * Dy

    Ni_x = int(Lx / Dy) - 1
    Ni_y = int(Ly / Dy) - 1

    xarr = np.linspace(Dy, Lx - Dy, Ni_x)
    yarr = np.linspace(Dy, Ly - Dy, Ni_y)

    rx = -Dt / (2j * Dy**2)
    ry = rx
    sx = rx / 12.0
    sy = ry / 12.0

    y0_paq = Ly / 2

    # Condition initiale
    X, Y = np.meshgrid(xarr, yarr)
    psi0 = (np.exp(-0.5 * ((X - x0_paq)**2 + (Y - y0_paq)**2) / sigma0**2)
            * np.exp(1j * k0 * (X - x0_paq)))
    norm_brute = np.sum(np.abs(psi0)**2) * Dy**2
    psi0 /= np.sqrt(norm_brute)

    # Pré-calculs solveurs
    # O2 : tridiagonal
    a_x_o2 = -rx;  b_x_o2 = 1.0 + 2.0*rx;  c_x_o2 = -rx
    a_y_o2 = -ry;  b_y_o2 = 1.0 + 2.0*ry;  c_y_o2 = -ry
    cp_x_o2, inv_x_o2 = thomas_precompute(Ni_x, a_x_o2, b_x_o2, c_x_o2)
    cp_y_o2, inv_y_o2 = thomas_precompute(Ni_y, a_y_o2, b_y_o2, c_y_o2)

    # O4 : pentadiagonal
    bm_x, cm_x, fm_x, al_x, be_x = penta_precompute(
        Ni_x, sx, -16.0*sx, 1.0+30.0*sx, -16.0*sx, sx)
    bm_y, cm_y, fm_y, al_y, be_y = penta_precompute(
        Ni_y, sy, -16.0*sy, 1.0+30.0*sy, -16.0*sy, sy)

    for order in [2, 4]:
        key = (Dy, order)
        print(f"{'='*60}")
        print(f"  Δ = {Dy} nm, Ordre {order}, Nt = {Nt}, "
              f"Dt = {Dt}, grille {Ni_x}×{Ni_y}")
        print(f"  k₀Δ = {k0*Dy:.3f} rad")
        print(f"{'='*60}")

        psi = psi0.copy()
        fit_times = []
        fit_sig_y = []
        fit_sig_z = []

        t_start = time.time()

        for t in range(Nt):
            if t % frame_every == 0:
                prob2 = np.abs(psi)**2
                py_marg = np.sum(prob2, axis=1) * Dy
                pz_marg = np.sum(prob2, axis=0) * Dy

                fit_times.append(t * Dt)
                fit_sig_y.append(fit_marginal(yarr, py_marg))
                fit_sig_z.append(fit_marginal(xarr, pz_marg))

            if t % 500 == 0 and t > 0:
                el = time.time() - t_start
                eta = el / t * (Nt - t)
                print(f"    {t:5d}/{Nt}  [{el:.0f}s / ETA {eta:.0f}s]",
                      flush=True)

            if order == 2:
                psi = adi_step_o2(psi, rx, ry, Ni_y, Ni_x,
                                  cp_x_o2, inv_x_o2, a_x_o2,
                                  cp_y_o2, inv_y_o2, a_y_o2)
            else:
                psi = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                                  bm_x, cm_x, fm_x, al_x, be_x,
                                  bm_y, cm_y, fm_y, al_y, be_y)

        elapsed = time.time() - t_start
        nf = compute_norm(psi, Dy)

        results[key] = {
            "times":  np.array(fit_times),
            "sig_y":  np.array(fit_sig_y),
            "sig_z":  np.array(fit_sig_z),
            "norme":  nf,
            "elapsed": elapsed,
            "Nt":     Nt,
            "Dt":     Dt,
            "Ni_x":   Ni_x,
            "Ni_y":   Ni_y,
        }
        print(f"  → Terminé en {elapsed:.0f}s, norme finale = {nf:.8f}\n")

# =============================================================================
# Théorie continue
# =============================================================================

t_theo = np.linspace(0, T_phys, 500)
sigma_theo = sigma_prob * np.sqrt(1.0 + (t_theo / tau)**2)

# =============================================================================
# Figure 1 : σ_y(t) — O2 vs O4, un panneau par direction
# =============================================================================

colors_dy = {2.0: "C0", 1.0: "C1", 0.5: "C2"}
labels_dy = {2.0: "Δ = 2 nm", 1.0: "Δ = 1 nm", 0.5: "Δ = 0.5 nm"}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for col, order in enumerate([2, 4]):
    for row, direction in enumerate(["y", "z"]):
        ax = axes[row, col]
        ax.plot(t_theo, sigma_theo, "k--", lw=1.5, label="Théorie continue")

        for Dy in Dy_list:
            key = (Dy, order)
            r = results[key]
            t_arr = r["times"]
            sig = r[f"sig_{direction}"]
            mask = ~np.isnan(sig)
            ax.plot(t_arr[mask], sig[mask], "o", color=colors_dy[Dy],
                    ms=2.5, label=labels_dy[Dy])

        ax.set_xlabel("Temps (unités code)")
        ax.set_ylabel(rf"$\sigma_{direction}$ (nm)")
        ax.set_title(rf"$\sigma_{direction}(t)$ — Stencil O{order}")
        ax.legend(fontsize=8)
        ax.set_xlim(0, T_phys)
        ax.grid(alpha=0.3)

fig.suptitle(
    rf"Comparaison O2 / O4 — $k_0$ = {k0}, $\sigma_0$ = {sigma0:.0f} nm, "
    rf"T = {T_phys:.0f}", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(output_dir, "sigma_comparaison.png"),
            dpi=150, bbox_inches="tight")
plt.close(fig)
print("Figure : sigma_comparaison.png")

# =============================================================================
# Figure 2 : erreur relative σ_z vs théorie continue
# =============================================================================

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

for col, order in enumerate([2, 4]):
    ax = axes2[col]
    for Dy in Dy_list:
        key = (Dy, order)
        r = results[key]
        t_arr = r["times"]
        sig_z = r["sig_z"]
        mask = ~np.isnan(sig_z) & (t_arr > 0)
        t_m = t_arr[mask]
        sig_m = sig_z[mask]
        theo_at_t = sigma_prob * np.sqrt(1.0 + (t_m / tau)**2)
        err = (sig_m - theo_at_t) / theo_at_t * 100
        ax.plot(t_m, err, "-", color=colors_dy[Dy], lw=1.2,
                label=f"{labels_dy[Dy]} (k₀Δ={k0*Dy:.2f})")

    ax.axhline(y=0, color="gray", ls="-", lw=0.5)
    ax.set_xlabel("Temps (unités code)")
    ax.set_ylabel("Erreur relative (%)")
    ax.set_title(f"Erreur σ_z vs théorie — O{order}")
    ax.legend(fontsize=8)
    ax.set_xlim(0, T_phys)
    ax.grid(alpha=0.3)

fig2.suptitle("Erreur relative de σ_z par rapport à la théorie continue",
              fontsize=13)
fig2.tight_layout(rect=[0, 0, 1, 0.93])
fig2.savefig(os.path.join(output_dir, "erreur_sigma_z_comparaison.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig2)
print("Figure : erreur_sigma_z_comparaison.png")

# =============================================================================
# Figure 3 : erreur relative σ_y vs théorie continue
# =============================================================================

fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))

for col, order in enumerate([2, 4]):
    ax = axes3[col]
    for Dy in Dy_list:
        key = (Dy, order)
        r = results[key]
        t_arr = r["times"]
        sig_y = r["sig_y"]
        mask = ~np.isnan(sig_y) & (t_arr > 0)
        t_m = t_arr[mask]
        sig_m = sig_y[mask]
        theo_at_t = sigma_prob * np.sqrt(1.0 + (t_m / tau)**2)
        err = (sig_m - theo_at_t) / theo_at_t * 100
        ax.plot(t_m, err, "-", color=colors_dy[Dy], lw=1.2,
                label=f"{labels_dy[Dy]} (k₀Δ={k0*Dy:.2f})")

    ax.axhline(y=0, color="gray", ls="-", lw=0.5)
    ax.set_xlabel("Temps (unités code)")
    ax.set_ylabel("Erreur relative (%)")
    ax.set_title(f"Erreur σ_y vs théorie — O{order}")
    ax.legend(fontsize=8)
    ax.set_xlim(0, T_phys)
    ax.grid(alpha=0.3)

fig3.suptitle("Erreur relative de σ_y par rapport à la théorie continue",
              fontsize=13)
fig3.tight_layout(rect=[0, 0, 1, 0.93])
fig3.savefig(os.path.join(output_dir, "erreur_sigma_y_comparaison.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig3)
print("Figure : erreur_sigma_y_comparaison.png")

# =============================================================================
# Tableau d'erreurs
# =============================================================================

print(f"\n{'='*90}")
print(f"  TABLEAU RÉCAPITULATIF — Erreur σ vs théorie continue")
print(f"{'='*90}")
print(f"  {'Δ (nm)':>8} {'Ordre':>6} {'k₀Δ':>7} "
      f"{'GVD':>8} {'Err GVD':>9} "
      f"{'σ_y RMS%':>10} {'σ_z RMS%':>10} {'σ_z max%':>10} "
      f"{'Nt':>8} {'Temps':>8}")
print(f"  {'─'*86}")

GVD_exact = 2.0

for Dy in Dy_list:
    for order in [2, 4]:
        key = (Dy, order)
        r = results[key]
        kd = k0 * Dy

        if order == 2:
            gvd = 2.0 * np.cos(kd)
        else:
            gvd = (-8.0*np.cos(2*kd) + 32.0*np.cos(kd)) / 12.0
        err_gvd = abs(gvd - GVD_exact) / GVD_exact * 100

        # Erreurs σ_y
        t_arr = r["times"]
        sig_y = r["sig_y"]
        mask_y = ~np.isnan(sig_y) & (t_arr > 0)
        theo_y = sigma_prob * np.sqrt(1.0 + (t_arr[mask_y] / tau)**2)
        err_y = (sig_y[mask_y] - theo_y) / theo_y
        rms_y = np.sqrt(np.mean(err_y**2)) * 100

        # Erreurs σ_z
        sig_z = r["sig_z"]
        mask_z = ~np.isnan(sig_z) & (t_arr > 0)
        theo_z = sigma_prob * np.sqrt(1.0 + (t_arr[mask_z] / tau)**2)
        err_z = (sig_z[mask_z] - theo_z) / theo_z
        rms_z = np.sqrt(np.mean(err_z**2)) * 100
        max_z = np.max(np.abs(err_z)) * 100

        print(f"  {Dy:8.1f} {'O'+str(order):>6} {kd:7.3f} "
              f"{gvd:8.4f} {err_gvd:8.1f}% "
              f"{rms_y:10.3f} {rms_z:10.3f} {max_z:10.3f} "
              f"{r['Nt']:8d} {r['elapsed']:7.0f}s")

print(f"  {'─'*86}")
print(f"  Théorie : GVD = {GVD_exact:.4f},  τ = σ_prob² = {tau:.0f},  "
      f"σ_prob = {sigma_prob:.2f} nm")
print(f"{'='*90}")

# =============================================================================
# Figure 4 : tableau visuel (image)
# =============================================================================

fig4, ax4 = plt.subplots(figsize=(12, 4))
ax4.axis("off")

col_labels = ["Δ (nm)", "Ordre", "k₀Δ", "GVD", "Err GVD",
              "σ_y RMS%", "σ_z RMS%", "σ_z max%", "Nt", "Temps"]
rows = []

for Dy in Dy_list:
    for order in [2, 4]:
        key = (Dy, order)
        r = results[key]
        kd = k0 * Dy
        if order == 2:
            gvd = 2.0 * np.cos(kd)
        else:
            gvd = (-8.0*np.cos(2*kd) + 32.0*np.cos(kd)) / 12.0
        err_gvd = abs(gvd - GVD_exact) / GVD_exact * 100

        t_arr = r["times"]
        sig_y = r["sig_y"];  mask_y = ~np.isnan(sig_y) & (t_arr > 0)
        sig_z = r["sig_z"];  mask_z = ~np.isnan(sig_z) & (t_arr > 0)
        theo_y = sigma_prob * np.sqrt(1.0 + (t_arr[mask_y] / tau)**2)
        theo_z = sigma_prob * np.sqrt(1.0 + (t_arr[mask_z] / tau)**2)
        rms_y = np.sqrt(np.mean(((sig_y[mask_y]-theo_y)/theo_y)**2))*100
        rms_z = np.sqrt(np.mean(((sig_z[mask_z]-theo_z)/theo_z)**2))*100
        max_z = np.max(np.abs((sig_z[mask_z]-theo_z)/theo_z))*100

        rows.append([
            f"{Dy:.1f}", f"O{order}", f"{kd:.3f}",
            f"{gvd:.3f}", f"{err_gvd:.1f}%",
            f"{rms_y:.3f}", f"{rms_z:.3f}", f"{max_z:.3f}",
            f"{r['Nt']}", f"{r['elapsed']:.0f}s"
        ])

table = ax4.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.0, 1.6)

# Colorer les lignes O4 en vert clair
for i, row in enumerate(rows):
    if "O4" in row[1]:
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor("#e6f5e6")

fig4.suptitle("Tableau récapitulatif — Erreur de dispersion numérique",
              fontsize=13, y=0.98)
fig4.tight_layout()
fig4.savefig(os.path.join(output_dir, "tableau_erreurs.png"),
             dpi=150, bbox_inches="tight")
plt.close(fig4)
print(f"Figure : tableau_erreurs.png")

print(f"\nTous les résultats dans : {output_dir}/")
print("=== OK ===")
