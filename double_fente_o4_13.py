#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Double fente — Crank-Nicolson ADI, stencil d'ORDRE 4 (pentadiagonal).
Bordures ABSORBANTES aux 4 bords externes (splitting de Strang).
Mur avec deux fentes : ψ = 0 sur les zones opaques (mur absorbant).
Diagnostics : bilan de norme décomposé + test de symétrie.
GIF animé de |ψ|² et de P(y).
Figures individuelles P(y) par écran.

Version accélérée avec Numba (JIT + parallélisme).
"""

import numpy as np
from numba import njit, prange
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import Rectangle
from PIL import Image
import os, time
from datetime import datetime
from scipy.signal import find_peaks

# =============================================================================
# Paramètres
# =============================================================================

k0     = 0.86
sigma0 = 30.0
lam    = 2 * np.pi / k0

Lx = 1600.0;  Ly = 600.0
Dy = 0.5
Dt = Dy**2 / 4

T_sim_target = 500.0          # durée physique voulue (unités code)
Nt = int(T_sim_target / Dt)   # Dt = Dy²/4 → Nt s'adapte automatiquement

Ni_x = int(Lx / Dy) - 1
Ni_y = int(Ly / Dy) - 1

rx = -Dt / (2j * Dy**2)
ry = rx
sx = rx / 12.0
sy = ry / 12.0

# Double fente
a_slit = 10.0
w_wall = 20.0
d_sep  = 50.0
x_wall = 300.0

# Potentiel absorbant aux 4 bords externes
# Absorbe : l'onde diffractée qui atteint les bords en y,
#           ET l'onde réfléchie par le mur qui revient vers z = 0.
absorb_width = 80.0
V0_absorb    = 0.2

# Paquet initial
x0_paq = x_wall - 150.0
y0_paq = Ly / 2

# Écrans de détection — limités à la portée du paquet
v_g = 2 * k0
T_sim = Nt * Dt
z_max_approx = x0_paq + v_g * T_sim
offset_max = z_max_approx - x_wall - 50   # marge de 50 nm pour les composantes à angle

# Écrans "figures" (pour les images individuelles P(y))
screen_offsets = np.arange(100, 1001, 100)
screen_offsets = screen_offsets[screen_offsets <= offset_max]
screen_positions = x_wall + screen_offsets

# Écrans "fins" (pour l'analyse d'erreur RMSE et pics, tous les 1)
screen_offsets_fine = np.arange(100, int(offset_max) + 1, 1)
screen_positions_fine = x_wall + screen_offsets_fine

print(f"Portée du paquet : z_max ≈ {z_max_approx:.0f} nm → "
      f"offset_max = {offset_max:.0f} nm après le mur")
print(f"Écrans figures : {screen_offsets[0]:.0f}–{screen_offsets[-1]:.0f} nm "
      f"({len(screen_offsets)} positions)")
print(f"Écrans fins    : {screen_offsets_fine[0]:.0f}–{screen_offsets_fine[-1]:.0f} nm "
      f"({len(screen_offsets_fine)} positions)")


# GIF
frame_every = 20
gif_fps = 12

# =============================================================================
# Fonctions mur / fentes (JIT)
# =============================================================================

@njit
def slit_indices(Lx, Ly, Dy, xw, w, sep, a):
    j0 = max(0, int((xw - w / 2) / Dy))
    j1 = min(int(Lx / Dy), int((xw + w / 2) / Dy))
    yc = Ly / 2
    iut = min(int(Ly / Dy), int((yc + sep / 2 + a / 2) / Dy))
    iub = int((yc + sep / 2 - a / 2) / Dy)
    ilt = int((yc - sep / 2 + a / 2) / Dy)
    ilb = max(0, int((yc - sep / 2 - a / 2) / Dy))
    return j0, j1, iut, iub, ilt, ilb

@njit
def apply_slit(psi, j0, j1, iut, iub, ilt, ilb):
    """Force ψ = 0 dans les zones opaques du mur."""
    Ni_y = psi.shape[0]
    for i in range(Ni_y):
        for j in range(j0, j1):
            if i < ilb:
                psi[i, j] = 0.0 + 0j
            elif i >= ilt and i < iub:
                psi[i, j] = 0.0 + 0j
            elif i >= iut:
                psi[i, j] = 0.0 + 0j
    return psi

@njit
def measure_wall_norm(psi, j0, j1, iut, iub, ilt, ilb, Dy):
    """Mesure la norme sur les points du mur AVANT le forçage ψ=0.
    C'est la probabilité qui va être détruite par apply_slit."""
    s = 0.0
    Ni_y = psi.shape[0]
    for i in range(Ni_y):
        for j in range(j0, j1):
            if i < ilb or (i >= ilt and i < iub) or i >= iut:
                s += psi[i, j].real**2 + psi[i, j].imag**2
    return s * Dy * Dy

# =============================================================================
# Potentiel absorbant aux bords externes
# =============================================================================

def build_damping_mask(Ni_y, Ni_x, Dy, width, V0, Dt):
    n = int(width / Dy)
    if n == 0:
        return np.ones((Ni_y, Ni_x))
    jj = np.arange(Ni_x);  ii = np.arange(Ni_y)
    px = np.zeros(Ni_x)
    m = jj < n;            px[m] = ((n - jj[m]) / n)**2
    m = (Ni_x-1-jj) < n;  px[m] = np.maximum(px[m], ((n-(Ni_x-1-jj[m]))/n)**2)
    py = np.zeros(Ni_y)
    m = ii < n;            py[m] = ((n - ii[m]) / n)**2
    m = (Ni_y-1-ii) < n;  py[m] = np.maximum(py[m], ((n-(Ni_y-1-ii[m]))/n)**2)
    V_profile = V0 * np.maximum(px[None, :], py[:, None])
    return np.exp(-V_profile * Dt / 2.0)

# =============================================================================
# Solveur pentadiagonal (JIT)
# =============================================================================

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

# =============================================================================
# Un pas ADI O4 (JIT + parallèle)
# =============================================================================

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
# Pré-calculs
# =============================================================================

xarr = np.linspace(Dy, Lx - Dy, Ni_x)
yarr = np.linspace(Dy, Ly - Dy, Ni_y)

damping_half = build_damping_mask(Ni_y, Ni_x, Dy, absorb_width, V0_absorb, Dt)
print(f"Couche absorbante : {absorb_width:.0f} nm, V0 = {V0_absorb}")

bm_x, cm_x, fm_x, alpha_x, beta_x = penta_precompute(
    Ni_x, sx, -16.0*sx, 1.0+30.0*sx, -16.0*sx, sx)
bm_y, cm_y, fm_y, alpha_y, beta_y = penta_precompute(
    Ni_y, sy, -16.0*sy, 1.0+30.0*sy, -16.0*sy, sy)

j0, j1, iut, iub, ilt, ilb = slit_indices(Lx, Ly, Dy, x_wall, w_wall, d_sep, a_slit)
yc1 = (ilb + ilt) * Dy / 2
yc2 = (iub + iut) * Dy / 2

# Diagnostic fentes
print(f"\nDiagnostic fentes :")
print(f"  Mur z : j = {j0}..{j1}  →  z = {j0*Dy:.0f}..{j1*Dy:.0f} nm  "
      f"(épaisseur = {(j1-j0)*Dy:.0f} nm, attendu {w_wall:.0f})")
print(f"  Fente basse : i = {ilb}..{ilt}  →  y = {ilb*Dy:.0f}..{ilt*Dy:.0f} nm  "
      f"(largeur = {(ilt-ilb)*Dy:.0f} nm, attendu {a_slit:.0f})")
print(f"  Fente haute : i = {iub}..{iut}  →  y = {iub*Dy:.0f}..{iut*Dy:.0f} nm  "
      f"(largeur = {(iut-iub)*Dy:.0f} nm, attendu {a_slit:.0f})")
print(f"  Centres : y1 = {yc1:.1f}, y2 = {yc2:.1f}  "
      f"(séparation = {yc2-yc1:.1f} nm, attendu {d_sep:.0f})")

j_screens = [min(int(xs / Dy) - 1, Ni_x - 1) for xs in screen_positions]
j_screens_fine = [min(int(xs / Dy) - 1, Ni_x - 1) for xs in screen_positions_fine]

# Dossier de sortie unique : date_dy_dt_Nt
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"resultats_{timestamp}_dy{Dy}_dt{Dt}_Nt{Nt}"
os.makedirs(output_dir, exist_ok=True)
print(f"\nDossier de sortie : {output_dir}")

print(f"\nGrille : {Ni_x} × {Ni_y} = {Ni_x * Ni_y:,} pts")
print(f"Δ = {Dy} nm, λ ≈ {lam:.1f} nm, k₀Δ = {k0*Dy:.3f} rad, Nt = {Nt}")
print(f"Fentes : a = {a_slit} nm, d = {d_sep} nm, mur @ z = {x_wall} nm")

# =============================================================================
# Condition initiale
# =============================================================================

X, Y = np.meshgrid(xarr, yarr)
psi = (np.exp(-0.5 * ((X - x0_paq)**2 + (Y - y0_paq)**2) / sigma0**2)
       * np.exp(1j * k0 * (X - x0_paq)))

psi = apply_slit(psi, j0, j1, iut, iub, ilt, ilb)

norm_brute = np.sum(np.abs(psi)**2) * Dy**2
psi /= np.sqrt(norm_brute)
norm0 = np.sum(np.abs(psi)**2) * Dy**2
print(f"Norme initiale : {norm0:.6f}")

# =============================================================================
# Compilation JIT
# =============================================================================

print("\nCompilation Numba...", flush=True)
t_jit = time.time()
_ = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                bm_x, cm_x, fm_x, alpha_x, beta_x,
                bm_y, cm_y, fm_y, alpha_y, beta_y)
_ = compute_norm(psi, Dy)
_ = measure_wall_norm(psi, j0, j1, iut, iub, ilt, ilb, Dy)
_ = apply_slit(psi.copy(), j0, j1, iut, iub, ilt, ilb)
print(f"  OK en {time.time() - t_jit:.1f}s\n")

# =============================================================================
# Simulation
# =============================================================================

frames = []
frames_py = []
normes = np.empty(Nt)
accumulated = {js: np.zeros(Ni_y) for js in j_screens}
accumulated_fine = {js: np.zeros(Ni_y) for js in j_screens_fine}

# Diagnostic : norme détruite par le mur et par les bords à chaque pas
norm_destroyed_wall  = np.zeros(Nt)
norm_destroyed_damp  = np.zeros(Nt)

prob2_init = np.abs(psi)**2
py_max_global = np.max(np.sum(prob2_init, axis=1) * Dy) * 1.3

t_start = time.time()
print("Simulation...", flush=True)

for t in range(Nt):
    prob2 = np.abs(psi)**2
    norme_t = np.sum(prob2) * Dy**2
    normes[t] = norme_t

    # Accumulation sur les écrans
    for js in j_screens:
        accumulated[js] += prob2[:, js]
    for js in j_screens_fine:
        accumulated_fine[js] += prob2[:, js]

    # --- Frames GIF ---
    if t % frame_every == 0:
        fig_f, ax_f = plt.subplots(figsize=(9, 3.5), dpi=80)
        vmax = max(np.max(prob2), 1e-30)
        ax_f.imshow(prob2, extent=[Dy, Lx-Dy, Dy, Ly-Dy], cmap="inferno",
                    norm=PowerNorm(gamma=0.35, vmin=0, vmax=vmax),
                    interpolation="bilinear", aspect="auto", origin="lower")
        xw_left = x_wall - w_wall / 2
        for (yb, yt) in [(0, ilb*Dy), (ilt*Dy, iub*Dy), (iut*Dy, Ly)]:
            ax_f.add_patch(Rectangle((xw_left, yb), w_wall, yt - yb,
                                      color="white", alpha=0.75))
        ax_f.set_xlabel("z (nm)", fontsize=9)
        ax_f.set_ylabel("y (nm)", fontsize=9)
        ax_f.set_title(f"|ψ|²   t = {t*Dt:.0f}   (pas {t}/{Nt})   "
                        f"norme = {norme_t:.6f}", fontsize=10)
        fig_f.tight_layout()
        fig_f.canvas.draw()
        w_px, h_px = fig_f.canvas.get_width_height()
        img = Image.frombytes("RGBA", (w_px, h_px),
                              fig_f.canvas.buffer_rgba())
        frames.append(img.convert("RGB"))
        plt.close(fig_f)

        py_marginal = np.sum(prob2, axis=1) * Dy
        fig_py, ax_py = plt.subplots(figsize=(8, 6), dpi=100)
        ax_py.fill_between(yarr, 0, py_marginal, color="navy", alpha=0.25)
        ax_py.plot(yarr, py_marginal, color="navy", lw=1.5)
        ax_py.axvline(x=yc1, color="red", lw=0.6, ls="--", alpha=0.4)
        ax_py.axvline(x=yc2, color="red", lw=0.6, ls="--", alpha=0.4)
        ax_py.set_xlim(yarr[0], yarr[-1])
        ax_py.set_ylim(0, py_max_global)
        ax_py.set_xlabel("y (nm)", fontsize=12)
        ax_py.set_ylabel("P(y) = ∫|ψ|² dz", fontsize=12)
        ax_py.set_title(f"P(y)   t = {t*Dt:.0f}   (pas {t}/{Nt})", fontsize=12)
        fig_py.tight_layout()
        fig_py.canvas.draw()
        w2, h2 = fig_py.canvas.get_width_height()
        img_py = Image.frombytes("RGBA", (w2, h2),
                                  fig_py.canvas.buffer_rgba())
        frames_py.append(img_py.convert("RGB"))
        plt.close(fig_py)

    if t % 200 == 0 and t > 0:
        el = time.time() - t_start
        eta = el / t * (Nt - t)
        print(f"  {t:4d}/{Nt}  norme = {norme_t:.6f}  "
              f"[{el:.0f}s / ETA {eta:.0f}s]", flush=True)

    # ─── Séquence de propagation ─────────────────────────────────────────

    # 1. Mesurer la norme sur le mur AVANT le forçage (= ce qui va être détruit)
    norm_destroyed_wall[t] = measure_wall_norm(psi, j0, j1, iut, iub, ilt, ilb, Dy)

    # 2. Mur à fentes : ψ = 0 sur les zones opaques
    psi = apply_slit(psi, j0, j1, iut, iub, ilt, ilb)

    # 3. Mesurer la norme avant l'amortissement aux bords
    norm_before_damp = compute_norm(psi, Dy)

    # 4. Demi-pas absorbant (Strang)
    psi *= damping_half

    # 5. Pas ADI O4 (Crank-Nicolson, unitaire)
    psi = adi_step_o4(psi, sx, sy, Ni_y, Ni_x,
                      bm_x, cm_x, fm_x, alpha_x, beta_x,
                      bm_y, cm_y, fm_y, alpha_y, beta_y)

    # 6. Demi-pas absorbant (Strang)
    psi *= damping_half

    # 7. Mesurer la norme après amortissement
    norm_after_damp = compute_norm(psi, Dy)
    norm_destroyed_damp[t] = norm_before_damp - norm_after_damp

t_total = time.time() - t_start
nf = compute_norm(psi, Dy)
print(f"\nTerminé en {t_total:.0f}s ({t_total/60:.1f} min)")

# =============================================================================
# Diagnostics de norme
# =============================================================================

perte_mur_totale  = np.sum(norm_destroyed_wall)
perte_damp_totale = np.sum(norm_destroyed_damp)
perte_totale_mesurée = normes[0] - nf
residu = perte_totale_mesurée - perte_mur_totale - perte_damp_totale

print(f"\n{'='*60}")
print(f"  BILAN DE NORME DÉCOMPOSÉ")
print(f"{'='*60}")
print(f"  Norme initiale       : {normes[0]:.10f}")
print(f"  Norme finale         : {nf:.10f}")
print(f"  Perte totale         : {perte_totale_mesurée:.6f}  "
      f"({perte_totale_mesurée/normes[0]*100:.2f}%)")
print(f"  ├─ Mur (ψ→0)        : {perte_mur_totale:.6f}  "
      f"({perte_mur_totale/normes[0]*100:.2f}%)")
print(f"  ├─ Bords absorbants  : {perte_damp_totale:.6f}  "
      f"({perte_damp_totale/normes[0]*100:.2f}%)")
print(f"  └─ Résidu numérique  : {residu:.2e}  "
      f"({abs(residu)/normes[0]*100:.4f}%)")
print(f"{'='*60}")
if abs(residu) / normes[0] < 1e-4:
    print(f"  ✓ Le résidu est négligeable → toute la perte est physique")
else:
    print(f"  ⚠ Résidu significatif → erreur numérique détectée")

# =============================================================================
# Test de symétrie du patron P(y)
# =============================================================================

print(f"\n{'='*60}")
print(f"  TEST DE SYMÉTRIE P(y)")
print(f"{'='*60}")

y_mid = Ly / 2
for k, (offset, js) in enumerate(zip(screen_offsets, j_screens)):
    acc = accumulated[js]
    if np.max(acc) < 1e-30:
        continue
    # P(y) et P(Ly - y)
    acc_flip = acc[::-1]
    # Erreur de symétrie relative
    denom = np.max(acc)
    err_sym = np.sqrt(np.mean((acc - acc_flip)**2)) / denom
    print(f"  Écran +{offset:4.0f} nm :  ε_sym = {err_sym:.2e}  "
          f"({'✓' if err_sym < 0.01 else '⚠'} "
          f"{'< 1%' if err_sym < 0.01 else '≥ 1%'})")

print(f"{'='*60}")

# =============================================================================
# GIFs
# =============================================================================

gif_path = os.path.join(output_dir, "double_fente_o4.gif")
if frames:
    fout = frames + [frames[-1]] * 10
    fout[0].save(gif_path, save_all=True, append_images=fout[1:],
                 duration=int(1000 / gif_fps), loop=0)
    print(f"\nGIF 2D : {gif_path} ({len(frames)} frames)")

gif_py_path = os.path.join(output_dir, "patron_py_o4.gif")
if frames_py:
    fout_py = frames_py + [frames_py[-1]] * 10
    fout_py[0].save(gif_py_path, save_all=True, append_images=fout_py[1:],
                    duration=int(1000 / gif_fps), loop=0)
    print(f"GIF P(y) : {gif_py_path} ({len(frames_py)} frames)")

# =============================================================================
# Figures individuelles P(y) par écran (sans normalisation)
# =============================================================================

for k, (offset, js) in enumerate(zip(screen_offsets, j_screens)):
    acc = accumulated[js]
    if np.max(acc) < 1e-30:
        continue

    fig_s, ax_s = plt.subplots(figsize=(8, 5))
    ax_s.plot(yarr, acc, color="navy", lw=1.2)
    ax_s.fill_between(yarr, 0, acc, color="navy", alpha=0.12)
    ax_s.axvline(x=yc1, color="red", lw=0.6, ls="--", alpha=0.4)
    ax_s.axvline(x=yc2, color="red", lw=0.6, ls="--", alpha=0.4)
    ax_s.set_xlim(yarr[0], yarr[-1])
    ax_s.set_xlabel("y (nm)", fontsize=11)
    ax_s.set_ylabel("|ψ|² accumulé", fontsize=11)
    ax_s.set_title(f"P(y) accumulé — écran z = +{offset:.0f} nm "
                    f"(z = {x_wall + offset:.0f} nm)", fontsize=12)
    ax_s.grid(alpha=0.3)
    fig_s.tight_layout()
    fig_s_path = os.path.join(output_dir, f"Py_ecran_{offset:.0f}nm.png")
    fig_s.savefig(fig_s_path, dpi=150)
    plt.close(fig_s)
    print(f"  Figure : {fig_s_path}")

# =============================================================================
# Figure : norme vs temps + décomposition
# =============================================================================

fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

temps = np.arange(Nt) * Dt

# Panneau haut : norme globale
ax2a.plot(temps, normes, color="navy", lw=1.2)
ax2a.set_ylabel("∫|ψ|² dA")
ax2a.set_title("Norme et sources de perte — Double fente CN ADI O4")
ax2a.set_ylim(0, 1.05)
ax2a.grid(alpha=0.3)

# Panneau bas : taux de perte instantané (par source)
ax2b.plot(temps, norm_destroyed_wall / Dt, color="red", lw=1.0,
          label="Mur (ψ→0)", alpha=0.8)
ax2b.plot(temps, norm_destroyed_damp / Dt, color="blue", lw=1.0,
          label="Bords absorbants", alpha=0.8)
ax2b.set_xlabel("Temps (unités code)")
ax2b.set_ylabel("dN/dt (taux de perte)")
ax2b.legend(fontsize=9)
ax2b.grid(alpha=0.3)

fig2.tight_layout()
fig2_path = os.path.join(output_dir, "norme_decomposition_o4.png")
fig2.savefig(fig2_path, dpi=150)
plt.close(fig2)
print(f"Figure : {fig2_path}")

# =============================================================================
# Comparaison théorique : Fresnel-Kirchhoff et Fraunhofer (double fente)
# =============================================================================
# Fresnel : intégrale exacte (valide à toute distance)
#   ψ(y,L) = 1/√(iλL) ∫_fentes ψ_inc(y') exp(iπ(y-y')²/(λL)) dy'
#
# Fraunhofer : approximation champ lointain (valide si N_F = d²/(λL) ≪ 1)
#   I(θ) ∝ sinc²(πa sinθ/λ) · cos²(πd sinθ/λ)

print(f"\n{'='*70}")
print(f"  COMPARAISON THÉORIQUE — Fresnel & Fraunhofer (double fente)")
print(f"{'='*70}")

y_centre = Ly / 2
y_rel = yarr - y_centre

# Centres des deux fentes (en coords centrées)
yf1 = yc1 - y_centre
yf2 = yc2 - y_centre
a = a_slit
d = d_sep

# Points d'intégration dans chaque fente
N_int = 500
yp_fente1 = np.linspace(yf1 - a/2, yf1 + a/2, N_int)
yp_fente2 = np.linspace(yf2 - a/2, yf2 + a/2, N_int)
dyp = yp_fente1[1] - yp_fente1[0]

def fresnel_double_slit(y_rel, L, lam, yp1, yp2, dyp, sigma=None, y0=0.0):
    """Intégrale de Fresnel-Kirchhoff pour une double fente."""
    prefactor = 1.0 / np.sqrt(1j * lam * L)
    psi_screen = np.zeros(len(y_rel), dtype=complex)
    for yp_fente in [yp1, yp2]:
        if sigma is not None:
            psi_inc = np.exp(-0.5 * (yp_fente - y0)**2 / sigma**2)
        else:
            psi_inc = np.ones_like(yp_fente)
        for k, yp in enumerate(yp_fente):
            phase = np.exp(1j * np.pi * (y_rel - yp)**2 / (lam * L))
            psi_screen += prefactor * psi_inc[k] * phase * dyp
    intensity = np.abs(psi_screen)**2
    return intensity / np.max(intensity)

def fraunhofer_double_slit(y_rel, L, lam, a, d, sigma=None):
    """Fraunhofer pour double fente : sinc² × cos² × enveloppe."""
    sin_theta = y_rel / np.sqrt(y_rel**2 + L**2)
    beta = np.pi * a * sin_theta / lam
    I_single = np.sinc(beta / np.pi)**2
    gamma = np.pi * d * sin_theta / lam
    I_double = np.cos(gamma)**2
    I = I_single * I_double
    if sigma is not None:
        I *= np.exp(-(2 * np.pi * sigma * sin_theta / lam)**2)
    return I / np.max(I)

def find_peak_positions(profile, yarr, height=0.05, distance=5):
    """Trouve les positions y des pics d'un profil normalisé."""
    peaks, props = find_peaks(profile, height=height, distance=distance)
    return yarr[peaks]

# =============================================================================
# Calcul sur les écrans fins (tous les 10 nm)
# =============================================================================

print(f"\nCalcul Fresnel/Fraunhofer sur {len(screen_offsets_fine)} écrans "
      f"({screen_offsets_fine[0]}–{screen_offsets_fine[-1]} nm, pas 10 nm)...",
      flush=True)

offsets_valid_fine = []
rmse_fresnel_fine = []
rmse_fraun_fine   = []
r2_fresnel_fine   = []
r2_fraun_fine     = []

# Stockage des décalages de pics
peak_shifts_fresnel = []   # shift moyen du pic central sim vs Fresnel
peak_shifts_fraun   = []
peak_pos_sim_all    = []   # positions des pics de la simulation
peak_pos_fres_all   = []
peak_pos_frau_all   = []
offsets_peaks       = []   # distances correspondantes

t_comp = time.time()
for idx, (offset, js) in enumerate(zip(screen_offsets_fine, j_screens_fine)):
    acc = accumulated_fine[js]
    if np.max(acc) < 1e-30:
        continue

    L = float(offset)
    sim = acc / np.max(acc)

    fres = fresnel_double_slit(
        y_rel, L, lam, yp_fente1, yp_fente2, dyp, sigma=sigma0)
    frau = fraunhofer_double_slit(y_rel, L, lam, a, d, sigma=sigma0)

    # RMSE
    rmse_f = np.sqrt(np.mean((sim - fres)**2))
    rmse_r = np.sqrt(np.mean((sim - frau)**2))

    # R²
    ss_tot = np.sum((sim - np.mean(sim))**2)
    r2_f = 1 - np.sum((sim - fres)**2) / ss_tot if ss_tot > 0 else 0
    r2_r = 1 - np.sum((sim - frau)**2) / ss_tot if ss_tot > 0 else 0

    offsets_valid_fine.append(offset)
    rmse_fresnel_fine.append(rmse_f)
    rmse_fraun_fine.append(rmse_r)
    r2_fresnel_fine.append(r2_f)
    r2_fraun_fine.append(r2_r)

    # --- Analyse des pics ---
    peaks_sim  = find_peak_positions(sim,  yarr, height=0.03, distance=3)
    peaks_fres = find_peak_positions(fres, yarr, height=0.03, distance=3)
    peaks_frau = find_peak_positions(frau, yarr, height=0.03, distance=3)

    peak_pos_sim_all.append(peaks_sim)
    peak_pos_fres_all.append(peaks_fres)
    peak_pos_frau_all.append(peaks_frau)
    offsets_peaks.append(offset)

    # Shift du pic central (le plus haut, proche de y = Ly/2)
    if len(peaks_sim) > 0 and len(peaks_fres) > 0:
        # Pic le plus proche du centre pour chaque profil
        ic_sim  = peaks_sim[np.argmin(np.abs(peaks_sim - y_centre))]
        ic_fres = peaks_fres[np.argmin(np.abs(peaks_fres - y_centre))]
        peak_shifts_fresnel.append(ic_sim - ic_fres)
    else:
        peak_shifts_fresnel.append(np.nan)

    if len(peaks_sim) > 0 and len(peaks_frau) > 0:
        ic_sim  = peaks_sim[np.argmin(np.abs(peaks_sim - y_centre))]
        ic_frau = peaks_frau[np.argmin(np.abs(peaks_frau - y_centre))]
        peak_shifts_fraun.append(ic_sim - ic_frau)
    else:
        peak_shifts_fraun.append(np.nan)

    if idx % 20 == 0:
        print(f"  {idx+1}/{len(screen_offsets_fine)}...", flush=True)

offsets_valid_fine = np.array(offsets_valid_fine)
rmse_fresnel_fine = np.array(rmse_fresnel_fine)
rmse_fraun_fine   = np.array(rmse_fraun_fine)
peak_shifts_fresnel = np.array(peak_shifts_fresnel)
peak_shifts_fraun   = np.array(peak_shifts_fraun)

print(f"  Calcul terminé en {time.time() - t_comp:.0f}s")

# =============================================================================
# Figures individuelles : simulation vs Fresnel (écrans 100 nm)
# =============================================================================

for offset, js in zip(screen_offsets, j_screens):
    acc = accumulated[js]
    if np.max(acc) < 1e-30:
        continue

    L = float(offset)
    N_F = d**2 / (lam * L)
    sim = acc / np.max(acc)

    fres = fresnel_double_slit(
        y_rel, L, lam, yp_fente1, yp_fente2, dyp, sigma=sigma0)

    fig_c, ax_c = plt.subplots(figsize=(9, 5))
    ax_c.plot(yarr, sim,  color="navy",  lw=1.5, label="Simulation")
    ax_c.plot(yarr, fres, color="green", lw=1.2, ls="--", label="Fresnel")
    ax_c.axvline(x=yc1, color="gray", lw=0.5, ls=":", alpha=0.4)
    ax_c.axvline(x=yc2, color="gray", lw=0.5, ls=":", alpha=0.4)
    ax_c.set_xlim(yarr[0], yarr[-1])
    ax_c.set_ylim(0, 1.08)
    ax_c.set_xlabel("y (nm)", fontsize=11)
    ax_c.set_ylabel("|ψ|² normalisé", fontsize=11)
    ax_c.set_title(f"L = {offset:.0f} nm  |  N_F = {N_F:.3f}  |  "
                    f"a = {a:.0f} nm, d = {d:.0f} nm, λ = {lam:.1f} nm",
                    fontsize=11)
    ax_c.legend(fontsize=9)
    ax_c.grid(alpha=0.3)
    fig_c.tight_layout()
    fig_c_path = os.path.join(output_dir, f"comparaison_L{offset:.0f}nm.png")
    fig_c.savefig(fig_c_path, dpi=150)
    plt.close(fig_c)
    print(f"  Figure : {fig_c_path}")

# =============================================================================
# Figure : RMSE et R² vs distance — Fresnel seulement (écrans fins)
# =============================================================================

fig_e, (ax_e1, ax_e2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax_e1.plot(offsets_valid_fine, rmse_fresnel_fine, "-", color="green", lw=1.2)
ax_e1.set_ylabel("RMSE (normalisé)", fontsize=11)
ax_e1.set_title("Erreur simulation vs Fresnel — double fente", fontsize=12)
ax_e1.grid(alpha=0.3)

ax_e2.plot(offsets_valid_fine, r2_fresnel_fine, "-", color="green", lw=1.2)
ax_e2.set_xlabel("Distance écran – fentes (nm)", fontsize=11)
ax_e2.set_ylabel("R²", fontsize=11)
ax_e2.grid(alpha=0.3)

fig_e.tight_layout()
fig_e_path = os.path.join(output_dir, "erreur_rmse_r2_vs_distance.png")
fig_e.savefig(fig_e_path, dpi=150)
plt.close(fig_e)
print(f"Figure erreurs : {fig_e_path}")

# =============================================================================
# Figure : décalage du pic central (simulation - Fresnel)
# =============================================================================

fig_p, ax_p = plt.subplots(figsize=(10, 5))
mask_f = ~np.isnan(peak_shifts_fresnel)
ax_p.plot(offsets_valid_fine[mask_f], peak_shifts_fresnel[mask_f],
          "-", color="green", lw=1.2)
ax_p.axhline(y=0, color="gray", ls="-", lw=0.5)
ax_p.set_xlabel("Distance écran – fentes (nm)", fontsize=11)
ax_p.set_ylabel("Décalage du pic central (nm)", fontsize=11)
ax_p.set_title("Shift pic central : simulation − Fresnel", fontsize=12)
ax_p.grid(alpha=0.3)
fig_p.tight_layout()
fig_p_path = os.path.join(output_dir, "shift_pic_central.png")
fig_p.savefig(fig_p_path, dpi=150)
plt.close(fig_p)
print(f"Figure shifts : {fig_p_path}")

# =============================================================================
# Figure : carte des pics — simulation et Fresnel superposés
# =============================================================================

fig_m, ax_m = plt.subplots(figsize=(12, 6))

for k, (off, peaks_s, peaks_f) in enumerate(
        zip(offsets_peaks, peak_pos_sim_all, peak_pos_fres_all)):
    if len(peaks_s) > 0:
        ax_m.scatter([off]*len(peaks_s), peaks_s, s=4, color="navy", alpha=0.6,
                     label="Simulation" if k == 0 else "")
    if len(peaks_f) > 0:
        ax_m.scatter([off]*len(peaks_f), peaks_f, s=4, color="green", alpha=0.6,
                     marker="x", linewidths=0.8,
                     label="Fresnel" if k == 0 else "")

ax_m.axhline(y=y_centre, color="gray", ls=":", lw=0.5)
ax_m.set_xlabel("Distance écran – fentes (nm)", fontsize=11)
ax_m.set_ylabel("Position y des pics (nm)", fontsize=11)
ax_m.set_title("Carte des pics — simulation (●) vs Fresnel (×)", fontsize=12)
ax_m.legend(fontsize=10, loc="upper left")
ax_m.grid(alpha=0.3)
fig_m.tight_layout()
fig_m_path = os.path.join(output_dir, "carte_pics_superposee.png")
fig_m.savefig(fig_m_path, dpi=150)
plt.close(fig_m)
print(f"Figure carte pics : {fig_m_path}")

# =============================================================================
# Analyse des 3 pics centraux — simulation vs Fresnel
# =============================================================================
# On isole le pic central + les 2 premiers pics latéraux (les plus proches
# du centre). On compare : position, amplitude normalisée, et RMSE local
# (calculé uniquement autour de ces 3 pics).

print(f"\n{'='*70}")
print(f"  ANALYSE DES 3 PICS CENTRAUX — Simulation vs Fresnel")
print(f"{'='*70}")

def get_top3_peaks(profile, yarr, y_centre, height=0.03, distance=3):
    """
    Trouve les 3 pics les plus proches du centre.
    Retourne (positions_y, amplitudes) triées par distance au centre.
    """
    peaks_idx, props = find_peaks(profile, height=height, distance=distance)
    if len(peaks_idx) == 0:
        return np.array([]), np.array([])
    y_peaks = yarr[peaks_idx]
    a_peaks = profile[peaks_idx]
    # Trier par distance au centre
    dist_to_centre = np.abs(y_peaks - y_centre)
    order = np.argsort(dist_to_centre)
    n = min(3, len(order))
    sel = order[:n]
    # Re-trier par position y (de bas en haut)
    sel = sel[np.argsort(y_peaks[sel])]
    return y_peaks[sel], a_peaks[sel]

# Stocker les résultats pour chaque distance
top3_offsets    = []
top3_pos_sim    = []   # positions des 3 pics (simulation)
top3_pos_fres   = []   # positions des 3 pics (Fresnel)
top3_amp_sim    = []   # amplitudes normalisées
top3_amp_fres   = []
top3_rmse_local = []   # RMSE calculé autour des 3 pics seulement

half_window = 15  # demi-largeur (en points) de la fenêtre autour de chaque pic

for offset, js in zip(screen_offsets_fine, j_screens_fine):
    acc = accumulated_fine[js]
    if np.max(acc) < 1e-30:
        continue

    L = float(offset)
    sim = acc / np.max(acc)
    fres = fresnel_double_slit(
        y_rel, L, lam, yp_fente1, yp_fente2, dyp, sigma=sigma0)

    pos_s, amp_s = get_top3_peaks(sim,  yarr, y_centre)
    pos_f, amp_f = get_top3_peaks(fres, yarr, y_centre)

    if len(pos_s) == 3 and len(pos_f) == 3:
        top3_offsets.append(offset)
        top3_pos_sim.append(pos_s)
        top3_pos_fres.append(pos_f)
        top3_amp_sim.append(amp_s)
        top3_amp_fres.append(amp_f)

        # RMSE local : seulement autour des 3 pics de la simulation
        mask_local = np.zeros(len(yarr), dtype=bool)
        for ps in pos_s:
            idx_c = np.argmin(np.abs(yarr - ps))
            i_lo = max(0, idx_c - half_window)
            i_hi = min(len(yarr), idx_c + half_window + 1)
            mask_local[i_lo:i_hi] = True
        rmse_loc = np.sqrt(np.mean((sim[mask_local] - fres[mask_local])**2))
        top3_rmse_local.append(rmse_loc)

top3_offsets    = np.array(top3_offsets)
top3_pos_sim    = np.array(top3_pos_sim)    # shape (N, 3)
top3_pos_fres   = np.array(top3_pos_fres)
top3_amp_sim    = np.array(top3_amp_sim)
top3_amp_fres   = np.array(top3_amp_fres)
top3_rmse_local = np.array(top3_rmse_local)

print(f"  {len(top3_offsets)} écrans avec 3 pics détectés")

# --- Figure : RMSE local (3 pics) vs RMSE global ---
fig_r3, ax_r3 = plt.subplots(figsize=(10, 5))
ax_r3.plot(offsets_valid_fine, rmse_fresnel_fine, "-", color="green",
           lw=1.0, alpha=0.5, label="RMSE global (tout le profil)")
ax_r3.plot(top3_offsets, top3_rmse_local, "-", color="navy",
           lw=1.5, label="RMSE local (3 pics centraux)")
ax_r3.set_xlabel("Distance écran – fentes (nm)", fontsize=11)
ax_r3.set_ylabel("RMSE (normalisé)", fontsize=11)
ax_r3.set_title("RMSE simulation vs Fresnel — global vs 3 pics centraux",
                fontsize=12)
ax_r3.legend(fontsize=10)
ax_r3.grid(alpha=0.3)
fig_r3.tight_layout()
fig_r3_path = os.path.join(output_dir, "rmse_3pics_vs_global.png")
fig_r3.savefig(fig_r3_path, dpi=150)
plt.close(fig_r3)
print(f"  Figure : {fig_r3_path}")

# --- Figure : positions des 3 pics (sim vs Fresnel) ---
# pic 0 = gauche, pic 1 = central, pic 2 = droit
labels_pic = ["Pic gauche", "Pic central", "Pic droit"]
colors_pic = ["C0", "C1", "C2"]

fig_pos, (ax_pos, ax_shift) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for ip in range(3):
    ax_pos.plot(top3_offsets, top3_pos_sim[:, ip], "-", color=colors_pic[ip],
                lw=1.2, label=f"Sim — {labels_pic[ip]}")
    ax_pos.plot(top3_offsets, top3_pos_fres[:, ip], "--", color=colors_pic[ip],
                lw=1.0, alpha=0.7)

ax_pos.axhline(y=y_centre, color="gray", ls=":", lw=0.5)
ax_pos.set_ylabel("Position y (nm)", fontsize=11)
ax_pos.set_title("Position des 3 pics centraux — trait plein = sim, "
                  "tirets = Fresnel", fontsize=11)
ax_pos.legend(fontsize=8, loc="upper left")
ax_pos.grid(alpha=0.3)

# Shift (sim - Fresnel) pour chaque pic
for ip in range(3):
    shift = top3_pos_sim[:, ip] - top3_pos_fres[:, ip]
    ax_shift.plot(top3_offsets, shift, "-", color=colors_pic[ip],
                  lw=1.2, label=labels_pic[ip])

ax_shift.axhline(y=0, color="gray", ls="-", lw=0.5)
ax_shift.set_xlabel("Distance écran – fentes (nm)", fontsize=11)
ax_shift.set_ylabel("Shift sim − Fresnel (nm)", fontsize=11)
ax_shift.set_title("Décalage des pics : simulation − Fresnel", fontsize=11)
ax_shift.legend(fontsize=9)
ax_shift.grid(alpha=0.3)

fig_pos.tight_layout()
fig_pos_path = os.path.join(output_dir, "positions_3pics.png")
fig_pos.savefig(fig_pos_path, dpi=150)
plt.close(fig_pos)
print(f"  Figure : {fig_pos_path}")

# --- Figure : amplitudes normalisées des 3 pics ---
fig_amp, (ax_a1, ax_a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for ip in range(3):
    ax_a1.plot(top3_offsets, top3_amp_sim[:, ip], "-", color=colors_pic[ip],
               lw=1.2, label=f"Sim — {labels_pic[ip]}")
    ax_a1.plot(top3_offsets, top3_amp_fres[:, ip], "--", color=colors_pic[ip],
               lw=1.0, alpha=0.7)

ax_a1.set_ylabel("Amplitude normalisée", fontsize=11)
ax_a1.set_title("Amplitude des 3 pics — trait plein = sim, tirets = Fresnel",
                fontsize=11)
ax_a1.legend(fontsize=8)
ax_a1.grid(alpha=0.3)

# Erreur relative d'amplitude
for ip in range(3):
    err_amp = (top3_amp_sim[:, ip] - top3_amp_fres[:, ip]) / top3_amp_fres[:, ip] * 100
    ax_a2.plot(top3_offsets, err_amp, "-", color=colors_pic[ip],
               lw=1.2, label=labels_pic[ip])

ax_a2.axhline(y=0, color="gray", ls="-", lw=0.5)
ax_a2.set_xlabel("Distance écran – fentes (nm)", fontsize=11)
ax_a2.set_ylabel("Erreur amplitude (%)", fontsize=11)
ax_a2.set_title("Erreur relative d'amplitude : (sim − Fresnel) / Fresnel",
                fontsize=11)
ax_a2.legend(fontsize=9)
ax_a2.grid(alpha=0.3)

fig_amp.tight_layout()
fig_amp_path = os.path.join(output_dir, "amplitudes_3pics.png")
fig_amp.savefig(fig_amp_path, dpi=150)
plt.close(fig_amp)
print(f"  Figure : {fig_amp_path}")

# Résumé 3 pics
print(f"\n{'─'*70}")
print(f"  Résumé 3 pics centraux ({len(top3_offsets)} écrans)")
print(f"{'─'*70}")
print(f"  RMSE local moyen      : {np.mean(top3_rmse_local):.4f} "
      f"± {np.std(top3_rmse_local):.4f}")
for ip in range(3):
    shift_ip = top3_pos_sim[:, ip] - top3_pos_fres[:, ip]
    err_amp_ip = (top3_amp_sim[:, ip] - top3_amp_fres[:, ip]) / top3_amp_fres[:, ip] * 100
    print(f"  {labels_pic[ip]:12s} :  "
          f"shift = {np.mean(shift_ip):+.2f} ± {np.std(shift_ip):.2f} nm  |  "
          f"err amp = {np.mean(err_amp_ip):+.1f} ± {np.std(err_amp_ip):.1f}%")
print(f"{'─'*70}")

# Résumé
print(f"\n{'─'*70}")
print(f"  Résumé comparaison Fresnel ({len(offsets_valid_fine)} écrans, "
      f"{offsets_valid_fine[0]:.0f}–{offsets_valid_fine[-1]:.0f} nm)")
print(f"{'─'*70}")
print(f"  RMSE moyen  : {np.mean(rmse_fresnel_fine):.4f} "
      f"± {np.std(rmse_fresnel_fine):.4f}")
print(f"  R² moyen    : {np.mean(r2_fresnel_fine):.4f}")
if np.any(mask_f):
    print(f"  Shift pic   : {np.nanmean(peak_shifts_fresnel):.2f} "
          f"± {np.nanstd(peak_shifts_fresnel):.2f} nm")
print(f"{'─'*70}")

# =============================================================================
# Interprétation SI
# =============================================================================

hbar = 1.0546e-34
m_e  = 9.1094e-31
L0   = 1.0e-9
T0   = 2 * m_e * L0**2 / hbar

print(f"\n{'─'*70}")
print(f"Interprétation SI")
print(f"{'─'*70}")
print(f"  1 unité de longueur = {L0*1e9:.0f} nm = {L0:.0e} m")
print(f"  1 unité de temps    = {T0*1e15:.2f} fs = {T0:.4e} s")
print(f"  Domaine  : {Lx*L0*1e6:.2f} × {Ly*L0*1e6:.2f} µm²")
print(f"  Durée    : {Nt*Dt*T0*1e12:.2f} ps  ({Nt} pas de {Dt*T0*1e15:.2f} fs)")
print(f"  Parcours : {2*k0*Nt*Dt*L0*1e9:.0f} nm")
print(f"{'─'*70}")

print("\n=== OK ===")
