"""TIPE : oscillateur de Van der Pol
Équation : x'' - mu (1 - x^2) x' + x = 0
Simulation par RK4 (codé à la main), validée contre scipy.solve_ivp.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

BASE = Path(__file__).resolve().parent
IMAGES = BASE / "images"
RESULTATS = BASE / "resultats"
IMAGES.mkdir(exist_ok=True)
RESULTATS.mkdir(exist_ok=True)

MUS = [0.1, 1.0, 5.0]               # de quasi-sinusoïdal à oscillations de relaxation
CONDITIONS_INITIALES = [0.5, 3.0]   # x0 (avec y0 = 0), à l'intérieur et à l'extérieur du cycle
T_FIN = 40.0
PAS = 0.005


def van_der_pol(t, etat, mu):
    """Système du premier ordre : x' = y ; y' = mu (1 - x^2) y - x."""
    x, y = etat
    return np.array([y, mu * (1 - x**2) * y - x])


def rk4(f, etat0, t0, tf, h, mu):
    """Méthode de Runge-Kutta d'ordre 4 à pas fixe."""
    n = int(round((tf - t0) / h))
    t = t0 + h * np.arange(n + 1)
    etats = np.empty((n + 1, len(etat0)))
    etats[0] = etat0
    for i in range(n):
        ti, ei = t[i], etats[i]
        k1 = f(ti, ei, mu)
        k2 = f(ti + h / 2, ei + h / 2 * k1, mu)
        k3 = f(ti + h / 2, ei + h / 2 * k2, mu)
        k4 = f(ti + h, ei + h * k3, mu)
        etats[i + 1] = ei + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, etats


def portrait_de_phase():
    fig, axes = plt.subplots(1, len(MUS), figsize=(5 * len(MUS), 4.5))
    for ax, mu in zip(axes, MUS):
        for x0 in CONDITIONS_INITIALES:
            _, e = rk4(van_der_pol, [x0, 0.0], 0.0, T_FIN, PAS, mu)
            ax.plot(e[:, 0], e[:, 1], label=f"$x_0 = {x0}$")
        ax.set_title(f"$\\mu = {mu}$")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$\\dot{x}$")
        ax.grid(True)
        ax.legend()
    fig.suptitle("Portraits de phase : convergence vers le cycle limite")
    fig.tight_layout()
    fig.savefig(IMAGES / "portraits_de_phase.png", dpi=150)
    plt.close(fig)


def trajectoires():
    fig, axes = plt.subplots(len(MUS), 1, figsize=(8, 3 * len(MUS)), sharex=True)
    for ax, mu in zip(axes, MUS):
        t, e = rk4(van_der_pol, [0.5, 0.0], 0.0, T_FIN, PAS, mu)
        ax.plot(t, e[:, 0])
        ax.set_ylabel("$x(t)$")
        ax.set_title(f"$\\mu = {mu}$")
        ax.grid(True)
        # export des données
        donnees = np.column_stack([t, e])
        np.savetxt(RESULTATS / f"trajectoire_mu_{mu}.csv", donnees,
                   delimiter=",", header="t,x,y", comments="")
    axes[-1].set_xlabel("$t$")
    fig.tight_layout()
    fig.savefig(IMAGES / "trajectoires.png", dpi=150)
    plt.close(fig)


def validation_rk4(mu=1.0):
    """Compare notre RK4 à solve_ivp (tolérances serrées) et écrit l'erreur max."""
    t, e = rk4(van_der_pol, [0.5, 0.0], 0.0, T_FIN, PAS, mu)
    ref = solve_ivp(van_der_pol, (0.0, T_FIN), [0.5, 0.0], args=(mu,),
                    t_eval=t, rtol=1e-10, atol=1e-12, method="DOP853")
    erreur = np.max(np.abs(e - ref.y.T))
    texte = f"mu = {mu}, pas = {PAS} : erreur max RK4 vs solve_ivp = {erreur:.2e}\n"
    (RESULTATS / "validation_rk4.txt").write_text(texte, encoding="utf-8")
    print(texte)


if __name__ == "__main__":
    portrait_de_phase()
    trajectoires()
    validation_rk4()
    print("Terminé : figures dans images/, données dans resultats/.")