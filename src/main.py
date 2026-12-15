# -*- coding: utf-8 -*-
"""
Exact Solution for the 1D Linearized Saint-Venant Riemann Problem.

Model equations:
  1) Free-surface elevation (eta):  d(eta)/dt + H * d(v)/dx = 0
  2) Fluid velocity (v):            d(v)/dt   + g * d(eta)/dx = 0

Where:
  - eta(x, t) is the free-surface elevation (m).
  - v(x, t) is the depth-averaged fluid velocity (m/s).
  - H > 0 is the uniform undisturbed water depth at rest (m).
  - g > 0 is the gravitational acceleration (m/s^2).
"""

import matplotlib.pyplot as plt
import numpy as np


def solve_linearized_riemann(
    x: np.ndarray,
    t: float,
    x0: float = 500.0,
    H: float = 10.0,
    g: float = 9.8,
    eta_L: float = 1.0,
    eta_R: float = 0.1,
    v_L: float = 0.0,
    v_R: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute exact (eta, v) at time t on spatial grid x."""
    a = float(np.sqrt(g * H))
    eta_star = 0.5 * (eta_L + eta_R) - 0.5 * (H / a) * (v_R - v_L)
    v_star = 0.5 * (v_L + v_R) - 0.5 * (a / H) * (eta_R - eta_L)

    x_wave1 = x0 - a * t
    x_wave2 = x0 + a * t

    eta = np.full_like(x, eta_star, dtype=float)
    v = np.full_like(x, v_star, dtype=float)

    left_mask = x <= x_wave1
    right_mask = x >= x_wave2

    eta[left_mask] = eta_L
    v[left_mask] = v_L
    eta[right_mask] = eta_R
    v[right_mask] = v_R

    return eta, v, a, eta_star, v_star


def main() -> None:
    H = 10.0
    g = 9.8
    eta_L, eta_R = 1.0, 0.1
    v_L, v_R = 0.0, 0.0
    x0 = 500.0
    x_min, x_max = 0.0, 1000.0
    T_out = 25.0

    x = np.linspace(start=x_min, stop=x_max, num=1000)
    eta, v, a, eta_star, v_star = solve_linearized_riemann(
        x=x, t=T_out, x0=x0, H=H, g=g, eta_L=eta_L, eta_R=eta_R, v_L=v_L, v_R=v_R
    )

    print("--- Calculated Parameters ---")
    print(f"Wave celerity (a): {a:.4f} m/s")
    print(f"Star-region elevation (eta*): {eta_star:.4f} m")
    print(f"Star-region velocity (v*): {v_star:.4f} m/s")
    print(f"Left wave front at T={T_out}s: {x0 - a * T_out:.2f} m")
    print(f"Right wave front at T={T_out}s: {x0 + a * T_out:.2f} m")
    print("-----------------------------")

    fig, (ax_eta, ax_v) = plt.subplots(nrows=2, ncols=1, figsize=(8, 6), sharex=True)

    ax_eta.plot(x, eta, color="blue", linewidth=2.5, label=r"$\eta(x,t)$")
    ax_eta.axvline(
        x=x0,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=r"Initial dam ($x_0=500$ m)",
    )
    ax_eta.set_ylabel(r"Elevation $\eta$ (m)", fontsize=11)
    ax_eta.set_title(
        rf"Exact Riemann Solution ($t = {T_out:.0f}$ s)", fontsize=13, fontweight="bold"
    )
    ax_eta.grid(True, linestyle=":", alpha=0.6)
    ax_eta.legend(loc="upper right")

    ax_v.plot(x, v, color="red", linewidth=2.5, label=r"$v(x,t)$")
    ax_v.axvline(x=x0, color="gray", linestyle="--", alpha=0.7)
    ax_v.set_xlabel(r"Position $x$ (m)", fontsize=11)
    ax_v.set_ylabel(r"Velocity $v$ (m/s)", fontsize=11)
    ax_v.grid(True, linestyle=":", alpha=0.6)
    ax_v.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
