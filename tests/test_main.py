import numpy as np
import pytest

from src.main import solve_linearized_riemann


def test_wave_celerity_and_star_region():
    x = np.linspace(0.0, 1000.0, 1001)
    eta, v, a, eta_star, v_star = solve_linearized_riemann(
        x=x, t=25.0, x0=500.0, H=10.0, g=9.8, eta_L=1.0, eta_R=0.1, v_L=0.0, v_R=0.0
    )

    assert a == pytest.approx(np.sqrt(98.0))
    assert eta_star == pytest.approx(0.55)
    assert v_star == pytest.approx(0.5 * (a / 10.0) * 0.9)

    # Left state preserved far left
    assert eta[0] == pytest.approx(1.0)
    assert v[0] == pytest.approx(0.0)

    # Star state at x0
    mid_idx = 500
    assert eta[mid_idx] == pytest.approx(eta_star)
    assert v[mid_idx] == pytest.approx(v_star)

    # Right state preserved far right
    assert eta[-1] == pytest.approx(0.1)
    assert v[-1] == pytest.approx(0.0)
