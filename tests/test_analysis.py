import numpy as np

from potentials import infinite_square_well, harmonic_oscillator
from schrodinger import solve_schrodinger
from analysis import (
    expectation_x,
    expectation_x2,
    expectation_p,
    expectation_p2,
    delta_x,
    delta_p,
    check_uncertainty_principle,
)


def test_expectation_x_symmetric():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    exp_x = expectation_x(x, psi)
    assert abs(exp_x) < 0.01, f"⟨x⟩ = {exp_x}, expected ~0 for symmetric well"


def test_expectation_x2_positive():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    exp_x2 = expectation_x2(x, psi)
    assert exp_x2 > 0, f"⟨x²⟩ = {exp_x2}, expected positive"


def test_expectation_p_stationary():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    dx = x[1] - x[0]
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    exp_p = expectation_p(psi, dx)
    assert abs(exp_p) < 0.01, f"⟨p⟩ = {exp_p}, expected ~0 for stationary state"


def test_uncertainty_principle_infinite_well():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    energy = energies[0]
    assert check_uncertainty_principle(x, psi, V, energy), (
        "Uncertainty principle violated"
    )


def test_uncertainty_principle_harmonic():
    omega = 1.0
    N = 2000
    x = np.linspace(-5, 5, N)
    V = harmonic_oscillator(x, omega=omega)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    energy = energies[0]
    dx_val = delta_x(x, psi)
    dp_val = delta_p(x, psi, V, energy)
    product = dx_val * dp_val
    assert product >= 0.5 - 0.05, (
        f"Uncertainty principle violated: Δx·Δp = {product} (expected ≥ 0.5)"
    )


def test_expectation_p2_positive():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    energy = energies[0]
    exp_p2 = expectation_p2(x, psi, V, energy)
    assert exp_p2 > 0, f"⟨p²⟩ = {exp_p2}, expected positive"


def test_delta_x_nonnegative():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    dx_val = delta_x(x, psi)
    assert dx_val >= 0, f"Δx = {dx_val}, expected non-negative"


def test_delta_p_nonnegative():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=1)
    psi = wavefunctions[:, 0]
    energy = energies[0]
    dp_val = delta_p(x, psi, V, energy)
    assert dp_val >= 0, f"Δp = {dp_val}, expected non-negative"
