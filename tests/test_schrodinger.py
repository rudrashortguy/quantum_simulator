import numpy as np
from scipy.integrate import trapezoid

from potentials import infinite_square_well, harmonic_oscillator
from schrodinger import solve_schrodinger


def test_infinite_well_ground_state():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=3)
    E_analytical = np.pi**2 / (2 * L**2)
    assert abs(energies[0] - E_analytical) < 0.05, (
        f"Ground state energy {energies[0]} deviates from analytical {E_analytical}"
    )


def test_infinite_well_first_excited():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=3)
    E2_analytical = 4 * np.pi**2 / (2 * L**2)
    assert abs(energies[1] - E2_analytical) < 0.2, (
        f"First excited state energy {energies[1]} deviates from analytical {E2_analytical}"
    )


def test_wavefunction_normalization():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=3)
    for i in range(3):
        norm = trapezoid(wavefunctions[:, i] ** 2, x)
        assert abs(norm - 1.0) < 1e-10, (
            f"State {i} norm = {norm}, expected 1.0"
        )


def test_wavefunction_orthogonality():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=3)
    for i in range(3):
        for j in range(i + 1, 3):
            overlap = trapezoid(wavefunctions[:, i] * wavefunctions[:, j], x)
            assert abs(overlap) < 1e-10, (
                f"Overlap between states {i} and {j} = {overlap}, expected 0"
            )


def test_energy_ordering():
    L = 1.0
    N = 2000
    x = np.linspace(-L / 2, L / 2, N)
    V = infinite_square_well(x, width=L)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=5)
    for i in range(4):
        assert energies[i] < energies[i + 1], (
            f"Energies not strictly increasing: E[{i}] = {energies[i]}, E[{i+1}] = {energies[i+1]}"
        )


def test_harmonic_oscillator_ground_state():
    omega = 1.0
    x = np.linspace(-5, 5, 2000)
    V = harmonic_oscillator(x, omega=omega)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=3)
    E0_analytical = 0.5 * omega
    assert abs(energies[0] - E0_analytical) < 0.01, (
        f"Ground state energy {energies[0]} deviates from analytical {E0_analytical}"
    )


def test_harmonic_oscillator_level_spacing():
    omega = 1.0
    x = np.linspace(-5, 5, 2000)
    V = harmonic_oscillator(x, omega=omega)
    energies, wavefunctions = solve_schrodinger(x, V, n_states=4)
    gaps = [energies[i + 1] - energies[i] for i in range(3)]
    for gap in gaps:
        assert abs(gap - omega) < 0.02, (
            f"Energy gap {gap} deviates from ω = {omega}"
        )
