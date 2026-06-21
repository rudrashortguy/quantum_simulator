import numpy as np

from potentials import (
    infinite_square_well,
    harmonic_oscillator,
    finite_well,
    double_well,
)


def test_infinite_square_well_shape():
    x = np.linspace(-2, 2, 1000)
    V = infinite_square_well(x, width=2.0)
    assert V.shape == x.shape


def test_infinite_square_well_inside():
    x = np.linspace(-0.9, 0.9, 100)
    V = infinite_square_well(x, width=2.0)
    assert np.allclose(V, 0.0)


def test_infinite_square_well_outside():
    x = np.array([-1.5, -1.1, 1.1, 1.5])
    V = infinite_square_well(x, width=2.0)
    assert np.all(V > 1e5)


def test_harmonic_oscillator_shape():
    x = np.linspace(-5, 5, 1000)
    V = harmonic_oscillator(x, omega=2.0)
    assert V.shape == x.shape


def test_harmonic_oscillator_values():
    x = np.linspace(-5, 5, 1000)
    omega = 2.0
    V = harmonic_oscillator(x, omega=omega)
    expected = 0.5 * omega**2 * x**2
    assert np.allclose(V, expected)


def test_finite_well_shape():
    x = np.linspace(-5, 5, 1000)
    V = finite_well(x, width=2.0, depth=10.0)
    assert V.shape == x.shape


def test_finite_well_inside():
    x = np.linspace(-0.9, 0.9, 100)
    V = finite_well(x, width=2.0, depth=10.0)
    assert np.allclose(V, 0.0)


def test_finite_well_outside():
    x = np.array([-3.0, 3.0])
    V = finite_well(x, width=2.0, depth=10.0)
    assert np.allclose(V, 10.0)


def test_double_well_shape():
    x = np.linspace(-5, 5, 1000)
    V = double_well(x, width=1.0, depth=10.0, separation=1.0)
    assert V.shape == x.shape


def test_double_well_wells():
    x = np.linspace(-5, 5, 2000)
    V = double_well(x, width=1.0, depth=10.0, separation=1.0)
    left_idx = np.argmin(np.abs(x + 1.0))
    assert np.isclose(V[left_idx], 0.0, atol=1e-10)
    right_idx = np.argmin(np.abs(x - 1.0))
    assert np.isclose(V[right_idx], 0.0, atol=1e-10)


def test_double_well_barrier():
    x = np.linspace(-5, 5, 2000)
    V = double_well(x, width=1.0, depth=10.0, separation=1.0)
    barrier_idx = np.argmin(np.abs(x))
    assert np.isclose(V[barrier_idx], 10.0, atol=1e-10)
