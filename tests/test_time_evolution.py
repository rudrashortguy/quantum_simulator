import numpy as np
from scipy.integrate import trapezoid

from time_evolution import make_gaussian_wavepacket, split_step_fourier


def test_make_gaussian_wavepacket_shape():
    x = np.linspace(-5, 5, 1000)
    psi = make_gaussian_wavepacket(x, x0=0.0, sigma=0.5, k0=0.0)
    assert psi.shape == x.shape


def test_make_gaussian_wavepacket_normalization():
    x = np.linspace(-10, 10, 2000)
    psi = make_gaussian_wavepacket(x, x0=0.0, sigma=0.5, k0=0.0)
    norm = trapezoid(np.abs(psi) ** 2, x)
    assert abs(norm - 1.0) < 1e-10


def test_make_gaussian_wavepacket_center():
    x = np.linspace(-10, 10, 2000)
    x0 = 2.0
    psi = make_gaussian_wavepacket(x, x0=x0, sigma=0.5, k0=0.0)
    prob = np.abs(psi) ** 2
    center = trapezoid(x * prob, x)
    assert abs(center - x0) < 0.05


def test_split_step_fourier_identity():
    x = np.linspace(-5, 5, 1000)
    V = np.zeros_like(x)
    psi0 = make_gaussian_wavepacket(x, x0=0.0, sigma=0.5, k0=0.0)
    history = split_step_fourier(x, psi0, V, dt=0.0, n_steps=5)
    assert len(history) == 6
    for psi in history:
        assert psi.shape == x.shape
        assert np.isfinite(psi).all()


def test_split_step_fourier_norm_conservation():
    x = np.linspace(-10, 10, 2000)
    V = np.zeros_like(x)
    psi0 = make_gaussian_wavepacket(x, x0=0.0, sigma=0.5, k0=1.0)
    history = split_step_fourier(x, psi0, V, dt=0.01, n_steps=10)
    for psi in history:
        norm = trapezoid(np.abs(psi) ** 2, x)
        assert abs(norm - 1.0) < 1e-10


def test_split_step_fourier_with_potential():
    x = np.linspace(-10, 10, 2000)
    V = 0.5 * x**2
    psi0 = make_gaussian_wavepacket(x, x0=1.0, sigma=0.3, k0=0.0)
    history = split_step_fourier(x, psi0, V, dt=0.005, n_steps=5)
    assert len(history) == 6
    for psi in history:
        assert np.isfinite(psi).all()
