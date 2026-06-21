import numpy as np
from scipy.integrate import trapezoid


def make_gaussian_wavepacket(x, x0, sigma, k0):
    psi = np.exp(-0.5 * ((x - x0) / sigma) ** 2) * np.exp(1j * k0 * x)
    psi /= np.sqrt(trapezoid(np.abs(psi) ** 2, x))
    return psi


def split_step_fourier(x, psi0, V, dt, n_steps):
    dx = x[1] - x[0]
    N = len(x)
    k = 2 * np.pi * np.fft.fftfreq(N, dx)
    T = 0.5 * k**2
    V_half = np.exp(-1j * V * dt / 2)
    T_full = np.exp(-1j * T * dt)
    psi = psi0.copy()
    history = [psi.copy()]
    for _ in range(n_steps):
        psi *= V_half
        psi_k = np.fft.fft(psi)
        psi_k *= T_full
        psi = np.fft.ifft(psi_k)
        psi *= V_half
        history.append(psi.copy())
    return history
