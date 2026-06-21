import numpy as np
from scipy.integrate import trapezoid


def expectation_x(x, psi):
    return trapezoid(psi**2 * x, x)


def expectation_x2(x, psi):
    return trapezoid(psi**2 * x**2, x)


def expectation_p(psi, dx):
    dpsi = np.gradient(psi, dx)
    val = -1j * trapezoid(psi.conj() * dpsi, dx=dx)
    return val.real


def expectation_p2(x, psi, V, energy):
    exp_V = trapezoid(psi**2 * V, x)
    return 2.0 * (energy - exp_V)


def delta_x(x, psi):
    e_x = expectation_x(x, psi)
    e_x2 = expectation_x2(x, psi)
    return np.sqrt(e_x2 - e_x**2)


def delta_p(x, psi, V, energy):
    e_p = expectation_p(psi, x[1] - x[0])
    e_p2 = expectation_p2(x, psi, V, energy)
    return np.sqrt(e_p2 - e_p**2)


def check_uncertainty_principle(x, psi, V, energy):
    dx_val = delta_x(x, psi)
    dp_val = delta_p(x, psi, V, energy)
    return dx_val * dp_val >= 0.5
