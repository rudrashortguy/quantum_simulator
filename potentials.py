import numpy as np


def infinite_square_well(x, width):
    V = np.where(np.abs(x) <= width / 2, 0.0, 1e10)
    return V


def harmonic_oscillator(x, omega=1.0):
    return 0.5 * omega**2 * x**2


def finite_well(x, width, depth):
    V = np.full_like(x, depth)
    V[np.abs(x) <= width / 2] = 0.0
    return V


def double_well(x, width, depth, separation):
    V = np.full_like(x, depth)
    left_center = -(width + separation) / 2
    right_center = (width + separation) / 2
    left_mask = np.abs(x - left_center) <= width / 2
    right_mask = np.abs(x - right_center) <= width / 2
    V[left_mask | right_mask] = 0.0
    return V
