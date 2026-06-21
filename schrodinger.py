import numpy as np


def solve_schrodinger(x, V, n_states=5):
    N = len(x)
    dx = x[1] - x[0]
    M = N - 2
    V_int = V[1:-1]

    diag = 1.0 / dx**2 + V_int
    off_diag = -0.5 / dx**2

    H = np.zeros((M, M))
    np.fill_diagonal(H, diag)
    row, col = np.diag_indices_from(H)
    H[row[:-1], col[1:]] = off_diag
    H[row[1:], col[:-1]] = off_diag

    energies, eigenvectors = np.linalg.eigh(H)

    n = min(n_states, M)
    energies = energies[:n]
    eigenvectors = eigenvectors[:, :n]

    wavefunctions = eigenvectors / np.sqrt(dx)

    full = np.zeros((N, n))
    full[1:-1, :] = wavefunctions

    return energies, full
