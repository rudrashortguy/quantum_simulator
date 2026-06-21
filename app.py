import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from potentials import infinite_square_well, harmonic_oscillator, finite_well, double_well
from schrodinger import solve_schrodinger
from analysis import delta_x, delta_p
from time_evolution import make_gaussian_wavepacket, split_step_fourier

st.set_page_config(layout="wide", page_title="Quantum Simulator")
st.title("1D Quantum Mechanics Simulator")

st.sidebar.header("Potential")
potential_type = st.sidebar.selectbox(
    "Type",
    ["Infinite Square Well", "Harmonic Oscillator", "Finite Well", "Double Well"],
    index=0,
)

st.sidebar.header("Grid")
x_min = st.sidebar.number_input("x min", value=-5.0, step=0.5)
x_max = st.sidebar.number_input("x max", value=5.0, step=0.5)
N = st.sidebar.slider("Grid points", 200, 5000, 2000, step=100)
n_states = st.sidebar.slider("Number of states", 1, 15, 5)

st.sidebar.header("Potential Parameters")
if potential_type == "Infinite Square Well":
    width = st.sidebar.slider("Well width", 0.5, 8.0, 2.0, step=0.1)
    params = {"width": width}
    V_func = infinite_square_well
elif potential_type == "Harmonic Oscillator":
    omega = st.sidebar.slider("ω", 0.1, 5.0, 1.0, step=0.1)
    params = {"omega": omega}
    V_func = harmonic_oscillator
elif potential_type == "Finite Well":
    width = st.sidebar.slider("Well width", 0.5, 8.0, 2.0, step=0.1)
    depth = st.sidebar.slider("Well depth", 1.0, 50.0, 10.0, step=0.5)
    params = {"width": width, "depth": depth}
    V_func = finite_well
else:
    width = st.sidebar.slider("Well width", 0.5, 4.0, 1.0, step=0.1)
    depth = st.sidebar.slider("Well depth", 1.0, 50.0, 10.0, step=0.5)
    separation = st.sidebar.slider("Barrier width", 0.1, 4.0, 1.0, step=0.1)
    params = {"width": width, "depth": depth, "separation": separation}
    V_func = double_well

x = np.linspace(x_min, x_max, N)
V = V_func(x, **params)
energies, wavefunctions = solve_schrodinger(x, V, n_states)

show_time_evolve = st.sidebar.checkbox("Time evolution", value=False)

tab1, tab2, tab3 = st.tabs(["Wavefunctions", "Energy Levels", "Expectation Values"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        for i in range(n_states):
            psi = wavefunctions[:, i]
            prob = psi**2
            offset = energies[i]
            ax1.plot(x, prob + offset, label=f"n={i+1}")
            ax1.fill_between(x, offset, prob + offset, alpha=0.3)
        ax1.plot(x, V, "k--", alpha=0.5, label="V(x)")
        ax1.set_xlabel("x")
        ax1.set_ylabel("|ψ|² + E")
        ax1.set_title("Probability Densities (shifted by energy)")
        ax1.legend(fontsize=8)
        ax1.set_xlim(x_min, x_max)
        st.pyplot(fig1)
    with col2:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        for i in range(n_states):
            psi = wavefunctions[:, i]
            offset = energies[i]
            ax2.plot(x, psi + offset, label=f"n={i+1}")
        ax2.plot(x, V, "k--", alpha=0.5, label="V(x)")
        ax2.set_xlabel("x")
        ax2.set_ylabel("ψ + E")
        ax2.set_title("Wavefunctions (shifted by energy)")
        ax2.legend(fontsize=8)
        ax2.set_xlim(x_min, x_max)
        st.pyplot(fig2)

with tab2:
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    y_min = min(0, np.min(V))
    y_max = max(np.max(energies) * 1.2, np.max(V) * 1.1)
    for i in range(n_states):
        ax3.axhline(y=energies[i], color=f"C{i}", linestyle="-", linewidth=2)
        ax3.text(x_max - 0.3 * (x_max - x_min), energies[i], f"E{i+1} = {energies[i]:.4f}",
                 color=f"C{i}", verticalalignment="center")
    ax3.plot(x, V, "k-", alpha=0.7, label="V(x)")
    ax3.set_xlabel("x")
    ax3.set_ylabel("Energy")
    ax3.set_title("Energy Levels")
    ax3.set_xlim(x_min, x_max)
    ax3.set_ylim(y_min, y_max)
    ax3.legend()
    st.pyplot(fig3)

with tab3:
    if n_states > 0:
        data = []
        for i in range(n_states):
            psi = wavefunctions[:, i]
            dx_val = delta_x(x, psi)
            dp_val = delta_p(x, psi, V, energies[i])
            up = dx_val * dp_val
            data.append([i + 1, f"{energies[i]:.4f}", f"{dx_val:.4f}", f"{dp_val:.4f}", f"{up:.4f}",
                         "Yes" if up >= 0.5 else "No"])
        col_labels = ["n", "E", "Δx", "Δp", "Δx·Δp", "Δx·Δp ≥ ℏ/2"]
        fig4, ax4 = plt.subplots(figsize=(8, 0.5 * n_states + 1))
        ax4.axis("off")
        table = ax4.table(cellText=data, colLabels=col_labels, loc="center",
                          cellLoc="center", colWidths=[0.08, 0.2, 0.14, 0.14, 0.18, 0.26])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        ax4.set_title("Expectation Values and Uncertainty Principle", fontsize=12, pad=20)
        st.pyplot(fig4)

if show_time_evolve:
    st.header("Time Evolution")
    col3, col4 = st.columns(2)
    with col3:
        x0 = st.number_input("Initial position x₀", value=0.0, step=0.5)
        sigma = st.number_input("Width σ", value=0.3, step=0.1, min_value=0.1)
        k0 = st.number_input("Momentum k₀", value=np.pi, step=0.5)
    with col4:
        dt = st.slider("Time step dt", 0.001, 0.1, 0.01, step=0.001, format="%.3f")
        n_frames = st.slider("Number of steps", 10, 500, 100, step=10)
        if st.button("Run Time Evolution"):
            psi0 = make_gaussian_wavepacket(x, x0, sigma, k0)
            with st.spinner("Evolving wavepacket..."):
                history = split_step_fourier(x, psi0, V, dt, n_frames)
            fig5, ax5 = plt.subplots(figsize=(10, 5))
            for idx in range(0, len(history), max(1, len(history) // 20)):
                prob = np.abs(history[idx]) ** 2
                ax5.plot(x, prob, alpha=0.5 + 0.5 * idx / len(history),
                         color="blue", lw=0.5)
            ax5.plot(x, V, "k--", alpha=0.5)
            ax5.set_xlabel("x")
            ax5.set_ylabel("|ψ|²")
            ax5.set_title("Time Evolution of Wavepacket")
            ax5.set_xlim(x_min, x_max)
            st.pyplot(fig5)
