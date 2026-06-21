# Quantum Mechanics Simulator

An interactive 1D quantum mechanics simulator built with Streamlit.

## Features

- Solve the time-independent Schrödinger equation using finite difference method
- Choose from multiple potentials: infinite square well, harmonic oscillator, finite well, double well
- Visualise energy eigenfunctions and probability densities
- Compute expectation values and verify the uncertainty principle
- Time evolution of wavepackets using split-step Fourier method

## Usage

```bash
poetry install
poetry run streamlit run app.py
```

## Tests

```bash
poetry run pytest --cov
```
