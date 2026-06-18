# Noise–Depth: how noise corrupts quantum circuits, measured systematically

A GPU-accelerated, open-source study of the relationship between **circuit depth** and
**observable error** under realistic noise, built in [NVIDIA CUDA-Q](https://nvidia.github.io/cuda-quantum/).

*By Özgür Nazlı — Research Assistant, İzmir University of Economics; MSc student, Middle East Technical University (METU).*

Every quantum algorithm faces the same wall: the deeper the circuit, the more noise drags the
result away from the ideal answer. This project measures *how fast* that happens and *what controls
the rate* — across multiple noise channels, qubit counts, noise strengths, and observables — and
fits the result to a simple, predictive scaling law.

> **Status:** research prototype. The full pipeline (sweep → fit → plots) runs today on CPU
> via the exact density-matrix backend. Scaling to larger systems on GPU is the active roadmap
> (see [Roadmap](#roadmap)).

---

## The idea in one picture

For a fixed random circuit, we compute the expectation value of an observable `⟨O⟩` with and
without noise, and track the gap as depth grows:

```
|error(d)|  =  | ⟨O⟩_noisy(d) − ⟨O⟩_ideal(d) |
```

As depth increases, noise pushes the state toward the maximally mixed state, where the observable
carries no signal. The error therefore **grows and then saturates**, which we model with a
two-parameter saturating curve:

```
|error(d)|  ≈  A · ( 1 − e^(−k·d) )
```

- **A** — the saturation ceiling (how bad it eventually gets)
- **k** — the decay rate (how fast it gets there)

The scientifically useful output is not a single curve but **how `A` and `k` scale** with the noise
level `p`, the qubit count `n`, the noise channel, and the observable. That turns the tool into a
predictive model: *at what depth does this observable stop being trustworthy under this noise?*

---

## What the study sweeps

| Axis | Values (full config) |
|------|----------------------|
| Noise channels | depolarizing, dephasing, amplitude damping, bit flip |
| Qubit counts | 2, 3, 4 (GPU target intended to push to 8–20+) |
| Circuit depth | 10 → 200 (step 10) |
| Noise levels `p` | 0.001, 0.005, 0.01, 0.02, 0.05 |
| Observables | all-Z, all-X, mixed Pauli sum |
| Circuits per point | 3 (averaged) |

Each noise channel is a single-qubit Kraus channel applied after every gate (`h`, `x`, `rx`,
`ry`, `rz`, `cx`); for the two-qubit `cx` the channel is applied on the involved qubits so that
entangling gates carry more error than single-qubit gates.

---

## Install

Requires Python 3.10+.

```bash
pip install cudaq numpy scipy matplotlib pandas tqdm
```

`cudaq >= 0.8` is recommended. GPU targets additionally require a CUDA-capable NVIDIA GPU and the
matching CUDA toolkit — see the [CUDA-Q installation guide](https://nvidia.github.io/cuda-quantum/latest/using/install.html).

---

## Run

```bash
# Full study (CPU, exact density-matrix simulation)
python comprehensive_noise_study_cudaq.py

# GPU state-vector / trajectory simulation (much faster, stochastic for noisy runs)
CUDAQ_TARGET=nvidia python comprehensive_noise_study_cudaq.py
```

For a quick (~3 minute) smoke test, set `SMALL_CONFIG = True` near the top of the script. This
reduces the qubit counts, depths, noise levels, and channels so you can confirm the pipeline end
to end before launching the full sweep.

### Targets

| Target | Method | Notes |
|--------|--------|-------|
| `density-matrix-cpu` (default) | Exact density matrix | Supports all noise channels; analytic noisy expectation values; CPU-bound, so practical only for small `n`. |
| `nvidia` | State-vector on GPU | Much faster; noisy simulation uses trajectory sampling, so expectation values are stochastic and depend on shot count. |

Select the target with the `CUDAQ_TARGET` environment variable.

---

## Outputs

Everything is written under `./noise_study_results_cudaq/`:

| File / folder | Contents |
|---------------|----------|
| `all_results.csv` | Full raw dataset: `mean_error` and `std_error` for every (channel, n, p, observable, depth). |
| `all_results.npz` | The same data in NumPy archive form. |
| `fitted_parameters.csv` | Fitted `A`, `k` (with uncertainties and `R²`) for every configuration. |
| `plots/` | Error-vs-depth panels, one figure per (channel, qubit count). |
| `validation_plots/` | Scaling checks: `k` vs `p`, `k` vs `n`, and `A` vs `p`. |

---

## How the code is organised

| Section | Role |
|---------|------|
| `make_noise_channel`, `build_noise_model` | Construct CUDA-Q `NoiseModel`s per channel and per gate. |
| `sample_gate_sequence`, `build_kernel` | Pre-sample a random gate sequence, then materialise a CUDA-Q kernel from it so the same circuit can be run noiselessly and noisily. |
| `make_observable` | Build the all-Z, all-X, and mixed Pauli `SpinOperator`s. |
| `measure_error` | One circuit → ideal and noisy `cudaq.observe` → `|error|`. |
| `run_sweep` | Iterate over the full grid of configurations and depths. |
| `fit_one_curve`, `fit_all` | Least-squares fit of the saturating model to each curve. |
| `plot_per_config`, `plot_scaling_laws` | Generate the figures above. |

Randomness is seeded (`CONFIG["seed"]`) so runs are reproducible.

---

## Roadmap

This is where the project is headed — and what external support would accelerate:

1. **Scale up.** Move noisy simulation to the GPU trajectory backend and push qubit counts from
   the current 2–4 toward 8–20+, where the depth–noise tradeoff actually bites.
2. **Validate against theory.** For small `p`, the fitted rate `k` is expected to grow roughly
   linearly with `p` and to increase with system size. Compare the empirical fits against these
   analytic predictions and quantify where they break.
3. **Strengthen statistics.** Increase the number of random circuits per point well beyond 3 for
   cleaner curves and tighter error bars — affordable once simulation runs on GPU.
4. **Package it.** Tests, a tutorial notebook, and a documented API so others can drop the tool
   into their own noise studies.
5. **Connect to error mitigation.** The depth–noise characterisation is directly relevant to
   error-mitigation workflows such as [mitiq](https://github.com/unitaryfund/mitiq); explore
   integration.

---

## License

Released under the MIT License — see [`LICENSE`](LICENSE). Open by design: anyone can reproduce
the results or run the tool on their own circuits.

## Acknowledgements

Developed with support from the [Unitary Foundation](https://unitary.foundation/) microgrant
program. Built on [NVIDIA CUDA-Q](https://nvidia.github.io/cuda-quantum/).

## Citation

If this tool is useful in your work, please cite the repository:

```bibtex
@software{noise_depth_cudaq,
  author  = {Özgür Nazlı},
  title   = {Noise--Depth: a GPU-accelerated study of the noise--depth relationship in CUDA-Q},
  year    = {2026},
  url     = {https://github.com/OzgurNazli/Noise-Depth-Relation}
}
```
