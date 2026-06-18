"""
comprehensive_noise_study_cudaq.py
===================================

Same comprehensive depth-vs-noise study as the Cirq version, but rewritten
in NVIDIA's CUDA-Q framework so it can take advantage of GPU acceleration.

Same five scientific goals:
  (1) MULTIPLE NOISE TYPES        : depolarizing, dephasing, amplitude damping, bit flip
  (2) VARIABLE QUBIT COUNTS       : 2, 3, 4  (push to 6 or 8 with GPU target)
  (3) EXTENDED DEPTH RANGE        : 10 -> 200
  (4) VARIABLE NOISE LEVELS       : 0.001 .. 0.05
  (5) MULTIPLE OBSERVABLES        : all-Z, all-X, mixed Pauli sum

Key CUDA-Q features used:
  - cudaq.make_kernel()           dynamic kernel construction so we can build
                                  random circuits without writing a decorated
                                  kernel function per circuit
  - cudaq.NoiseModel              channel-based noise applied per gate name
  - cudaq.observe(kernel, H, ...) one-shot expectation value of a Pauli sum
  - cudaq.set_target('density-matrix-cpu')   exact density-matrix simulation
                                  swap to 'nvidia' for state-vector on GPU

Targets:
  density-matrix-cpu  : exact, CPU, supports all noise channels
  nvidia              : state-vector, GPU, much faster but stochastic (sampling)
                        for noisy simulation, use 'nvidia-mqpu' if available

Run:
  python comprehensive_noise_study_cudaq.py
  (or)  CUDAQ_TARGET=nvidia python comprehensive_noise_study_cudaq.py

Outputs (under ./noise_study_results_cudaq/):
  - all_results.csv               full raw dataset
  - fitted_parameters.csv         A, k for each (n, p, noise_type, obs)
  - plots/, validation_plots/     same panels as the Cirq version

Dependencies:
  cudaq >= 0.8, numpy, scipy, matplotlib, pandas, tqdm
"""

# ─── IMPORTS ──────────────────────────────────────────────────────────────
import os
import json
import random
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from tqdm import tqdm

import cudaq
from cudaq import spin


# ─── CONFIGURATION ────────────────────────────────────────────────────────
SMALL_CONFIG = False     # True = ~3 min smoke test, False = full study

if SMALL_CONFIG:
    CONFIG = {
        "qubit_counts":  [2, 3],
        "depths":        list(range(10, 81, 10)),
        "noise_levels":  [0.005, 0.02],
        "noise_types":   ["depolarizing", "dephasing"],
        "num_circuits":  2,
    }
else:
    CONFIG = {
        "qubit_counts":  [2, 3, 4],
        "depths":        list(range(10, 201, 10)),
        "noise_levels":  [0.001, 0.005, 0.01, 0.02, 0.05],
        "noise_types":   ["depolarizing", "dephasing",
                          "amplitude_damping", "bit_flip"],
        "num_circuits":  3,
    }

CONFIG["seed"]       = 42
CONFIG["output_dir"] = "noise_study_results_cudaq"
CONFIG["target"]     = os.environ.get("CUDAQ_TARGET", "density-matrix-cpu")

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

OUT = Path(CONFIG["output_dir"])
(OUT / "plots").mkdir(parents=True, exist_ok=True)
(OUT / "validation_plots").mkdir(parents=True, exist_ok=True)

# Density-matrix backend is required for analytic noisy expectation values.
# The 'nvidia' GPU target uses trajectory sampling for noisy simulation.
cudaq.set_target(CONFIG["target"])
print(f"CUDA-Q target: {cudaq.get_target().name}")


# ─── NOISE CHANNEL FACTORY ────────────────────────────────────────────────
def make_noise_channel(noise_type: str, p: float):
    """
    Return a CUDA-Q single-qubit Kraus channel for the requested noise type.

    CUDA-Q channels:
      DepolarizationChannel(p)    : depolarizing noise
      PhaseFlipChannel(p)         : dephasing (Z-error with probability p)
      AmplitudeDampingChannel(p)  : T1-style energy relaxation
      BitFlipChannel(p)           : bit-flip (X-error with probability p)
    """
    if p <= 0:
        return None
    if noise_type == "depolarizing":
        return cudaq.DepolarizationChannel(p)
    if noise_type == "dephasing":
        return cudaq.PhaseFlipChannel(p)
    if noise_type == "amplitude_damping":
        return cudaq.AmplitudeDampingChannel(p)
    if noise_type == "bit_flip":
        return cudaq.BitFlipChannel(p)
    raise ValueError(f"Unknown noise type: {noise_type}")


def build_noise_model(num_qubits: int, noise_type: str, p: float,
                      gate_names=("h", "x", "rx", "ry", "rz", "cx")):
    """
    Build a CUDA-Q NoiseModel that applies the given channel after every
    instance of every gate in `gate_names` on every qubit.

    For CX gates the channel is applied to BOTH the control and target qubits
    so that two-qubit gates carry roughly twice the per-gate error of single-
    qubit gates, matching the convention used in the Cirq script.
    """
    noise = cudaq.NoiseModel()
    channel = make_noise_channel(noise_type, p)
    if channel is None:
        return noise   # empty noise model = noiseless

    for gate in gate_names:
        if gate == "cx":
            # 2-qubit gate: apply single-qubit noise on both qubits
            for c in range(num_qubits):
                for t in range(num_qubits):
                    if c != t:
                        noise.add_channel(gate, [c, t], channel)   # on control
                        noise.add_channel(gate, [c, t], channel)   # on target
        else:
            for q in range(num_qubits):
                noise.add_channel(gate, [q], channel)
    return noise


# ─── CIRCUIT GENERATION ───────────────────────────────────────────────────
def sample_gate_sequence(num_qubits: int, depth: int, rng: random.Random,
                         np_rng: np.random.Generator):
    """
    Pre-sample the random gate sequence in Python so the same sequence can be
    replayed by build_kernel() noiselessly or noisily.

    Returns a list of (gate_kind, *args) tuples for the kernel builder.
        ("h", q)                   : Hadamard on qubit q
        ("x", q)                   : Pauli X on qubit q
        ("rot", axis, angle, q)    : single-qubit rotation about axis
        ("cx", ctl, tgt)           : CNOT
    """
    seq = []
    for _ in range(depth):
        # Single-qubit Clifford layer
        for q in range(num_qubits):
            gate = rng.choice(["h", "x"])
            seq.append((gate, q))
        # Entangling layer: parameterized via rotation BEFORE a CNOT
        n_entanglers = max(1, num_qubits // 3)
        for _ in range(n_entanglers):
            if num_qubits >= 2:
                ctl, tgt = rng.sample(range(num_qubits), 2)
                axis = rng.choice(["x", "y", "z"])
                angle = float(np_rng.uniform(0, 2 * np.pi))
                seq.append(("rot", axis, angle, ctl))
                seq.append(("cx", ctl, tgt))
    return seq


def build_kernel(num_qubits: int, gate_seq):
    """
    Materialize a CUDA-Q kernel from a pre-sampled gate sequence.
    Uses make_kernel() so the structure is data-driven.
    """
    kernel = cudaq.make_kernel()
    qubits = kernel.qalloc(num_qubits)

    for op in gate_seq:
        if op[0] == "h":
            kernel.h(qubits[op[1]])
        elif op[0] == "x":
            kernel.x(qubits[op[1]])
        elif op[0] == "rot":
            _, axis, angle, q = op
            if axis == "x":
                kernel.rx(angle, qubits[q])
            elif axis == "y":
                kernel.ry(angle, qubits[q])
            else:
                kernel.rz(angle, qubits[q])
        elif op[0] == "cx":
            _, c, t = op
            kernel.cx(qubits[c], qubits[t])
    return kernel


# ─── OBSERVABLES ──────────────────────────────────────────────────────────
def make_observable(num_qubits: int, kind: str):
    """
    Build a CUDA-Q SpinOperator for the requested observable kind.

    CUDA-Q SpinOperators are constructed by multiplying/adding spin.x, spin.y,
    spin.z, spin.i operations on specified qubit indices.
    """
    if kind == "all_z":
        op = spin.z(0)
        for q in range(1, num_qubits):
            op *= spin.z(q)
        return op

    if kind == "all_x":
        op = spin.x(0)
        for q in range(1, num_qubits):
            op *= spin.x(q)
        return op

    if kind == "mixed":
        # ZZ I I ... - 1.75 X I I ... + 0.5 I I ... YY
        zz = spin.z(0) * spin.z(1) if num_qubits >= 2 else spin.z(0)
        x_first = spin.x(0)
        terms = zz - 1.75 * x_first
        if num_qubits >= 2:
            yy = spin.y(num_qubits - 2) * spin.y(num_qubits - 1)
            terms = terms + 0.5 * yy
        return terms

    raise ValueError(f"Unknown observable kind: {kind}")


OBSERVABLE_KINDS = ["all_z", "all_x", "mixed"]


# ─── CORE EXPERIMENT ──────────────────────────────────────────────────────
def measure_error(num_qubits, depth, noise_type, noise_level, obs_kind,
                  rng, np_rng):
    """
    Build one random circuit, compute ideal and noisy expectation values
    of the requested observable, and return |error|.
    """
    seq = sample_gate_sequence(num_qubits, depth, rng, np_rng)
    kernel = build_kernel(num_qubits, seq)
    H = make_observable(num_qubits, obs_kind)

    # Ideal: empty noise model
    ideal_result = cudaq.observe(kernel, H)
    exp_ideal = ideal_result.expectation()

    # Noisy
    noise_model = build_noise_model(num_qubits, noise_type, noise_level)
    noisy_result = cudaq.observe(kernel, H, noise_model=noise_model)
    exp_noisy = noisy_result.expectation()

    return abs(exp_noisy - exp_ideal)


# ─── RUN THE FULL SWEEP ───────────────────────────────────────────────────
def run_sweep(config):
    records = []
    combinations = list(product(
        config["noise_types"],
        config["qubit_counts"],
        config["noise_levels"],
        OBSERVABLE_KINDS,
    ))
    total = len(combinations) * len(config["depths"]) * config["num_circuits"]
    print(f"Running {total:,} CUDA-Q simulations across {len(combinations)} configs")

    pbar = tqdm(total=total, desc="Simulations")
    for noise_type, n_qubits, p, obs_kind in combinations:
        for depth in config["depths"]:
            errors = []
            for c_idx in range(config["num_circuits"]):
                rng    = random.Random(config["seed"] + 1000 * c_idx + depth)
                np_rng = np.random.default_rng(config["seed"] + 1000 * c_idx + depth)
                err = measure_error(n_qubits, depth, noise_type, p,
                                    obs_kind, rng, np_rng)
                errors.append(err)
                pbar.update(1)
            records.append({
                "noise_type":  noise_type,
                "num_qubits":  n_qubits,
                "noise_level": p,
                "observable":  obs_kind,
                "depth":       depth,
                "mean_error":  float(np.mean(errors)),
                "std_error":   float(np.std(errors, ddof=1) if len(errors) > 1 else 0.0),
            })
    pbar.close()
    return records


# ─── ANALYSIS  (identical to Cirq version) ────────────────────────────────
def saturating(d, A, k):
    return A * (1 - np.exp(-k * d))


def fit_one_curve(depths, errors):
    try:
        popt, pcov = curve_fit(
            saturating, depths, errors,
            p0=[max(errors), 0.05],
            bounds=([0, 0], [10, 1]),
            maxfev=10000,
        )
        perr = np.sqrt(np.diag(pcov))
        pred = saturating(np.asarray(depths), *popt)
        ss_res = np.sum((np.asarray(errors) - pred) ** 2)
        ss_tot = np.sum((np.asarray(errors) - np.mean(errors)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return popt[0], popt[1], perr[0], perr[1], r2
    except Exception:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")


def fit_all(df):
    fits = []
    keys = ["noise_type", "num_qubits", "noise_level", "observable"]
    for key, sub in df.groupby(keys):
        sub = sub.sort_values("depth")
        A, k, A_err, k_err, r2 = fit_one_curve(
            sub["depth"].values, sub["mean_error"].values
        )
        rec = dict(zip(keys, key))
        rec.update(dict(A=A, k=k, A_err=A_err, k_err=k_err, R2=r2))
        fits.append(rec)
    return pd.DataFrame(fits)


# ─── PLOTTING  (identical structure to the Cirq version) ─────────────────
def plot_per_config(df):
    for (noise_type, n_qubits), sub in df.groupby(["noise_type", "num_qubits"]):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, obs_kind in zip(axes, OBSERVABLE_KINDS):
            obs_sub = sub[sub["observable"] == obs_kind]
            for p, p_sub in obs_sub.groupby("noise_level"):
                p_sub = p_sub.sort_values("depth")
                ax.errorbar(
                    p_sub["depth"], p_sub["mean_error"],
                    yerr=p_sub["std_error"],
                    fmt="o-", capsize=2, markersize=4,
                    label=f"p={p}", alpha=0.85,
                )
            ax.set_xlabel("Depth")
            ax.set_ylabel("|error|")
            ax.set_title(f"{obs_kind}")
            ax.grid(alpha=0.3, linestyle="--")
            ax.legend(fontsize=8)
        fig.suptitle(f"[CUDA-Q]  {noise_type}, n={n_qubits} qubits", fontsize=13)
        plt.tight_layout()
        plt.savefig(OUT / "plots" / f"{noise_type}_n{n_qubits}.png", dpi=130)
        plt.close()


def plot_scaling_laws(fits_df):
    df = fits_df[fits_df["observable"] == "mixed"]

    # k vs p
    fig, ax = plt.subplots(figsize=(9, 6))
    for (nt, n), sub in df.groupby(["noise_type", "num_qubits"]):
        sub = sub.sort_values("noise_level")
        ax.plot(sub["noise_level"], sub["k"], "o-",
                label=f"{nt}, n={n}", alpha=0.85)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Noise level p")
    ax.set_ylabel("Fitted rate k")
    ax.set_title("[CUDA-Q] Scaling validation:  k vs p")
    ax.grid(alpha=0.3, which="both", linestyle="--")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "validation_plots" / "k_vs_p.png", dpi=140)
    plt.close()

    # k vs n
    n_levels = sorted(df["noise_level"].unique())
    fig, axes = plt.subplots(1, len(n_levels),
                             figsize=(4 * len(n_levels), 4), sharey=True)
    if not hasattr(axes, "__len__"):
        axes = [axes]
    for ax, p in zip(axes, n_levels):
        sub_p = df[df["noise_level"] == p]
        for nt, sub_nt in sub_p.groupby("noise_type"):
            sub_nt = sub_nt.sort_values("num_qubits")
            ax.plot(sub_nt["num_qubits"], sub_nt["k"], "o-",
                    label=nt, alpha=0.85)
        ax.set_xlabel("Number of qubits n")
        ax.set_ylabel("Fitted rate k")
        ax.set_title(f"p = {p}")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "validation_plots" / "k_vs_n.png", dpi=140)
    plt.close()

    # A vs p
    fig, ax = plt.subplots(figsize=(9, 6))
    for (nt, n), sub in df.groupby(["noise_type", "num_qubits"]):
        sub = sub.sort_values("noise_level")
        ax.plot(sub["noise_level"], sub["A"], "s-",
                label=f"{nt}, n={n}", alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("Noise level p")
    ax.set_ylabel("Saturation A")
    ax.set_title("[CUDA-Q] Saturation A vs p")
    ax.grid(alpha=0.3, which="both", linestyle="--")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "validation_plots" / "A_vs_p.png", dpi=140)
    plt.close()


# ─── MAIN ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Comprehensive depth-vs-noise study (CUDA-Q)")
    print("=" * 60)
    print(json.dumps(CONFIG, indent=2, default=str))
    print()

    records = run_sweep(CONFIG)
    df = pd.DataFrame(records)

    df.to_csv(OUT / "all_results.csv", index=False)
    np.savez(OUT / "all_results.npz", **{c: df[c].values for c in df.columns})
    print(f"\nRaw data saved: {OUT / 'all_results.csv'}")

    fits = fit_all(df)
    fits.to_csv(OUT / "fitted_parameters.csv", index=False)
    print(f"Fitted parameters saved: {OUT / 'fitted_parameters.csv'}")

    plot_per_config(df)
    plot_scaling_laws(fits)
    print(f"\nPlots saved in {OUT / 'plots'} and {OUT / 'validation_plots'}")

    print("\nFitted parameters (mixed observable only):")
    print(fits[fits["observable"] == "mixed"].to_string(index=False))


if __name__ == "__main__":
    main()
