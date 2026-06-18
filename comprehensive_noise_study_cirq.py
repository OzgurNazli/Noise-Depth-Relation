"""
comprehensive_noise_study_cirq.py
==================================

Comprehensive depth-vs-noise study that addresses the scientific limitations
of the original notebook:

  (1) MULTIPLE NOISE TYPES
        Empirically validates the taxonomy by running the same study with
        depolarizing, dephasing (phase damping), amplitude damping, and
        bit-flip noise channels.

  (2) VARIABLE QUBIT COUNTS
        Tests n in {2, 3, 4} so the predicted scaling  k ~ n·p  can be
        verified directly from the data.

  (3) EXTENDED DEPTH RANGE
        Depths 10 -> 200 (vs. 20 -> 79 originally) so the saturation
        plateau is actually observed, not extrapolated.

  (4) VARIABLE NOISE LEVELS
        p in {0.001, 0.005, 0.01, 0.02, 0.05} so the fitted rate k can be
        plotted against p to confirm linear scaling.

  (5) MULTIPLE OBSERVABLES
        Three observables (all-Z, mixed Pauli, all-X) are measured on every
        circuit so observable-dependence of the noise floor is quantified.

Outputs (all saved under ./noise_study_results/):
  - all_results.npz           full raw dataset (depth, error, std, ...)
  - fitted_parameters.csv     A and k fitted to E(d) = A(1 - e^{-kd})
  - plots/                    PNG figures for each (noise_type, n, p) panel
  - validation_plots/         scaling-law validation:  k vs p,  k vs n

Runtime:
  ~15-30 minutes on a laptop (no GPU required). Use the small_config
  flag at the bottom of CONFIG for a fast (~3 min) smoke test.

Dependencies:
  cirq>=1.4,  numpy,  scipy,  matplotlib,  tqdm,  pandas
"""

# ─── IMPORTS ──────────────────────────────────────────────────────────────
import os
import json
import random
from pathlib import Path
from itertools import product

import numpy as np
import cirq
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from tqdm import tqdm


# ─── CONFIGURATION ────────────────────────────────────────────────────────
# Edit values here, not deeper in the code.  The 'small_config' flag flips
# every list to a 1-2 element version for a quick smoke test.

SMALL_CONFIG = False     # True = ~3 min smoke test;  False = full study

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
CONFIG["output_dir"] = "noise_study_results"

random.seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

OUT = Path(CONFIG["output_dir"])
(OUT / "plots").mkdir(parents=True, exist_ok=True)
(OUT / "validation_plots").mkdir(parents=True, exist_ok=True)


# ─── NOISE CHANNEL FACTORY ────────────────────────────────────────────────
def get_noise_channel(noise_type: str, p: float):
    """Return a Cirq single-qubit noise gate for the requested type."""
    if p <= 0:
        return None
    if noise_type == "depolarizing":
        return cirq.depolarize(p)
    if noise_type == "dephasing":
        return cirq.phase_damp(p)
    if noise_type == "amplitude_damping":
        return cirq.amplitude_damp(p)
    if noise_type == "bit_flip":
        return cirq.bit_flip(p)
    raise ValueError(f"Unknown noise type: {noise_type}")


# ─── CIRCUIT GENERATION ───────────────────────────────────────────────────
# We separate "circuit structure" (deterministic given seed) from "noise"
# so the noisy and ideal circuits are exactly matched.

def sample_circuit_structure(num_qubits: int, depth: int, rng: random.Random,
                             np_rng: np.random.Generator):
    """
    Build a list of operations (no noise) for a random parameterized circuit.

    Returns a list of (cirq.Operation, list_of_affected_qubits) tuples
    so we can later insert noise channels at the right places.
    """
    qubits = cirq.LineQubit.range(num_qubits)
    ops = []
    for _ in range(depth):
        # Single-qubit Clifford layer
        for q in qubits:
            gate = rng.choice([cirq.H, cirq.X])
            ops.append((gate.on(q), [q]))
        # Entangling layer
        n_entanglers = max(1, num_qubits // 3)
        for _ in range(n_entanglers):
            if num_qubits >= 2:
                ctl, tgt = rng.sample(list(qubits), 2)
                angle = float(np_rng.uniform(0, 2 * np.pi))
                rotation = rng.choice([cirq.rx(angle), cirq.ry(angle), cirq.rz(angle)])
                ops.append((cirq.ControlledGate(rotation).on(ctl, tgt), [ctl, tgt]))
    return qubits, ops


def build_circuit(qubits, ops, noise_type=None, noise_level=0.0):
    """
    Materialize a Cirq circuit from operations, optionally inserting a noise
    channel on every affected qubit after every gate.
    """
    circuit = cirq.Circuit()
    noise_gate = get_noise_channel(noise_type, noise_level)
    for op, affected in ops:
        circuit.append(op)
        if noise_gate is not None:
            for q in affected:
                circuit.append(noise_gate.on(q))
    return circuit


# ─── OBSERVABLES ──────────────────────────────────────────────────────────
# Three observables span different physical content:
#   - "all_z"   : Z^n     (population observable)
#   - "all_x"   : X^n     (coherence observable)
#   - "mixed"   : sum of non-commuting Paulis with non-trivial coefficients

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)


def _kron_list(ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def get_observable(num_qubits: int, kind: str) -> np.ndarray:
    """Build the dense matrix of the requested observable."""
    if kind == "all_z":
        return _kron_list([_Z] * num_qubits)
    if kind == "all_x":
        return _kron_list([_X] * num_qubits)
    if kind == "mixed":
        # ZZ...I  -  1.75 X I...I  +  0.50 I...YY      (truncated/padded as needed)
        terms = []
        zz = [_Z, _Z] + [_I] * (num_qubits - 2) if num_qubits >= 2 else [_Z]
        terms.append(_kron_list(zz[:num_qubits]))
        x_first = [_X] + [_I] * (num_qubits - 1)
        terms.append(-1.75 * _kron_list(x_first[:num_qubits]))
        if num_qubits >= 2:
            yy = [_I] * (num_qubits - 2) + [_Y, _Y]
            terms.append(0.50 * _kron_list(yy[-num_qubits:]))
        return sum(terms)
    raise ValueError(f"Unknown observable kind: {kind}")


OBSERVABLE_KINDS = ["all_z", "all_x", "mixed"]


# ─── CORE EXPERIMENT ──────────────────────────────────────────────────────
def measure_error(num_qubits, depth, noise_type, noise_level, obs_kind, rng, np_rng):
    """
    Generate one random circuit, simulate ideal and noisy density matrices,
    return |Tr(O rho_noisy) - Tr(O rho_ideal)| for the chosen observable.
    """
    qubits, ops = sample_circuit_structure(num_qubits, depth, rng, np_rng)

    noisy_circ = build_circuit(qubits, ops, noise_type, noise_level)
    ideal_circ = build_circuit(qubits, ops, None, 0.0)

    sim = cirq.DensityMatrixSimulator()
    rho_noisy = sim.simulate(noisy_circ).final_density_matrix
    rho_ideal = sim.simulate(ideal_circ).final_density_matrix

    O = get_observable(num_qubits, obs_kind)
    exp_noisy = np.trace(O @ rho_noisy).real
    exp_ideal = np.trace(O @ rho_ideal).real
    return abs(exp_noisy - exp_ideal)


# ─── RUN THE FULL SWEEP ───────────────────────────────────────────────────
def run_sweep(config):
    """Iterate every (noise_type, n, p, obs, depth) combination."""
    records = []
    combinations = list(product(
        config["noise_types"],
        config["qubit_counts"],
        config["noise_levels"],
        OBSERVABLE_KINDS,
    ))
    total = len(combinations) * len(config["depths"]) * config["num_circuits"]
    print(f"Running {total:,} simulations across {len(combinations)} configs")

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


# ─── ANALYSIS: FIT SATURATING EXPONENTIAL ─────────────────────────────────
def saturating(d, A, k):
    return A * (1 - np.exp(-k * d))


def fit_one_curve(depths, errors):
    """Fit E(d) = A(1 - e^{-kd}).  Returns (A, k, A_err, k_err, R2)."""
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
    """Fit one (A, k) per (noise_type, n, p, observable) combination."""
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


# ─── PLOTTING ─────────────────────────────────────────────────────────────
def plot_per_config(df):
    """One PNG per (noise_type, num_qubits): all p and observables on it."""
    for (noise_type, n_qubits), sub in df.groupby(["noise_type", "num_qubits"]):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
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
        fig.suptitle(f"{noise_type}, n={n_qubits} qubits", fontsize=13)
        plt.tight_layout()
        path = OUT / "plots" / f"{noise_type}_n{n_qubits}.png"
        plt.savefig(path, dpi=130)
        plt.close()


def plot_scaling_laws(fits_df):
    """Validate predicted scaling:  k ~ p  (linear)  and  k ~ n*p."""
    # Use mixed observable for cleanest results
    df = fits_df[fits_df["observable"] == "mixed"]

    # (A) k vs p, one line per (noise_type, n_qubits)
    fig, ax = plt.subplots(figsize=(9, 6))
    for (nt, n), sub in df.groupby(["noise_type", "num_qubits"]):
        sub = sub.sort_values("noise_level")
        ax.plot(sub["noise_level"], sub["k"], "o-",
                label=f"{nt}, n={n}", alpha=0.85)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Noise level p")
    ax.set_ylabel("Fitted rate k")
    ax.set_title("Scaling validation: k vs p  (linear law would be slope=1)")
    ax.grid(alpha=0.3, which="both", linestyle="--")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "validation_plots" / "k_vs_p.png", dpi=140)
    plt.close()

    # (B) k vs n for fixed p, one line per noise_type
    fig, axes = plt.subplots(1, len(df["noise_level"].unique()),
                             figsize=(4 * len(df["noise_level"].unique()), 4),
                             sharey=True)
    if not hasattr(axes, "__len__"):
        axes = [axes]
    for ax, p in zip(axes, sorted(df["noise_level"].unique())):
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

    # (C) Saturation A vs p
    fig, ax = plt.subplots(figsize=(9, 6))
    for (nt, n), sub in df.groupby(["noise_type", "num_qubits"]):
        sub = sub.sort_values("noise_level")
        ax.plot(sub["noise_level"], sub["A"], "s-",
                label=f"{nt}, n={n}", alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("Noise level p")
    ax.set_ylabel("Saturation value A")
    ax.set_title("Saturation A vs p across noise types")
    ax.grid(alpha=0.3, which="both", linestyle="--")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(OUT / "validation_plots" / "A_vs_p.png", dpi=140)
    plt.close()


# ─── MAIN ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Comprehensive depth-vs-noise study (Cirq + NumPy)")
    print("=" * 60)
    print(json.dumps(CONFIG, indent=2, default=str))
    print()

    records = run_sweep(CONFIG)
    df = pd.DataFrame(records)

    # Save raw data
    df.to_csv(OUT / "all_results.csv", index=False)
    np.savez(OUT / "all_results.npz", **{c: df[c].values for c in df.columns})
    print(f"\nRaw data saved: {OUT / 'all_results.csv'}")

    # Fit saturating exponential to every curve
    fits = fit_all(df)
    fits.to_csv(OUT / "fitted_parameters.csv", index=False)
    print(f"Fitted parameters saved: {OUT / 'fitted_parameters.csv'}")

    # Plot per-config curves and scaling-law validations
    plot_per_config(df)
    plot_scaling_laws(fits)
    print(f"\nPlots saved in {OUT / 'plots'} and {OUT / 'validation_plots'}")

    # Print summary table to stdout
    print("\nFitted parameters (mixed observable only):")
    print(fits[fits["observable"] == "mixed"].to_string(index=False))


if __name__ == "__main__":
    main()
