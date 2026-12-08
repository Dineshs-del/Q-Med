"""Simulated two-qubit depolarizing noise sweep for VQE energy error vs. chemical accuracy.

Evaluates how Q-Med's VQE energy error scales with the simulated two-qubit depolarizing
error rate ``p_2q`` (using Qiskit Aer's depolarizing + readout noise model — simulated
noise, not real quantum hardware) and estimates where error crosses chemical accuracy
(1.6 mHa) via log-linear interpolation.
"""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from qiskit_aer.primitives import Estimator as AerEstimator

from qmed.active_space import prepare_benchmark_problem
from qmed.classical import run_benchmark_reference
from qmed.config import (
    DEFAULT_SHOTS,
    HIGH_RELIABILITY_ERROR_HA,
    NOISE_SWEEP_DEFAULT_P1Q_RATIO,
    NOISE_SWEEP_DEFAULT_P2Q_GRID,
    NOISE_SWEEP_DEFAULT_PATH,
    NOISE_SWEEP_DEFAULT_RO_RATIO,
    NOISE_SWEEP_DEFAULT_SEEDS,
    VARIATIONAL_BOUND_TOLERANCE_HA,
)
from qmed.vqe_runner import (
    build_ansatz,
    build_depolarizing_readout_noise_model,
    run_vqe_from_prepared,
)

SUPPORTED_NOISE_SWEEP_MODES = frozenset({"fixed_params", "reoptimize"})


@dataclass(frozen=True)
class NoiseSweepPoint:
    """Single noise-level evaluation point in a simulated depolarizing noise sweep."""

    p_2q: float
    p_1q: float
    p_ro: float
    mean_energy: float
    abs_error_mha: float
    std_mha: float
    n_seeds: int
    below_fci_flagged: bool = False
    min_energy: Optional[float] = None
    max_energy: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary for this noise-sweep point."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NoiseSweepPoint":
        """Reconstruct a NoiseSweepPoint from a parsed JSON dictionary."""
        return cls(
            p_2q=float(data["p_2q"]),
            p_1q=float(data["p_1q"]),
            p_ro=float(data["p_ro"]),
            mean_energy=float(data["mean_energy"]),
            abs_error_mha=float(data["abs_error_mha"]),
            std_mha=float(data["std_mha"]),
            n_seeds=int(data["n_seeds"]),
            below_fci_flagged=bool(data.get("below_fci_flagged", False)),
            min_energy=float(data["min_energy"]) if data.get("min_energy") is not None else None,
            max_energy=float(data["max_energy"]) if data.get("max_energy") is not None else None,
        )


@dataclass(frozen=True)
class NoiseSweepResult:
    """Complete result of a simulated depolarizing noise sweep against matched FCI/HF baselines."""

    points: List[NoiseSweepPoint]
    reference_energy_fci: float
    hf_energy: float
    chemical_accuracy_crossing_p2q: Optional[float]
    mode: str
    notes: List[str] = field(default_factory=list)
    molecule_id: str = "H2"
    chemical_accuracy_mha: float = round(HIGH_RELIABILITY_ERROR_HA * 1000.0, 2)
    p1q_ratio: float = NOISE_SWEEP_DEFAULT_P1Q_RATIO
    ro_ratio: float = NOISE_SWEEP_DEFAULT_RO_RATIO
    shots: int = DEFAULT_SHOTS

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary suitable for data/scans/noise_sweep_h2.json."""
        return {
            "molecule_id": self.molecule_id,
            "mode": self.mode,
            "reference_energy_fci": self.reference_energy_fci,
            "hf_energy": self.hf_energy,
            "chemical_accuracy_mha": self.chemical_accuracy_mha,
            "chemical_accuracy_crossing_p2q": self.chemical_accuracy_crossing_p2q,
            "p1q_ratio": self.p1q_ratio,
            "ro_ratio": self.ro_ratio,
            "shots": self.shots,
            "notes": list(self.notes),
            "points": [pt.to_dict() for pt in self.points],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NoiseSweepResult":
        """Reconstruct a NoiseSweepResult from a parsed JSON dictionary."""
        raw_cross = data.get("chemical_accuracy_crossing_p2q")
        return cls(
            points=[NoiseSweepPoint.from_dict(p) for p in data.get("points", [])],
            reference_energy_fci=float(data["reference_energy_fci"]),
            hf_energy=float(data["hf_energy"]),
            chemical_accuracy_crossing_p2q=float(raw_cross) if raw_cross is not None else None,
            mode=str(data["mode"]),
            notes=[str(n) for n in data.get("notes", [])],
            molecule_id=str(data.get("molecule_id", "H2")),
            chemical_accuracy_mha=float(
                data.get("chemical_accuracy_mha", round(HIGH_RELIABILITY_ERROR_HA * 1000.0, 2))
            ),
            p1q_ratio=float(data.get("p1q_ratio", NOISE_SWEEP_DEFAULT_P1Q_RATIO)),
            ro_ratio=float(data.get("ro_ratio", NOISE_SWEEP_DEFAULT_RO_RATIO)),
            shots=int(data.get("shots", DEFAULT_SHOTS)),
        )


def interpolate_chemical_accuracy_crossing(
    points: Sequence[NoiseSweepPoint],
    threshold_mha: float = HIGH_RELIABILITY_ERROR_HA * 1000.0,
) -> Tuple[Optional[float], str]:
    """Estimate the ``p_2q`` crossing at ``threshold_mha`` via log-linear interpolation.

    Interpolates ``abs_error_mha`` linearly as a function of ``log10(p_2q)`` between the
    first adjacent pair of ascending ``p_2q`` points that straddles ``threshold_mha``
    (default ``1.6 mHa``). Returns ``(crossing_p2q, explanatory_note)``.
    """
    valid = sorted(
        [p for p in points if p.p_2q > 0.0 and math.isfinite(p.abs_error_mha)],
        key=lambda p: p.p_2q,
    )
    if not valid:
        return (
            None,
            "No valid positive p_2q points were available to estimate a chemical-accuracy crossing.",
        )

    errors = [p.abs_error_mha for p in valid]
    if all(e < threshold_mha for e in errors):
        return (
            None,
            f"Mean simulated error stayed below chemical accuracy ({threshold_mha:.1f} mHa) "
            f"across the entire tested p_2q range [{valid[0].p_2q:.2e}, {valid[-1].p_2q:.2e}] "
            "(no crossing within grid).",
        )
    if all(e > threshold_mha for e in errors):
        return (
            None,
            f"Chemical accuracy ({threshold_mha:.1f} mHa) was not reached anywhere in the "
            f"tested p_2q range [{valid[0].p_2q:.2e}, {valid[-1].p_2q:.2e}]; even the lowest "
            f"tested rate ({valid[0].p_2q:.2e}) had {valid[0].abs_error_mha:.3f} mHa error.",
        )

    for idx in range(len(valid) - 1):
        p_lo, p_hi = valid[idx], valid[idx + 1]
        e_lo, e_hi = p_lo.abs_error_mha, p_hi.abs_error_mha
        if abs(e_lo - threshold_mha) <= 1e-12:
            return (
                float(p_lo.p_2q),
                f"Simulated error hit {threshold_mha:.1f} mHa directly at p_2q = {p_lo.p_2q:.3e}.",
            )
        if (e_lo < threshold_mha <= e_hi) or (e_lo > threshold_mha >= e_hi):
            if abs(e_hi - e_lo) <= 1e-15:
                crossing = float(p_lo.p_2q)
            else:
                frac = (threshold_mha - e_lo) / (e_hi - e_lo)
                log_p = math.log10(p_lo.p_2q) + frac * (
                    math.log10(p_hi.p_2q) - math.log10(p_lo.p_2q)
                )
                crossing = float(10.0 ** log_p)
            return (
                crossing,
                f"Log-linear interpolation estimates that simulated VQE error crosses chemical "
                f"accuracy ({threshold_mha:.1f} mHa) at p_2q ≈ {crossing:.3e} "
                "(simulated depolarizing + readout noise, not real quantum hardware).",
            )

    if abs(valid[-1].abs_error_mha - threshold_mha) <= 1e-12:
        return (
            float(valid[-1].p_2q),
            f"Simulated error hit {threshold_mha:.1f} mHa directly at p_2q = {valid[-1].p_2q:.3e}.",
        )

    return (
        None,
        f"No single crossing of {threshold_mha:.1f} mHa was identified across the tested p_2q grid.",
    )


def _evaluate_fixed_params_noisy_energy(
    ansatz: Any,
    qubit_op: Any,
    optimal_parameters: Sequence[float],
    energy_offset: float,
    noise_model: Any,
    num_qubits: int,
    seed: int,
    shots: int,
) -> float:
    """Evaluate a fixed parameterized ansatz under a Qiskit Aer noise model.

    Reuses the exact ``AerEstimator`` configuration from ``qmed.vqe_runner.run_vqe_from_prepared``
    so noise-sweep energies are directly comparable to Q-Med's multi-seed VQE benchmarks.
    """
    backend_options: Dict[str, Any] = {
        "noise_model": noise_model,
        "method": "statevector",
    }
    run_options: Dict[str, Any] = {
        "seed": int(seed),
        "shots": None,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        estimator = AerEstimator(
            backend_options=backend_options,
            run_options=run_options,
            approximation=True,
            skip_transpilation=True,
        )
        n_traj = 64 if num_qubits >= 6 else 256
        estimator._backend.set_options(
            shots=min(int(shots), n_traj),
            seed_simulator=int(seed),
        )
        job = estimator.run([ansatz], [qubit_op], [list(optimal_parameters)])
        est_result = job.result()

    electronic_energy = float(est_result.values[0].real)
    return electronic_energy + float(energy_offset)


def run_noise_sweep(
    molecule_id: str = "H2",
    p2q_grid: Optional[Sequence[float]] = None,
    p1q_ratio: float = NOISE_SWEEP_DEFAULT_P1Q_RATIO,
    ro_ratio: float = NOISE_SWEEP_DEFAULT_RO_RATIO,
    seeds: Sequence[int] = NOISE_SWEEP_DEFAULT_SEEDS,
    mode: str = "fixed_params",
    shots: int = DEFAULT_SHOTS,
    ideal_maxiter: int = 120,
    reopt_maxiter: int = 40,
    frozen_core: bool = True,
    active_space: Optional[Tuple[int, int]] = None,
    mapping: Optional[str] = None,
) -> NoiseSweepResult:
    """Sweep simulated two-qubit depolarizing error ``p_2q`` and measure VQE energy error.

    Args:
        molecule_id: Benchmark molecule ID (default ``"H2"``).
        p2q_grid: Sequence of two-qubit depolarizing error rates ``p_2q`` (defaults to
            ``NOISE_SWEEP_DEFAULT_P2Q_GRID`` in ``qmed/config.py``).
        p1q_ratio: Ratio ``p_1q / p_2q`` (default ``0.1``).
        ro_ratio: Ratio ``p_ro / p_2q`` (default ``1.5``).
        seeds: Random seeds evaluated per noise level (default ``(42, 43, 44)``).
        mode: ``"fixed_params"`` (fast default: run one ideal VQE per seed, then evaluate
            those optimal parameters at every noise rate) or ``"reoptimize"`` (opt-in:
            rerun noisy COBYLA VQE optimization at each noise level).
        shots: Requested shot budget passed to Qiskit Aer (default ``DEFAULT_SHOTS``).
        ideal_maxiter: Max SLSQP iterations for ideal VQE optimization.
        reopt_maxiter: Max COBYLA evaluations per point when ``mode="reoptimize"``.
        frozen_core: Whether to freeze core orbitals.
        active_space: Optional ``(active_electrons, active_orbitals)`` override.
        mapping: Optional fermion-to-qubit mapping override.

    Returns:
        :class:`NoiseSweepResult` with per-rate statistics, matched FCI/HF references,
        log-linear chemical-accuracy crossing estimate, and honesty/variational notes.
    """
    norm_mode = mode.strip().lower()
    if norm_mode not in SUPPORTED_NOISE_SWEEP_MODES:
        raise ValueError(
            f"Unsupported mode '{mode}'. Choose 'fixed_params' or 'reoptimize'."
        )

    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")

    grid = sorted(
        float(p) for p in (p2q_grid if p2q_grid is not None else NOISE_SWEEP_DEFAULT_P2Q_GRID)
    )
    if not grid:
        raise ValueError("p2q_grid must contain at least one error rate.")
    if any(p < 0.0 or p > 1.0 for p in grid):
        raise ValueError("All p_2q values must satisfy 0.0 <= p_2q <= 1.0.")

    # 1. Matched PySCF classical references (HF and exact FCI/CASCI)
    matched_ref = run_benchmark_reference(
        molecule_id,
        frozen_core=frozen_core,
        active_space=active_space,
    )
    if matched_ref.fci_energy is None:
        raise RuntimeError(
            f"Matched exact FCI/CASCI reference is required for noise sweep on '{molecule_id}'."
        )
    ref_fci = float(matched_ref.fci_energy)
    ref_hf = float(matched_ref.hf_energy)

    # 2. Prepare quantum problem and build the exact VQE ansatz
    prepared = prepare_benchmark_problem(
        benchmark=molecule_id,
        frozen_core=frozen_core,
        active_space=active_space,
        mapping=mapping,
    )
    ansatz, _ = build_ansatz(prepared=prepared, ansatz_type="UCCSD", reps=1)

    # 3. Run ideal VQE once per seed to obtain optimal parameters (used in fixed_params
    #    evaluation and as consistent warm starts when comparing reoptimize mode)
    ideal_runs = [
        run_vqe_from_prepared(
            prepared=prepared,
            ansatz_type="UCCSD",
            optimizer_name="SLSQP",
            seed=s,
            maxiter=int(ideal_maxiter),
            shots=None,
            noise_model="ideal",
            noise_model_name="ideal",
            matched_reference_energy=ref_fci,
            full_frozen_core_energy=ref_fci,
        )
        for s in seed_list
    ]

    sweep_points: List[NoiseSweepPoint] = []
    notes: List[str] = [
        "All values come from simulated Qiskit Aer depolarizing + readout noise "
        "(not real quantum hardware) and do not demonstrate quantum advantage.",
        f"Noise scaling ratios: p_1q = {p1q_ratio:.3g} * p_2q, p_ro = {ro_ratio:.3g} * p_2q "
        f"(clamped to valid probability bounds). Evaluation mode: '{norm_mode}'.",
    ]
    if norm_mode == "fixed_params":
        notes.append(
            "In 'fixed_params' mode, ideal UCCSD parameters are optimized once per seed "
            "and evaluated at every noise rate to isolate circuit noise damage."
        )
    else:
        notes.append(
            f"In 'reoptimize' mode, noisy COBYLA VQE (maxiter={int(reopt_maxiter)}) is rerun "
            "at each noise rate."
        )

    for p_2q in grid:
        p_1q = min(1.0, max(0.0, float(p_2q) * float(p1q_ratio)))
        p_ro = min(0.5, max(0.0, float(p_2q) * float(ro_ratio)))
        noise_model = build_depolarizing_readout_noise_model(
            p_1q=p_1q,
            p_2q=p_2q,
            p_ro=p_ro,
        )

        seed_energies: List[float] = []
        for s, ideal_run in zip(seed_list, ideal_runs):
            if norm_mode == "fixed_params":
                e_noisy = _evaluate_fixed_params_noisy_energy(
                    ansatz=ansatz,
                    qubit_op=prepared.qubit_op,
                    optimal_parameters=ideal_run.optimal_parameters,
                    energy_offset=ideal_run.energy_offset,
                    noise_model=noise_model,
                    num_qubits=prepared.summary.num_qubits,
                    seed=s,
                    shots=int(shots),
                )
            else:
                noisy_run = run_vqe_from_prepared(
                    prepared=prepared,
                    ansatz_type="UCCSD",
                    optimizer_name="COBYLA",
                    seed=s,
                    maxiter=int(reopt_maxiter),
                    shots=int(shots),
                    noise_model=noise_model,
                    noise_model_name=f"depol_p2q_{p_2q:.2e}",
                    initial_point=ideal_run.optimal_parameters,
                    matched_reference_energy=ref_fci,
                    full_frozen_core_energy=ref_fci,
                )
                e_noisy = float(noisy_run.vqe_energy)
            seed_energies.append(e_noisy)

        arr = np.array(seed_energies, dtype=float)
        mean_e = float(np.mean(arr))
        min_e = float(np.min(arr))
        max_e = float(np.max(arr))
        abs_err_mha = abs(mean_e - ref_fci) * 1000.0
        std_mha = (float(np.std(arr, ddof=1)) * 1000.0) if len(seed_energies) > 1 else 0.0

        below_fci = bool(min_e < ref_fci - VARIATIONAL_BOUND_TOLERANCE_HA)
        if below_fci:
            notes.append(
                f"VARIATIONAL_FLAG (p_2q={p_2q:.2e}): Simulated noisy energy "
                f"({min_e:.8f} Ha) fell below matched FCI ({ref_fci:.8f} Ha) by "
                f"{(ref_fci - min_e) * 1000.0:.4f} mHa due to depolarizing leakage or "
                "finite-trajectory variance."
            )

        sweep_points.append(
            NoiseSweepPoint(
                p_2q=float(p_2q),
                p_1q=float(p_1q),
                p_ro=float(p_ro),
                mean_energy=mean_e,
                abs_error_mha=abs_err_mha,
                std_mha=std_mha,
                n_seeds=len(seed_energies),
                below_fci_flagged=below_fci,
                min_energy=min_e,
                max_energy=max_e,
            )
        )

    chem_acc_mha = HIGH_RELIABILITY_ERROR_HA * 1000.0
    crossing_p2q, crossing_note = interpolate_chemical_accuracy_crossing(
        sweep_points,
        threshold_mha=chem_acc_mha,
    )
    notes.append(crossing_note)

    return NoiseSweepResult(
        points=sweep_points,
        reference_energy_fci=ref_fci,
        hf_energy=ref_hf,
        chemical_accuracy_crossing_p2q=crossing_p2q,
        mode=norm_mode,
        notes=notes,
        molecule_id=matched_ref.molecule_id,
        chemical_accuracy_mha=round(chem_acc_mha, 2),
        p1q_ratio=float(p1q_ratio),
        ro_ratio=float(ro_ratio),
        shots=int(shots),
    )


def save_noise_sweep_json(
    result: NoiseSweepResult,
    output_path: Optional[Union[Path, str]] = None,
) -> Path:
    """Save a NoiseSweepResult to JSON (default: ``data/scans/noise_sweep_h2.json``)."""
    resolved = Path(output_path) if output_path is not None else NOISE_SWEEP_DEFAULT_PATH
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)
    return resolved


def load_noise_sweep_json(
    input_path: Optional[Union[Path, str]] = None,
) -> Optional[NoiseSweepResult]:
    """Load a previously saved NoiseSweepResult JSON file, returning None if absent."""
    resolved = Path(input_path) if input_path is not None else NOISE_SWEEP_DEFAULT_PATH
    if not resolved.exists():
        return None
    with resolved.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return NoiseSweepResult.from_dict(payload)
