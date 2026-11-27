"""Multi-seed VQE benchmark aggregation, reliability labels, advantage verdicts, and bond-dissociation scans."""

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from qmed.active_space import prepare_active_space_problem, prepare_benchmark_problem
from qmed.classical import run_benchmark_reference, run_classical_reference
from qmed.config import (
    DATA_DIR,
    DEFAULT_BASIS,
    DEFAULT_BENCHMARK_SEEDS,
    DEFAULT_HYBRID_ACTIVE_SPACE,
    DEFAULT_SHOTS,
    HIGH_RELIABILITY_ERROR_HA,
    HIGH_RELIABILITY_UNCERTAINTY_HA,
    LOW_RELIABILITY_ERROR_HA,
    MAX_ACTIVE_SPACE_ERROR_FOR_HIGH_MHA,
    MEDIUM_RELIABILITY_ERROR_HA,
    MIN_SEEDS_FOR_VERDICT,
    VARIATIONAL_BOUND_TOLERANCE_HA,
)
from qmed.molecules import BenchmarkMolecule, get_benchmark
from qmed.vqe_runner import VQERunResult, run_vqe_from_prepared

SCANS_DIR: Path = DATA_DIR / "scans"

# Equilibrium H-O-H bond angle in degrees matching data/benchmarks.json (104.52 deg)
H2O_BOND_ANGLE_DEG: float = 104.52

# Default bond-length scan grids (Angstroms) spanning compressed, equilibrium, and stretched dissociation regimes
DEFAULT_SCAN_GRIDS: Dict[str, List[float]] = {
    "H2": [0.30, 0.50, 0.70, 0.735, 0.90, 1.10, 1.30, 1.50, 1.70, 1.90, 2.10, 2.30, 2.50],
    "LiH": [0.90, 1.10, 1.30, 1.595, 1.80, 2.00, 2.30, 2.60, 3.00, 3.50],
    "H2O": [0.75, 0.85, 0.9572, 1.10, 1.30, 1.50, 1.75, 2.00, 2.25, 2.50],
}

_SCAN_SPECS: Dict[str, Dict[str, Any]] = {
    "H2": {
        "coordinate_label": "H-H bond length (Angstrom)",
        "equilibrium_r": 0.735,
        "frozen_core": False,
        "vqe_active_space": None,
        "vqe_mapping": "parity",
    },
    "LiH": {
        "coordinate_label": "Li-H bond length (Angstrom)",
        "equilibrium_r": 1.595,
        "frozen_core": True,
        "vqe_active_space": None,
        "vqe_mapping": "parity",
    },
    "H2O": {
        "coordinate_label": f"Symmetric O-H bond length (Angstrom, H-O-H = {H2O_BOND_ANGLE_DEG:.2f} deg)",
        "equilibrium_r": 0.9572,
        "frozen_core": True,
        "vqe_active_space": DEFAULT_HYBRID_ACTIVE_SPACE,
        "vqe_mapping": "jordan_wigner",
    },
}


class AdvantageVerdict(str, Enum):
    """Quantum-advantage verdict categories for Q-Med benchmarks.

    In this prototype, only ``NO_DEMONSTRATED_ADVANTAGE`` and
    ``INSUFFICIENT_EVIDENCE`` are reachable:
    - ``NO_DEMONSTRATED_ADVANTAGE``: Exact classical FCI/CASCI is available and
      was solved in the matched active space, and the VQE benchmark achieved
      valid reliability (``HIGH``, ``MEDIUM``, or ``LOW``) across at least
      ``MIN_SEEDS_FOR_VERDICT`` random seeds.
    - ``INSUFFICIENT_EVIDENCE``: The VQE result is ``UNRELIABLE`` or
      ``INVALID``, fewer than ``MIN_SEEDS_FOR_VERDICT`` seeds were evaluated,
      or the exact classical FCI/CASCI reference was unavailable.
    - ``POTENTIAL_ADVANTAGE``: Reserved for future scale (unreachable in this
      prototype; classical statevector simulation of small active spaces scales
      exponentially and cannot establish potential quantum advantage).
    - ``DEMONSTRATED_ADVANTAGE``: Reserved for future scale (unreachable in
      this prototype; demonstrating advantage requires real quantum hardware
      outperforming the best classical solvers beyond exact diagonalization).
    """

    NO_DEMONSTRATED_ADVANTAGE = "NO_DEMONSTRATED_ADVANTAGE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    POTENTIAL_ADVANTAGE = "POTENTIAL_ADVANTAGE"
    DEMONSTRATED_ADVANTAGE = "DEMONSTRATED_ADVANTAGE"

    def __str__(self) -> str:
        return self.value


_VALID_RELIABLE_LABELS = frozenset({"HIGH", "MEDIUM", "LOW"})


@dataclass(frozen=True)
class MultiSeedBenchmarkResult:
    """Aggregated multi-seed benchmark comparison between VQE and PySCF baselines."""

    molecule_id: str
    basis: str
    active_electrons: int
    active_orbitals: int
    mapping: str
    ansatz: str
    optimizer: str
    noise_mode: str
    shots: Optional[int]
    seeds: List[int]
    num_qubits: int
    circuit_depth: int
    gate_count: int
    num_parameters: int
    hf_energy: float
    matched_fci_energy: float
    full_frozen_core_fci_energy: float
    mean_vqe_energy: float
    min_vqe_energy: float
    max_vqe_energy: float
    mean_error_ha: float
    abs_mean_error_ha: float
    abs_mean_error_mha: float
    uncertainty_ha: float
    uncertainty_mha: float
    active_space_error_mha: float
    mean_iterations: float
    all_converged: bool
    converged_fraction: float
    mean_vqe_runtime_sec: float
    total_vqe_runtime_sec: float
    classical_runtime_sec: float
    status: str
    reliability: str
    verdict: str
    warnings: List[str] = field(default_factory=list)
    seed_runs: List[VQERunResult] = field(default_factory=list)
    ccsd_energy: Optional[float] = None
    ccsd_t_energy: Optional[float] = None
    ccsd_t_status: str = "NOT_RUN"
    ccsd_t_note: str = ""
    ccsd_runtime_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary of the multi-seed benchmark result."""
        return asdict(self)


def classify_reliability(
    abs_error_ha: float,
    uncertainty_ha: float,
    converged: bool,
    active_space_error_mha: float = 0.0,
    vqe_energy: Optional[float] = None,
    matched_fci_energy: Optional[float] = None,
    is_noisy: bool = False,
) -> Tuple[str, str, List[str]]:
    """Assign status and reliability label per Q-Med specification.

    Rules:
    - Variational Guard (ideal runs): if vqe_energy < matched_fci_energy - 1e-8 Ha -> INVALID.
    - HIGH: converged, |error| <= 1.6 mHa, uncertainty <= 1.6 mHa (capped at MEDIUM if
      |active_space_error_mha| > 1.6 mHa).
    - MEDIUM: converged, |error| <= 10 mHa (includes runs with |error| <= 1.6 mHa when
      uncertainty > 1.6 mHa or when capped by active-space truncation error).
    - LOW: converged, |error| <= 50 mHa.
    - UNRELIABLE: not converged, or |error| > 50 mHa.
    """
    notes: List[str] = []

    if vqe_energy is not None and matched_fci_energy is not None:
        if vqe_energy < matched_fci_energy - VARIATIONAL_BOUND_TOLERANCE_HA:
            diff_ha = matched_fci_energy - vqe_energy
            if not is_noisy:
                notes.append(
                    f"VARIATIONAL_BOUND_VIOLATION: Ideal VQE energy ({vqe_energy:.8f} Ha) is below "
                    f"matched FCI ({matched_fci_energy:.8f} Ha) by {diff_ha:.2e} Ha."
                )
                return "INVALID", "INVALID", notes
            else:
                notes.append(
                    f"PHYSICALLY_SUSPICIOUS_NOISY_ENERGY: Noisy VQE energy ({vqe_energy:.8f} Ha) "
                    f"is below matched N-electron FCI ({matched_fci_energy:.8f} Ha) by {diff_ha*1000:.4f} mHa "
                    "(caused by finite-shot statistical fluctuation or depolarizing leakage into "
                    "non-particle-conserving Fock sectors)."
                )

    if not converged or abs_error_ha > LOW_RELIABILITY_ERROR_HA:
        label = "UNRELIABLE"
    elif (
        abs_error_ha <= HIGH_RELIABILITY_ERROR_HA
        and uncertainty_ha <= HIGH_RELIABILITY_UNCERTAINTY_HA
    ):
        label = "HIGH"
    elif abs_error_ha <= MEDIUM_RELIABILITY_ERROR_HA:
        label = "MEDIUM"
    else:
        label = "LOW"

    if abs(active_space_error_mha) > MAX_ACTIVE_SPACE_ERROR_FOR_HIGH_MHA:
        notes.append(
            f"ACTIVE_SPACE_TRUNCATION: Reduced active space introduces "
            f"{active_space_error_mha:+.4f} mHa error vs. full frozen-core CASCI."
        )
        if label == "HIGH":
            label = "MEDIUM"
            notes.append(
                "RELIABILITY_CAPPED: Capped from HIGH to MEDIUM because active_space_error_mHa "
                f"exceeds {MAX_ACTIVE_SPACE_ERROR_FOR_HIGH_MHA:.2f} mHa."
            )

    return "VALID", label, notes


def classify_advantage_verdict(
    reliability: str,
    classical_exact_available: bool = True,
    num_seeds: int = MIN_SEEDS_FOR_VERDICT,
) -> str:
    """Assign an honest, runtime-independent quantum-advantage verdict.

    Wall-clock timings of PySCF vs. classical statevector VQE are intentionally
    excluded because classical simulation of a quantum circuit scales
    exponentially and comparing simulator wall-clock runtime to PySCF is
    meaningless.

    Decision rules:
    - ``INSUFFICIENT_EVIDENCE``:
        * ``reliability`` is ``UNRELIABLE`` or ``INVALID`` (or unrecognized), OR
        * ``classical_exact_available`` is ``False`` (exact matched FCI/CASCI
          reference was unavailable), OR
        * ``num_seeds < MIN_SEEDS_FOR_VERDICT`` (fewer than 3 random seeds).
    - ``NO_DEMONSTRATED_ADVANTAGE``:
        * ``classical_exact_available`` is ``True``,
          ``num_seeds >= MIN_SEEDS_FOR_VERDICT``, and ``reliability`` is in
          ``{"HIGH", "MEDIUM", "LOW"}``.
    - ``POTENTIAL_ADVANTAGE`` and ``DEMONSTRATED_ADVANTAGE``:
        * Kept in :class:`AdvantageVerdict` as reserved labels for future scale
          and intentionally unreachable in this prototype.
    """
    normalized_reliability = reliability.strip().upper() if isinstance(reliability, str) else ""

    if (
        not classical_exact_available
        or num_seeds < MIN_SEEDS_FOR_VERDICT
        or normalized_reliability not in _VALID_RELIABLE_LABELS
    ):
        return AdvantageVerdict.INSUFFICIENT_EVIDENCE.value

    return AdvantageVerdict.NO_DEMONSTRATED_ADVANTAGE.value


def run_multi_seed_benchmark(
    benchmark: Union[str, BenchmarkMolecule],
    seeds: Sequence[int] = DEFAULT_BENCHMARK_SEEDS,
    noise_mode: str = "ideal",
    shots: Optional[int] = None,
    frozen_core: bool = True,
    active_space: Optional[Tuple[int, int]] = None,
    mapping: Optional[str] = None,
    ansatz_type: str = "UCCSD",
    optimizer_name: Optional[str] = None,
    maxiter: Optional[int] = None,
    reps: int = 1,
) -> MultiSeedBenchmarkResult:
    """Run ideal or noisy VQE across multiple seeds and compare against PySCF HF, FCI, and CCSD(T)."""
    bm = get_benchmark(benchmark) if isinstance(benchmark, str) else benchmark
    is_ideal = noise_mode.strip().lower() in {"ideal", "none", "exact", "statevector"} and (shots is None)

    # Default optimizer: SLSQP for exact statevector, COBYLA for shot-sampled/noisy landscapes
    if optimizer_name is None:
        opt_choice = "SLSQP" if is_ideal else "COBYLA"
    else:
        opt_choice = optimizer_name

    if maxiter is None:
        eff_maxiter = 200 if is_ideal else 80
    else:
        eff_maxiter = int(maxiter)

    eff_shots = None if is_ideal else (int(shots) if shots is not None else DEFAULT_SHOTS)

    # 1. Classical PySCF references (matched active space and full frozen-core valence space)
    matched_ref = run_benchmark_reference(bm, frozen_core=frozen_core, active_space=active_space)
    full_fc_ref = run_benchmark_reference(bm, frozen_core=True, active_space=None)

    # 2. Prepare quantum problem once and run across all seeds
    prepared = prepare_benchmark_problem(
        benchmark=bm,
        frozen_core=frozen_core,
        active_space=active_space,
        mapping=mapping,
    )

    seed_runs: List[VQERunResult] = []
    for s in seeds:
        run_res = run_vqe_from_prepared(
            prepared=prepared,
            ansatz_type=ansatz_type,
            optimizer_name=opt_choice,
            seed=int(s),
            maxiter=eff_maxiter,
            shots=eff_shots,
            noise_model=noise_mode,
            noise_model_name=noise_mode,
            reps=reps,
            matched_reference_energy=matched_ref.fci_energy,
            full_frozen_core_energy=full_fc_ref.fci_energy,
        )
        seed_runs.append(run_res)

    energies = np.array([r.vqe_energy for r in seed_runs], dtype=float)
    iters = np.array([r.iterations for r in seed_runs], dtype=float)
    runtimes = np.array([r.runtime_sec for r in seed_runs], dtype=float)
    conv_flags = [bool(r.converged) for r in seed_runs]

    mean_vqe = float(np.mean(energies))
    min_vqe = float(np.min(energies))
    max_vqe = float(np.max(energies))
    uncertainty_ha = float(np.std(energies, ddof=1)) if len(energies) > 1 else 0.0

    assert matched_ref.fci_energy is not None
    assert full_fc_ref.fci_energy is not None
    mean_error_ha = mean_vqe - matched_ref.fci_energy
    abs_mean_error_ha = abs(mean_error_ha)
    active_space_error_mha = (matched_ref.fci_energy - full_fc_ref.fci_energy) * 1000.0

    all_converged = all(conv_flags)
    converged_fraction = float(sum(conv_flags)) / float(len(conv_flags))
    mean_vqe_runtime = float(np.mean(runtimes))
    total_vqe_runtime = float(np.sum(runtimes))

    status, reliability, agg_warnings = classify_reliability(
        abs_error_ha=abs_mean_error_ha,
        uncertainty_ha=uncertainty_ha,
        converged=all_converged,
        active_space_error_mha=active_space_error_mha,
        vqe_energy=min_vqe if not is_ideal else mean_vqe,
        matched_fci_energy=matched_ref.fci_energy,
        is_noisy=not is_ideal,
    )

    # Check if any noisy seed exceeded the Hartree-Fock energy (meaning noise destroyed correlation)
    if mean_vqe > matched_ref.hf_energy:
        agg_warnings.append(
            f"NOISE_ABOVE_HF_WARNING: Mean VQE energy ({mean_vqe:.6f} Ha) is higher (worse) than "
            f"classical mean-field Hartree-Fock ({matched_ref.hf_energy:.6f} Ha) by "
            f"{(mean_vqe - matched_ref.hf_energy)*1000:.2f} mHa due to gate/readout decoherence."
        )

    verdict = classify_advantage_verdict(
        reliability=reliability,
        classical_exact_available=True,
        num_seeds=len(seeds),
    )

    first = seed_runs[0]
    return MultiSeedBenchmarkResult(
        molecule_id=bm.id,
        basis=bm.basis,
        active_electrons=first.active_electrons,
        active_orbitals=first.active_orbitals,
        mapping=first.mapping,
        ansatz=first.ansatz,
        optimizer=first.optimizer,
        noise_mode=first.noise_model,
        shots=first.shots,
        seeds=[int(s) for s in seeds],
        num_qubits=first.num_qubits,
        circuit_depth=first.circuit_depth,
        gate_count=first.gate_count,
        num_parameters=first.num_parameters,
        hf_energy=matched_ref.hf_energy,
        matched_fci_energy=matched_ref.fci_energy,
        full_frozen_core_fci_energy=full_fc_ref.fci_energy,
        mean_vqe_energy=mean_vqe,
        min_vqe_energy=min_vqe,
        max_vqe_energy=max_vqe,
        mean_error_ha=mean_error_ha,
        abs_mean_error_ha=abs_mean_error_ha,
        abs_mean_error_mha=abs_mean_error_ha * 1000.0,
        uncertainty_ha=uncertainty_ha,
        uncertainty_mha=uncertainty_ha * 1000.0,
        active_space_error_mha=active_space_error_mha,
        mean_iterations=float(np.mean(iters)),
        all_converged=all_converged,
        converged_fraction=converged_fraction,
        mean_vqe_runtime_sec=mean_vqe_runtime,
        total_vqe_runtime_sec=total_vqe_runtime,
        classical_runtime_sec=matched_ref.total_runtime_sec,
        status=status,
        reliability=reliability,
        verdict=verdict,
        warnings=agg_warnings,
        seed_runs=seed_runs,
        ccsd_energy=full_fc_ref.ccsd_energy,
        ccsd_t_energy=full_fc_ref.ccsd_t_energy,
        ccsd_t_status=full_fc_ref.ccsd_t_status,
        ccsd_t_note=full_fc_ref.ccsd_t_note,
        ccsd_runtime_sec=full_fc_ref.ccsd_runtime_sec,
    )


@dataclass(frozen=True)
class BondScanPoint:
    """Single geometry point on a bond-dissociation potential energy scan."""

    bond_length_angstrom: float
    atom_spec: str
    hf_energy: float
    fci_energy: Optional[float]
    ccsd_energy: Optional[float]
    ccsd_t_energy: Optional[float]
    hf_to_fci_gap_ha: Optional[float]
    hf_to_fci_gap_mha: Optional[float]
    ccsd_t_error_vs_fci_mha: Optional[float]
    hf_converged: bool
    fci_converged: bool
    ccsd_converged: bool
    ccsd_t_status: str
    ccsd_t_note: str
    vqe_energy: Optional[float] = None
    vqe_active_space: Optional[Tuple[int, int]] = None
    vqe_matched_fci_energy: Optional[float] = None
    vqe_error_vs_matched_fci_mha: Optional[float] = None
    vqe_converged: Optional[bool] = None
    vqe_runtime_sec: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary for this bond-scan point."""
        payload = asdict(self)
        if self.vqe_active_space is not None:
            payload["vqe_active_space"] = list(self.vqe_active_space)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BondScanPoint":
        """Reconstruct a BondScanPoint from a parsed JSON dictionary."""
        raw_as = data.get("vqe_active_space")
        vqe_as = (int(raw_as[0]), int(raw_as[1])) if raw_as is not None else None
        return cls(
            bond_length_angstrom=float(data["bond_length_angstrom"]),
            atom_spec=str(data["atom_spec"]),
            hf_energy=float(data["hf_energy"]),
            fci_energy=float(data["fci_energy"]) if data.get("fci_energy") is not None else None,
            ccsd_energy=float(data["ccsd_energy"]) if data.get("ccsd_energy") is not None else None,
            ccsd_t_energy=float(data["ccsd_t_energy"]) if data.get("ccsd_t_energy") is not None else None,
            hf_to_fci_gap_ha=(
                float(data["hf_to_fci_gap_ha"]) if data.get("hf_to_fci_gap_ha") is not None else None
            ),
            hf_to_fci_gap_mha=(
                float(data["hf_to_fci_gap_mha"]) if data.get("hf_to_fci_gap_mha") is not None else None
            ),
            ccsd_t_error_vs_fci_mha=(
                float(data["ccsd_t_error_vs_fci_mha"])
                if data.get("ccsd_t_error_vs_fci_mha") is not None
                else None
            ),
            hf_converged=bool(data.get("hf_converged", True)),
            fci_converged=bool(data.get("fci_converged", True)),
            ccsd_converged=bool(data.get("ccsd_converged", False)),
            ccsd_t_status=str(data.get("ccsd_t_status", "NOT_RUN")),
            ccsd_t_note=str(data.get("ccsd_t_note", "")),
            vqe_energy=float(data["vqe_energy"]) if data.get("vqe_energy") is not None else None,
            vqe_active_space=vqe_as,
            vqe_matched_fci_energy=(
                float(data["vqe_matched_fci_energy"])
                if data.get("vqe_matched_fci_energy") is not None
                else None
            ),
            vqe_error_vs_matched_fci_mha=(
                float(data["vqe_error_vs_matched_fci_mha"])
                if data.get("vqe_error_vs_matched_fci_mha") is not None
                else None
            ),
            vqe_converged=(
                bool(data["vqe_converged"]) if data.get("vqe_converged") is not None else None
            ),
            vqe_runtime_sec=(
                float(data["vqe_runtime_sec"]) if data.get("vqe_runtime_sec") is not None else None
            ),
        )


@dataclass(frozen=True)
class BondDissociationScanResult:
    """Complete bond-dissociation potential energy scan result for H2, LiH, or H2O."""

    molecule_id: str
    coordinate_label: str
    basis: str
    frozen_core: bool
    active_space: Tuple[int, int]
    equilibrium_bond_length_angstrom: float
    chemical_accuracy_mha: float
    vqe_enabled_points: List[float]
    points: List[BondScanPoint]
    max_hf_to_fci_gap_mha: Optional[float]
    equilibrium_hf_to_fci_gap_mha: Optional[float]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary suitable for data/scans/*.json."""
        return {
            "molecule_id": self.molecule_id,
            "coordinate_label": self.coordinate_label,
            "basis": self.basis,
            "frozen_core": self.frozen_core,
            "active_space": list(self.active_space),
            "equilibrium_bond_length_angstrom": self.equilibrium_bond_length_angstrom,
            "chemical_accuracy_mha": self.chemical_accuracy_mha,
            "vqe_enabled_points": list(self.vqe_enabled_points),
            "max_hf_to_fci_gap_mha": self.max_hf_to_fci_gap_mha,
            "equilibrium_hf_to_fci_gap_mha": self.equilibrium_hf_to_fci_gap_mha,
            "notes": list(self.notes),
            "points": [p.to_dict() for p in self.points],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BondDissociationScanResult":
        """Reconstruct a BondDissociationScanResult from a parsed JSON dictionary."""
        raw_as = data.get("active_space", [0, 0])
        return cls(
            molecule_id=str(data["molecule_id"]),
            coordinate_label=str(data["coordinate_label"]),
            basis=str(data["basis"]),
            frozen_core=bool(data["frozen_core"]),
            active_space=(int(raw_as[0]), int(raw_as[1])),
            equilibrium_bond_length_angstrom=float(data["equilibrium_bond_length_angstrom"]),
            chemical_accuracy_mha=float(data.get("chemical_accuracy_mha", 1.6)),
            vqe_enabled_points=[float(x) for x in data.get("vqe_enabled_points", [])],
            points=[BondScanPoint.from_dict(p) for p in data.get("points", [])],
            max_hf_to_fci_gap_mha=(
                float(data["max_hf_to_fci_gap_mha"])
                if data.get("max_hf_to_fci_gap_mha") is not None
                else None
            ),
            equilibrium_hf_to_fci_gap_mha=(
                float(data["equilibrium_hf_to_fci_gap_mha"])
                if data.get("equilibrium_hf_to_fci_gap_mha") is not None
                else None
            ),
            notes=[str(n) for n in data.get("notes", [])],
        )


def _normalize_scan_molecule_id(molecule_id: str) -> str:
    """Normalize a molecule identifier or alias into 'H2', 'LiH', or 'H2O'."""
    alias_map = {
        "H2": "H2",
        "HYDROGEN": "H2",
        "[H][H]": "H2",
        "LIH": "LiH",
        "LITHIUM HYDRIDE": "LiH",
        "[LIH]": "LiH",
        "[LI][H]": "LiH",
        "H2O": "H2O",
        "WATER": "H2O",
        "O": "H2O",
    }
    key = molecule_id.strip().upper()
    if key not in alias_map:
        raise ValueError(
            f"Unsupported scan molecule '{molecule_id}'. Supported molecules: H2, LiH, H2O."
        )
    return alias_map[key]


def get_default_scan_grid(molecule_id: str) -> List[float]:
    """Return the default bond-length grid (in Angstroms) for H2, LiH, or H2O."""
    canonical = _normalize_scan_molecule_id(molecule_id)
    return list(DEFAULT_SCAN_GRIDS[canonical])


def build_scan_geometry(molecule_id: str, bond_length_angstrom: float) -> str:
    """Build a PySCF atom specification string at the requested bond length (Angstroms).

    - ``H2``: linear H-H stretch along the z-axis.
    - ``LiH``: linear Li-H stretch along the z-axis.
    - ``H2O``: symmetric O-H stretch keeping the equilibrium H-O-H bond angle fixed at 104.52 deg.
    """
    r = float(bond_length_angstrom)
    if r <= 0.0:
        raise ValueError(f"bond_length_angstrom must be positive, got {bond_length_angstrom}.")

    canonical = _normalize_scan_molecule_id(molecule_id)
    if canonical == "H2":
        return f"H 0.000000 0.000000 0.000000; H 0.000000 0.000000 {r:.6f}"
    if canonical == "LiH":
        return f"Li 0.000000 0.000000 0.000000; H 0.000000 0.000000 {r:.6f}"

    # H2O symmetric O-H stretch matching data/benchmarks.json orientation
    half_angle_rad = math.radians(H2O_BOND_ANGLE_DEG / 2.0)
    y_coord = r * math.sin(half_angle_rad)
    z_coord = r * math.cos(half_angle_rad)
    return (
        "O 0.000000 0.000000 0.000000; "
        f"H 0.000000 {y_coord:.6f} {z_coord:.6f}; "
        f"H 0.000000 {-y_coord:.6f} {z_coord:.6f}"
    )


def save_bond_scan_json(
    scan_result: BondDissociationScanResult,
    output_path: Optional[Union[Path, str]] = None,
) -> Path:
    """Save a BondDissociationScanResult to JSON (default: ``data/scans/<mol>_scan.json``)."""
    resolved = (
        Path(output_path)
        if output_path is not None
        else SCANS_DIR / f"{scan_result.molecule_id.lower()}_scan.json"
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(scan_result.to_dict(), handle, indent=2)
    return resolved


def load_bond_scan_json(
    molecule_id_or_path: Union[str, Path],
    scans_dir: Path = SCANS_DIR,
) -> Optional[BondDissociationScanResult]:
    """Load a saved bond-dissociation scan JSON from ``data/scans/`` or an explicit path."""
    candidate = Path(molecule_id_or_path)
    if candidate.suffix.lower() == ".json":
        target_path = candidate
    else:
        canonical = _normalize_scan_molecule_id(str(molecule_id_or_path))
        target_path = scans_dir / f"{canonical.lower()}_scan.json"

    if not target_path.exists():
        return None

    with target_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return BondDissociationScanResult.from_dict(payload)


def run_bond_dissociation_scan(
    molecule_id: str,
    bond_lengths: Optional[Sequence[float]] = None,
    basis: str = DEFAULT_BASIS,
    frozen_core: Optional[bool] = None,
    vqe_bond_lengths: Optional[Sequence[float]] = None,
    vqe_all_points: bool = False,
    vqe_seed: int = 42,
    vqe_maxiter: int = 120,
    save_path: Optional[Union[Path, str]] = None,
    auto_save: bool = True,
) -> BondDissociationScanResult:
    """Scan bond length for H2, LiH, or H2O (symmetric O-H stretch) with PySCF HF, FCI/CASCI, and CCSD(T).

    By default, VQE is **not** executed across scan points (``vqe_bond_lengths=None`` and
    ``vqe_all_points=False``). Callers can opt in to run ideal statevector VQE at specific
    bond lengths via ``vqe_bond_lengths=[...]`` (or all points via ``vqe_all_points=True``).
    For H2O, optional per-point VQE runs in the HYBRID ``(4e, 4o)`` active space and records
    its matched ``CASCI(4e, 4o)`` reference alongside the full frozen-core ``(8e, 6o)`` scan.
    """
    canonical = _normalize_scan_molecule_id(molecule_id)
    spec = _SCAN_SPECS[canonical]
    eff_frozen_core = bool(spec["frozen_core"]) if frozen_core is None else bool(frozen_core)
    grid = [float(r) for r in (bond_lengths if bond_lengths is not None else DEFAULT_SCAN_GRIDS[canonical])]
    if not grid:
        raise ValueError("bond_lengths must contain at least one positive bond distance.")

    requested_vqe_r: List[float] = (
        list(grid)
        if vqe_all_points
        else ([float(r) for r in vqe_bond_lengths] if vqe_bond_lengths is not None else [])
    )

    def _should_run_vqe(r_val: float) -> bool:
        return any(abs(r_val - target) < 1e-4 for target in requested_vqe_r)

    scan_points: List[BondScanPoint] = []
    vqe_ran_at: List[float] = []
    prev_vqe_params: Optional[List[float]] = None
    active_space_dims: Tuple[int, int] = (0, 0)

    for r in grid:
        atom_str = build_scan_geometry(canonical, r)
        ref = run_classical_reference(
            atoms=atom_str,
            basis=basis,
            charge=0,
            spin=0,
            frozen_core=eff_frozen_core,
            active_space=None,
            molecule_id=f"{canonical}_{r:.4f}A",
            include_ccsd_t=True,
        )
        active_space_dims = (ref.active_electrons, ref.active_orbitals)

        hf_to_fci_gap_ha = (
            (ref.hf_energy - ref.fci_energy) if ref.fci_energy is not None else None
        )
        hf_to_fci_gap_mha = (
            hf_to_fci_gap_ha * 1000.0 if hf_to_fci_gap_ha is not None else None
        )
        ccsd_t_err_mha = (
            (ref.ccsd_t_energy - ref.fci_energy) * 1000.0
            if (ref.ccsd_t_energy is not None and ref.fci_energy is not None)
            else None
        )

        vqe_energy: Optional[float] = None
        vqe_as: Optional[Tuple[int, int]] = None
        vqe_matched_fci: Optional[float] = None
        vqe_err_mha: Optional[float] = None
        vqe_conv: Optional[bool] = None
        vqe_rt: Optional[float] = None

        if _should_run_vqe(r):
            vqe_target_as: Optional[Tuple[int, int]] = spec["vqe_active_space"]
            vqe_mapping: str = spec["vqe_mapping"]
            if vqe_target_as is not None:
                matched_vqe_ref = run_classical_reference(
                    atoms=atom_str,
                    basis=basis,
                    charge=0,
                    spin=0,
                    frozen_core=eff_frozen_core,
                    active_space=vqe_target_as,
                    molecule_id=f"{canonical}_{r:.4f}A_vqe",
                    include_ccsd_t=False,
                )
                vqe_matched_fci = matched_vqe_ref.fci_energy
            else:
                vqe_matched_fci = ref.fci_energy

            prepared = prepare_active_space_problem(
                atoms=atom_str,
                basis=basis,
                charge=0,
                spin=0,
                frozen_core=eff_frozen_core,
                active_space=vqe_target_as,
                mapping=vqe_mapping,
                molecule_id=canonical,
            )
            vqe_res = run_vqe_from_prepared(
                prepared=prepared,
                ansatz_type="UCCSD",
                optimizer_name="SLSQP",
                seed=int(vqe_seed),
                maxiter=int(vqe_maxiter),
                shots=None,
                noise_model="ideal",
                noise_model_name="ideal",
                initial_point=prev_vqe_params,
                matched_reference_energy=vqe_matched_fci,
                full_frozen_core_energy=ref.fci_energy,
            )
            prev_vqe_params = vqe_res.optimal_parameters
            vqe_energy = float(vqe_res.vqe_energy)
            vqe_as = (vqe_res.active_electrons, vqe_res.active_orbitals)
            vqe_err_mha = (
                (vqe_energy - vqe_matched_fci) * 1000.0 if vqe_matched_fci is not None else None
            )
            vqe_conv = bool(vqe_res.converged)
            vqe_rt = float(vqe_res.runtime_sec)
            vqe_ran_at.append(r)

        scan_points.append(
            BondScanPoint(
                bond_length_angstrom=r,
                atom_spec=atom_str,
                hf_energy=ref.hf_energy,
                fci_energy=ref.fci_energy,
                ccsd_energy=ref.ccsd_energy,
                ccsd_t_energy=ref.ccsd_t_energy,
                hf_to_fci_gap_ha=hf_to_fci_gap_ha,
                hf_to_fci_gap_mha=hf_to_fci_gap_mha,
                ccsd_t_error_vs_fci_mha=ccsd_t_err_mha,
                hf_converged=ref.hf_converged,
                fci_converged=ref.fci_converged,
                ccsd_converged=ref.ccsd_converged,
                ccsd_t_status=ref.ccsd_t_status,
                ccsd_t_note=ref.ccsd_t_note,
                vqe_energy=vqe_energy,
                vqe_active_space=vqe_as,
                vqe_matched_fci_energy=vqe_matched_fci,
                vqe_error_vs_matched_fci_mha=vqe_err_mha,
                vqe_converged=vqe_conv,
                vqe_runtime_sec=vqe_rt,
            )
        )

    valid_gaps = [p.hf_to_fci_gap_mha for p in scan_points if p.hf_to_fci_gap_mha is not None]
    max_gap_mha = max(valid_gaps) if valid_gaps else None

    eq_r = float(spec["equilibrium_r"])
    closest_eq_point = min(scan_points, key=lambda p: abs(p.bond_length_angstrom - eq_r))
    eq_gap_mha = closest_eq_point.hf_to_fci_gap_mha

    notes = [
        f"Computed live with PySCF ({basis}, frozen_core={eff_frozen_core}, active_space={active_space_dims}).",
        "HF-to-FCI correlation gap (E_HF - E_FCI) grows sharply at stretched geometries where static correlation dominates.",
    ]
    if canonical == "H2O" and vqe_ran_at:
        notes.append(
            "Optional VQE points for H2O run in the HYBRID (4e, 4o) active space and report errors against matched CASCI(4e, 4o)."
        )
    if not vqe_ran_at:
        notes.append("VQE was not run (default fast classical scan; enable per-point VQE optionally).")

    result = BondDissociationScanResult(
        molecule_id=canonical,
        coordinate_label=str(spec["coordinate_label"]),
        basis=basis,
        frozen_core=eff_frozen_core,
        active_space=active_space_dims,
        equilibrium_bond_length_angstrom=eq_r,
        chemical_accuracy_mha=round(HIGH_RELIABILITY_ERROR_HA * 1000.0, 2),
        vqe_enabled_points=vqe_ran_at,
        points=scan_points,
        max_hf_to_fci_gap_mha=max_gap_mha,
        equilibrium_hf_to_fci_gap_mha=eq_gap_mha,
        notes=notes,
    )

    if auto_save or save_path is not None:
        save_bond_scan_json(result, output_path=save_path)

    return result
