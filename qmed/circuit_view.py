"""UCCSD ansatz circuit inspection, gate summaries, and matplotlib rendering for Q-Med.

Constructs circuits through the exact same helpers used by the VQE runner
(``qmed.active_space.prepare_benchmark_problem`` and ``qmed.vqe_runner.build_ansatz``)
so diagrams and gate/depth metrics match what Qiskit Aer VQE actually executes.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import EfficientSU2
from qiskit_nature.second_q.circuit.library import HartreeFock, UCCSD

from qmed.active_space import PreparedQuantumProblem, prepare_benchmark_problem
from qmed.config import DEFAULT_HYBRID_ACTIVE_SPACE
from qmed.vqe_runner import build_ansatz, compute_circuit_metrics

# Supported benchmark molecules for the circuit viewer
SUPPORTED_CIRCUIT_MOLECULES: Tuple[str, ...] = ("H2", "LiH", "H2O")

# Maximum gate count for rendering a fully decomposed circuit diagram before falling back
# to the compact un-decomposed (boxed) representation for readability.
MAX_DECOMPOSED_GATES_FOR_DIAGRAM: int = 60

# Non-gate directives excluded from two-qubit gate tallies
_NON_GATE_OPS = frozenset({"barrier", "measure", "delay", "reset", "snapshot"})


@dataclass(frozen=True)
class CircuitLevelMetrics:
    """Gate and depth metrics for a single circuit abstraction level."""

    num_qubits: int
    num_parameters: int
    depth: int
    gate_count: int
    gate_counts: Dict[str, int]
    two_qubit_gates: int

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary of circuit metrics."""
        return asdict(self)


@dataclass(frozen=True)
class CircuitSummary:
    """Summary comparing high-level boxed and fully decomposed VQE ansatz circuits."""

    num_qubits: int
    num_parameters: int
    depth: int
    gate_count: int
    gate_counts: Dict[str, int]
    two_qubit_gates: int
    high_level: CircuitLevelMetrics
    decomposed: CircuitLevelMetrics
    molecule_id: Optional[str] = None
    ansatz: Optional[str] = None
    active_space: Optional[Tuple[int, int]] = None
    mapping: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary of circuit metrics."""
        payload = asdict(self)
        if self.active_space is not None:
            payload["active_space"] = list(self.active_space)
        return payload


def _normalize_molecule_id(molecule_id: str) -> str:
    """Normalize supported molecule aliases into 'H2', 'LiH', or 'H2O'."""
    alias_map = {
        "H2": "H2",
        "HYDROGEN": "H2",
        "[H][H]": "H2",
        "LIH": "LiH",
        "LITHIUM HYDRIDE": "LiH",
        "[LIH]": "LiH",
        "H2O": "H2O",
        "WATER": "H2O",
        "O": "H2O",
    }
    key = molecule_id.strip().upper()
    if key not in alias_map:
        raise ValueError(
            f"Unsupported molecule_id '{molecule_id}'. Choose one of: {', '.join(SUPPORTED_CIRCUIT_MOLECULES)}."
        )
    return alias_map[key]


def _build_high_level_ansatz(
    prepared: PreparedQuantumProblem,
    ansatz_type: str = "UCCSD",
    reps: int = 1,
) -> QuantumCircuit:
    """Construct the un-decomposed (boxed) ansatz matching ``qmed.vqe_runner.build_ansatz``."""
    problem = prepared.problem
    mapper = prepared.mapper
    num_qubits = prepared.summary.num_qubits

    hf_initial_state = HartreeFock(
        num_spatial_orbitals=problem.num_spatial_orbitals,
        num_particles=problem.num_particles,
        qubit_mapper=mapper,
    )

    normalized = ansatz_type.strip().upper().replace("-", "_")
    if normalized == "UCCSD":
        return UCCSD(
            num_spatial_orbitals=problem.num_spatial_orbitals,
            num_particles=problem.num_particles,
            qubit_mapper=mapper,
            initial_state=hf_initial_state,
            reps=reps,
        )

    if normalized in {"EFFICIENT_SU2", "EFFICIENTSU2", "HEA", "HARDWARE_EFFICIENT"}:
        return EfficientSU2(
            num_qubits=num_qubits,
            su2_gates=["ry", "rz"],
            entanglement="linear",
            reps=max(1, reps),
            initial_state=hf_initial_state,
        )

    raise ValueError(
        f"Unsupported ansatz '{ansatz_type}'. Choose 'UCCSD' or 'EfficientSU2'."
    )


def get_ansatz_circuit(
    molecule_id: str,
    ansatz_type: str = "UCCSD",
    reps: int = 1,
    frozen_core: bool = True,
    active_space: Optional[Tuple[int, int]] = None,
    mapping: Optional[str] = None,
) -> QuantumCircuit:
    """Build the exact ansatz QuantumCircuit executed by Q-Med's VQE runner.

    Uses ``qmed.active_space.prepare_benchmark_problem`` and ``qmed.vqe_runner.build_ansatz``
    directly. For ``H2O``, defaults to Q-Med's ``HYBRID`` active space ``(4e, 4o)``
    (``DEFAULT_HYBRID_ACTIVE_SPACE``) unless an explicit ``active_space`` override is passed.

    Both the high-level boxed circuit and the decomposed VQE-executed circuit are attached
    in ``circuit.metadata`` so ``circuit_summary`` and ``render_circuit_figure`` can inspect
    and display either representation consistently.
    """
    canonical_id = _normalize_molecule_id(molecule_id)
    eff_active_space = (
        DEFAULT_HYBRID_ACTIVE_SPACE
        if (canonical_id == "H2O" and active_space is None)
        else active_space
    )

    prepared = prepare_benchmark_problem(
        benchmark=canonical_id,
        frozen_core=frozen_core,
        active_space=eff_active_space,
        mapping=mapping,
    )
    decomposed_circuit, canonical_ansatz = build_ansatz(
        prepared=prepared,
        ansatz_type=ansatz_type,
        reps=reps,
    )
    high_level_circuit = _build_high_level_ansatz(
        prepared=prepared,
        ansatz_type=ansatz_type,
        reps=reps,
    )

    meta: Dict[str, Any] = dict(decomposed_circuit.metadata or {})
    meta.update(
        {
            "qmed_molecule_id": canonical_id,
            "qmed_ansatz": canonical_ansatz,
            "qmed_active_space": (
                prepared.summary.active_electrons,
                prepared.summary.active_spatial_orbitals,
            ),
            "qmed_mapping": prepared.summary.mapping,
            "qmed_high_level_circuit": high_level_circuit,
            "qmed_decomposed_circuit": decomposed_circuit,
        }
    )
    decomposed_circuit.metadata = meta
    return decomposed_circuit


def _count_ops_dict(circuit: QuantumCircuit) -> Dict[str, int]:
    """Return a plain sorted dict mapping operation names to integer counts."""
    raw_ops = circuit.count_ops()
    return {str(name): int(count) for name, count in sorted(raw_ops.items())}


def _count_two_qubit_gates(circuit: QuantumCircuit) -> int:
    """Count instructions acting on exactly two qubits (excluding non-gate directives)."""
    two_q = 0
    for instruction in circuit.data:
        op_name = str(getattr(instruction.operation, "name", "")).lower()
        if op_name in _NON_GATE_OPS:
            continue
        if len(instruction.qubits) == 2:
            two_q += 1
    return two_q


def _compute_level_metrics(circuit: QuantumCircuit) -> CircuitLevelMetrics:
    """Compute CircuitLevelMetrics for a single circuit using ``compute_circuit_metrics``."""
    depth, gate_count = compute_circuit_metrics(circuit)
    return CircuitLevelMetrics(
        num_qubits=int(circuit.num_qubits),
        num_parameters=int(circuit.num_parameters),
        depth=int(depth),
        gate_count=int(gate_count),
        gate_counts=_count_ops_dict(circuit),
        two_qubit_gates=_count_two_qubit_gates(circuit),
    )


def _decompose_n_levels(circuit: QuantumCircuit, levels: int) -> QuantumCircuit:
    """Apply ``QuantumCircuit.decompose()`` ``levels`` times without mutating input."""
    current = circuit
    for _ in range(max(0, int(levels))):
        current = current.decompose()
    return current


def _extract_high_level_and_decomposed(
    circuit: QuantumCircuit,
    default_decompose_levels: int = 3,
) -> Tuple[QuantumCircuit, QuantumCircuit]:
    """Resolve paired (high_level, decomposed) circuits from metadata or live decomposition."""
    meta = circuit.metadata if isinstance(circuit.metadata, dict) else {}
    high_level = meta.get("qmed_high_level_circuit")
    decomposed = meta.get("qmed_decomposed_circuit")

    if isinstance(high_level, QuantumCircuit) and isinstance(decomposed, QuantumCircuit):
        return high_level, decomposed

    # Standalone circuit passed directly by a caller/test
    high_level_qc = high_level if isinstance(high_level, QuantumCircuit) else circuit
    decomposed_qc = (
        decomposed
        if isinstance(decomposed, QuantumCircuit)
        else _decompose_n_levels(circuit, default_decompose_levels)
    )
    return high_level_qc, decomposed_qc


def circuit_summary(circuit: QuantumCircuit) -> Dict[str, Any]:
    """Compute qubit, parameter, depth, gate-count, and 2Q-gate metrics for a circuit.

    Reports metrics for both the high-level (boxed) circuit and the decomposed circuit
    that Qiskit Aer actually executes, reusing ``qmed.vqe_runner.compute_circuit_metrics``.
    Top-level ``depth``, ``gate_count``, ``gate_counts``, and ``two_qubit_gates`` reflect
    the decomposed circuit executed during VQE.
    """
    high_level_qc, decomposed_qc = _extract_high_level_and_decomposed(circuit)
    high_metrics = _compute_level_metrics(high_level_qc)
    decomp_metrics = _compute_level_metrics(decomposed_qc)

    meta = circuit.metadata if isinstance(circuit.metadata, dict) else {}
    raw_as = meta.get("qmed_active_space")
    active_space = (int(raw_as[0]), int(raw_as[1])) if raw_as is not None else None

    summary = CircuitSummary(
        num_qubits=decomp_metrics.num_qubits,
        num_parameters=decomp_metrics.num_parameters,
        depth=decomp_metrics.depth,
        gate_count=decomp_metrics.gate_count,
        gate_counts=decomp_metrics.gate_counts,
        two_qubit_gates=decomp_metrics.two_qubit_gates,
        high_level=high_metrics,
        decomposed=decomp_metrics,
        molecule_id=meta.get("qmed_molecule_id"),
        ansatz=meta.get("qmed_ansatz"),
        active_space=active_space,
        mapping=meta.get("qmed_mapping"),
    )
    return summary.to_dict()


def _draw_circuit_mpl(circuit: QuantumCircuit) -> Tuple[Figure, Optional[str]]:
    """Render a circuit with ``circuit.draw('mpl', fold=-1)``, with text-on-Figure fallback."""
    try:
        fig = circuit.draw("mpl", fold=-1)
        return fig, None
    except Exception as exc:
        # Qiskit's MatplotlibDrawer requires optional pylatexenc; if absent in the environment,
        # render Qiskit's text circuit diagram cleanly onto an Agg matplotlib Figure.
        text_diagram = str(circuit.draw("text", fold=-1))
        lines: List[str] = text_diagram.splitlines() or ["(empty circuit)"]
        max_cols = max(len(line) for line in lines)
        fig_w = max(6.5, min(18.0, max_cols * 0.11 + 1.0))
        fig_h = max(2.2, min(12.0, len(lines) * 0.28 + 1.0))

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.axis("off")
        ax.text(
            0.01,
            0.5,
            text_diagram,
            family="monospace",
            fontsize=8.5,
            va="center",
            ha="left",
        )
        fig.tight_layout()
        fallback_note = (
            f"Rendered using text-to-matplotlib fallback because Qiskit's mpl drawer "
            f"was unavailable ({type(exc).__name__}: {exc})."
        )
        return fig, fallback_note


def render_circuit_figure(
    circuit: QuantumCircuit,
    decompose_levels: int = 0,
    max_decomposed_gates: int = MAX_DECOMPOSED_GATES_FOR_DIAGRAM,
) -> Tuple[Figure, Optional[str]]:
    """Render a matplotlib Figure of the circuit using ``circuit.draw('mpl', fold=-1)``.

    Args:
        circuit: A Qiskit ``QuantumCircuit`` (typically from ``get_ansatz_circuit``).
        decompose_levels: ``0`` renders the high-level (boxed) circuit; ``>= 1`` requests
            the decomposed gate-level circuit (using the VQE-decomposed circuit when
            available or calling ``.decompose()`` ``decompose_levels`` times).
        max_decomposed_gates: Gate-count threshold (default ``60``). If the decomposed
            circuit exceeds this threshold, this function automatically draws the
            un-decomposed (boxed) circuit instead and returns an explanatory note string.

    Returns:
        Tuple of ``(figure, note)``, where ``figure`` is a ``matplotlib.figure.Figure``
        (Agg backend) and ``note`` is ``None`` or a human-readable explanation string.
    """
    high_level_qc, decomposed_qc = _extract_high_level_and_decomposed(circuit)
    levels = max(0, int(decompose_levels))

    notes: List[str] = []
    if levels == 0:
        target_qc = high_level_qc
    else:
        meta = circuit.metadata if isinstance(circuit.metadata, dict) else {}
        if isinstance(meta.get("qmed_decomposed_circuit"), QuantumCircuit) and levels >= 3:
            candidate_qc = decomposed_qc
        else:
            candidate_qc = _decompose_n_levels(high_level_qc, levels)

        cand_depth, cand_gates = compute_circuit_metrics(candidate_qc)
        if cand_gates > int(max_decomposed_gates):
            target_qc = high_level_qc
            notes.append(
                f"Decomposed circuit contains {cand_gates:,} gates (depth {cand_depth:,}), "
                f"exceeding the {int(max_decomposed_gates)}-gate diagram readability limit; "
                "displaying the un-decomposed (boxed) circuit instead."
            )
        else:
            target_qc = candidate_qc

    fig, drawer_note = _draw_circuit_mpl(target_qc)
    if drawer_note:
        notes.append(drawer_note)

    combined_note = " ".join(notes) if notes else None
    if combined_note:
        fig.subplots_adjust(bottom=0.18)
        fig.text(
            0.5,
            0.02,
            combined_note,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#475569",
            wrap=True,
        )

    return fig, combined_note
