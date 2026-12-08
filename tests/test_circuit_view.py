"""Pytest suite for Q-Med's UCCSD circuit viewer (qmed/circuit_view.py)."""

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from qiskit.circuit import QuantumCircuit

from qmed.circuit_view import (
    MAX_DECOMPOSED_GATES_FOR_DIAGRAM,
    circuit_summary,
    get_ansatz_circuit,
    render_circuit_figure,
)


def test_h2_ansatz_circuit_dimensions_and_summary() -> None:
    """H2 UCCSD circuit has 2 qubits, 3 parameters, and complete high-level + decomposed summary keys."""
    qc = get_ansatz_circuit("H2")

    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert qc.num_parameters == 3

    summary = circuit_summary(qc)
    expected_top_keys = {
        "num_qubits",
        "num_parameters",
        "depth",
        "gate_count",
        "gate_counts",
        "two_qubit_gates",
        "high_level",
        "decomposed",
    }
    assert expected_top_keys.issubset(summary.keys())
    assert summary["num_qubits"] == 2
    assert summary["num_parameters"] == 3
    assert summary["depth"] > 0
    assert summary["gate_count"] > 0
    assert isinstance(summary["gate_counts"], dict)
    assert len(summary["gate_counts"]) > 0
    assert summary["two_qubit_gates"] >= 0

    for section in ("high_level", "decomposed"):
        sub = summary[section]
        for key in (
            "num_qubits",
            "num_parameters",
            "depth",
            "gate_count",
            "gate_counts",
            "two_qubit_gates",
        ):
            assert key in sub
        assert sub["num_qubits"] == 2
        assert sub["num_parameters"] == 3

    # Decomposed H2 UCCSD circuit has more primitive gates than the boxed circuit
    assert summary["decomposed"]["gate_count"] >= summary["high_level"]["gate_count"]
    assert summary["decomposed"]["two_qubit_gates"] > 0


def test_h2_render_circuit_figure_boxed_and_decomposed() -> None:
    """render_circuit_figure returns a matplotlib Figure for both boxed and decomposed H2 views."""
    qc = get_ansatz_circuit("H2")

    fig_boxed, note_boxed = render_circuit_figure(qc, decompose_levels=0)
    try:
        assert isinstance(fig_boxed, Figure)
    finally:
        plt.close(fig_boxed)

    fig_decomp, note_decomp = render_circuit_figure(qc, decompose_levels=3)
    try:
        assert isinstance(fig_decomp, Figure)
        # H2 decomposed gate count (~21) is well below the 60-gate fallback threshold
        if note_decomp is not None:
            assert "exceeding" not in note_decomp.lower()
    finally:
        plt.close(fig_decomp)


def test_large_circuit_falls_back_to_boxed_with_note() -> None:
    """Circuits exceeding the 60-gate decomposed limit fall back cleanly with an explanatory note."""
    # Construct a lightweight synthetic composite circuit with > 60 decomposed gates
    sub = QuantumCircuit(2, name="HeavyBlock")
    for _ in range(MAX_DECOMPOSED_GATES_FOR_DIAGRAM + 10):
        sub.cx(0, 1)
    boxed = QuantumCircuit(2)
    boxed.append(sub.to_gate(), [0, 1])

    summary = circuit_summary(boxed)
    assert summary["high_level"]["gate_count"] == 1
    assert summary["decomposed"]["gate_count"] == MAX_DECOMPOSED_GATES_FOR_DIAGRAM + 10
    assert summary["decomposed"]["two_qubit_gates"] == MAX_DECOMPOSED_GATES_FOR_DIAGRAM + 10

    fig, note = render_circuit_figure(boxed, decompose_levels=1)
    try:
        assert isinstance(fig, Figure)
        assert note is not None
        assert "exceeding" in note.lower()
        assert "boxed" in note.lower()
    finally:
        plt.close(fig)
