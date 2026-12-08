"""Streamlit UI component for Q-Med's UCCSD Circuit Viewer."""

from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from qiskit.circuit import QuantumCircuit
import streamlit as st

from qmed.circuit_view import (
    MAX_DECOMPOSED_GATES_FOR_DIAGRAM,
    SUPPORTED_CIRCUIT_MOLECULES,
    circuit_summary,
    get_ansatz_circuit,
    render_circuit_figure,
)

_MOLECULE_LABELS: Dict[str, str] = {
    "H2": "H2 — (2e, 2o), Parity 2Q-Reduced (2 qubits)",
    "LiH": "LiH — (2e, 5o) Frozen-Core, Parity 2Q-Reduced (8 qubits)",
    "H2O": "H2O — (4e, 4o) HYBRID Active Space, Jordan-Wigner (8 qubits)",
}


@st.cache_resource(show_spinner=False)
def _load_cached_ansatz_and_summary(
    molecule_id: str,
) -> Tuple[QuantumCircuit, Dict[str, Any]]:
    """Build and cache the UCCSD ansatz circuit and summary metrics per molecule."""
    circuit = get_ansatz_circuit(molecule_id=molecule_id, ansatz_type="UCCSD", reps=1)
    summary = circuit_summary(circuit)
    return circuit, summary


def render_circuit_section(molecule_id: str = "H2") -> None:
    """Render the interactive UCCSD circuit viewer section inside Streamlit."""
    st.subheader("UCCSD Ansatz Circuit Viewer")
    st.caption(
        "Inspect the exact Qiskit Nature UCCSD ansatz circuit constructed by Q-Med's VQE runner "
        "(using the same active space, qubit mapping, and 3-level decomposition)."
    )

    default_mol = molecule_id if molecule_id in SUPPORTED_CIRCUIT_MOLECULES else "H2"
    default_idx = list(SUPPORTED_CIRCUIT_MOLECULES).index(default_mol)

    ctrl1, ctrl2 = st.columns([2.0, 1.0])
    with ctrl1:
        selected_mol = st.selectbox(
            "Select Benchmark Molecule",
            options=list(SUPPORTED_CIRCUIT_MOLECULES),
            index=default_idx,
            format_func=lambda m: _MOLECULE_LABELS.get(m, m),
            key="circuit_viewer_molecule_select",
            help="Choose H2, LiH, or H2O (HYBRID 4e,4o) to inspect the exact UCCSD circuit used in VQE.",
        )
    with ctrl2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        show_decomposed = st.toggle(
            "Show decomposed gates",
            value=False,
            key="circuit_viewer_show_decomposed",
            help=(
                f"Expand the boxed UCCSD circuit into primitive gates when total decomposed "
                f"gates are <= {MAX_DECOMPOSED_GATES_FOR_DIAGRAM} (e.g., H2). Larger circuits "
                "automatically stay boxed for diagram readability."
            ),
        )

    with st.spinner(f"Building UCCSD ansatz circuit for {selected_mol}..."):
        circuit, summary = _load_cached_ansatz_and_summary(selected_mol)

    high = summary["high_level"]
    decomp = summary["decomposed"]

    # Row 1: Circuit dimensions & high-level vs decomposed depth
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Qubits",
        f"{summary['num_qubits']}",
        help=f"Mapped qubit count ({summary.get('mapping') or 'default mapping'}).",
    )
    c2.metric(
        "Trainable Parameters",
        f"{summary['num_parameters']}",
        help="Number of variational UCCSD excitation amplitudes optimized by VQE.",
    )
    c3.metric(
        "High-Level Depth / Gates",
        f"{high['depth']:,} / {high['gate_count']:,}",
        help="Depth and instruction count of the un-decomposed (boxed) UCCSD circuit.",
    )
    c4.metric(
        "Decomposed Depth",
        f"{decomp['depth']:,}",
        help="Sequential primitive gate layers after 3-level decomposition (what VQE executes).",
    )

    # Row 2: Decomposed gate totals & two-qubit gate overhead
    d1, d2, d3 = st.columns(3)
    d1.metric(
        "Decomposed Total Gates",
        f"{decomp['gate_count']:,}",
        help="Total primitive gates in the decomposed UCCSD circuit.",
    )
    d2.metric(
        "Decomposed 2-Qubit Gates",
        f"{decomp['two_qubit_gates']:,}",
        help="Two-qubit entangling gates (e.g., CX), which dominate simulated depolarizing noise.",
    )
    active_space = summary.get("active_space")
    as_label = f"({active_space[0]}e, {active_space[1]}o)" if active_space else "—"
    d3.metric(
        "Active Space / Mapping",
        f"{as_label} · {summary.get('mapping') or '—'}",
        help="Active orbital window and fermion-to-qubit mapping used by Q-Med's VQE runner.",
    )

    st.caption(
        "Note: The decomposed depth, total gate count, and two-qubit gate count above are what "
        "Q-Med's simulated Qiskit Aer noisy VQE actually executes (simulated depolarizing/readout "
        "noise, not real quantum hardware). High two-qubit gate counts explain why deep unmitigated "
        "circuits such as LiH and H2O decohere severely under simulated noise."
    )

    decompose_levels = 3 if show_decomposed else 0
    fig, note = render_circuit_figure(
        circuit=circuit,
        decompose_levels=decompose_levels,
        max_decomposed_gates=MAX_DECOMPOSED_GATES_FOR_DIAGRAM,
    )
    if note:
        st.info(note)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("Gate Counts by Name (High-Level vs. Decomposed)"):
        gcol1, gcol2 = st.columns(2)
        with gcol1:
            st.markdown("**High-Level (Boxed) Operations**")
            df_high = pd.DataFrame(
                [{"Gate / Op": k, "Count": v} for k, v in high["gate_counts"].items()]
            )
            st.dataframe(df_high, use_container_width=True, hide_index=True)
        with gcol2:
            st.markdown("**Decomposed Primitive Operations (Executed by VQE)**")
            df_decomp = pd.DataFrame(
                [{"Gate / Op": k, "Count": v} for k, v in decomp["gate_counts"].items()]
            )
            st.dataframe(df_decomp, use_container_width=True, hide_index=True)
