"""Streamlit decision-support UI for Q-Med: Interactive 3D/2D Viewer, Plain-Language Help, QEE, VQE vs FCI, and SQLite History."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from rdkit import Chem
from rdkit.Chem import Draw
import streamlit as st
import streamlit.components.v1 as components

from qmed.batch import (
    BatchConfig,
    BatchRunResult,
    get_sample_batch_csv,
    run_batch_screening,
    validate_batch_csv,
)
from qmed.benchmark import (
    BondDissociationScanResult,
    SCANS_DIR,
    get_default_scan_grid,
    load_bond_scan_json,
    run_bond_dissociation_scan,
)
from qmed.config import (
    BATCH_CUSTOM_GEOMETRY_CAPTION,
    BATCH_DEFAULT_MAX_SIMULATED,
    BATCH_DEFAULT_MOLECULE_TIMEOUT_SEC,
    BATCH_DEFAULT_TOTAL_BUDGET_SEC,
    BATCH_MAX_ROWS,
    DEFAULT_BENCHMARK_SEEDS,
    DEFAULT_DB_PATH,
    HIGH_RELIABILITY_ERROR_HA,
    MAX_CIRCUIT_DEPTH,
    MAX_HYBRID_FULL_QUBITS,
    MAX_SIMULATED_QUBITS,
    PROJECT_ROOT,
)
from qmed.molecules import (
    APPROXIMATE_GEOMETRY_CAPTION,
    CPK_ELEMENT_COLORS,
    MoleculeValidationError,
    Structure3DData,
    load_molecule_3d_structure,
    validate_and_describe,
)
from qmed.qee import QEEResult, evaluate_eligibility, resolve_input_smiles
from qmed.storage import (
    MoleculePipelineConfig,
    PipelineExecutionResult,
    list_experiments,
    replay_experiment,
    run_molecule_pipeline,
    run_qmed_pipeline,
)
from qmed.ui_circuit import render_circuit_section
from qmed.ui_noise_sweep import render_noise_sweep_section
from qmed.vqe_runner import run_water_option_b_demo

PRESET_MOLECULES: Dict[str, str] = {
    "H2 — Hydrogen (0.735 Å Benchmark)": "H2",
    "LiH — Lithium Hydride (1.595 Å Benchmark)": "LiH",
    "H2O — Water (Equilibrium Benchmark)": "H2O",
    "HF — Hydrogen Fluoride (Custom Eligible Demo)": "F",
    "Aspirin — Acetylsalicylic Acid (DEFERRED Demo)": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "Helium — Closed-Shell Atom (CLASSICAL_ONLY Demo)": "[He]",
    "Ammonia — NH3 (HYBRID Active-Space Demo)": "N",
    "Ethanol — C2H5OH (DEFERRED Demo)": "CCO",
}

BENCHMARK_PRESET_IDS = {"H2", "LiH", "H2O"}

DECISION_COLORS: Dict[str, str] = {
    "SIMULATED_QUANTUM": "#059669",
    "HYBRID": "#d97706",
    "CLASSICAL_ONLY": "#0284c7",
    "DEFERRED": "#4f46e5",
    "REJECTED": "#dc2626",
}

RELIABILITY_COLORS: Dict[str, str] = {
    "HIGH": "#059669",
    "MEDIUM": "#ca8a04",
    "LOW": "#ea580c",
    "UNRELIABLE": "#dc2626",
    "INVALID": "#7f1d1d",
}

CURATED_CSV_DATA: Dict[str, Tuple[str, str]] = {
    "Built-in Mixed Validation Sample (10 rows)": (
        "sample_batch_10.csv",
        get_sample_batch_csv(),
    ),
    "Small First/Second-Row Hydrides Set (10 rows)": (
        "quantum_hydrides_set.csv",
        """name,smiles,charge,spin
Hydrogen,[H][H],0,0
Lithium_Hydride,[LiH],0,0
Hydrogen_Fluoride,F,0,0
Water,O,0,0
Ammonia,N,0,0
Methane,C,0,0
Helium,[He],0,0
Neon,[Ne],0,0
Beryllium_Hydride,[BeH2],0,0
Borane,B,0,0
""",
    ),
    "FDA Analgesics & Controls Library (20 rows)": (
        "fda_analgesics_library.csv",
        """name,smiles,charge,spin
Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O,0,0
Paracetamol,CC(=O)NC1=CC=C(O)C=C1,0,0
Ibuprofen,CC(C)CC1=CC=C(C=C1)C(C)C(=O)O,0,0
Naproxen,COC1=CC2=C(C=C1)C=C(C=C2)C(C)C(=O)O,0,0
Caffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,0,0
Salicylic_Acid,OC1=CC=CC=C1C(=O)O,0,0
Benzocaine,CCOC(=O)C1=CC=C(N)C=C1,0,0
Lidocaine,CCN(CC)CC(=O)NC1=C(C)C=CC=C1C,0,0
Phenacetin,CCOC1=CC=C(NC(C)=O)C=C1,0,0
Ketoprofen,CC(C(=O)O)C1=CC(=CC=C1)C(=O)C2=CC=CC=C2,0,0
Flurbiprofen,CC(C(=O)O)C1=CC=C(C(=C1)F)C2=CC=CC=C2,0,0
Nabumetone,COC1=CC2=C(C=C1)C=C(CCC(=O)C)C=C2,0,0
Diflunisal,OC(=O)C1=C(O)C=CC(=C1)C2=C(F)C=C(F)C=C2,0,0
Etodolac,CCC1=CC=CC2=C1NC3=C2CCOC3(CC)CC(=O)O,0,0
Tolmetin,CC1=CC=C(C=C1)C(=O)C2=CC=C(C)N2CC(=O)O,0,0
Diclofenac,OC(=O)CC1=CC=CC=C1NC2=C(Cl)C=CC=C2Cl,0,0
Indomethacin,COC1=CC2=C(C=C1)N(C(=O)C3=CC=C(Cl)C=C3)C(C)=C2CC(=O)O,0,0
Water_Control,O,0,0
Hydrogen_Control,[H][H],0,0
Helium_Control,[He],0,0
""",
    ),
}

CURATED_CSV_PACKS: Dict[str, Path] = {
    label: PROJECT_ROOT / "data" / fname
    for label, (fname, _) in CURATED_CSV_DATA.items()
}

PLAIN_LANGUAGE_GLOSSARY: Dict[str, str] = {
    "SMILES": (
        "Simplified Molecular Input Line Entry System — a compact text notation for writing "
        "chemical structures using ASCII characters (for example, 'O' for water, 'CCO' for ethanol, "
        "or 'CC(=O)OC1=CC=CC=C1C(=O)O' for aspirin)."
    ),
    "Hartree": (
        "The standard atomic unit of energy in quantum chemistry (1 Hartree ≈ 627.5 kcal/mol ≈ 27.21 eV). "
        "Bound electronic ground-state energies are negative because bound electrons have lower energy than separated particles."
    ),
    "mHa": (
        "Milli-Hartree (0.001 Hartree ≈ 0.6275 kcal/mol). 'Chemical accuracy' — the accuracy needed to "
        "predict room-temperature chemical reaction rates — is 1 kcal/mol, or about 1.6 mHa."
    ),
    "HF": (
        "Hartree–Fock — a fast classical baseline method that approximates each electron as moving in the "
        "average electric field of all other electrons. It misses instantaneous electron-electron avoidance (correlation energy)."
    ),
    "FCI/CASCI": (
        "Full Configuration Interaction (FCI) / Complete Active Space CI (CASCI) — the exact mathematical "
        "ground-state energy within the chosen basis set and active orbital window, computed classically with PySCF. "
        "Because FCI cost grows exponentially with system size, it is only tractable for small active spaces."
    ),
    "CCSD(T)": (
        "Coupled Cluster Singles, Doubles, and Perturbative Triples — the standard classical 'gold-standard' "
        "post-Hartree–Fock reference for closed-shell molecules near equilibrium. It scales polynomially O(N^7) "
        "so it stays tractable beyond exact FCI, though it can struggle on strongly stretched multireference bonds."
    ),
    "VQE": (
        "Variational Quantum Eigensolver — a hybrid quantum-classical algorithm where a quantum circuit "
        "prepares a trial molecular state and a classical optimizer adjusts the circuit angles to minimize the measured energy."
    ),
    "UCCSD": (
        "Unitary Coupled Cluster Singles and Doubles — a chemistry-inspired quantum circuit ansatz that "
        "excites one or two electrons at a time from occupied to virtual orbitals while preserving quantum unitarity."
    ),
    "qubit": (
        "The basic unit of quantum information. In molecular simulation, each spin-orbital (an orbital with "
        "spin-up or spin-down) typically maps to one qubit, minus two qubits when parity symmetry reduction is used."
    ),
    "seed": (
        "A fixed starting number for the random number generator. Running VQE across multiple seeds (e.g., 42..46) "
        "tests whether the optimizer reliably finds the same ground state from different starting guesses."
    ),
    "shots": (
        "The number of repeated quantum circuit measurements used to estimate an average energy in noisy or "
        "hardware simulation. More shots reduce statistical sampling noise (which scales as 1/√shots)."
    ),
    "Pauli terms": (
        "The tensor-product Pauli strings (combinations of I, X, Y, Z operators on qubits) that make up a mapped "
        "molecular qubit Hamiltonian. Each term (or commuting group of terms) must be measured on the quantum "
        "circuit to estimate the total energy, so Pauli term count directly drives VQE measurement overhead."
    ),
    "noise": (
        "Physical hardware imperfections modeled in Qiskit Aer, including gate depolarizing errors (random qubit "
        "flips during 1-qubit and 2-qubit gates) and readout errors (misclassifying a 0 as 1 during measurement)."
    ),
    "active space": (
        "A selected subset of chemically important valence electrons and molecular orbitals — written as (Ne, No) — "
        "simulated on the quantum circuit while tightly bound inner-core orbitals are frozen classically."
    ),
    "reliability labels": (
        "Q-Med's trust rating for a VQE run: HIGH (error ≤ 1.6 mHa, seed spread ≤ 1.6 mHa, and active-space truncation "
        "≤ 1.6 mHa), MEDIUM (error ≤ 10 mHa, or capped because active-space truncation exceeds 1.6 mHa), LOW (error ≤ 50 mHa), "
        "UNRELIABLE (error > 50 mHa or unconverged), and INVALID (violates the variational lower bound on an ideal run)."
    ),
    "quantum advantage": (
        "A rule-based verdict reflecting whether an exact classical FCI/CASCI reference was solved in the matched active space "
        "and whether the VQE result is reliable. Wall-clock runtimes of classical statevector simulation are never used to "
        "judge advantage. When exact PySCF FCI/CASCI is solved and VQE reliability is HIGH, MEDIUM, or LOW (at least 3 seeds), "
        "the verdict is NO_DEMONSTRATED_ADVANTAGE; UNRELIABLE or INVALID runs (or missing references) receive "
        "INSUFFICIENT_EVIDENCE. POTENTIAL_ADVANTAGE and DEMONSTRATED_ADVANTAGE are reserved for future scale and unreachable here."
    ),
}


def inject_scientific_workbench_css() -> None:
    """Inject clean laboratory styling, Plus Jakarta Sans + JetBrains Mono typography, and tabular numeral rules."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0f172a;
        }
        code, pre, [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums;
        }
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1400px;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            color: #64748b !important;
            letter-spacing: 0.01em;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
            font-weight: 600 !important;
            color: #0f172a !important;
        }
        .qmed-telemetry-strip {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 20px;
            margin-bottom: 18px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
        }
        .qmed-telemetry-meta {
            font-size: 0.82rem;
            color: #475569;
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }
        .qmed-panel {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }
        .qmed-gauge-track {
            width: 100%;
            height: 6px;
            background: #f1f5f9;
            border-radius: 3px;
            overflow: hidden;
            margin-top: 6px;
        }
        .qmed-gauge-fill {
            height: 100%;
            border-radius: 3px;
        }
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_badge_html(label: str, color_map: Dict[str, str], tooltip: str = "") -> str:
    """Render an inline HTML status indicator with an optional hover title attribute."""
    bg = color_map.get(label, "#475569")
    title_attr = f' title="{tooltip}"' if tooltip else ""
    return (
        f'<span{title_attr} style="background-color:{bg};color:white;padding:3px 10px;'
        f'border-radius:4px;font-family:\'JetBrains Mono\',monospace;font-weight:600;'
        f'font-size:0.82rem;letter-spacing:0.01em;cursor:help;">{label}</span>'
    )


def render_rdkit_2d_image(smiles: str, size: Tuple[int, int] = (280, 240)) -> Optional[Any]:
    """Render a 2D chemical structure depiction (PIL Image) from a SMILES string using RDKit Draw."""
    mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
    if mol is None:
        return None
    return Draw.MolToImage(mol, size=size)


def build_py3dmol_html(
    struct: Structure3DData,
    style: str = "Ball-and-stick",
    show_labels: bool = True,
    show_hydrogens: bool = True,
    spin: bool = False,
    background: str = "Light",
    width: int = 480,
    height: int = 340,
) -> str:
    """Build self-contained HTML for py3Dmol using view._make_html() without stmol."""
    import py3Dmol

    view = py3Dmol.view(width=width, height=height)
    view.addModel(struct.xyz_block, "xyz")

    style_norm = style.strip().lower()
    if style_norm in {"ball-and-stick", "ball_and_stick"}:
        style_spec: Dict[str, Any] = {
            "stick": {"radius": 0.14, "colorscheme": "Jmol"},
            "sphere": {"scale": 0.28, "colorscheme": "Jmol"},
        }
    elif style_norm == "stick":
        style_spec = {"stick": {"radius": 0.20, "colorscheme": "Jmol"}}
    elif style_norm in {"space-filling", "space_filling", "vdw"}:
        style_spec = {"sphere": {"scale": 0.85, "colorscheme": "Jmol"}}
    elif style_norm == "wireframe":
        style_spec = {"line": {"linewidth": 3.0, "colorscheme": "Jmol"}}
    else:
        style_spec = {
            "stick": {"radius": 0.14, "colorscheme": "Jmol"},
            "sphere": {"scale": 0.28, "colorscheme": "Jmol"},
        }

    view.setStyle({}, style_spec)

    has_non_h = any(a.symbol != "H" for a in struct.atoms)
    if not show_hydrogens and has_non_h:
        view.setStyle({"elem": "H"}, {})

    bg_hex = "#0f172a" if background.strip().lower() == "dark" else "#f8fafc"
    view.setBackgroundColor(bg_hex)

    if show_labels:
        lbl_bg = "#1e293b" if background.strip().lower() == "dark" else "#ffffff"
        lbl_fg = "#f8fafc" if background.strip().lower() == "dark" else "#0f172a"
        for idx, atom in enumerate(struct.atoms):
            if not show_hydrogens and has_non_h and atom.symbol == "H":
                continue
            view.addLabel(
                f"{atom.symbol}{idx + 1}",
                {
                    "position": {
                        "x": float(atom.coords[0]),
                        "y": float(atom.coords[1]),
                        "z": float(atom.coords[2]),
                    },
                    "backgroundColor": lbl_bg,
                    "fontColor": lbl_fg,
                    "fontSize": 12,
                    "backgroundOpacity": 0.78,
                },
            )

    view.zoomTo()
    view.spin(bool(spin))
    raw_html = str(view._make_html())

    # Replace single-CDN jsdelivr loader (often blocked on campus/ISP networks) with a multi-CDN fallback chain
    multi_cdn_loader = """var loadScriptWithFallback = function(uris, idx) {
  idx = idx || 0;
  return new Promise((resolve, reject) => {
    if (idx >= uris.length) {
      reject(new Error("All 3Dmol CDNs unreachable"));
      return;
    }
    var savedexports, savedmodule;
    if (typeof exports !== 'undefined') savedexports = exports;
    else exports = {};
    if (typeof module !== 'undefined') savedmodule = module;
    else module = {};
    var tag = document.createElement('script');
    tag.src = uris[idx];
    tag.async = true;
    tag.onload = () => {
      exports = savedexports;
      module = savedmodule;
      resolve();
    };
    tag.onerror = () => {
      exports = savedexports;
      module = savedmodule;
      loadScriptWithFallback(uris, idx + 1).then(resolve).catch(reject);
    };
    var firstScriptTag = document.getElementsByTagName('script')[0];
    firstScriptTag.parentNode.insertBefore(tag, firstScriptTag);
  });
};
if(typeof $3Dmolpromise === 'undefined') {
  $3Dmolpromise = loadScriptWithFallback([
    'https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.5.4/3Dmol-min.js',
    'https://unpkg.com/3dmol@2.5.5/build/3Dmol-min.js',
    'https://3Dmol.org/build/3Dmol-min.js',
    'https://cdn.jsdelivr.net/npm/3dmol@2.5.5/build/3Dmol-min.js'
  ]);
}"""
    if "if(typeof $3Dmolpromise === 'undefined')" in raw_html:
        prefix, suffix = raw_html.split("if(typeof $3Dmolpromise === 'undefined')", 1)
        if "var viewer_" in suffix:
            _, viewer_tail = suffix.split("var viewer_", 1)
            raw_html = prefix + multi_cdn_loader + "\nvar viewer_" + viewer_tail

    return raw_html


def build_plotly_3d_molecule_figure(
    struct: Structure3DData,
    show_labels: bool = True,
    show_hydrogens: bool = True,
    background: str = "Light",
) -> go.Figure:
    """Fallback 3D ball-and-stick Plotly figure if py3Dmol fails."""
    fig = go.Figure()
    has_non_h = any(a.symbol != "H" for a in struct.atoms)

    # Draw covalent bond segments
    for i, j in struct.bonds:
        ai, aj = struct.atoms[i], struct.atoms[j]
        if not show_hydrogens and has_non_h and (ai.symbol == "H" or aj.symbol == "H"):
            continue
        fig.add_trace(
            go.Scatter3d(
                x=[ai.coords[0], aj.coords[0]],
                y=[ai.coords[1], aj.coords[1]],
                z=[ai.coords[2], aj.coords[2]],
                mode="lines",
                line={"color": "#94a3b8", "width": 6},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Draw atoms with CPK colors
    xs, ys, zs, colors, sizes, labels = [], [], [], [], [], []
    for idx, atom in enumerate(struct.atoms):
        if not show_hydrogens and has_non_h and atom.symbol == "H":
            continue
        xs.append(atom.coords[0])
        ys.append(atom.coords[1])
        zs.append(atom.coords[2])
        colors.append(CPK_ELEMENT_COLORS.get(atom.symbol, "#38bdf8"))
        sizes.append(10 if atom.symbol == "H" else 16)
        labels.append(f"{atom.symbol}{idx + 1}")

    mode = "markers+text" if show_labels else "markers"
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode=mode,
            text=labels if show_labels else None,
            textposition="top center",
            marker={
                "size": sizes,
                "color": colors,
                "line": {"color": "#0f172a", "width": 1},
            },
            showlegend=False,
        )
    )

    bg_color = "#0f172a" if background.strip().lower() == "dark" else "#f8fafc"
    fig.update_layout(
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        height=340,
        paper_bgcolor=bg_color,
        scene={
            "bgcolor": bg_color,
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
        },
    )
    return fig


def build_geometry_tables(struct: Structure3DData) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build DataFrames of bond lengths (Å) and bond angles (°) from Structure3DData."""
    bond_rows = [
        {
            "Bond": b.bond_label,
            "Length (Å)": f"{b.distance_angstrom:.4f}",
        }
        for b in struct.bond_lengths
    ]
    angle_rows = [
        {
            "Angle": a.angle_label,
            "Degrees (°)": f"{a.angle_degrees:.2f}°",
        }
        for a in struct.bond_angles
    ]
    return pd.DataFrame(bond_rows), pd.DataFrame(angle_rows)


def build_results_dataframe(
    result: PipelineExecutionResult,
    include_ccsd_t: bool = False,
) -> pd.DataFrame:
    """Build a comparison DataFrame of Classical HF, Exact FCI/CASCI, optional CCSD/CCSD(T), Ideal VQE, and Noisy VQE."""
    rows: List[Dict[str, Any]] = []
    if result.ideal_benchmark is None:
        return pd.DataFrame(rows)

    ideal = result.ideal_benchmark
    space_str = f"({ideal.active_electrons}e, {ideal.active_orbitals}o)"

    hf_err_mha = abs(ideal.hf_energy - ideal.matched_fci_energy) * 1000.0
    rows.append(
        {
            "Method": "Classical Hartree–Fock (PySCF)",
            "Mode": "exact_mean_field",
            "Active Space": space_str,
            "Qubits": ideal.num_qubits,
            "Depth / Gates": "—",
            "Mean Energy (Ha)": round(ideal.hf_energy, 8),
            "Matched FCI/CASCI (Ha)": round(ideal.matched_fci_energy, 8),
            "|Mean Error| (mHa)": round(hf_err_mha, 4),
            "Uncertainty ±σ (mHa)": 0.0,
            "AS Truncation Error (mHa)": round(ideal.active_space_error_mha, 4),
            "Converged": "100%",
            "Mean Runtime (s)": round(ideal.classical_runtime_sec, 4),
            "Reliability": "BASELINE",
            "Advantage Verdict": "BASELINE",
        }
    )

    rows.append(
        {
            "Method": "Classical Exact FCI / CASCI (PySCF)",
            "Mode": "exact_diagonalization",
            "Active Space": space_str,
            "Qubits": ideal.num_qubits,
            "Depth / Gates": "—",
            "Mean Energy (Ha)": round(ideal.matched_fci_energy, 8),
            "Matched FCI/CASCI (Ha)": round(ideal.matched_fci_energy, 8),
            "|Mean Error| (mHa)": 0.0,
            "Uncertainty ±σ (mHa)": 0.0,
            "AS Truncation Error (mHa)": round(ideal.active_space_error_mha, 4),
            "Converged": "100%",
            "Mean Runtime (s)": round(ideal.classical_runtime_sec, 4),
            "Reliability": "EXACT_REFERENCE",
            "Advantage Verdict": "BASELINE",
        }
    )

    if include_ccsd_t and ideal.ccsd_energy is not None:
        ccsd_err_mha = abs(ideal.ccsd_energy - ideal.full_frozen_core_fci_energy) * 1000.0
        rows.append(
            {
                "Method": "Classical CCSD (PySCF, Frozen-Core)",
                "Mode": "coupled_cluster_sd",
                "Active Space": "full frozen-core",
                "Qubits": "—",
                "Depth / Gates": "—",
                "Mean Energy (Ha)": round(ideal.ccsd_energy, 8),
                "Matched FCI/CASCI (Ha)": round(ideal.full_frozen_core_fci_energy, 8),
                "|Mean Error| (mHa)": round(ccsd_err_mha, 4),
                "Uncertainty ±σ (mHa)": 0.0,
                "AS Truncation Error (mHa)": 0.0,
                "Converged": "100%" if ideal.ccsd_t_status == "CONVERGED" else ideal.ccsd_t_status,
                "Mean Runtime (s)": round(ideal.ccsd_runtime_sec, 4),
                "Reliability": "CLASSICAL_REF",
                "Advantage Verdict": "BASELINE",
            }
        )

    if include_ccsd_t and ideal.ccsd_t_energy is not None:
        ccsd_t_err_mha = abs(ideal.ccsd_t_energy - ideal.full_frozen_core_fci_energy) * 1000.0
        rows.append(
            {
                "Method": "Classical CCSD(T) (PySCF, Frozen-Core)",
                "Mode": "coupled_cluster_sd_t",
                "Active Space": "full frozen-core",
                "Qubits": "—",
                "Depth / Gates": "—",
                "Mean Energy (Ha)": round(ideal.ccsd_t_energy, 8),
                "Matched FCI/CASCI (Ha)": round(ideal.full_frozen_core_fci_energy, 8),
                "|Mean Error| (mHa)": round(ccsd_t_err_mha, 4),
                "Uncertainty ±σ (mHa)": 0.0,
                "AS Truncation Error (mHa)": 0.0,
                "Converged": "100%" if ideal.ccsd_t_status == "CONVERGED" else ideal.ccsd_t_status,
                "Mean Runtime (s)": round(ideal.ccsd_runtime_sec, 4),
                "Reliability": "CLASSICAL_REF",
                "Advantage Verdict": "BASELINE",
            }
        )

    rows.append(
        {
            "Method": f"VQE Ideal ({ideal.ansatz} + {ideal.optimizer})",
            "Mode": ideal.noise_mode,
            "Active Space": space_str,
            "Qubits": ideal.num_qubits,
            "Depth / Gates": f"{ideal.circuit_depth} / {ideal.gate_count}",
            "Mean Energy (Ha)": round(ideal.mean_vqe_energy, 8),
            "Matched FCI/CASCI (Ha)": round(ideal.matched_fci_energy, 8),
            "|Mean Error| (mHa)": round(ideal.abs_mean_error_mha, 4),
            "Uncertainty ±σ (mHa)": round(ideal.uncertainty_mha, 4),
            "AS Truncation Error (mHa)": round(ideal.active_space_error_mha, 4),
            "Converged": f"{int(round(ideal.converged_fraction * 100))}% ({len(ideal.seeds)} seeds)",
            "Mean Runtime (s)": round(ideal.mean_vqe_runtime_sec, 3),
            "Reliability": ideal.reliability,
            "Advantage Verdict": ideal.verdict,
        }
    )

    if result.noisy_benchmark is not None:
        noisy = result.noisy_benchmark
        rows.append(
            {
                "Method": f"VQE Noisy ({noisy.ansatz} + {noisy.optimizer})",
                "Mode": f"{noisy.noise_mode} ({noisy.shots} shots)",
                "Active Space": space_str,
                "Qubits": noisy.num_qubits,
                "Depth / Gates": f"{noisy.circuit_depth} / {noisy.gate_count}",
                "Mean Energy (Ha)": round(noisy.mean_vqe_energy, 8),
                "Matched FCI/CASCI (Ha)": round(noisy.matched_fci_energy, 8),
                "|Mean Error| (mHa)": round(noisy.abs_mean_error_mha, 4),
                "Uncertainty ±σ (mHa)": round(noisy.uncertainty_mha, 4),
                "AS Truncation Error (mHa)": round(noisy.active_space_error_mha, 4),
                "Converged": f"{int(round(noisy.converged_fraction * 100))}% ({len(noisy.seeds)} seeds)",
                "Mean Runtime (s)": round(noisy.mean_vqe_runtime_sec, 3),
                "Reliability": noisy.reliability,
                "Advantage Verdict": noisy.verdict,
            }
        )

    return pd.DataFrame(rows)


def build_error_vs_exact_figure(result: PipelineExecutionResult) -> go.Figure:
    """Create a Plotly bar chart of |Error vs. Exact FCI/CASCI| (mHa) with a 1.6 mHa chemical accuracy line."""
    fig = go.Figure()
    if result.ideal_benchmark is None:
        return fig

    ideal = result.ideal_benchmark
    hf_err_mha = abs(ideal.hf_energy - ideal.matched_fci_energy) * 1000.0

    methods = [
        "Classical Hartree–Fock (PySCF)",
        f"VQE Ideal ({ideal.ansatz} + {ideal.optimizer})",
    ]
    errors_mha = [hf_err_mha, ideal.abs_mean_error_mha]
    spreads_mha = [0.0, ideal.uncertainty_mha]
    colors = ["#64748b", "#059669"]

    if result.noisy_benchmark is not None:
        noisy = result.noisy_benchmark
        methods.append(f"VQE Noisy [{noisy.noise_mode}]")
        errors_mha.append(noisy.abs_mean_error_mha)
        spreads_mha.append(noisy.uncertainty_mha)
        colors.append("#dc2626")

    fig.add_trace(
        go.Bar(
            x=methods,
            y=errors_mha,
            error_y={"type": "data", "array": spreads_mha, "visible": True, "color": "#0f172a"},
            marker_color=colors,
            marker_line={"color": "#0f172a", "width": 0.8},
            text=[f"{err:.4f} ± {std:.4f} mHa" for err, std in zip(errors_mha, spreads_mha)],
            textposition="outside",
            name="|Error vs. Exact| (mHa)",
        )
    )

    chem_acc_mha = HIGH_RELIABILITY_ERROR_HA * 1000.0
    # Shape 0 MUST be the horizontal line at y0 = y1 = 1.6 mHa for test_week6.py compatibility
    fig.add_hline(
        y=chem_acc_mha,
        line_dash="dash",
        line_color="#059669",
        line_width=2,
        annotation_text=f"Chemical Accuracy Threshold ({chem_acc_mha:.1f} mHa)",
        annotation_position="top left",
    )
    fig.add_hrect(
        y0=0.0,
        y1=chem_acc_mha,
        fillcolor="rgba(5, 150, 105, 0.07)",
        line_width=0,
    )

    fig.update_layout(
        title={
            "text": (
                f"{ideal.molecule_id} ({ideal.active_electrons}e, {ideal.active_orbitals}o) — "
                "Absolute Error vs. Exact FCI/CASCI (mHa, Lower is Better)"
            ),
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": "#0f172a"},
        },
        yaxis_title="|Energy − Matched FCI/CASCI| (mHa)",
        xaxis_title="Method",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": "#0f172a"},
        yaxis={"gridcolor": "#e2e8f0", "zerolinecolor": "#cbd5e1"},
        height=440,
        margin={"l": 50, "r": 30, "t": 60, "b": 45},
    )
    return fig


# Keep backward-compatible alias for existing tests
build_ideal_vs_noisy_figure = build_error_vs_noisy_figure = build_error_vs_exact_figure


def render_glossary_expander() -> None:
    """Render the plain-language 'What am I looking at?' glossary expander."""
    with st.expander("What am I looking at? (Plain-Language Quantum Chemistry Glossary)"):
        st.markdown(
            "New to quantum chemistry? Here is a concise reference for every technical term and unit on this workbench:"
        )
        g_cols = st.columns(2)
        items = list(PLAIN_LANGUAGE_GLOSSARY.items())
        half = (len(items) + 1) // 2
        for col_idx, subset in enumerate([items[:half], items[half:]]):
            with g_cols[col_idx]:
                for term, definition in subset:
                    st.markdown(f"- **{term}**: {definition}")


def render_molecule_viewer_and_descriptors(
    target_input: str,
    is_preset_mode: bool,
    preview_qee: Optional[QEEResult] = None,
) -> bool:
    """Render the top molecular telemetry ribbon, interactive 3D/2D viewer, and RDKit descriptors."""
    resolved_smiles, bm_id = resolve_input_smiles(target_input)
    val_res = validate_and_describe(resolved_smiles)

    if not val_res.is_valid or val_res.descriptors is None:
        st.warning(
            f"Could not parse '{target_input}' as a valid molecule. "
            f"{val_res.error or 'Please check your SMILES string (for example: O for water, CCO for ethanol).'}"
        )
        return False

    desc = val_res.descriptors
    use_bm_coords = bool(is_preset_mode and bm_id in BENCHMARK_PRESET_IDS)

    try:
        struct_3d = load_molecule_3d_structure(
            target_input if use_bm_coords else resolved_smiles,
            use_benchmark_coords=use_bm_coords,
            seed=42,
        )
    except MoleculeValidationError as exc:
        st.warning(f"Could not build 3D structure: {exc}")
        return False

    # Top Molecular Telemetry Ribbon
    if preview_qee is not None:
        dec_label = preview_qee.decision or "UNKNOWN"
        badge_html = format_badge_html(dec_label, DECISION_COLORS)
        est_q = preview_qee.features.get("estimated_qubits", "—")
        est_d = preview_qee.features.get("estimated_circuit_depth", 0)
        act_e = preview_qee.features.get("active_electrons", "—")
        act_o = preview_qee.features.get("active_spatial_orbitals", "—")
        pauli_n = (
            preview_qee.pauli_term_count
            if preview_qee.pauli_term_count is not None
            else preview_qee.features.get("pauli_term_count")
        )
        pauli_is_est = bool(
            preview_qee.features.get(
                "pauli_term_is_estimate",
                preview_qee.pauli_term_count_source != "exact_mapped_hamiltonian",
            )
        )
        shots_est = (
            preview_qee.estimated_shots_per_eval
            if preview_qee.estimated_shots_per_eval is not None
            else preview_qee.features.get("estimated_shots_per_eval")
        )
        meas_html = ""
        if pauli_n is not None:
            pauli_tag = "est." if pauli_is_est else "exact"
            pauli_fmt = f"~{pauli_n:.1e}" if pauli_n >= 1_000_000 else (f"~{pauli_n:,}" if pauli_is_est else f"{pauli_n:,}")
            meas_html += (
                f'<span style="color:#cbd5e1;">·</span>'
                f'<span class="qmed-telemetry-meta">Pauli: {pauli_fmt} ({pauli_tag})</span>'
            )
        if shots_est is not None:
            meas_html += (
                f'<span style="color:#cbd5e1;">·</span>'
                f'<span class="qmed-telemetry-meta">Shots/eval: ~{shots_est:.1e}</span>'
            )
        geom_tag = "Exact Benchmark Coordinates" if use_bm_coords else "Seeded RDKit MMFF94 Coordinates"
        st.markdown(
            f"""
            <div class="qmed-telemetry-strip">
                <div>
                    <span style="font-weight:700;font-size:1.05rem;color:#0f172a;">{struct_3d.input_identifier}</span>
                    <span style="margin:0 10px;color:#cbd5e1;">·</span>
                    <span class="qmed-telemetry-meta">Formula: <strong>{desc.formula}</strong></span>
                    <span style="margin:0 10px;color:#cbd5e1;">·</span>
                    <span class="qmed-telemetry-meta">Canonical SMILES: <strong>{desc.canonical_smiles}</strong></span>
                    <span style="margin:0 10px;color:#cbd5e1;">·</span>
                    <span style="font-size:0.8rem;color:#64748b;">{geom_tag}</span>
                </div>
                <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;">
                    <span class="qmed-telemetry-meta">Active: ({act_e}e, {act_o}o)</span>
                    <span style="color:#cbd5e1;">·</span>
                    <span class="qmed-telemetry-meta">Qubits: {est_q}/{MAX_SIMULATED_QUBITS}</span>
                    <span style="color:#cbd5e1;">·</span>
                    <span class="qmed-telemetry-meta">Depth: {est_d:,}/{MAX_CIRCUIT_DEPTH:,}</span>
                    {meas_html}
                    {badge_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([1.45, 1.0], gap="large")

    with left_col:
        st.subheader(f"Interactive 3D & 2D Structure — `{desc.formula}`")
        ctrl0, ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.35, 1.35, 0.95, 0.95, 0.9, 1.0])
        renderer_choice = ctrl0.selectbox(
            "3D Engine",
            options=["py3Dmol (WebGL)", "Plotly 3D (Offline)"],
            help="Use py3Dmol WebGL viewer or switch to built-in Plotly 3D (works 100% offline without external JS CDNs).",
        )
        style_choice = ctrl1.selectbox(
            "3D Style",
            options=["Ball-and-stick", "Stick", "Space-filling", "Wireframe"],
            help="Choose how atoms and chemical bonds are drawn in the 3D viewer.",
        )
        show_labels = ctrl2.checkbox(
            "Atom labels",
            value=True,
            help="Show each atom's element symbol and index number (e.g., O1, H2) in 3D.",
        )
        show_hydrogens = ctrl3.checkbox(
            "Hydrogens",
            value=True,
            help="Show or hide hydrogen (H) atoms on heavy-atom molecules.",
        )
        auto_spin = ctrl4.checkbox(
            "Auto-spin",
            value=False,
            help="Continuously rotate the 3D molecule automatically.",
        )
        bg_choice = ctrl5.selectbox(
            "Background",
            options=["Light", "Dark"],
            help="Switch the 3D canvas between a light or dark background.",
        )

        v3d_col, v2d_col = st.columns([1.65, 1.0])
        with v3d_col:
            if renderer_choice == "Plotly 3D (Offline)":
                fallback_fig = build_plotly_3d_molecule_figure(
                    struct_3d,
                    show_labels=show_labels,
                    show_hydrogens=show_hydrogens,
                    background=bg_choice,
                )
                st.plotly_chart(fallback_fig, use_container_width=True)
            else:
                try:
                    html_str = build_py3dmol_html(
                        struct_3d,
                        style=style_choice,
                        show_labels=show_labels,
                        show_hydrogens=show_hydrogens,
                        spin=auto_spin,
                        background=bg_choice,
                        width=430,
                        height=330,
                    )
                    components.html(html_str, height=345, scrolling=False)
                except Exception:
                    fallback_fig = build_plotly_3d_molecule_figure(
                        struct_3d,
                        show_labels=show_labels,
                        show_hydrogens=show_hydrogens,
                        background=bg_choice,
                    )
                    st.plotly_chart(fallback_fig, use_container_width=True)

            st.caption(
                "Mouse: **Drag** to rotate · **Scroll** to zoom · **Right-drag** or **Shift+drag** to pan. "
                "(Tip: If offline or behind a firewall, switch **3D Engine** above to **Plotly 3D (Offline)**.)"
            )
            st.caption(struct_3d.caption)

        with v2d_col:
            st.markdown("**2D Topological Structure (RDKit)**")
            img_2d = render_rdkit_2d_image(desc.canonical_smiles, size=(240, 220))
            if img_2d is not None:
                st.image(img_2d, caption=f"SMILES: {desc.canonical_smiles}", use_container_width=True)
            else:
                st.caption(f"SMILES: `{desc.canonical_smiles}`")

    with right_col:
        st.subheader("Physicochemical Descriptors (RDKit)")
        m1, m2 = st.columns(2)
        m1.metric(
            "MW (g/mol)",
            f"{desc.mw:.2f}",
            help="Molecular Weight in grams per mole — total mass of all atoms in the molecule.",
        )
        m2.metric(
            "LogP",
            f"{desc.logp:.2f}",
            help="Octanol-water partition coefficient — measures how fat-loving (positive) or water-loving (negative) the molecule is.",
        )
        m3, m4 = st.columns(2)
        m3.metric(
            "HBD",
            f"{desc.hbd}",
            help="Hydrogen Bond Donors — number of N–H or O–H groups that can donate a hydrogen bond.",
        )
        m4.metric(
            "HBA",
            f"{desc.hba}",
            help="Hydrogen Bond Acceptors — number of nitrogen or oxygen atoms capable of accepting a hydrogen bond.",
        )
        m5, m6, m7 = st.columns(3)
        m5.metric(
            "TPSA (Å²)",
            f"{desc.tpsa:.2f}",
            help="Topological Polar Surface Area — surface area of polar atoms; values below 140 Å² generally favor cell membrane permeation.",
        )
        m6.metric(
            "Rot. Bonds",
            f"{desc.rotatable_bonds}",
            help="Rotatable Bonds — single non-ring bonds that allow the molecule to flex in 3D space.",
        )
        m7.metric(
            "QED",
            f"{desc.qed:.3f}",
            help="Quantitative Estimate of Drug-likeness (0 to 1) — combines molecular weight, polarity, and flexibility into an overall drug-likeness score.",
        )

        df_bonds, df_angles = build_geometry_tables(struct_3d)
        st.markdown("**Internal Coordinates (from Displayed 3D Geometry)**")
        if not df_bonds.empty:
            g1, g2 = st.columns([1.1, 1.0])
            with g1:
                st.caption("Bond Lengths (Å)")
                st.dataframe(df_bonds.head(10), use_container_width=True, hide_index=True, height=155)
            with g2:
                st.caption("Bond Angles (°)")
                if not df_angles.empty:
                    st.dataframe(df_angles.head(6), use_container_width=True, hide_index=True, height=155)
                else:
                    st.caption("Diatomic molecule (no 3-atom bond angle).")
        else:
            st.caption("Monoatomic species (no covalent bonds).")

    return True


def render_qee_card(qee: QEEResult) -> None:
    """Render the Quantum Eligibility Engine (QEE v1) decision card with capacity bars and tooltips."""
    st.subheader("Quantum Eligibility Engine (QEE v1) Decision")
    decision_label = qee.decision or "INVALID_INPUT"
    decision_tooltip = (
        "QEE routing outcome: SIMULATED_QUANTUM runs full frozen-core VQE; HYBRID reduces the active "
        "space to (4e, 4o) to keep gate depth manageable; CLASSICAL_ONLY skips VQE because classical "
        "Hartree-Fock is already exact; DEFERRED skips VQE because the molecule exceeds simulator limits."
    )
    badge_html = format_badge_html(decision_label, DECISION_COLORS, tooltip=decision_tooltip)

    est_q = int(qee.features.get("estimated_qubits", 0) or 0)
    est_d = int(qee.features.get("estimated_circuit_depth", 0) or 0)

    col1, col2, col3, col4 = st.columns(4)
    col1.markdown(
        f"**Routing Decision** ℹ️<br>{badge_html}",
        unsafe_allow_html=True,
        help=decision_tooltip,
    )
    col2.metric(
        "Estimated Qubits (Frozen-Core)",
        f"{est_q} / {MAX_SIMULATED_QUBITS}",
        help="Number of quantum bits required to represent the active valence orbitals after freezing inner-shell core electrons (direct limit: 12 qubits; hybrid limit: 24 qubits).",
    )
    col3.metric(
        "Estimated UCCSD Depth",
        f"{est_d:,} / {MAX_CIRCUIT_DEPTH:,}",
        help="Estimated number of sequential quantum gate layers in the decomposed UCCSD circuit (direct limit: 5,000 layers).",
    )
    col4.metric(
        "Heuristic Confidence",
        f"{int(round(qee.confidence * 100))}%",
        help="Rule-based score indicating how clearly the molecule falls inside or outside the qubit and circuit-depth thresholds.",
    )

    pauli_n = (
        qee.pauli_term_count
        if qee.pauli_term_count is not None
        else qee.features.get("pauli_term_count")
    )
    pauli_source = qee.pauli_term_count_source or qee.features.get("pauli_term_count_source")
    pauli_is_est = bool(
        qee.features.get("pauli_term_is_estimate", pauli_source != "exact_mapped_hamiltonian")
    )
    pauli_space = qee.features.get("pauli_term_active_space")
    shots_est = (
        qee.estimated_shots_per_eval
        if qee.estimated_shots_per_eval is not None
        else qee.features.get("estimated_shots_per_eval")
    )
    precision_mha = qee.features.get("shot_target_precision_mha", round(HIGH_RELIABILITY_ERROR_HA * 1000.0, 2))

    if pauli_n is not None or shots_est is not None:
        mcol1, mcol2 = st.columns(2)
        if pauli_n is not None:
            space_note = f"({pauli_space[0]}e, {pauli_space[1]}o)" if pauli_space else "active space"
            if not pauli_is_est:
                pauli_label = f"Hamiltonian Pauli Terms — Exact {space_note}"
                pauli_val = f"{pauli_n:,}"
                pauli_help = (
                    f"Exact number of Pauli strings in the Qiskit Nature mapped qubit Hamiltonian for {space_note}. "
                    "Each term contributes to VQE measurement overhead."
                )
            else:
                pauli_label = "Hamiltonian Pauli Terms — Analytic Est. O(N_o^4)"
                pauli_val = f"~{pauli_n:,} (~{pauli_n:.1e})" if pauli_n >= 1_000_000 else f"~{pauli_n:,}"
                pauli_help = (
                    f"Analytic O(N_o^4) estimate for {space_note} because the explicit qubit Hamiltonian "
                    "was not constructed (molecule too large or skipped as CLASSICAL_ONLY)."
                )
            mcol1.metric(pauli_label, pauli_val, help=pauli_help)
        else:
            mcol1.metric("Hamiltonian Pauli Terms", "—")

        if shots_est is not None:
            shots_val = f"~{shots_est:.1e}" if shots_est >= 1_000_000 else f"~{shots_est:,} (~{shots_est:.1e})"
            shots_help = (
                f"Rough order-of-magnitude shot budget per single VQE energy evaluation at {precision_mha:.1f} mHa "
                "(chemical accuracy) target precision, using N_shots = ceil(M * (0.1 / 0.0016)^2). Assumes "
                "independent ungrouped Pauli sampling, Var(P_i) <= 1, typical coefficient scale 0.1 Ha, and no hardware noise bias."
            )
            mcol2.metric(
                f"Rough Shot Budget / Eval ({precision_mha:.1f} mHa)",
                shots_val,
                help=shots_help,
            )
        else:
            mcol2.metric(f"Rough Shot Budget / Eval ({precision_mha:.1f} mHa)", "—")

    # Capacity gauges for Qubits and Gate Depth
    q_pct = min(100.0, (float(est_q) / float(MAX_HYBRID_FULL_QUBITS)) * 100.0)
    q_color = "#059669" if est_q <= MAX_SIMULATED_QUBITS else ("#d97706" if est_q <= MAX_HYBRID_FULL_QUBITS else "#dc2626")
    d_pct = min(100.0, (float(est_d) / float(MAX_CIRCUIT_DEPTH)) * 100.0)
    d_color = "#059669" if est_d <= MAX_CIRCUIT_DEPTH else "#d97706"

    gcol1, gcol2 = st.columns(2)
    with gcol1:
        st.markdown(
            f"""
            <div style="font-size:0.78rem;color:#475569;display:flex;justify-content:space-between;">
                <span>Full Frozen-Core Qubit Load</span>
                <span style="font-family:'JetBrains Mono',monospace;">{est_q}q (Direct ≤ {MAX_SIMULATED_QUBITS}q · Hybrid ≤ {MAX_HYBRID_FULL_QUBITS}q)</span>
            </div>
            <div class="qmed-gauge-track"><div class="qmed-gauge-fill" style="width:{q_pct:.1f}%;background:{q_color};"></div></div>
            """,
            unsafe_allow_html=True,
        )
    with gcol2:
        st.markdown(
            f"""
            <div style="font-size:0.78rem;color:#475569;display:flex;justify-content:space-between;">
                <span>Decomposed UCCSD Circuit Depth Load</span>
                <span style="font-family:'JetBrains Mono',monospace;">{est_d:,} / {MAX_CIRCUIT_DEPTH:,} gates</span>
            </div>
            <div class="qmed-gauge-track"><div class="qmed-gauge-fill" style="width:{d_pct:.1f}%;background:{d_color};"></div></div>
            """,
            unsafe_allow_html=True,
        )

    if qee.recommended_active_space is not None:
        st.info(
            f"**Recommended Reduced Active Space (HYBRID):** "
            f"`({qee.recommended_active_space[0]}e, {qee.recommended_active_space[1]}o)`"
        )

    st.markdown("**Routing Reasons:**")
    for reason in qee.reasons:
        st.markdown(f"- {reason}")

    if qee.warnings:
        st.markdown("**Methodological Warnings & Caveats:**")
        for warn in qee.warnings:
            st.warning(warn)


def render_history_tab(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Render the SQLite experiment history table and deterministic replay inspector."""
    st.subheader("SQLite Experiment History (`experiments` Table)")
    records = list_experiments(limit=200, db_path=db_path)

    if not records:
        st.info("No experiments stored in SQLite yet. Click below to seed a quick H2 benchmark run or run an analysis in Tab 1.")
        if st.button(
            "Seed Quick H2 Benchmark into SQLite History",
            type="primary",
            key="seed_hist_btn",
            help="Run a fast 3-seed H2 benchmark (~1 second) and store it in SQLite so you can inspect and replay it here.",
        ):
            with st.spinner("Running 3-seed H2 benchmark and saving to SQLite..."):
                run_qmed_pipeline(
                    input_identifier="H2",
                    seeds=(42, 43, 44),
                    run_noisy=False,
                    ideal_maxiter=25,
                    use_benchmark_geometry=True,
                    db_path=db_path,
                )
            st.rerun()
        return

    summary_rows = []
    for r in records:
        summary_rows.append(
            {
                "ID": r["id"],
                "Timestamp (UTC)": r["timestamp"][:19].replace("T", " "),
                "Input": r["input_identifier"],
                "Run Type": r["config"].get("run_type", "single_seed_vqe"),
                "QEE Decision": r["qee_decision"],
                "Active Space": r["active_space"],
                "Noise Model": r["noise_model"] or "—",
                "Seed": r["seed"] if r["seed"] is not None else "—",
                "Qubits": r["qubits"],
                "Depth": r["depth"],
                "VQE Energy (Ha)": round(r["vqe_energy"], 6) if r["vqe_energy"] is not None else None,
                "FCI Energy (Ha)": round(r["fci_energy"], 6) if r["fci_energy"] is not None else None,
                "|Error| (mHa)": round(r["error_ha"] * 1000.0, 4) if r["error_ha"] is not None else None,
                "Reliability": r["reliability"] or "—",
                "Verdict": r["verdict"] or "—",
            }
        )

    df_hist = pd.DataFrame(summary_rows)
    st.dataframe(
        df_hist,
        use_container_width=True,
        hide_index=True,
        column_config={
            "VQE Energy (Ha)": st.column_config.NumberColumn("VQE Energy (Ha)", format="%.6f"),
            "FCI Energy (Ha)": st.column_config.NumberColumn("FCI Energy (Ha)", format="%.6f"),
            "|Error| (mHa)": st.column_config.NumberColumn("|Error| (mHa)", format="%.4f"),
        },
    )

    st.divider()
    st.subheader("Deterministic Experiment Replay by ID")
    st.caption(
        "Select any stored experiment ID from SQLite to re-execute its exact saved configuration "
        "and verify whether it reproduces the same QEE decision and VQE energy."
    )
    available_ids = [int(r["id"]) for r in records]
    selected_id = st.selectbox(
        "Select Experiment ID to Replay",
        options=available_ids,
        help="Choose a row ID from the SQLite experiments table to re-run from its saved configuration JSON.",
    )

    if st.button(
        "Replay Stored Experiment",
        key="replay_btn",
        help="Re-run the selected experiment with the exact same random seed and compare against the stored energy.",
    ):
        with st.spinner(f"Replaying experiment #{selected_id} from saved config_json..."):
            rep = replay_experiment(selected_id, db_path=db_path)

        if rep.reproduced:
            st.success(
                f"Experiment #{rep.experiment_id} (`{rep.input_identifier}`, `{rep.run_type}`) "
                f"reproduced identically (`reproduced = True`)."
            )
        else:
            st.error(
                f"Experiment #{rep.experiment_id} showed a discrepancy (`reproduced = False`)."
            )

        rcol1, rcol2, rcol3, rcol4 = st.columns(4)
        rcol1.metric(
            "Stored QEE Decision",
            rep.stored_qee_decision,
            help="The QEE routing decision originally saved in SQLite for this experiment ID.",
        )
        rcol2.metric(
            "Replayed QEE Decision",
            rep.replayed_qee_decision,
            help="The QEE routing decision produced when re-evaluating the saved configuration.",
        )
        rcol3.metric(
            "Stored VQE Energy",
            f"{rep.stored_vqe_energy:.8f} Ha" if rep.stored_vqe_energy is not None else "N/A",
            help="The VQE ground-state energy originally saved in SQLite.",
        )
        rcol4.metric(
            "Replayed VQE Energy (|ΔE|)",
            f"{rep.replayed_vqe_energy:.8f} Ha" if rep.replayed_vqe_energy is not None else "N/A",
            delta=f"{rep.energy_diff_ha:.2e} Ha" if rep.energy_diff_ha is not None else None,
            help="The VQE energy obtained on replay and its absolute difference from the stored value.",
        )


def build_batch_decisions_chart(batch_res: BatchRunResult) -> go.Figure:
    """Create a Plotly bar chart of molecule counts per QEE decision in a batch run."""
    counts: Dict[str, int] = {}
    for item in batch_res.items:
        counts[item.qee_decision] = counts.get(item.qee_decision, 0) + 1

    decisions = list(counts.keys())
    values = [counts[d] for d in decisions]
    colors = [DECISION_COLORS.get(d, "#64748b") for d in decisions]

    fig = go.Figure(
        data=[
            go.Bar(
                x=decisions,
                y=values,
                marker_color=colors,
                marker_line={"color": "#0f172a", "width": 0.8},
                text=[str(v) for v in values],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title={
            "text": "Batch Screening — Molecule Count by QEE Decision",
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": "#0f172a"},
        },
        xaxis_title="QEE Decision",
        yaxis_title="Number of Molecules",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": "#0f172a"},
        yaxis={"gridcolor": "#e2e8f0"},
        height=360,
        margin={"l": 50, "r": 30, "t": 55, "b": 45},
    )
    return fig


def render_batch_screening_tab(
    seeds: Tuple[int, ...],
    run_noisy_default: bool,
    noisy_mode: str,
    shots: int,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Render Tab 4: Batch CSV Screening, Validation, Capped VQE Simulation, and Results Filter/Export."""
    st.subheader("Batch Molecular Screening (CSV Upload & Capped Active-Space VQE)")
    st.caption(
        f"Screen up to {BATCH_MAX_ROWS} molecules from a CSV (`smiles` required; `name`, `charge`, `spin` optional). "
        "Eligible molecules (`SIMULATED_QUANTUM` or `HYBRID`) run on seeded RDKit 3D geometries with a capped "
        "active-space policy (`(4e, 4o)`) and matched-geometry PySCF HF/CASCI references."
    )

    with st.expander("Where can I get CSV files for Batch Screening? (Built-in Packs & Public Databases)"):
        st.markdown(
            """
            You can either select one of the **3 built-in CSV datasets** stored in `data/` right here in Q-Med, or download standard SMILES CSV files from public chemical repositories:
            - **Built-in `data/` Datasets (Ready to Run or Download Below)**:
              1. `data/sample_batch_10.csv` — 10-row validation showcase (`H2`, `Water`, `Helium`, `Ammonia`, `Aspirin`, duplicate row, open-shell methyl radical, charged hydroxide ion, chloroethane, and invalid SMILES).
              2. `data/quantum_hydrides_set.csv` — 10 small first- and second-row hydrides (`[H][H]`, `[LiH]`, `F`, `O`, `N`, `C`, `[He]`, `[Ne]`, `[BeH2]`, `B`) testing `SIMULATED_QUANTUM`, `HYBRID`, and `CLASSICAL_ONLY`.
              3. `data/fda_analgesics_library.csv` — 20 FDA analgesics & anti-inflammatory compounds (`Aspirin`, `Paracetamol`, `Ibuprofen`, `Naproxen`, `Caffeine`, `Lidocaine`, etc.) demonstrating fast QEE screening at scale.
            - **External Public Chemical Databases**:
              - **MoleculeNet (DeepChem)**: Benchmark CSV datasets (`ESOL/Delaney` water solubility, `FreeSolv` hydration free energy, `QM9` small organic molecules, `BBBP`, `ClinTox`) already include a `smiles` column and can be uploaded directly.
              - **ChEMBL (`ebi.ac.uk/chembl`)**: Search any target or drug class and click *Download CSV*; rename the `Smiles` / `Canonical SMILES` column to `smiles`.
              - **PubChem (`pubchem.ncbi.nlm.nih.gov`)**: Use *PubChem Compound Search* $\\rightarrow$ *Download* $\\rightarrow$ *CSV* (select `CanonicalSMILES` and rename the header to `smiles`).
              - **ZINC20 / ZINC15 (`zinc.docking.org`)**: Download fragment or lead-like subsets as `.csv` or `.smi` with `smiles,name` headers.
            """
        )

    top_c1, top_c2, top_c3 = st.columns([1.8, 1.4, 1.0])
    with top_c1:
        csv_mode = st.radio(
            "Batch Input Source",
            options=["Upload CSV File", "Use Built-in Sample CSV"],
            horizontal=True,
            help="Upload your own CSV file or test immediately using one of the built-in CSV datasets.",
        )
    with top_c2:
        selected_pack_label = st.selectbox(
            "Built-in CSV Dataset (`data/`)",
            options=list(CURATED_CSV_DATA.keys()),
            help="Choose which curated CSV dataset to load or download (embedded in app.py and mirrored in data/).",
        )
        default_fname, embedded_csv_text = CURATED_CSV_DATA[selected_pack_label]
        selected_pack_path = CURATED_CSV_PACKS[selected_pack_label]
        if selected_pack_path.exists():
            pack_csv_text = selected_pack_path.read_text(encoding="utf-8")
        else:
            pack_csv_text = embedded_csv_text
            try:
                selected_pack_path.parent.mkdir(parents=True, exist_ok=True)
                selected_pack_path.write_text(embedded_csv_text, encoding="utf-8")
            except Exception:
                pass
    with top_c3:
        st.download_button(
            "Download Sample Batch CSV",
            data=pack_csv_text,
            file_name=default_fname,
            mime="text/csv",
            use_container_width=True,
            help="Download the selected built-in CSV dataset to inspect or edit in Excel / pandas.",
        )

    csv_payload: Optional[Any] = None
    if csv_mode == "Upload CSV File":
        uploaded = st.file_uploader(
            f"Upload CSV (max {BATCH_MAX_ROWS} rows; `smiles` column required)",
            type=["csv"],
            help="Upload a comma-separated file with a required 'smiles' column and optional 'name', 'charge', and 'spin' columns.",
        )
        if uploaded is not None:
            csv_payload = uploaded.getvalue()
    else:
        csv_payload = pack_csv_text

    if csv_payload is None:
        st.info("Upload a CSV file or switch to 'Use Built-in Sample CSV' to preview validation and run batch screening.")
        return

    val_res = validate_batch_csv(csv_payload, max_rows=BATCH_MAX_ROWS)
    if not val_res.is_valid:
        st.error(val_res.error or "CSV validation failed.")
        return

    v1, v2, v3, v4 = st.columns(4)
    v1.metric(
        "Total CSV Rows",
        f"{val_res.total_rows}",
        help=f"Total rows read from the CSV (maximum allowed: {BATCH_MAX_ROWS}).",
    )
    v2.metric(
        "Valid Unique Rows",
        f"{len(val_res.valid_rows)}",
        help="Rows with valid SMILES strings after removing duplicate structures.",
    )
    v3.metric(
        "Duplicate SMILES Removed",
        f"{val_res.duplicates_removed}",
        help="Number of duplicate SMILES rows automatically deduplicated before screening.",
    )
    v4.metric(
        "Invalid CSV Rows",
        f"{len(val_res.invalid_rows)}",
        help="Rows rejected during CSV parsing due to malformed/empty SMILES or non-integer charge/spin.",
    )

    if val_res.invalid_rows:
        with st.expander(f"View {len(val_res.invalid_rows)} Invalid CSV Row(s) & Reasons", expanded=True):
            df_inv = pd.DataFrame([r.to_dict() for r in val_res.invalid_rows])
            st.dataframe(df_inv, use_container_width=True, hide_index=True)

    if val_res.duplicate_rows:
        with st.expander(f"View {val_res.duplicates_removed} Removed Duplicate Row(s)"):
            st.dataframe(pd.DataFrame(val_res.duplicate_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Batch Execution Controls**")
    bc1, bc2, bc3, bc4, bc5 = st.columns(5)
    max_sim = bc1.number_input(
        "Max Molecules to Simulate",
        min_value=0,
        max_value=BATCH_MAX_ROWS,
        value=BATCH_DEFAULT_MAX_SIMULATED,
        help="Maximum number of eligible molecules (SIMULATED_QUANTUM or HYBRID) to run full PySCF + VQE simulation on. Set to 0 for instant QEE-only screening.",
    )
    mol_timeout = bc2.number_input(
        "Per-Molecule Timeout (s)",
        min_value=1.0,
        max_value=600.0,
        value=float(BATCH_DEFAULT_MOLECULE_TIMEOUT_SEC),
        step=5.0,
        help="Maximum time in seconds allowed for a single molecule's simulation before marking it as TIMEOUT.",
    )
    total_budget = bc3.number_input(
        "Total Time Budget (s)",
        min_value=5.0,
        max_value=3600.0,
        value=float(BATCH_DEFAULT_TOTAL_BUDGET_SEC),
        step=15.0,
        help="Total wall-clock time budget in seconds for the entire batch run.",
    )
    batch_noisy = bc4.checkbox(
        "Include Noisy VQE",
        value=False,
        help="Run noisy Qiskit Aer simulation in addition to ideal statevector VQE for simulated batch items.",
    )
    resume_flag = bc5.checkbox(
        "Resume from SQLite",
        value=True,
        help="Skip re-simulating molecules that are already stored in SQLite batch_items for the same configuration and seed.",
    )

    btn_col1, btn_col2 = st.columns([1.5, 1.0])
    start_batch = btn_col1.button(
        "Start Batch Screening",
        type="primary",
        use_container_width=True,
        help="Validate, screen all rows with QEE, run capped-active-space VQE on eligible rows, and save to SQLite.",
    )
    stop_batch = btn_col2.button(
        "Stop Batch",
        use_container_width=True,
        help="Request clean early termination after the current molecule finishes.",
    )

    if stop_batch:
        st.session_state["batch_stop_requested"] = True
        st.warning("Stop requested — batch will halt after the current molecule.")

    if start_batch:
        st.session_state["batch_stop_requested"] = False
        progress_bar = st.progress(0.0, text="Initializing batch screening...")
        status_box = st.empty()

        def _on_progress(curr: int, total: int, mol_name: str, stage: str) -> None:
            frac = min(1.0, float(curr) / float(max(1, total)))
            progress_bar.progress(
                frac,
                text=f"[{curr}/{total}] Molecule: {mol_name} — {stage}",
            )
            status_box.caption(f"Current molecule: **{mol_name}** (`{curr}/{total}`) · Stage: *{stage}*")

        batch_cfg = BatchConfig(
            seeds=seeds,
            run_noisy=bool(batch_noisy),
            noisy_mode=noisy_mode,
            shots=int(shots),
            max_simulated_molecules=int(max_sim),
            per_molecule_timeout_sec=float(mol_timeout),
            total_time_budget_sec=float(total_budget),
            resume=bool(resume_flag),
        )

        batch_res = run_batch_screening(
            csv_source=csv_payload,
            config=batch_cfg,
            max_rows=BATCH_MAX_ROWS,
            db_path=db_path,
            progress_callback=_on_progress,
            stop_requested_fn=lambda: bool(st.session_state.get("batch_stop_requested", False)),
        )
        progress_bar.progress(1.0, text=f"Batch #{batch_res.batch_id} finished ({batch_res.status}).")
        st.session_state["last_batch_result"] = batch_res

    batch_display: Optional[BatchRunResult] = st.session_state.get("last_batch_result")
    if batch_display is not None:
        st.divider()
        st.subheader(f"Batch #{batch_display.batch_id} Results (`{batch_display.status}`)")
        st.caption(BATCH_CUSTOM_GEOMETRY_CAPTION)

        if batch_display.status == "COMPLETED_WITH_ERRORS" or batch_display.failed_count > 0:
            st.error(
                f"Batch status: **{batch_display.status}** — "
                f"**{batch_display.simulated_count}** simulation(s) succeeded, "
                f"**{batch_display.failed_count}** simulation(s) failed."
            )
            failed_items = [
                it for it in batch_display.items if it.outcome in {"SIMULATION_ERROR", "TIMEOUT"}
            ]
            for fit in failed_items:
                st.warning(
                    f"**Row {fit.row_index} ({fit.name} — `{fit.input_smiles}`)** failed with `{fit.outcome}` "
                    f"at stage **{fit.error_stage or 'unknown'}**: `{fit.error_message or '; '.join(fit.reasons)}`"
                )
        elif batch_display.status == "STOPPED":
            st.warning(
                f"Batch status: **STOPPED** — **{batch_display.simulated_count}** simulation(s) succeeded, "
                f"**{batch_display.failed_count}** failed before stop."
            )
        else:
            st.success(
                f"Batch status: **COMPLETED** — **{batch_display.simulated_count}** simulation(s) succeeded, "
                f"**0** simulations failed ({batch_display.resumed_count} resumed from SQLite)."
            )

        df_all = batch_display.to_dataframe()
        decision_counts = df_all["QEE Decision"].value_counts().to_dict() if not df_all.empty else {}

        s1, s2, s3, s4, s5, s6, s7 = st.columns(7)
        s1.metric("Processed Rows", f"{len(batch_display.items)}", help="Total unique valid CSV rows processed.")
        s2.metric(
            "SIMULATED_QUANTUM",
            f"{decision_counts.get('SIMULATED_QUANTUM', 0)}",
            help="Molecules fitting within direct full frozen-core quantum simulation limits.",
        )
        s3.metric(
            "HYBRID",
            f"{decision_counts.get('HYBRID', 0)}",
            help="Molecules routed to reduced active-space (4e, 4o) hybrid simulation.",
        )
        s4.metric(
            "CLASSICAL_ONLY / DEFERRED",
            f"{decision_counts.get('CLASSICAL_ONLY', 0) + decision_counts.get('DEFERRED', 0)}",
            help="Molecules routed to classical-only or deferred due to resource limits.",
        )
        s5.metric(
            "REJECTED",
            f"{decision_counts.get('REJECTED', 0)}",
            help="Molecules rejected due to non-zero charge, open-shell spin, or unsupported elements.",
        )
        s6.metric(
            "Sim. Succeeded / Resumed",
            f"{batch_display.simulated_count} / {batch_display.resumed_count}",
            help="Number of eligible molecules whose VQE simulation succeeded vs. resumed from SQLite cache.",
        )
        s7.metric(
            "Sim. Failed",
            f"{batch_display.failed_count}",
            help="Number of eligible molecules whose VQE simulation failed or timed out.",
        )

        fig_dec = build_batch_decisions_chart(batch_display)
        st.plotly_chart(fig_dec, use_container_width=True)

        if not df_all.empty:
            fcol1, fcol2 = st.columns(2)
            all_decisions = sorted(df_all["QEE Decision"].unique().tolist())
            all_reliabilities = sorted(df_all["Reliability"].unique().tolist())

            sel_decisions = fcol1.multiselect(
                "Filter by QEE Decision",
                options=all_decisions,
                default=all_decisions,
                help="Filter the batch results table by QEE routing decision.",
            )
            sel_reliabilities = fcol2.multiselect(
                "Filter by Reliability Label",
                options=all_reliabilities,
                default=all_reliabilities,
                help="Filter the batch results table by VQE reliability rating.",
            )

            df_filtered = df_all[
                df_all["QEE Decision"].isin(sel_decisions)
                & df_all["Reliability"].isin(sel_reliabilities)
            ]
            st.dataframe(df_filtered, use_container_width=True, hide_index=True)

            st.download_button(
                "Download Batch Results CSV",
                data=df_filtered.to_csv(index=False),
                file_name=f"qmed_batch_{batch_display.batch_id}_results.csv",
                mime="text/csv",
                help="Export the filtered batch screening results table as a CSV file.",
            )


SCAN_MOLECULE_OPTIONS: Dict[str, str] = {
    "H2 — Hydrogen (H–H Bond Stretch)": "H2",
    "LiH — Lithium Hydride (Li–H Bond Stretch)": "LiH",
    "H2O — Water (Symmetric O–H Stretch, 104.52°)": "H2O",
}


def build_bond_scan_pes_figure(scan: BondDissociationScanResult) -> go.Figure:
    """Build a Plotly Potential Energy Surface figure comparing HF, FCI/CASCI, CCSD(T), and optional VQE."""
    fig = go.Figure()
    if not scan.points:
        return fig

    xs = [p.bond_length_angstrom for p in scan.points]
    hf_ys = [p.hf_energy for p in scan.points]
    fci_ys = [p.fci_energy for p in scan.points]
    ccsd_t_ys = [p.ccsd_t_energy for p in scan.points]

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=hf_ys,
            mode="lines+markers",
            name="Classical RHF (PySCF)",
            line={"color": "#64748b", "width": 2, "dash": "dot"},
            marker={"size": 7, "symbol": "circle"},
        )
    )
    if any(y is not None for y in fci_ys):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=fci_ys,
                mode="lines+markers",
                name="Exact FCI / CASCI (PySCF)",
                line={"color": "#0f172a", "width": 2.5},
                marker={"size": 7, "symbol": "square"},
            )
        )
    if any(y is not None for y in ccsd_t_ys):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ccsd_t_ys,
                mode="lines+markers",
                name="Classical CCSD(T) (PySCF)",
                line={"color": "#0284c7", "width": 2, "dash": "dash"},
                marker={"size": 7, "symbol": "diamond"},
            )
        )

    vqe_pts = [p for p in scan.points if p.vqe_energy is not None]
    if vqe_pts:
        raw_as = vqe_pts[0].vqe_active_space
        vqe_space = f"({raw_as[0]}e, {raw_as[1]}o)" if raw_as is not None else "active space"
        fig.add_trace(
            go.Scatter(
                x=[p.bond_length_angstrom for p in vqe_pts],
                y=[p.vqe_energy for p in vqe_pts],
                mode="markers",
                name=f"Optional Ideal VQE {vqe_space}",
                marker={
                    "size": 11,
                    "color": "#059669",
                    "symbol": "star",
                    "line": {"color": "#0f172a", "width": 1},
                },
            )
        )

    fig.add_vline(
        x=scan.equilibrium_bond_length_angstrom,
        line_dash="dot",
        line_color="#94a3b8",
        annotation_text=f"Equilibrium ({scan.equilibrium_bond_length_angstrom:.3f} Å)",
        annotation_position="top right",
    )

    fig.update_layout(
        title={
            "text": f"{scan.molecule_id} Potential Energy Surface — {scan.coordinate_label} ({scan.basis})",
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": "#0f172a"},
        },
        xaxis_title="Bond Length (Å)",
        yaxis_title="Total Electronic Energy (Ha)",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": "#0f172a"},
        xaxis={"gridcolor": "#e2e8f0"},
        yaxis={"gridcolor": "#e2e8f0"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        height=430,
        margin={"l": 60, "r": 30, "t": 75, "b": 50},
    )
    return fig


def build_bond_scan_gap_figure(scan: BondDissociationScanResult) -> go.Figure:
    """Build a Plotly chart of HF-to-FCI correlation gap and |CCSD(T) - FCI| error (mHa) vs. 1.6 mHa reference."""
    fig = go.Figure()
    if not scan.points:
        return fig

    xs = [p.bond_length_angstrom for p in scan.points]
    gaps_mha = [p.hf_to_fci_gap_mha for p in scan.points]
    ccsd_t_errs = [
        abs(p.ccsd_t_error_vs_fci_mha) if p.ccsd_t_error_vs_fci_mha is not None else None
        for p in scan.points
    ]

    if any(g is not None for g in gaps_mha):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=gaps_mha,
                mode="lines+markers",
                name="HF − FCI Correlation Gap (mHa)",
                line={"color": "#dc2626", "width": 2.5},
                marker={"size": 7, "symbol": "circle"},
            )
        )

    if any(e is not None for e in ccsd_t_errs):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ccsd_t_errs,
                mode="lines+markers",
                name="|CCSD(T) − FCI/CASCI| Error (mHa)",
                line={"color": "#0284c7", "width": 2, "dash": "dash"},
                marker={"size": 7, "symbol": "diamond"},
            )
        )

    vqe_pts = [p for p in scan.points if p.vqe_error_vs_matched_fci_mha is not None]
    if vqe_pts:
        fig.add_trace(
            go.Scatter(
                x=[p.bond_length_angstrom for p in vqe_pts],
                y=[abs(float(p.vqe_error_vs_matched_fci_mha)) for p in vqe_pts],
                mode="markers",
                name="|VQE − Matched FCI/CASCI| (mHa)",
                marker={
                    "size": 11,
                    "color": "#059669",
                    "symbol": "star",
                    "line": {"color": "#0f172a", "width": 1},
                },
            )
        )

    chem_acc_mha = HIGH_RELIABILITY_ERROR_HA * 1000.0
    fig.add_hline(
        y=chem_acc_mha,
        line_dash="dash",
        line_color="#059669",
        line_width=2,
        annotation_text=f"Chemical Accuracy Reference ({chem_acc_mha:.1f} mHa)",
        annotation_position="top left",
    )
    fig.add_hrect(
        y0=0.0,
        y1=chem_acc_mha,
        fillcolor="rgba(5, 150, 105, 0.08)",
        line_width=0,
    )

    fig.update_layout(
        title={
            "text": f"{scan.molecule_id} Correlation Gap & Method Error vs. Exact FCI/CASCI (mHa)",
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": "#0f172a"},
        },
        xaxis_title="Bond Length (Å)",
        yaxis_title="Energy Gap / Absolute Error (mHa)",
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": "#0f172a"},
        xaxis={"gridcolor": "#e2e8f0"},
        yaxis={"gridcolor": "#e2e8f0", "rangemode": "tozero"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        height=430,
        margin={"l": 60, "r": 30, "t": 75, "b": 50},
    )
    return fig


def render_bond_scans_tab() -> None:
    """Render Tab 5: Bond-Dissociation Scans for H2, LiH, and H2O (symmetric O-H stretch)."""
    st.subheader("Bond-Dissociation Scans: Where Hartree–Fock Fails (HF vs. FCI/CASCI vs. CCSD(T))")
    st.caption(
        "Stretched covalent bonds introduce strong static (multireference) electron correlation where single-reference "
        "Hartree–Fock breaks down by tens to hundreds of mHa. Classical PySCF scans (HF, FCI/CASCI, and CCSD(T)) run "
        "by default and save to data/scans/*.json; VQE is optional per bond length so scans remain fast."
    )

    c1, c2 = st.columns([1.4, 1.6])
    with c1:
        mol_label = st.selectbox(
            "Select Scan Molecule",
            options=list(SCAN_MOLECULE_OPTIONS.keys()),
            key="scan_mol_select",
            help="Choose H2, LiH, or H2O (symmetric O-H stretch at 104.52 deg).",
        )
        mol_id = SCAN_MOLECULE_OPTIONS[mol_label]
        default_grid = get_default_scan_grid(mol_id)

    with c2:
        vqe_selected = st.multiselect(
            "Optional VQE Bond Lengths (Å) — None Selected by Default",
            options=default_grid,
            default=[],
            key=f"scan_vqe_pts_{mol_id}",
            help="Leave empty to run only fast classical PySCF baselines (HF, FCI/CASCI, CCSD(T)). Select specific bond lengths to overlay optional ideal UCCSD VQE.",
        )

    b1, b2, b3 = st.columns([1.1, 1.1, 1.0])
    run_one_clicked = b1.button(
        f"Run {mol_id} Scan & Save to data/scans/{mol_id.lower()}_scan.json",
        type="primary",
        use_container_width=True,
        key="run_single_scan_btn",
    )
    run_all_clicked = b2.button(
        "Run All 3 Classical Scans (H2, LiH, H2O)",
        use_container_width=True,
        key="run_all_scans_btn",
        help="Computes classical HF, FCI/CASCI, and CCSD(T) scans for H2, LiH, and H2O without VQE and saves all three JSON files to data/scans/.",
    )
    vqe_maxiter_scan = int(
        b3.number_input(
            "Optional VQE Max Iterations",
            min_value=10,
            max_value=200,
            value=80,
            disabled=len(vqe_selected) == 0,
            key="scan_vqe_maxiter",
        )
    )

    scan_cache_key = f"bond_scan_result_{mol_id}"
    if run_one_clicked:
        with st.spinner(
            f"Running {mol_id} bond-dissociation scan ({len(default_grid)} points; "
            f"VQE on {len(vqe_selected)} point(s))..."
        ):
            scan_res = run_bond_dissociation_scan(
                molecule_id=mol_id,
                bond_lengths=default_grid,
                vqe_bond_lengths=vqe_selected if vqe_selected else None,
                vqe_all_points=False,
                vqe_maxiter=vqe_maxiter_scan,
                auto_save=True,
            )
        st.session_state[scan_cache_key] = scan_res
        st.success(f"Saved {mol_id} scan to `data/scans/{mol_id.lower()}_scan.json`.")

    if run_all_clicked:
        with st.spinner("Running classical PySCF bond-dissociation scans for H2, LiH, and H2O..."):
            for mid in ("H2", "LiH", "H2O"):
                res_m = run_bond_dissociation_scan(
                    molecule_id=mid,
                    vqe_bond_lengths=None,
                    vqe_all_points=False,
                    auto_save=True,
                )
                st.session_state[f"bond_scan_result_{mid}"] = res_m
        st.success("Saved classical scans for H2, LiH, and H2O to `data/scans/*.json`.")

    scan_display: Optional[BondDissociationScanResult] = st.session_state.get(scan_cache_key)
    disk_path = SCANS_DIR / f"{mol_id.lower()}_scan.json"
    if scan_display is None and disk_path.exists():
        try:
            scan_display = load_bond_scan_json(disk_path)
            st.session_state[scan_cache_key] = scan_display
        except Exception as exc:
            st.warning(f"Could not read saved scan file `{disk_path.name}`: {exc}")

    if scan_display is None:
        st.info(
            f"No saved scan found at `data/scans/{mol_id.lower()}_scan.json` yet. "
            f"Click **Run {mol_id} Scan** above to compute live PySCF HF, FCI/CASCI, and CCSD(T) curves."
        )
        return

    # Summary metrics highlighting equilibrium vs stretched correlation gap
    eq_pt = min(
        scan_display.points,
        key=lambda p: abs(p.bond_length_angstrom - scan_display.equilibrium_bond_length_angstrom),
    )
    valid_gaps = [p for p in scan_display.points if p.hf_to_fci_gap_mha is not None]
    max_gap_pt = max(valid_gaps, key=lambda p: float(p.hf_to_fci_gap_mha or 0.0)) if valid_gaps else None
    valid_cc = [p for p in scan_display.points if p.ccsd_t_error_vs_fci_mha is not None]
    max_cc_err = (
        max(abs(float(p.ccsd_t_error_vs_fci_mha or 0.0)) for p in valid_cc) if valid_cc else None
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Equilibrium HF–FCI Gap ({eq_pt.bond_length_angstrom:.3f} Å)",
        f"{eq_pt.hf_to_fci_gap_mha:.2f} mHa" if eq_pt.hf_to_fci_gap_mha is not None else "—",
        help="Correlation energy missed by single-reference Hartree–Fock near equilibrium.",
    )
    m2.metric(
        f"Max Stretched HF–FCI Gap ({max_gap_pt.bond_length_angstrom:.2f} Å)" if max_gap_pt else "Max HF–FCI Gap",
        f"{max_gap_pt.hf_to_fci_gap_mha:.2f} mHa" if max_gap_pt and max_gap_pt.hf_to_fci_gap_mha is not None else "—",
        help="Largest correlation gap along the scan; grows steeply as bonds stretch and RHF fails.",
    )
    m3.metric(
        "Max |CCSD(T) − FCI| Error",
        f"{max_cc_err:.2f} mHa" if max_cc_err is not None else "—",
        help="Maximum deviation of closed-shell CCSD(T) from exact FCI/CASCI across the scanned geometries.",
    )
    m4.metric(
        "Chemical Accuracy Reference",
        f"{HIGH_RELIABILITY_ERROR_HA * 1000.0:.1f} mHa",
        help="1 kcal/mol (~1.6 mHa) target accuracy threshold plotted on the correlation-gap chart.",
    )

    pcol1, pcol2 = st.columns(2)
    with pcol1:
        st.plotly_chart(build_bond_scan_pes_figure(scan_display), use_container_width=True)
    with pcol2:
        st.plotly_chart(build_bond_scan_gap_figure(scan_display), use_container_width=True)

    rows = []
    for p in scan_display.points:
        rows.append(
            {
                "Bond Length (Å)": round(p.bond_length_angstrom, 4),
                "HF (Ha)": round(p.hf_energy, 8),
                "FCI/CASCI (Ha)": round(p.fci_energy, 8) if p.fci_energy is not None else None,
                "CCSD (Ha)": round(p.ccsd_energy, 8) if p.ccsd_energy is not None else None,
                "CCSD(T) (Ha)": round(p.ccsd_t_energy, 8) if p.ccsd_t_energy is not None else None,
                "HF–FCI Gap (mHa)": round(p.hf_to_fci_gap_mha, 3) if p.hf_to_fci_gap_mha is not None else None,
                "CCSD(T) − FCI (mHa)": round(p.ccsd_t_error_vs_fci_mha, 3) if p.ccsd_t_error_vs_fci_mha is not None else None,
                "CCSD(T) Status": p.ccsd_t_status,
                "Optional VQE (Ha)": round(p.vqe_energy, 8) if p.vqe_energy is not None else None,
                "|VQE − Matched FCI| (mHa)": (
                    round(abs(p.vqe_error_vs_matched_fci_mha), 3)
                    if p.vqe_error_vs_matched_fci_mha is not None
                    else None
                ),
            }
        )
    st.markdown("**Per-Geometry Scan Table**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    import json as _json

    st.download_button(
        f"Download {scan_display.molecule_id} Scan JSON",
        data=_json.dumps(scan_display.to_dict(), indent=2),
        file_name=f"{scan_display.molecule_id.lower()}_scan.json",
        mime="application/json",
    )


def main() -> None:
    """Main Streamlit application entry point for Q-Med."""
    st.set_page_config(
        page_title="Q-Med | Quantum Chemistry Eligibility & VQE Benchmark",
        layout="wide",
    )
    inject_scientific_workbench_css()

    st.title("Q-Med: Quantum Chemistry Eligibility & VQE Decision-Support Workbench")
    st.caption(
        "Research & educational workbench evaluating when small-molecule quantum simulation (VQE) "
        "is worth running against exact PySCF Hartree–Fock and FCI/CASCI baselines · "
        "STO-3G basis · Qiskit Aer statevector & noise models."
    )

    render_glossary_expander()

    with st.sidebar:
        st.header("01. Molecule Input")
        input_mode = st.radio(
            "Select Input Mode",
            options=["Preset Benchmark / Demo Molecule", "Custom SMILES String"],
            help="Choose a pre-configured benchmark molecule (with exact quantum reference coordinates) or type any custom chemical SMILES string.",
        )

        is_preset_mode = input_mode == "Preset Benchmark / Demo Molecule"
        if is_preset_mode:
            preset_label = st.selectbox(
                "Choose Molecule",
                options=list(PRESET_MOLECULES.keys()),
                help="Select a benchmark molecule (H2, LiH, H2O) or a demonstration molecule (HF, Aspirin, Helium, Ammonia, Ethanol).",
            )
            target_input = PRESET_MOLECULES[preset_label]
        else:
            target_input = st.text_input(
                "Enter SMILES String",
                value="O",
                help="Type any valid SMILES text notation — for example: [H][H] (H2), F (HF), O (water), CCO (ethanol), or CC(=O)OC1=CC=CC=C1C(=O)O (aspirin).",
            )

        st.header("02. Quantum Solver Settings")
        num_seeds = st.slider(
            "Number of Random Seeds (min 3 for verdict)",
            min_value=3,
            max_value=5,
            value=5,
            help="Number of independent random starting guesses (seeds 42..46) used to measure optimizer consistency and uncertainty.",
        )
        seeds: Tuple[int, ...] = DEFAULT_BENCHMARK_SEEDS[:num_seeds]

        run_noisy = st.checkbox(
            "Run Noisy Qiskit Aer Simulation",
            value=True,
            help="Also run VQE under simulated quantum hardware noise (gate depolarizing errors and measurement readout flips) to compare against the ideal noiseless run.",
        )
        noisy_mode = st.selectbox(
            "Noise Model",
            options=["depolarizing_readout", "fake_backend"],
            disabled=not run_noisy,
            help="Choose between a uniform 1Q/2Q depolarizing + readout bit-flip noise model or Qiskit's GenericBackendV2 calibrated fake device.",
        )
        shots = st.select_slider(
            "Measurement Shots (Noisy Mode)",
            options=[256, 512, 1024, 2048],
            value=1024,
            disabled=not run_noisy,
            help="Number of repeated circuit measurements per energy evaluation in noisy mode. Higher shots lower statistical sampling jitter.",
        )
        ideal_maxiter = st.number_input(
            "Ideal SLSQP Max Iterations",
            min_value=5,
            max_value=200,
            value=40,
            help="Maximum number of gradient-based SLSQP optimization steps for the ideal noiseless statevector VQE run.",
        )
        noisy_maxiter = st.number_input(
            "Noisy COBYLA Max Evaluations",
            min_value=4,
            max_value=100,
            value=20,
            disabled=not run_noisy,
            help="Maximum number of derivative-free COBYLA energy evaluations for the noisy VQE run.",
        )

        run_clicked = st.button(
            "Run Q-Med Pipeline",
            type="primary",
            use_container_width=True,
            help="Run the full Q-Med workflow: QEE eligibility routing, PySCF HF & FCI baselines, multi-seed VQE (if eligible), and SQLite logging.",
        )

    tab_sim, tab_scan, tab_hist, tab_batch, tab_dissoc, tab_circuit, tab_noise = st.tabs(
        [
            "1. 3D Structure, Eligibility & VQE Benchmark",
            "2. H2 Potential Energy Surface & Water Demos",
            "3. SQLite History & Replay",
            "4. Batch Screening",
            "5. Bond-Dissociation Scans",
            "6. UCCSD Circuit Viewer",
            "7. H2 Noise Sweep",
        ]
    )

    with tab_sim:
        preview_res = run_molecule_pipeline(
            target_input,
            config=MoleculePipelineConfig(run_simulation=False, persist_to_sqlite=False),
        )
        valid_molecule = render_molecule_viewer_and_descriptors(
            target_input=target_input,
            is_preset_mode=is_preset_mode,
            preview_qee=preview_res.qee if preview_res.qee.is_valid else None,
        )

        if valid_molecule:
            st.divider()
            render_qee_card(preview_res.qee)

            if run_clicked:
                use_bm_geom = bool(is_preset_mode and target_input in BENCHMARK_PRESET_IDS)
                with st.spinner(
                    f"Running Q-Med pipeline for '{target_input}' across seeds {list(seeds)}..."
                ):
                    pipe_res = run_qmed_pipeline(
                        input_identifier=target_input,
                        seeds=seeds,
                        run_noisy=run_noisy,
                        noisy_mode=noisy_mode,
                        shots=int(shots),
                        ideal_maxiter=int(ideal_maxiter),
                        noisy_maxiter=int(noisy_maxiter),
                        use_benchmark_geometry=use_bm_geom,
                        db_path=DEFAULT_DB_PATH,
                    )
                st.session_state["last_pipeline_result"] = pipe_res

            pipe_res_display: Optional[PipelineExecutionResult] = st.session_state.get(
                "last_pipeline_result"
            )
            if (
                pipe_res_display is not None
                and pipe_res_display.input_identifier == target_input
            ):
                st.divider()
                st.subheader("Benchmark Results: VQE vs. PySCF Hartree–Fock, Exact FCI/CASCI & CCSD(T)")

                if pipe_res_display.status_category == "SIMULATION_FAILED":
                    st.error(pipe_res_display.status_message)
                elif pipe_res_display.status_category == "REJECTED":
                    st.warning(pipe_res_display.status_message)
                elif pipe_res_display.status_category in {"DEFERRED", "CLASSICAL_ONLY"} or pipe_res_display.ideal_benchmark is None:
                    st.info(pipe_res_display.status_message)
                else:
                    st.success(pipe_res_display.status_message)
                    if pipe_res_display.geometry_caption:
                        st.caption(pipe_res_display.geometry_caption)

                    ideal_bm = pipe_res_display.ideal_benchmark
                    rel_tooltip = (
                        "Reliability rating: HIGH (error ≤ 1.6 mHa, seed std ≤ 1.6 mHa, AS error ≤ 1.6 mHa), "
                        "MEDIUM (error ≤ 10 mHa or capped by active-space truncation), LOW (error ≤ 50 mHa), "
                        "UNRELIABLE (> 50 mHa or unconverged), INVALID (variational bound violation)."
                    )
                    verdict_tooltip = (
                        "Rule-based verdict (never uses wall-clock runtime comparisons): NO_DEMONSTRATED_ADVANTAGE when exact "
                        "PySCF FCI/CASCI is solved in the matched active space and VQE reliability is HIGH/MEDIUM/LOW (>= 3 seeds); "
                        "INSUFFICIENT_EVIDENCE when VQE is UNRELIABLE or INVALID, < 3 seeds, or the classical reference is unavailable. "
                        "POTENTIAL_ADVANTAGE and DEMONSTRATED_ADVANTAGE are reserved for future scale and unreachable in this prototype."
                    )

                    b1, b2, b3, b4 = st.columns(4)
                    b1.markdown(
                        f"**Ideal Reliability** ℹ️<br>{format_badge_html(ideal_bm.reliability, RELIABILITY_COLORS, rel_tooltip)}",
                        unsafe_allow_html=True,
                        help=rel_tooltip,
                    )
                    b2.markdown(
                        f"**Ideal Verdict** ℹ️<br>`{ideal_bm.verdict}`",
                        unsafe_allow_html=True,
                        help=verdict_tooltip,
                    )
                    if pipe_res_display.noisy_benchmark is not None:
                        noisy_bm = pipe_res_display.noisy_benchmark
                        b3.markdown(
                            f"**Noisy Reliability** ℹ️<br>{format_badge_html(noisy_bm.reliability, RELIABILITY_COLORS, rel_tooltip)}",
                            unsafe_allow_html=True,
                            help=rel_tooltip,
                        )
                        b4.markdown(
                            f"**Noisy Verdict** ℹ️<br>`{noisy_bm.verdict}`",
                            unsafe_allow_html=True,
                            help=verdict_tooltip,
                        )

                    # 1. Error vs. Exact (mHa) Bar Chart with 1.6 mHa Chemical Accuracy Line
                    err_fig = build_error_vs_exact_figure(pipe_res_display)
                    st.plotly_chart(err_fig, use_container_width=True)

                    # 2. Flagged Warnings (including NOISE_ABOVE_HF_WARNING and RELIABILITY_CAPPED)
                    all_warnings = list(
                        dict.fromkeys(
                            ideal_bm.warnings
                            + (
                                pipe_res_display.noisy_benchmark.warnings
                                if pipe_res_display.noisy_benchmark
                                else []
                            )
                        )
                    )
                    if all_warnings:
                        st.markdown("**Physical & Numerical Diagnostics Flagged:**")
                        for w in all_warnings:
                            st.warning(w)

                    # 3. Full Total-Energy & Error Comparison Table below the chart
                    st.markdown("**Total Energies & Multi-Seed Benchmark Table**")
                    df_res = build_results_dataframe(pipe_res_display, include_ccsd_t=True)
                    st.dataframe(
                        df_res,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Mean Energy (Ha)": st.column_config.NumberColumn("Mean Energy (Ha)", format="%.8f"),
                            "Matched FCI/CASCI (Ha)": st.column_config.NumberColumn("Matched FCI/CASCI (Ha)", format="%.8f"),
                            "|Mean Error| (mHa)": st.column_config.NumberColumn("|Mean Error| (mHa)", format="%.4f"),
                            "Uncertainty ±σ (mHa)": st.column_config.NumberColumn("Uncertainty ±σ (mHa)", format="%.4f"),
                            "AS Truncation Error (mHa)": st.column_config.NumberColumn("AS Truncation Error (mHa)", format="%.4f"),
                            "Mean Runtime (s)": st.column_config.NumberColumn("Mean Runtime (s)", format="%.4f"),
                        },
                    )
                    if ideal_bm.ccsd_t_note:
                        st.caption(f"CCSD / CCSD(T) reference note: {ideal_bm.ccsd_t_note}")

                    if pipe_res_display.stored_experiment_ids:
                        st.caption(
                            f"Saved {len(pipe_res_display.stored_experiment_ids)} experiment records "
                            f"(IDs: `{pipe_res_display.stored_experiment_ids}`) to `{DEFAULT_DB_PATH.name}`."
                        )

    with tab_scan:
        st.subheader("H2 Bond-Length Dissociation Curve (0.30 Å – 2.50 Å)")
        curve_path = PROJECT_ROOT / "docs" / "h2_curve.png"
        if curve_path.exists():
            st.image(
                str(curve_path),
                caption="Warm-started UCCSD VQE vs. Exact PySCF FCI and RHF across H2 bond lengths (STO-3G).",
                use_container_width=True,
            )
        else:
            st.warning("docs/h2_curve.png not found. Run notebooks/h2_curve.ipynb to generate.")

        st.divider()
        st.subheader("Water Option B: (8e, 6o) EfficientSU2(reps=1) Ansatz-Limitation Demonstration")
        st.caption(
            "Demonstrates why a shallow hardware-efficient ansatz (EfficientSU2, reps=1, 40 parameters, "
            "depth 11 on 10 qubits with Parity mapping) cannot recover the full correlation energy of "
            "H2O (8e, 6o), leaving ~29–46 mHa residual error vs. CASCI(8e, 6o)."
        )
        if st.button(
            "Run Water (8e, 6o) EfficientSU2 Ansatz-Limitation Demo (3 Seeds)",
            help="Run a 3-seed hardware-efficient VQE demo on water's 10-qubit valence space to illustrate ansatz expressibility limits.",
        ):
            with st.spinner("Running 3-seed EfficientSU2(reps=1) demo on H2O (8e, 6o)..."):
                demo_runs = run_water_option_b_demo(seeds=(42, 43, 44), maxiter=80)
            demo_rows = [
                {
                    "Seed": r.seed,
                    "Active Space": f"({r.active_electrons}e, {r.active_orbitals}o)",
                    "Mapping": r.mapping,
                    "Qubits": r.num_qubits,
                    "Ansatz": f"{r.ansatz}(reps=1)",
                    "Depth / Gates": f"{r.circuit_depth} / {r.gate_count}",
                    "VQE Energy (Ha)": round(r.vqe_energy, 6),
                    "Matched CASCI(8e,6o) (Ha)": round(-75.01232538, 6),
                    "Error vs CASCI (mHa)": round((r.vqe_energy - (-75.01232538)) * 1000.0, 2),
                    "Iterations": r.iterations,
                    "Reliability": r.reliability,
                    "Label": r.run_label,
                }
                for r in demo_runs
            ]
            st.dataframe(pd.DataFrame(demo_rows), use_container_width=True, hide_index=True)

    with tab_hist:
        render_history_tab(db_path=DEFAULT_DB_PATH)

    with tab_batch:
        render_batch_screening_tab(
            seeds=seeds,
            run_noisy_default=run_noisy,
            noisy_mode=noisy_mode,
            shots=int(shots),
            db_path=DEFAULT_DB_PATH,
        )

    with tab_dissoc:
        render_bond_scans_tab()

    with tab_circuit:
        render_circuit_section(target_input if target_input in BENCHMARK_PRESET_IDS else "H2")

    with tab_noise:
        render_noise_sweep_section()


if __name__ == "__main__":
    main()
