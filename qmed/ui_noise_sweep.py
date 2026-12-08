"""Streamlit UI component for Q-Med's simulated H2 two-qubit noise sweep."""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from qmed.config import (
    HIGH_RELIABILITY_ERROR_HA,
    NOISE_SWEEP_DEFAULT_P2Q_GRID,
    NOISE_SWEEP_DEFAULT_PATH,
    NOISE_SWEEP_DEFAULT_SEEDS,
)
from qmed.noise_sweep import (
    NoiseSweepResult,
    load_noise_sweep_json,
    run_noise_sweep,
    save_noise_sweep_json,
)


def build_noise_sweep_figure(result: NoiseSweepResult) -> go.Figure:
    """Build a Plotly log-x chart of simulated VQE error (mHa) vs. p_2q with 1.6 mHa and HF lines."""
    fig = go.Figure()
    if not result.points:
        return fig

    xs = [pt.p_2q for pt in result.points]
    ys = [pt.abs_error_mha for pt in result.points]
    errs = [pt.std_mha for pt in result.points]

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            error_y={"type": "data", "array": errs, "visible": True, "color": "#0f172a"},
            mode="lines+markers",
            name=f"Simulated Noisy VQE Error ({result.mode})",
            line={"color": "#dc2626", "width": 2.5},
            marker={"size": 8, "symbol": "circle", "line": {"color": "#0f172a", "width": 0.8}},
        )
    )

    chem_acc_mha = HIGH_RELIABILITY_ERROR_HA * 1000.0
    fig.add_hline(
        y=chem_acc_mha,
        line_dash="dash",
        line_color="#059669",
        line_width=2,
        annotation_text=f"Chemical Accuracy ({chem_acc_mha:.1f} mHa)",
        annotation_position="top left",
    )
    fig.add_hrect(
        y0=0.0,
        y1=chem_acc_mha,
        fillcolor="rgba(5, 150, 105, 0.08)",
        line_width=0,
    )

    hf_err_mha = abs(result.hf_energy - result.reference_energy_fci) * 1000.0
    fig.add_hline(
        y=hf_err_mha,
        line_dash="dot",
        line_color="#64748b",
        line_width=2,
        annotation_text=f"Classical Hartree–Fock Error ({hf_err_mha:.2f} mHa)",
        annotation_position="top right",
    )

    if result.chemical_accuracy_crossing_p2q is not None:
        fig.add_vline(
            x=result.chemical_accuracy_crossing_p2q,
            line_dash="dot",
            line_color="#059669",
            line_width=1.5,
            annotation_text=f"1.6 mHa crossing ≈ {result.chemical_accuracy_crossing_p2q:.2e}",
            annotation_position="bottom right",
        )

    fig.update_layout(
        title={
            "text": (
                f"{result.molecule_id} Simulated Depolarizing Noise Sweep — "
                f"|VQE − Exact FCI| vs. Two-Qubit Error Rate p_2q ({result.mode})"
            ),
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": "#0f172a"},
        },
        xaxis_title="Simulated Two-Qubit Depolarizing Error Rate (p_2q, log scale)",
        yaxis_title="|Mean Simulated VQE Energy − Exact FCI| (mHa)",
        xaxis={"type": "log", "gridcolor": "#e2e8f0", "exponentformat": "e"},
        yaxis={"gridcolor": "#e2e8f0", "rangemode": "tozero"},
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": "#0f172a"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        height=460,
        margin={"l": 60, "r": 30, "t": 75, "b": 55},
    )
    return fig


def render_noise_sweep_section(
    default_path: Path = NOISE_SWEEP_DEFAULT_PATH,
) -> None:
    """Render the interactive H2 simulated depolarizing noise sweep section in Streamlit."""
    st.subheader("H2 Simulated Depolarizing Noise Sweep (Error vs. p_2q)")
    st.caption(
        "Sweeps the simulated two-qubit depolarizing error rate p_2q across "
        f"{len(NOISE_SWEEP_DEFAULT_P2Q_GRID)} log-spaced points "
        f"({NOISE_SWEEP_DEFAULT_P2Q_GRID[0]:.0e} to {NOISE_SWEEP_DEFAULT_P2Q_GRID[-1]:.0e}) "
        "using Qiskit Aer's depolarizing + readout noise model (simulated noise, not real "
        "quantum hardware) to measure where H2 VQE crosses the 1.6 mHa chemical-accuracy threshold."
    )

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        mode = st.selectbox(
            "Sweep Mode",
            options=["fixed_params", "reoptimize"],
            index=0,
            key="noise_sweep_mode_select",
            format_func=lambda m: (
                "fixed_params — Evaluate ideal optimal parameters under noise (fast)"
                if m == "fixed_params"
                else "reoptimize — Rerun noisy COBYLA VQE per noise rate (slower, opt-in)"
            ),
            help=(
                "fixed_params runs ideal VQE once per seed and evaluates those angles under "
                "each noise level. reoptimize reruns noisy COBYLA at every p_2q point."
            ),
        )
    with c2:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run sweep",
            type="primary",
            use_container_width=True,
            key="noise_sweep_run_btn",
            help="Execute the live simulated H2 noise sweep and save to data/scans/noise_sweep_h2.json.",
        )
    with c3:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        load_clicked = st.button(
            "Load precomputed",
            use_container_width=True,
            key="noise_sweep_load_btn",
            help=f"Load a previously saved noise sweep from {default_path.name}.",
        )

    state_key = "h2_noise_sweep_result"
    if run_clicked:
        with st.spinner(
            f"Running simulated H2 noise sweep ({mode}, {len(NOISE_SWEEP_DEFAULT_P2Q_GRID)} p_2q points, "
            f"{len(NOISE_SWEEP_DEFAULT_SEEDS)} seeds)..."
        ):
            sweep_res = run_noise_sweep(
                molecule_id="H2",
                p2q_grid=NOISE_SWEEP_DEFAULT_P2Q_GRID,
                seeds=NOISE_SWEEP_DEFAULT_SEEDS,
                mode=mode,
            )
            saved_to = save_noise_sweep_json(sweep_res, output_path=default_path)
        st.session_state[state_key] = sweep_res
        st.success(f"Completed simulated H2 noise sweep and saved to `{saved_to.name}`.")

    if load_clicked:
        loaded = load_noise_sweep_json(input_path=default_path)
        if loaded is None:
            st.info(
                f"No precomputed file found at `data/scans/{default_path.name}` yet. "
                "Click **Run sweep** to compute and save it live."
            )
        else:
            st.session_state[state_key] = loaded
            st.success(f"Loaded precomputed sweep from `data/scans/{default_path.name}`.")

    display_res: Optional[NoiseSweepResult] = st.session_state.get(state_key)
    if display_res is None and default_path.exists():
        try:
            display_res = load_noise_sweep_json(input_path=default_path)
            st.session_state[state_key] = display_res
        except Exception as exc:
            st.warning(f"Could not load saved noise sweep `{default_path.name}`: {exc}")

    if display_res is None:
        st.info(
            "Click **Run sweep** to execute a live simulated H2 noise sweep on CPU (~2–5 s in "
            "`fixed_params` mode), or **Load precomputed** if `data/scans/noise_sweep_h2.json` exists."
        )
        return

    hf_err_mha = abs(display_res.hf_energy - display_res.reference_energy_fci) * 1000.0
    min_err_mha = min(pt.abs_error_mha for pt in display_res.points)
    max_err_mha = max(pt.abs_error_mha for pt in display_res.points)
    chem_acc_mha = HIGH_RELIABILITY_ERROR_HA * 1000.0
    crossing = display_res.chemical_accuracy_crossing_p2q

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "1.6 mHa Crossing p_2q",
        f"{crossing:.2e}" if crossing is not None else "No crossing in grid",
        help="Log-linearly interpolated two-qubit depolarizing error rate where mean error crosses 1.6 mHa.",
    )
    m2.metric(
        "Lowest Simulated Error",
        f"{min_err_mha:.3f} mHa",
        help=f"Mean |VQE - FCI| at lowest tested p_2q ({display_res.points[0].p_2q:.1e}).",
    )
    m3.metric(
        "Highest Simulated Error",
        f"{max_err_mha:.2f} mHa",
        help=f"Mean |VQE - FCI| at highest tested p_2q ({display_res.points[-1].p_2q:.1e}).",
    )
    m4.metric(
        "Classical HF Error",
        f"{hf_err_mha:.2f} mHa",
        help="Exact PySCF Hartree–Fock error vs. FCI for H2 (STO-3G). Above this line, noisy VQE is worse than HF.",
    )

    fig = build_noise_sweep_figure(display_res)
    st.plotly_chart(fig, use_container_width=True)

    # Honest plain-language summary (simulated noise, crossing p_2q, no advantage claim)
    if crossing is not None:
        st.markdown(
            f"**Summary (Simulated Depolarizing Noise, Not Real Hardware):** "
            f"Under Qiskit Aer's simulated depolarizing + readout noise model (`mode='{display_res.mode}'`, "
            f"`p_1q = {display_res.p1q_ratio:g} * p_2q`, `p_ro = {display_res.ro_ratio:g} * p_2q`), "
            f"mean H2 VQE error crosses the **{chem_acc_mha:.1f} mHa** chemical-accuracy threshold at "
            f"approximately **`p_2q ≈ {crossing:.3e}`** (and surpasses classical Hartree–Fock error of "
            f"`{hf_err_mha:.2f} mHa` at higher noise rates). Because PySCF solves H2 exactly in milliseconds, "
            "this sweep is a noise-sensitivity diagnostic and does not indicate quantum advantage."
        )
    elif min_err_mha > chem_acc_mha:
        st.warning(
            f"**Summary (Simulated Depolarizing Noise, Not Real Hardware):** "
            f"Chemical accuracy (**{chem_acc_mha:.1f} mHa**) was **not reached** anywhere in the tested "
            f"simulated `p_2q` grid (`{display_res.points[0].p_2q:.1e}` to "
            f"`{display_res.points[-1].p_2q:.1e}`); even the lowest simulated error was "
            f"`{min_err_mha:.3f} mHa`."
        )
    else:
        st.info(
            f"**Summary (Simulated Depolarizing Noise, Not Real Hardware):** "
            f"Mean simulated H2 error remained below the **{chem_acc_mha:.1f} mHa** chemical-accuracy "
            f"threshold across the entire tested `p_2q` grid (`max = {max_err_mha:.3f} mHa`), so no "
            "upward crossing occurred within this grid."
        )

    flagged_points = [pt for pt in display_res.points if pt.below_fci_flagged]
    if flagged_points:
        st.warning(
            f"Variational consistency flag: {len(flagged_points)} noise point(s) produced at least "
            "one simulated noisy energy below the matched FCI reference due to depolarizing leakage "
            "or finite-trajectory variance."
        )

    rows = [
        {
            "p_2q": f"{pt.p_2q:.2e}",
            "p_1q": f"{pt.p_1q:.2e}",
            "p_ro": f"{pt.p_ro:.2e}",
            "Mean Energy (Ha)": round(pt.mean_energy, 8),
            "|Mean Error| (mHa)": round(pt.abs_error_mha, 4),
            "Seed Std ±σ (mHa)": round(pt.std_mha, 4),
            "Seeds": pt.n_seeds,
            "Below FCI Flag": "YES" if pt.below_fci_flagged else "No",
        }
        for pt in display_res.points
    ]
    st.markdown("**Simulated Noise Sweep Table**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.download_button(
        "Download H2 Noise Sweep JSON",
        data=json.dumps(display_res.to_dict(), indent=2),
        file_name=default_path.name,
        mime="application/json",
        key="noise_sweep_download_btn",
    )
