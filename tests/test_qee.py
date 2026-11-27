"""Quantum Eligibility Engine (QEE v1) and analytical active-space resource estimation tests."""

import math
from typing import Optional, Tuple

import pytest

from qmed.active_space import (
    SHOT_ESTIMATE_TARGET_PRECISION_HA,
    SHOT_ESTIMATE_TYPICAL_COEFF_HA,
    estimate_circuit_depth,
    estimate_pauli_terms_analytic,
    estimate_qubits_from_smiles,
    estimate_shots_per_energy_eval,
)
from qmed.config import (
    HIGH_RELIABILITY_ERROR_HA,
    MAX_CIRCUIT_DEPTH,
    MAX_HYBRID_FULL_QUBITS,
    MAX_SIMULATED_QUBITS,
)
from qmed.qee import (
    PAULI_SOURCE_ANALYTIC,
    PAULI_SOURCE_EXACT,
    evaluate_eligibility,
)


def test_active_space_qubit_and_depth_estimation() -> None:
    """Verify analytical qubit, UCCSD parameter, and circuit depth estimates in active_space.py."""
    h2_est = estimate_qubits_from_smiles("[H][H]", frozen_core=True)
    assert h2_est.active_electrons == 2
    assert h2_est.active_spatial_orbitals == 2
    assert h2_est.num_qubits == 2
    assert h2_est.estimated_uccsd_parameters == 3
    assert h2_est.estimated_circuit_depth == 15

    lih_est = estimate_qubits_from_smiles("[LiH]", frozen_core=True)
    assert lih_est.active_electrons == 2
    assert lih_est.active_spatial_orbitals == 5
    assert lih_est.num_qubits == 8
    assert lih_est.estimated_uccsd_parameters == 24
    assert lih_est.estimated_circuit_depth == 1771

    h2o_est = estimate_qubits_from_smiles("O", frozen_core=True)
    assert h2o_est.active_electrons == 8
    assert h2o_est.active_spatial_orbitals == 6
    assert h2o_est.num_qubits == 12
    assert h2o_est.estimated_uccsd_parameters == 92
    assert h2o_est.estimated_circuit_depth == 10388

    params_44, depth_44 = estimate_circuit_depth(4, 4, 8, ansatz_type="UCCSD")
    assert params_44 == 26
    assert depth_44 == 2005


def test_analytic_pauli_and_shot_budget_helpers() -> None:
    """Verify O(N_o^4) analytic Pauli estimator and rough shot-budget formula at 1.6 mHa."""
    assert estimate_pauli_terms_analytic(0) == 0
    assert estimate_pauli_terms_analytic(1) == 1
    assert estimate_pauli_terms_analytic(4) == 256
    assert estimate_pauli_terms_analytic(60) == 60 ** 4

    assert SHOT_ESTIMATE_TARGET_PRECISION_HA == HIGH_RELIABILITY_ERROR_HA
    assert estimate_shots_per_energy_eval(0) == 0

    expected_5 = math.ceil(5 * ((SHOT_ESTIMATE_TYPICAL_COEFF_HA / HIGH_RELIABILITY_ERROR_HA) ** 2))
    assert estimate_shots_per_energy_eval(5) == expected_5
    assert estimate_shots_per_energy_eval(100) > estimate_shots_per_energy_eval(5)

    with pytest.raises(ValueError):
        estimate_shots_per_energy_eval(5, target_precision_ha=0.0)


def test_qee_decision_classical_only() -> None:
    """Verify QEE routes closed-shell 0-virtual-orbital systems ([He]) and classical_sufficient to CLASSICAL_ONLY."""
    he_res = evaluate_eligibility("[He]")
    assert he_res.is_valid is True
    assert he_res.decision == "CLASSICAL_ONLY"
    assert he_res.features["estimated_uccsd_parameters"] == 0
    assert any("0 virtual orbitals" in r or "Hartree-Fock is exact" in r for r in he_res.reasons)

    forced_res = evaluate_eligibility("[H][H]", classical_sufficient=True)
    assert forced_res.is_valid is True
    assert forced_res.decision == "CLASSICAL_ONLY"


def test_qee_decision_simulated_quantum() -> None:
    """Verify QEE routes H2 and LiH (qubits <= 12 and depth <= 5000) to SIMULATED_QUANTUM."""
    h2_res = evaluate_eligibility("H2")
    assert h2_res.is_valid is True
    assert h2_res.decision == "SIMULATED_QUANTUM"
    assert h2_res.features["estimated_qubits"] == 2
    assert h2_res.features["estimated_circuit_depth"] <= MAX_CIRCUIT_DEPTH
    assert any(str(MAX_SIMULATED_QUBITS) in r for r in h2_res.reasons)

    lih_res = evaluate_eligibility("LiH")
    assert lih_res.is_valid is True
    assert lih_res.decision == "SIMULATED_QUANTUM"
    assert lih_res.features["estimated_qubits"] == 8
    assert lih_res.features["estimated_circuit_depth"] == 1771


def test_qee_decision_hybrid() -> None:
    """Verify QEE routes water (depth > 5000) and ammonia (14 qubits <= 24) to HYBRID."""
    water_res = evaluate_eligibility("O")
    assert water_res.is_valid is True
    assert water_res.decision == "HYBRID"
    assert water_res.recommended_active_space == (4, 4)
    assert any(str(MAX_CIRCUIT_DEPTH) in r for r in water_res.reasons)
    assert any("active_space_error_mHa" in w for w in water_res.warnings)

    nh3_res = evaluate_eligibility("N")
    assert nh3_res.is_valid is True
    assert nh3_res.decision == "HYBRID"
    assert nh3_res.features["estimated_qubits"] == 14
    assert nh3_res.recommended_active_space == (4, 4)
    assert any(str(MAX_HYBRID_FULL_QUBITS) in r for r in nh3_res.reasons)


def test_qee_decision_deferred_aspirin() -> None:
    """Verify aspirin (CC(=O)OC1=CC=CC=C1C(=O)O) returns DEFERRED with a clear explanation."""
    aspirin_smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
    res = evaluate_eligibility(aspirin_smiles)

    assert res.is_valid is True
    assert res.decision == "DEFERRED"
    assert res.features["formula"] == "C9H8O4"
    assert res.features["active_electrons"] == 68
    assert res.features["active_spatial_orbitals"] == 60
    assert res.features["estimated_qubits"] == 120
    assert res.features["estimated_circuit_depth"] > MAX_CIRCUIT_DEPTH
    assert len(res.reasons) >= 2
    assert any("120 qubits" in r for r in res.reasons)
    assert any(str(MAX_SIMULATED_QUBITS) in r for r in res.reasons)
    assert any("discard" in r or "intractable" in r for r in res.reasons)


@pytest.mark.parametrize(
    ("identifier", "expected_decision", "expected_space"),
    [
        ("[He]", "CLASSICAL_ONLY", None),
        ("H2", "SIMULATED_QUANTUM", None),
        ("LiH", "SIMULATED_QUANTUM", None),
        ("H2O", "HYBRID", (4, 4)),
        ("NH3", "HYBRID", (4, 4)),
        ("CC(=O)OC1=CC=CC=C1C(=O)O", "DEFERRED", None),
    ],
)
def test_qee_routing_decisions_preserved_for_reference_molecules(
    identifier: str,
    expected_decision: str,
    expected_space: Optional[Tuple[int, int]],
) -> None:
    """Confirm routing decisions for He, H2, LiH, H2O, NH3, and aspirin are unchanged."""
    res = evaluate_eligibility(identifier)
    assert res.is_valid is True
    assert res.decision == expected_decision
    assert res.recommended_active_space == expected_space
    assert res.pauli_term_count is not None and res.pauli_term_count > 0
    assert res.estimated_shots_per_eval == estimate_shots_per_energy_eval(res.pauli_term_count)
    assert any("Pauli" in r for r in res.reasons)
    assert any("shot" in r.lower() for r in res.reasons)


def test_qee_exact_pauli_counts_for_eligible_molecules() -> None:
    """Verify eligible cases (H2, LiH, H2O, NH3) compute exact Pauli counts via Qiskit Nature."""
    h2_res = evaluate_eligibility("H2")
    assert h2_res.pauli_term_count == 5
    assert h2_res.pauli_term_count_source == PAULI_SOURCE_EXACT
    assert h2_res.features["pauli_term_is_estimate"] is False
    assert h2_res.estimated_shots_per_eval == estimate_shots_per_energy_eval(5)
    assert any("5 exact Pauli terms" in r for r in h2_res.reasons)

    for ident in ("LiH", "H2O", "NH3"):
        res = evaluate_eligibility(ident)
        assert res.pauli_term_count_source == PAULI_SOURCE_EXACT
        assert res.features["pauli_term_is_estimate"] is False
        assert res.pauli_term_count is not None and res.pauli_term_count > 5
        assert res.estimated_shots_per_eval == estimate_shots_per_energy_eval(res.pauli_term_count)
        assert any("exact Pauli terms" in r for r in res.reasons)
        assert any("1.6 mHa" in r for r in res.reasons)


def test_qee_analytic_pauli_estimate_for_large_deferred_molecule() -> None:
    """Verify large molecules (aspirin) use clearly labeled O(N_o^4) analytic Pauli & shot estimates."""
    aspirin_res = evaluate_eligibility("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert aspirin_res.decision == "DEFERRED"
    assert aspirin_res.pauli_term_count == 60 ** 4
    assert aspirin_res.pauli_term_count_source == PAULI_SOURCE_ANALYTIC
    assert aspirin_res.features["pauli_term_is_estimate"] is True
    assert aspirin_res.estimated_shots_per_eval == estimate_shots_per_energy_eval(60 ** 4)
    assert any("O(N_o^4)" in r and "estimate" in r.lower() for r in aspirin_res.reasons)
    assert any("shot" in r.lower() and "1.6 mHa" in r for r in aspirin_res.reasons)
