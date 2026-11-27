"""Benchmark pytest suite: Qiskit Aer noise models, reliability labels, advantage verdict rules, and multi-seed benchmarks."""

from pathlib import Path
import inspect
import pytest

from qmed.benchmark import (
    AdvantageVerdict,
    BondDissociationScanResult,
    build_scan_geometry,
    classify_advantage_verdict,
    classify_reliability,
    get_default_scan_grid,
    load_bond_scan_json,
    run_bond_dissociation_scan,
    run_multi_seed_benchmark,
    save_bond_scan_json,
)
from qmed.vqe_runner import (
    build_depolarizing_readout_noise_model,
    build_fake_backend_noise_model,
)


def test_synthetic_reliability_labels_all_branches() -> None:
    """Verify HIGH, MEDIUM, LOW, UNRELIABLE, active-space capping, and INVALID bound via synthetic inputs."""
    # 1. HIGH: converged, |err| <= 1.6 mHa (0.0005 Ha), uncertainty <= 1.6 mHa (0.0002 Ha), AS err = 0
    status, label, warns = classify_reliability(
        abs_error_ha=0.0005,
        uncertainty_ha=0.0002,
        converged=True,
        active_space_error_mha=0.0,
    )
    assert status == "VALID"
    assert label == "HIGH"
    assert len(warns) == 0

    # 2. MEDIUM (by error): converged, 1.6 mHa < |err| <= 10 mHa (0.005 Ha)
    _, label_med_err, _ = classify_reliability(
        abs_error_ha=0.0050,
        uncertainty_ha=0.0005,
        converged=True,
    )
    assert label_med_err == "MEDIUM"

    # 3. MEDIUM (by uncertainty): converged, |err| <= 1.6 mHa, but uncertainty > 1.6 mHa (0.003 Ha)
    _, label_med_unc, _ = classify_reliability(
        abs_error_ha=0.0008,
        uncertainty_ha=0.0030,
        converged=True,
    )
    assert label_med_unc == "MEDIUM"

    # 4. MEDIUM (capped from HIGH by active_space_error_mha > 1.6 mHa):
    _, label_capped, warns_capped = classify_reliability(
        abs_error_ha=0.0004,
        uncertainty_ha=0.0001,
        converged=True,
        active_space_error_mha=41.98,
    )
    assert label_capped == "MEDIUM"
    assert any("RELIABILITY_CAPPED" in w for w in warns_capped)

    # 5. LOW: converged, 10 mHa < |err| <= 50 mHa (0.025 Ha)
    _, label_low, _ = classify_reliability(
        abs_error_ha=0.0250,
        uncertainty_ha=0.0040,
        converged=True,
    )
    assert label_low == "LOW"

    # 6. UNRELIABLE (by error > 50 mHa):
    _, label_unrel_err, _ = classify_reliability(
        abs_error_ha=0.0800,
        uncertainty_ha=0.0050,
        converged=True,
    )
    assert label_unrel_err == "UNRELIABLE"

    # 7. UNRELIABLE (not converged even with small error):
    _, label_unrel_conv, _ = classify_reliability(
        abs_error_ha=0.0005,
        uncertainty_ha=0.0001,
        converged=False,
    )
    assert label_unrel_conv == "UNRELIABLE"

    # 8. INVALID (ideal VQE energy below matched FCI by > 1e-8 Ha):
    status_inv, label_inv, warns_inv = classify_reliability(
        abs_error_ha=0.001,
        uncertainty_ha=0.0,
        converged=True,
        vqe_energy=-1.138306,
        matched_fci_energy=-1.137306,
        is_noisy=False,
    )
    assert status_inv == "INVALID"
    assert label_inv == "INVALID"
    assert any("VARIATIONAL_BOUND_VIOLATION" in w for w in warns_inv)


def test_advantage_verdict_enum_and_no_runtime_parameters() -> None:
    """Verify AdvantageVerdict keeps reserved future-scale values and classify_advantage_verdict takes no runtimes."""
    assert {v.value for v in AdvantageVerdict} == {
        "NO_DEMONSTRATED_ADVANTAGE",
        "INSUFFICIENT_EVIDENCE",
        "POTENTIAL_ADVANTAGE",
        "DEMONSTRATED_ADVANTAGE",
    }
    assert str(AdvantageVerdict.NO_DEMONSTRATED_ADVANTAGE) == "NO_DEMONSTRATED_ADVANTAGE"
    assert str(AdvantageVerdict.INSUFFICIENT_EVIDENCE) == "INSUFFICIENT_EVIDENCE"

    params = set(inspect.signature(classify_advantage_verdict).parameters.keys())
    assert "vqe_runtime_sec" not in params
    assert "classical_runtime_sec" not in params


@pytest.mark.parametrize("reliability", ["HIGH", "MEDIUM", "LOW"])
def test_advantage_verdict_no_demonstrated_advantage_branches(reliability: str) -> None:
    """HIGH, MEDIUM, and LOW reliability with exact classical reference and >= 3 seeds -> NO_DEMONSTRATED_ADVANTAGE."""
    verdict = classify_advantage_verdict(
        reliability=reliability,
        classical_exact_available=True,
        num_seeds=5,
    )
    assert verdict == AdvantageVerdict.NO_DEMONSTRATED_ADVANTAGE.value


@pytest.mark.parametrize("reliability", ["UNRELIABLE", "INVALID", "UNKNOWN", ""])
def test_advantage_verdict_unreliable_or_invalid_branches(reliability: str) -> None:
    """UNRELIABLE, INVALID, or unrecognized reliability -> INSUFFICIENT_EVIDENCE even with exact reference."""
    verdict = classify_advantage_verdict(
        reliability=reliability,
        classical_exact_available=True,
        num_seeds=5,
    )
    assert verdict == AdvantageVerdict.INSUFFICIENT_EVIDENCE.value


@pytest.mark.parametrize("reliability", ["HIGH", "MEDIUM", "LOW", "UNRELIABLE", "INVALID"])
def test_advantage_verdict_missing_classical_reference_branch(reliability: str) -> None:
    """When classical exact reference is unavailable, verdict is always INSUFFICIENT_EVIDENCE."""
    verdict = classify_advantage_verdict(
        reliability=reliability,
        classical_exact_available=False,
        num_seeds=5,
    )
    assert verdict == AdvantageVerdict.INSUFFICIENT_EVIDENCE.value


@pytest.mark.parametrize("num_seeds", [0, 1, 2])
def test_advantage_verdict_insufficient_seeds_branch(num_seeds: int) -> None:
    """Fewer than MIN_SEEDS_FOR_VERDICT (3) seeds always yields INSUFFICIENT_EVIDENCE."""
    verdict = classify_advantage_verdict(
        reliability="HIGH",
        classical_exact_available=True,
        num_seeds=num_seeds,
    )
    assert verdict == AdvantageVerdict.INSUFFICIENT_EVIDENCE.value


def test_advantage_verdict_consistency_and_reserved_unreachable() -> None:
    """Identical reliability labels yield identical verdicts; POTENTIAL/DEMONSTRATED_ADVANTAGE are unreachable."""
    # Both noisy LiH (unconverged, >50 mHa) and noisy H2O (converged on plateau, >50 mHa) classify as UNRELIABLE
    _, rel_noisy_lih, _ = classify_reliability(
        abs_error_ha=1.9758,
        uncertainty_ha=0.0108,
        converged=False,
        is_noisy=True,
    )
    _, rel_noisy_h2o, _ = classify_reliability(
        abs_error_ha=1.7895,
        uncertainty_ha=0.0255,
        converged=True,
        active_space_error_mha=41.98,
        is_noisy=True,
    )
    assert rel_noisy_lih == "UNRELIABLE"
    assert rel_noisy_h2o == "UNRELIABLE"
    assert classify_advantage_verdict(
        reliability=rel_noisy_lih, classical_exact_available=True, num_seeds=5
    ) == AdvantageVerdict.INSUFFICIENT_EVIDENCE.value
    assert classify_advantage_verdict(
        reliability=rel_noisy_h2o, classical_exact_available=True, num_seeds=5
    ) == AdvantageVerdict.INSUFFICIENT_EVIDENCE.value

    # Exhaustive check: POTENTIAL_ADVANTAGE and DEMONSTRATED_ADVANTAGE are never returned
    reserved = {
        AdvantageVerdict.POTENTIAL_ADVANTAGE.value,
        AdvantageVerdict.DEMONSTRATED_ADVANTAGE.value,
    }
    for rel in ("HIGH", "MEDIUM", "LOW", "UNRELIABLE", "INVALID", ""):
        for exact_avail in (True, False):
            for seeds in (0, 1, 2, 3, 5):
                verdict = classify_advantage_verdict(
                    reliability=rel,
                    classical_exact_available=exact_avail,
                    num_seeds=seeds,
                )
                assert verdict not in reserved
                assert verdict in {
                    AdvantageVerdict.NO_DEMONSTRATED_ADVANTAGE.value,
                    AdvantageVerdict.INSUFFICIENT_EVIDENCE.value,
                }


def test_noise_models_construction() -> None:
    """Verify depolarizing+readout and GenericBackendV2 fake-backend noise models build cleanly."""
    nm_depol = build_depolarizing_readout_noise_model(p_1q=0.001, p_2q=0.01, p_ro=0.02)
    assert "cx" in nm_depol.noise_instructions
    assert "measure" in nm_depol.noise_instructions

    nm_fake, label_fake = build_fake_backend_noise_model(num_qubits=4, seed=42)
    assert label_fake == "fake_generic_v2_4q"
    assert len(nm_fake.noise_instructions) > 0


def test_h2_5_seed_ideal_vs_noisy_benchmark() -> None:
    """Run 5-seed H2 ideal and depolarizing_readout benchmarks and verify metrics."""
    seeds = (42, 43, 44, 45, 46)
    ideal_res = run_multi_seed_benchmark("H2", seeds=seeds, noise_mode="ideal")
    noisy_res = run_multi_seed_benchmark(
        "H2", seeds=seeds, noise_mode="depolarizing_readout", shots=1024, maxiter=40
    )

    assert len(ideal_res.seed_runs) == 5
    assert ideal_res.reliability == "HIGH"
    assert ideal_res.verdict == AdvantageVerdict.NO_DEMONSTRATED_ADVANTAGE.value
    assert ideal_res.abs_mean_error_mha < 1.0
    assert ideal_res.uncertainty_mha < 1.0

    assert len(noisy_res.seed_runs) == 5
    assert noisy_res.shots == 1024
    assert noisy_res.noise_mode == "depolarizing_readout"
    # Noisy run has larger error and uncertainty than ideal statevector
    assert noisy_res.abs_mean_error_mha > ideal_res.abs_mean_error_mha
    assert noisy_res.uncertainty_mha > ideal_res.uncertainty_mha
    if noisy_res.reliability in {"HIGH", "MEDIUM", "LOW"}:
        assert noisy_res.verdict == AdvantageVerdict.NO_DEMONSTRATED_ADVANTAGE.value
    else:
        assert noisy_res.verdict == AdvantageVerdict.INSUFFICIENT_EVIDENCE.value


def test_bond_scan_geometry_builders_match_equilibrium() -> None:
    """Verify H2, LiH, and symmetric H2O scan geometries match expected equilibrium distances and angle."""
    def _parse_atoms(spec: str):
        parsed = []
        for entry in spec.split(";"):
            parts = entry.strip().split()
            parsed.append((parts[0], (float(parts[1]), float(parts[2]), float(parts[3]))))
        return parsed

    h2_atoms = _parse_atoms(build_scan_geometry("H2", 0.735))
    assert len(h2_atoms) == 2
    assert h2_atoms[0] == ("H", (0.0, 0.0, 0.0))
    assert h2_atoms[1][1][2] == pytest.approx(0.735, abs=1e-6)

    lih_atoms = _parse_atoms(build_scan_geometry("LiH", 1.595))
    assert [a[0] for a in lih_atoms] == ["Li", "H"]
    assert lih_atoms[1][1][2] == pytest.approx(1.595, abs=1e-6)

    h2o_atoms = _parse_atoms(build_scan_geometry("H2O", 0.9572))
    assert [a[0] for a in h2o_atoms] == ["O", "H", "H"]
    # Matches data/benchmarks.json equilibrium H2O (r_OH = 0.9572 A, angle = 104.52 deg)
    assert h2o_atoms[1][1][1] == pytest.approx(0.756950, abs=1e-5)
    assert h2o_atoms[1][1][2] == pytest.approx(0.585882, abs=1e-5)
    assert h2o_atoms[2][1][1] == pytest.approx(-0.756950, abs=1e-5)
    assert h2o_atoms[2][1][2] == pytest.approx(0.585882, abs=1e-5)

    for mol_id in ("H2", "LiH", "H2O"):
        grid = get_default_scan_grid(mol_id)
        assert len(grid) >= 8
        assert grid == sorted(grid)


@pytest.mark.parametrize(
    "molecule_id,eq_r,stretched_r",
    [
        ("H2", 0.735, 2.20),
        ("LiH", 1.595, 3.20),
        ("H2O", 0.9572, 2.10),
    ],
)
def test_bond_dissociation_scan_default_no_vqe_and_growing_hf_gap(
    molecule_id: str,
    eq_r: float,
    stretched_r: float,
    tmp_path: Path,
) -> None:
    """Default scan computes HF, FCI/CASCI, CCSD(T), and HF-to-FCI gap without running VQE, and saves JSON cleanly."""
    out_file = tmp_path / f"{molecule_id.lower()}_scan.json"
    scan = run_bond_dissociation_scan(
        molecule_id=molecule_id,
        bond_lengths=[eq_r, stretched_r],
        save_path=out_file,
        auto_save=True,
    )

    assert isinstance(scan, BondDissociationScanResult)
    assert scan.molecule_id == molecule_id
    assert scan.vqe_enabled_points == []
    assert len(scan.points) == 2
    assert out_file.exists()

    p_eq, p_str = scan.points
    for pt in (p_eq, p_str):
        assert pt.vqe_energy is None
        assert pt.fci_energy is not None
        assert pt.hf_to_fci_gap_mha is not None
        assert pt.hf_to_fci_gap_mha > 0.0
        assert pt.ccsd_t_status == "CONVERGED"
        assert pt.ccsd_t_energy is not None

    # Stretched geometry exhibits much larger HF-to-FCI static correlation gap than equilibrium
    assert p_str.hf_to_fci_gap_mha > p_eq.hf_to_fci_gap_mha

    # JSON round-trip check
    loaded = load_bond_scan_json(out_file)
    assert loaded is not None
    assert loaded.molecule_id == scan.molecule_id
    assert len(loaded.points) == 2
    assert loaded.points[0].hf_energy == pytest.approx(p_eq.hf_energy, abs=1e-10)
    assert loaded.points[1].hf_to_fci_gap_mha == pytest.approx(p_str.hf_to_fci_gap_mha, abs=1e-8)


def test_bond_dissociation_scan_optional_single_point_vqe(tmp_path: Path) -> None:
    """VQE runs only on explicitly requested bond lengths and leaves unselected points classical-only."""
    out_file = tmp_path / "h2_vqe_opt.json"
    scan = run_bond_dissociation_scan(
        molecule_id="H2",
        bond_lengths=[0.735, 1.80],
        vqe_bond_lengths=[0.735],
        vqe_seed=42,
        vqe_maxiter=40,
        save_path=out_file,
        auto_save=True,
    )

    assert scan.vqe_enabled_points == [0.735]
    p0, p1 = scan.points
    assert p0.vqe_energy is not None
    assert p0.vqe_error_vs_matched_fci_mha is not None
    assert abs(p0.vqe_error_vs_matched_fci_mha) < 1.6
    assert p1.vqe_energy is None
    assert p1.vqe_error_vs_matched_fci_mha is None

