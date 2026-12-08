"""Pytest suite for Q-Med's simulated H2 depolarizing noise sweep (qmed/noise_sweep.py)."""

from pathlib import Path
import pytest

from qmed.noise_sweep import (
    NoiseSweepPoint,
    NoiseSweepResult,
    interpolate_chemical_accuracy_crossing,
    load_noise_sweep_json,
    run_noise_sweep,
    save_noise_sweep_json,
)


def test_h2_noise_sweep_monotonic_increase_and_json_roundtrip(tmp_path: Path) -> None:
    """Tiny 3-point H2 sweep runs fast on CPU, error grows with p_2q, and JSON round-trips cleanly."""
    tiny_grid = (1.0e-5, 1.0e-3, 2.0e-2)
    res = run_noise_sweep(
        molecule_id="H2",
        p2q_grid=tiny_grid,
        seeds=(42, 43),
        mode="fixed_params",
        ideal_maxiter=40,
    )

    assert isinstance(res, NoiseSweepResult)
    assert res.molecule_id == "H2"
    assert res.mode == "fixed_params"
    assert len(res.points) == 3
    assert res.reference_energy_fci < res.hf_energy
    assert any("simulated" in note.lower() for note in res.notes)

    # Error should increase across well-separated simulated depolarizing noise rates
    e_low, e_mid, e_high = [pt.abs_error_mha for pt in res.points]
    assert e_low < e_mid < e_high
    assert e_high > 1.6  # At p_2q = 0.02, 2-qubit H2 clearly exceeds 1.6 mHa

    if e_low < 1.6:
        assert res.chemical_accuracy_crossing_p2q is not None
        assert tiny_grid[0] <= res.chemical_accuracy_crossing_p2q <= tiny_grid[-1]

    # Save / load JSON round-trip check
    out_file = tmp_path / "noise_sweep_h2.json"
    saved_path = save_noise_sweep_json(res, output_path=out_file)
    assert saved_path == out_file
    assert out_file.exists()

    loaded = load_noise_sweep_json(out_file)
    assert loaded is not None
    assert loaded.molecule_id == res.molecule_id
    assert loaded.mode == res.mode
    assert loaded.reference_energy_fci == pytest.approx(res.reference_energy_fci, abs=1e-12)
    assert loaded.hf_energy == pytest.approx(res.hf_energy, abs=1e-12)
    assert len(loaded.points) == len(res.points)
    for orig_pt, load_pt in zip(res.points, loaded.points):
        assert load_pt.p_2q == pytest.approx(orig_pt.p_2q, abs=1e-12)
        assert load_pt.mean_energy == pytest.approx(orig_pt.mean_energy, abs=1e-10)
        assert load_pt.abs_error_mha == pytest.approx(orig_pt.abs_error_mha, abs=1e-8)
        assert load_pt.n_seeds == orig_pt.n_seeds

    if res.chemical_accuracy_crossing_p2q is not None:
        assert loaded.chemical_accuracy_crossing_p2q == pytest.approx(
            res.chemical_accuracy_crossing_p2q, rel=1e-9
        )


def test_crossing_interpolation_edge_cases() -> None:
    """Verify log-linear crossing math and None return + note when grid never crosses 1.6 mHa."""
    # Exact geometric midpoint crossing: error 0.6 at 1e-4 and 2.6 at 1e-2 -> 1.6 at 1e-3
    pts_cross = [
        NoiseSweepPoint(1e-4, 1e-5, 1.5e-4, -1.1367, 0.6, 0.0, 2),
        NoiseSweepPoint(1e-2, 1e-3, 1.5e-2, -1.1347, 2.6, 0.0, 2),
    ]
    crossing, note = interpolate_chemical_accuracy_crossing(pts_cross, threshold_mha=1.6)
    assert crossing == pytest.approx(1.0e-3, rel=1e-6)
    assert "1.6 mha" in note.lower()

    # Never reaches chemical accuracy (all > 1.6 mHa) -> None + honest note
    pts_above = [
        NoiseSweepPoint(1e-3, 1e-4, 1.5e-3, -1.130, 7.0, 0.1, 2),
        NoiseSweepPoint(1e-2, 1e-3, 1.5e-2, -1.100, 37.0, 0.2, 2),
    ]
    cross_above, note_above = interpolate_chemical_accuracy_crossing(pts_above, threshold_mha=1.6)
    assert cross_above is None
    assert "not reached" in note_above.lower()

    # Always below 1.6 mHa -> None + note
    pts_below = [
        NoiseSweepPoint(1e-5, 1e-6, 1.5e-5, -1.1372, 0.1, 0.0, 2),
        NoiseSweepPoint(1e-4, 1e-5, 1.5e-4, -1.1368, 0.5, 0.0, 2),
    ]
    cross_below, note_below = interpolate_chemical_accuracy_crossing(pts_below, threshold_mha=1.6)
    assert cross_below is None
    assert "below" in note_below.lower()
