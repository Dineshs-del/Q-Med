"""SQLite persistence schema, end-to-end pipeline storage, and deterministic replay tests."""

from pathlib import Path

from qmed.storage import (
    get_experiment_by_id,
    get_table_columns,
    init_db,
    list_experiments,
    replay_experiment,
    run_qmed_pipeline,
)


def test_sqlite_schema_initialization(tmp_path: Path) -> None:
    """Verify that storage.init_db creates the experiments table with all required columns."""
    db_file = tmp_path / "test_qmed.db"
    created_path = init_db(db_file)
    assert created_path.exists()

    columns = set(get_table_columns("experiments", db_file))
    expected_columns = {
        "id",
        "input_identifier",
        "timestamp",
        "config_json",
        "descriptors_json",
        "qee_decision",
        "qee_explanation_json",
        "basis",
        "active_space",
        "mapping",
        "ansatz",
        "optimizer",
        "backend",
        "shots",
        "seed",
        "noise_model",
        "vqe_energy",
        "hf_energy",
        "fci_energy",
        "error_ha",
        "uncertainty_ha",
        "iterations",
        "converged",
        "runtime_sec",
        "qubits",
        "depth",
        "gate_count",
        "reliability",
        "verdict",
    }
    assert expected_columns.issubset(columns)


def test_full_pipeline_and_sqlite_replay_reproducibility(tmp_path: Path) -> None:
    """Wire input -> QEE -> active space -> VQE ideal+noisy -> benchmark -> SQLite -> replay by ID."""
    db_file = tmp_path / "test_storage_pipeline.db"

    # 1. Run full pipeline on H2 across 3 seeds (both ideal and noisy)
    pipe_h2 = run_qmed_pipeline(
        "H2",
        seeds=(42, 43, 44),
        run_noisy=True,
        noisy_mode="depolarizing_readout",
        shots=512,
        noisy_maxiter=25,
        db_path=db_file,
    )

    assert pipe_h2.qee.decision == "SIMULATED_QUANTUM"
    assert pipe_h2.ideal_benchmark is not None
    assert pipe_h2.noisy_benchmark is not None
    assert pipe_h2.ideal_benchmark.reliability == "HIGH"
    assert len(pipe_h2.stored_experiment_ids) == 8  # 3 ideal seeds + 1 ideal agg + 3 noisy seeds + 1 noisy agg
    assert pipe_h2.primary_experiment_id is not None

    # 2. Replay a stored ideal single-seed experiment by ID and confirm exact reproduction
    ideal_seed_id = pipe_h2.stored_experiment_ids[0]
    replay_ideal = replay_experiment(ideal_seed_id, db_path=db_file)
    assert replay_ideal.reproduced is True
    assert replay_ideal.stored_qee_decision == "SIMULATED_QUANTUM"
    assert replay_ideal.replayed_qee_decision == "SIMULATED_QUANTUM"
    assert replay_ideal.energy_diff_ha is not None
    assert replay_ideal.energy_diff_ha < 1e-10
    assert replay_ideal.replayed_iterations == replay_ideal.stored_iterations

    # 3. Replay a stored noisy single-seed experiment by ID and confirm seeded reproduction
    noisy_seed_id = pipe_h2.stored_experiment_ids[4]
    replay_noisy = replay_experiment(noisy_seed_id, db_path=db_file)
    assert replay_noisy.reproduced is True
    assert replay_noisy.energy_diff_ha is not None
    assert replay_noisy.energy_diff_ha < 1e-10

    # 4. Run pipeline on Aspirin (DEFERRED) and verify SQLite storage + replay
    pipe_aspirin = run_qmed_pipeline(
        "CC(=O)OC1=CC=CC=C1C(=O)O",
        db_path=db_file,
    )
    assert pipe_aspirin.qee.decision == "DEFERRED"
    assert pipe_aspirin.ideal_benchmark is None
    assert pipe_aspirin.noisy_benchmark is None
    assert pipe_aspirin.primary_experiment_id is not None

    stored_aspirin = get_experiment_by_id(pipe_aspirin.primary_experiment_id, db_path=db_file)
    assert stored_aspirin["qee_decision"] == "DEFERRED"
    assert stored_aspirin["qubits"] == 120
    assert stored_aspirin["vqe_energy"] is None

    replay_aspirin = replay_experiment(pipe_aspirin.primary_experiment_id, db_path=db_file)
    assert replay_aspirin.reproduced is True
    assert replay_aspirin.replayed_qee_decision == "DEFERRED"

    all_rows = list_experiments(db_path=db_file)
    assert len(all_rows) == 9
