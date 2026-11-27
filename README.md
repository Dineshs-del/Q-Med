# Q-Med: Quantum Chemistry Eligibility & VQE Benchmarking Prototype

**Q-Med** is a Python and Streamlit research and educational prototype that evaluates **when** small-molecule Variational Quantum Eigensolver (**VQE**) simulation is practical, and benchmarks ideal and noisy VQE circuits (Qiskit Nature / Qiskit Aer) against live **PySCF** Hartree-Fock (HF) and exact Full Configuration Interaction (FCI / CASCI) baselines in matched active spaces.

> **Disclaimer:** Q-Med is a research and educational decision-support prototype for evaluating quantum chemistry simulation trade-offs. It is **not** a clinical, diagnostic, or drug-approval tool.

---

## What It Does

- **Molecular Input, Validation & 3D/2D Viewing (`qmed/molecules.py`, `app.py`):** Validates SMILES strings, computes RDKit physicochemical descriptors, loads exact `STO-3G` benchmark coordinates from `data/benchmarks.json` (`H2`, `LiH`, `H2O`) or seeded RDKit `ETKDGv3` + `MMFF94` coordinates for custom SMILES, and renders interactive 3D (`py3Dmol` with offline Plotly 3D mode) and 2D depictions.
- **Rule-Based Quantum Eligibility Engine — QEE v1 (`qmed/qee.py`, `qmed/active_space.py`):** Estimates frozen-core active-space dimensions `(Ne, No)`, mapped qubits, spin-conserving UCCSD parameter counts, and decomposed gate depths, routing molecules to `CLASSICAL_ONLY`, `SIMULATED_QUANTUM`, `HYBRID`, or `DEFERRED`.
- **Live Classical vs. VQE Benchmarking (`qmed/classical.py`, `qmed/vqe_runner.py`, `qmed/benchmark.py`):** Computes matched-space PySCF HF and FCI/CASCI references live, runs multi-seed (3-5 seeds) ideal statevector and noisy Aer VQE (`UCCSD` or `EfficientSU2`), checks variational bounds (`1e-8 Ha` guard), tracks active-space truncation error (`active_space_error_mHa`), and assigns reliability labels (`HIGH`, `MEDIUM`, `LOW`, `UNRELIABLE`, `INVALID`) and advantage verdicts.
- **SQLite History, Replay & Batch CSV Screening (`qmed/storage.py`, `qmed/batch.py`):** Persists runs to `qmed_experiments.db` (`experiments`, `batches`, `batch_items`), supports deterministic replay by experiment ID, and screens CSV uploads (up to 500 rows) with deduplication, timeouts, SQLite resume, and capped `(4e, 4o)` active spaces.

### Scope of QEE Thresholds

The QEE v1 thresholds in `qmed/config.py` — **`MAX_SIMULATED_QUBITS = 12`**, **`MAX_CIRCUIT_DEPTH = 5000`**, and **`MAX_HYBRID_FULL_QUBITS = 24`** — describe **what is practical for classical statevector simulation in this prototype**, not a statement about real quantum hardware capability.

---

## Local Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

**Deploying to Streamlit Community Cloud:** Push the repository to GitHub, connect it at [share.streamlit.io](https://share.streamlit.io/), set **Main file path** to `app.py`, and choose **Python 3.10** under Advanced settings. No API keys or secrets are required (all calculations run locally).

---

## Results Summary

All benchmark runs use `STO-3G`, 5 random seeds (`42..46`), and matched active spaces against live PySCF references:

| Molecule | Active Space (Qubits) | Ideal VQE (Ha) | Matched FCI/CASCI (Ha) | Ideal Abs. Error (mHa) | AS Truncation Error (mHa) | Reliability | Advantage Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `H2` | `(2e, 2o)` (2q, Parity) | `-1.137306` | `-1.137306` | `0.0001` | `0.00` | `HIGH` | `NO_DEMONSTRATED_ADVANTAGE` |
| `LiH` | `(2e, 5o)` (8q, Parity) | `-7.882174` | `-7.882175` | `0.0006` | `0.00` | `HIGH` | `NO_DEMONSTRATED_ADVANTAGE` |
| `H2O` | `(4e, 4o)` (8q, JW, `HYBRID`) | `-74.970311` | `-74.970341` | `0.0301` | `+41.98` | `MEDIUM` (capped) | `NO_DEMONSTRATED_ADVANTAGE` |

- Under depolarizing + readout noise (`p_1q = 0.001`, `p_2q = 0.010`, `p_ro = 0.015`), 2-qubit `H2` (depth `15`) degrades to `34.53 mHa` (`LOW`, `NO_DEMONSTRATED_ADVANTAGE`), while deep 8-qubit UCCSD circuits for `LiH` (depth `1,771`) and `H2O` (depth `2,005`) decohere to `1789-1976 mHa` error (`UNRELIABLE`, worse than classical Hartree-Fock, `INSUFFICIENT_EVIDENCE`).
- The advantage verdict never compares PySCF and statevector VQE wall-clock runtimes (classical statevector simulation scales exponentially and such timing comparisons are meaningless). Every simulated active space above is solved exactly by PySCF FCI/CASCI, so valid (`HIGH`/`MEDIUM`/`LOW`) runs receive `NO_DEMONSTRATED_ADVANTAGE`, while `UNRELIABLE`/`INVALID` runs (or missing references / `< 3` seeds) receive `INSUFFICIENT_EVIDENCE`.

See **[docs/RESULTS.md](docs/RESULTS.md)** for the verdict decision table, full classical baselines, ideal vs. noisy VQE tables, QEE routing examples, and Key Scientific Findings, and **[docs/h2_curve.png](docs/h2_curve.png)** for the H2 dissociation scan.

---

## Limitations

1. **Minimal Basis & Closed-Shell Pipeline Scope:** All quantum calculations use the minimal `STO-3G` basis (lacking polarization and diffuse functions). The main pipeline (`qmed/storage.py`) supports neutral closed-shell singlets over elements `H..Ne` only and rejects charged ions, open-shell/radical species, and heavier elements (even though `qmed/classical.py` contains low-level `ROHF` support).
2. **Heuristic Simulator Thresholds & Constant Confidence:** `MAX_SIMULATED_QUBITS = 12`, `MAX_CIRCUIT_DEPTH = 5000`, and `MAX_HYBRID_FULL_QUBITS = 24` are heuristics for local statevector simulation, not hardware limits. QEE confidence scores (`0.80-0.95`) are fixed per-branch constants, not calibrated probabilities or distance-to-threshold metrics.
3. **Noisy Simulation Trajectory Cap & No Error Mitigation:** `qmed/vqe_runner.py` runs noisy VQE via `AerEstimator(approximation=True)` with `method="statevector"` and caps internal trajectories at `256` (`< 6` qubits) or `64` (`>= 6` qubits) regardless of higher requested shot counts. No error mitigation (ZNE, PEC, or symmetry post-selection) is applied.
4. **Advantage Verdict & Active-Space Capping:** The verdict is purely rule-based (no wall-clock runtime comparison). Only `NO_DEMONSTRATED_ADVANTAGE` and `INSUFFICIENT_EVIDENCE` are reachable in this prototype; `POTENTIAL_ADVANTAGE` and `DEMONSTRATED_ADVANTAGE` remain in `AdvantageVerdict` solely as reserved labels for future scale. Custom SMILES and batch simulations cap active spaces to `(4e, 4o)` via `min(requested, available)`.
5. **Static / Approximate Geometries:** Preset benchmarks use fixed geometries from `data/benchmarks.json`, and custom/batch SMILES use approximate RDKit `ETKDGv3` + `MMFF94` force-field coordinates rather than quantum geometry optimization.

---

## Repository Layout

```text
q-med/
  app.py
  pytest.ini
  requirements.txt
  LICENSE
  README.md
  .gitignore
  .streamlit/
    config.toml
  .github/
    workflows/
      ci.yml
  qmed/
    __init__.py
    active_space.py
    batch.py
    benchmark.py
    classical.py
    config.py
    molecules.py
    qee.py
    storage.py
    vqe_runner.py
  data/
    benchmarks.json
    fda_analgesics_library.csv
    quantum_hydrides_set.csv
    sample_batch_10.csv
  docs/
    RESULTS.md
    h2_curve.png
  notebooks/
    h2_curve.ipynb
  tests/
    test_batch.py
    test_benchmark.py
    test_classical.py
    test_molecules.py
    test_qee.py
    test_storage.py
    test_ui_and_docs.py
    test_vqe_runner.py
```

---

## License

MIT License. See [LICENSE](LICENSE).
