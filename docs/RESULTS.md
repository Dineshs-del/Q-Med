# Q-Med Benchmark Results & Scientific Findings

All energies below come from live PySCF (HF, FCI/CASCI) and Qiskit Aer (ideal and noisy VQE) runs in the minimal `STO-3G` basis set.

---

## 1. Classical PySCF Baselines (STO-3G)

| Molecule | Geometry | Regime / Active Space | Spatial Orbitals | HF Energy (Ha) | Exact FCI / CASCI Energy (Ha) | Correlation Energy E_corr (mHa) | Active-Space Truncation Error (mHa) | PySCF Runtime (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H2` | R = 0.735 Å | All-Electron / Frozen-Core `(2e, 2o)` | 2 | `-1.11699900` | `-1.13730604` | `-20.3070` | `0.0000` | `0.04` |
| `LiH` | R = 1.595 Å | All-Electron `(4e, 6o)` | 6 | `-7.86202386` | `-7.88240193` | `-20.3781` | — | `0.05` |
| `LiH` | R = 1.595 Å | Frozen-Core `(2e, 5o)` (Li 1s2 frozen) | 5 | `-7.86202386` | `-7.88217451` | `-20.1506` | `+0.2274` (vs. all-elec) | `0.03` |
| `H2O` | r_OH = 0.9572 Å, 104.52° | All-Electron `(10e, 7o)` | 7 | `-74.96292818` | `-75.01298039` | `-50.0522` | — | `0.06` |
| `H2O` | r_OH = 0.9572 Å, 104.52° | Full Frozen-Core `(8e, 6o)` (O 1s2 frozen) | 6 | `-74.96292818` | `-75.01232538` | `-49.3972` | `0.0000` (valence ref) | `0.04` |
| `H2O` | r_OH = 0.9572 Å, 104.52° | Reduced `HYBRID` `(4e, 4o)` (MOs #3..#6) | 4 | `-74.96292818` | `-74.97034075` | `-7.4126` | `+41.9846` (vs. 8e, 6o) | `0.03` |

---

## 2. Multi-Seed Ideal vs. Noisy VQE Benchmark Results (Seeds: 42, 43, 44, 45, 46)

Note on noisy simulation settings: `qmed/vqe_runner.py` constructs `AerEstimator(approximation=True)` with `method="statevector"` and caps the underlying backend trajectories to `min(requested_shots, 256)` for `< 6` qubits and `min(requested_shots, 64)` for `>= 6` qubits. The shot values shown below are the requested settings passed to `run_multi_seed_benchmark()`.

| Molecule | Active Space | Mapping (Qubits) | Ansatz (Params) | Depth / Gates | Simulation Mode (Optimizer) | Matched FCI / CASCI (Ha) | Mean VQE Energy (Ha) | Abs. Mean Error (mHa) | Seed Std ±σ (mHa) | AS Truncation Error (mHa) | Reliability | Advantage Verdict | Mean Runtime / Seed (s) |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H2` | `(2e, 2o)` | Parity 2Q-red (`2q`) | `UCCSD` (`3`) | `15 / 21` | `ideal` (`SLSQP`) | `-1.137306` | `-1.137306` | `0.0001` | `0.0001` | `0.00` | `HIGH` | `NO_DEMONSTRATED_ADVANTAGE` | `0.14` |
| `H2` | `(2e, 2o)` | Parity 2Q-red (`2q`) | `UCCSD` (`3`) | `15 / 21` | `depolarizing_readout` (`COBYLA`, 1024 req. shots) | `-1.137306` | `-1.102773` | `34.5332` | `0.0004` | `0.00` | `LOW` | `NO_DEMONSTRATED_ADVANTAGE` | `2.09` |
| `H2` | `(2e, 2o)` | Parity 2Q-red (`2q`) | `UCCSD` (`3`) | `15 / 21` | `fake_generic_v2_2q` (`COBYLA`, 1024 req. shots) | `-1.137306` | `-1.120008` | `17.2982` | `6.1865` | `0.00` | `LOW` | `NO_DEMONSTRATED_ADVANTAGE` | `1.80` |
| `LiH` | `(2e, 5o)` | Parity 2Q-red (`8q`) | `UCCSD` (`24`) | `1771 / 3256` | `ideal` (`SLSQP`) | `-7.882175` | `-7.882174` | `0.0006` | `0.0002` | `0.00` | `HIGH` | `NO_DEMONSTRATED_ADVANTAGE` | `49.05` |
| `LiH` | `(2e, 5o)` | Parity 2Q-red (`8q`) | `UCCSD` (`24`) | `1771 / 3256` | `depolarizing_readout` (`COBYLA`, 512 req. shots) | `-7.882175` | `-5.906403` | `1975.7717` | `10.8173` | `0.00` | `UNRELIABLE` | `INSUFFICIENT_EVIDENCE` | `11.32` |
| `H2O` | `(4e, 4o)` Option A | Jordan-Wigner (`8q`) | `UCCSD` (`26`) | `2005 / 3428` | `ideal` (`SLSQP`) | `-74.970341` | `-74.970311` | `0.0301` | `0.0116` | `+41.98` | `MEDIUM` (capped) | `NO_DEMONSTRATED_ADVANTAGE` | `33.10` |
| `H2O` | `(4e, 4o)` Option A | Jordan-Wigner (`8q`) | `UCCSD` (`26`) | `2005 / 3428` | `depolarizing_readout` (`COBYLA`, 256 req. shots) | `-74.970341` | `-73.180808` | `1789.5326` | `25.4987` | `+41.98` | `UNRELIABLE` | `INSUFFICIENT_EVIDENCE` | `6.23` |
| `H2O` | `(8e, 6o)` Option B | Parity 2Q-red (`10q`) | `EfficientSU2(reps=1)` (`40`) | `11 / 90` | `ideal` (`COBYLA`, seeds `42..44`, 120 evals) | `-75.012325` | `-74.973517` | `38.8087` | `8.8912` | `0.00` | `LOW` (ansatz demo) | `NO_DEMONSTRATED_ADVANTAGE` | `0.81` |

---

## 3. Quantum-Advantage Verdict Decision Rule

The advantage verdict in `qmed/benchmark.py` (`AdvantageVerdict` and `classify_advantage_verdict`) does **not** compare wall-clock runtimes between PySCF and statevector VQE. Classical statevector simulation of a quantum circuit scales exponentially with qubit count, so comparing simulator wall-clock time to PySCF is meaningless; runtime columns in the tables above are recorded strictly for execution profiling.

| Exact Classical FCI/CASCI Available | Reliability Label | Seeds Evaluated | Assigned Verdict | Reachable in Prototype? | Rationale |
| :---: | :--- | :---: | :--- | :---: | :--- |
| Yes | `HIGH`, `MEDIUM`, or `LOW` | `>= 3` | `NO_DEMONSTRATED_ADVANTAGE` | Yes | Exact classical FCI/CASCI solved the matched active space and VQE produced a valid reliability rating. |
| Yes | `UNRELIABLE` or `INVALID` | Any | `INSUFFICIENT_EVIDENCE` | Yes | Unreliable (`> 50 mHa` error or unconverged) or variationally invalid VQE output cannot support an advantage claim; identical reliability labels receive identical verdicts. |
| No | Any | Any | `INSUFFICIENT_EVIDENCE` | Yes | Matched exact classical reference was unavailable, so no verified benchmark comparison exists in this prototype. |
| Any | Any | `< 3` | `INSUFFICIENT_EVIDENCE` | Yes | Fewer than `MIN_SEEDS_FOR_VERDICT` (`3`) random seeds is insufficient for multi-seed verdict assignment. |
| — | — | — | `POTENTIAL_ADVANTAGE` | **No** (reserved) | Retained in `AdvantageVerdict` enum for future scale beyond classical exact diagonalization; intentionally unreachable in this prototype. |
| — | — | — | `DEMONSTRATED_ADVANTAGE` | **No** (reserved) | Retained in `AdvantageVerdict` enum for future real quantum hardware outperforming classical solvers; intentionally unreachable in this prototype. |

---

## 4. Quantum Eligibility Engine (QEE v1) Routing Table

Thresholds (`MAX_SIMULATED_QUBITS = 12`, `MAX_CIRCUIT_DEPTH = 5000`, `MAX_HYBRID_FULL_QUBITS = 24`) describe what is practical for classical statevector simulation in this prototype, not real quantum hardware capability.

| Molecule | Input / SMILES | Formula (MW) | Frozen-Core Space | Mapped Qubits | UCCSD Params | Est. Circuit Depth | QEE v1 Decision | Primary Routing Reason |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Helium | `[He]` | He (`4.00`) | `(2e, 1o)` | `2` | `0` | `0` | `CLASSICAL_ONLY` | All STO-3G orbitals doubly occupied (`0` virtual orbitals, `0` excitations); HF is exact. |
| Hydrogen | `H2` / `[H][H]` | H2 (`2.02`) | `(2e, 2o)` | `2` | `3` | `15` | `SIMULATED_QUANTUM` | `2 <= 12` qubits and depth `15 <= 5000` fit within full active-space simulator limits. |
| Lithium Hydride | `LiH` / `[LiH]` | HLi (`7.95`) | `(2e, 5o)` | `8` | `24` | `1,771` | `SIMULATED_QUANTUM` | `8 <= 12` qubits and depth `1,771 <= 5000` fit within full frozen-core simulator limits. |
| Water | `H2O` / `O` | H2O (`18.02`) | `(8e, 6o)` | `12` | `92` | `10,388` | `HYBRID` | Fits in `12 <= 12` qubits, but UCCSD depth `10,388 > MAX_CIRCUIT_DEPTH (5000)`; reduces to `(4e, 4o)` (`8q`, depth `2,005`). |
| Ammonia | `N` | H3N (`17.03`) | `(8e, 7o)` | `14` | `204` | `29,820` | `HYBRID` | Full frozen-core qubits (`14`) exceed `12` but are `<= MAX_HYBRID_FULL_QUBITS (24)`; reduces to `(4e, 4o)`. |
| Aspirin | `CC(=O)OC1=CC=CC=C1C(=O)O` | C9H8O4 (`180.16`) | `(68e, 60o)` | `120` | `1,147,874` | `1,582,156,680` | `DEFERRED` | Exceeds `MAX_SIMULATED_QUBITS (12)` and `MAX_HYBRID_FULL_QUBITS (24)`; truncating 68 valence electrons to `<= 12` qubits discards >90% of the valence shell. |

---

## 5. H2 Potential Energy Surface

![H2 Potential Energy Surface](h2_curve.png)

---

## 6. Key Scientific Findings

1. **2-Electron Exactness of UCCSD (H2 and Frozen-Core LiH):**
   Because Unitary Coupled Cluster Singles and Doubles (UCCSD) includes all single and double fermionic excitations from the Hartree-Fock determinant, it spans the complete symmetry-allowed FCI space for any 2-active-electron system (`H2` in `(2e, 2o)` and frozen-core `LiH` in `(2e, 5o)`). Ideal VQE achieves sub-micro-Hartree agreement with FCI/CASCI (`0.0001 mHa` for `H2`; `0.0006 mHa` for `LiH`), which validates the Hamiltonian mapping and optimization pipeline rather than testing approximate ansatz expressibility.
2. **No Demonstrated Quantum Advantage at This Scale (`NO_DEMONSTRATED_ADVANTAGE`):**
   Across all benchmark configurations (`2` to `10` qubits), classical exact diagonalization (PySCF FCI/CASCI) solves the electronic ground state exactly in the matched active space. Because an exact classical reference is available and solved, every valid (`HIGH`, `MEDIUM`, or `LOW` reliability across `>= 3` seeds) VQE benchmark receives `NO_DEMONSTRATED_ADVANTAGE` — independent of wall-clock runtime, since comparing exponentially scaling statevector simulation against PySCF timing is meaningless. `POTENTIAL_ADVANTAGE` and `DEMONSTRATED_ADVANTAGE` remain in `AdvantageVerdict` strictly as reserved labels for future scale and are unreachable in this prototype.
3. **Severe Decoherence of Deep Unmitigated 8-Qubit UCCSD Circuits Under Noise:**
   While 2-qubit `H2` (depth `15`, `21` gates) survives noisy simulation with `17.30-34.53 mHa` error (`LOW` reliability, `NO_DEMONSTRATED_ADVANTAGE`), 8-qubit UCCSD circuits for `LiH (2e, 5o)` (depth `1,771`, `3,256` gates) and `H2O (4e, 4o)` (depth `2,005`, `3,428` gates) execute ~1,000 two-qubit CNOT gates. Under a 1% two-qubit depolarizing error rate (`p_2q = 0.01`), circuit fidelity decays as `(1 - 0.01)^1000 ~ 4.3e-5`, pushing the quantum state toward the maximally mixed state and producing energies `1.78 to 1.96 Ha` worse than classical Hartree-Fock (`NOISE_ABOVE_HF_WARNING`, `UNRELIABLE`). Because both noisy `LiH` and noisy `H2O` are classified as `UNRELIABLE`, both consistently receive `INSUFFICIENT_EVIDENCE`.
4. **Active-Space Truncation Error Dominates Subspace VQE Error in Water (Option A vs. Option B):**
   - **Option A (`HYBRID` `(4e, 4o)` UCCSD):** Selecting 4 frontier orbitals around the HOMO-LUMO gap of `H2O` reduces the circuit from 12 qubits (depth `10,388`) to 8 qubits (depth `2,005`). Ideal VQE converges to within `0.0301 mHa` of `CASCI(4e, 4o)`, but freezing the inner-valence orbitals omits `+41.9846 mHa` of correlation energy relative to full frozen-core `CASCI(8e, 6o)`. Q-Med tracks this gap as `active_space_error_mHa` and caps reliability at `MEDIUM`.
   - **Option B (`(8e, 6o)` `EfficientSU2(reps=1)` Ansatz-Limitation Demo):** Retaining the full `(8e, 6o)` valence space on 10 qubits (Parity 2Q-reduced) with a shallow hardware-efficient `EfficientSU2(reps=1)` circuit (depth `11`, `90` gates, `40` parameters) avoids gate-depth blowup, but lacks chemical excitation structure and plateaus `29.1-46.7 mHa` above `CASCI(8e, 6o)` (mean error `38.81 mHa`, `LOW` reliability).
