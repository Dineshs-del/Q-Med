# Bond-Dissociation Scans: Why Stretched Geometries Matter

## Why Equilibrium Molecules Are Misleading

Near equilibrium bond lengths, most small closed-shell molecules (such as H2 at 0.735 A, LiH at 1.595 A, and H2O at 0.9572 A) are dominated by a single Slater determinant. In that regime:

- Restricted Hartree-Fock (RHF) gives a qualitatively reasonable starting wavefunction, missing mainly dynamic electron correlation (typically tens of mHa in STO-3G).
- Single-reference classical coupled-cluster theory, especially CCSD(T), recovers almost all of the remaining correlation energy and is often within or near the 1.6 mHa (1 kcal/mol) chemical-accuracy threshold.

Benchmarking only at equilibrium therefore hides the physical regime where standard single-reference classical methods fail.

## What Happens When Covalent Bonds Stretch

As a covalent bond is stretched toward dissociation, bonding and antibonding orbitals become nearly degenerate. The true electronic ground state becomes a superposition of multiple important electron configurations (**static** or **multireference correlation**):

- **Restricted Hartree-Fock (RHF) fails qualitatively**: forcing paired electrons into a single determinant introduces spurious ionic terms at large bond lengths. The **HF-to-FCI correlation gap** grows from ~20-50 mHa near equilibrium to well over 150-300 mHa at stretched geometries — two orders of magnitude larger than the 1.6 mHa chemical-accuracy target.
- **CCSD(T) degrades on strongly multireference stretches**: for 2-electron active spaces (H2 and frozen-core LiH), CCSD is exact within the active space and the perturbative triples correction (T) is identically zero by Pauli exclusion. For multi-bond dissociation such as the **symmetric O-H stretch of H2O** (simultaneously breaking two O-H bonds in an 8-electron valence space), single-reference RHF-based CCSD(T) loses accuracy at large bond lengths and can even overshoot or fail to converge because the perturbative triples correction assumes the RHF reference is a good zeroth-order state.
- **Exact FCI / CASCI remains exact, but scales exponentially**: PySCF FCI/CASCI handles H2, LiH, and H2O effortlessly because their STO-3G active spaces have only 2 to 6 spatial orbitals. However, exact diagonalization scales combinatorially with active-space size and becomes intractable classically once an active space reaches roughly 18-24+ strongly correlated orbitals.

## Why Stretched Geometries Show Where Quantum Methods Could Matter

Stretched bonds, transition states, and open-shell metal centers are the chemical regimes where single-reference classical approximations (HF and perturbative CCSD(T)) break down. Because quantum states can represent superpositions of many electronic configurations compactly on qubits, multireference bond-breaking problems are a primary scientific motivation for quantum chemistry algorithms (such as VQE with expressive unitary ansatze or future fault-tolerant phase estimation) once systems outgrow classical exact solvers.

## Scope and Honest Limitations in Q-Med

- The three scans implemented in Q-Med (`H2`, `LiH`, and symmetric `H2O` O-H stretch at 104.52 deg) use the minimal **STO-3G** basis and small active spaces that PySCF solves exactly in milliseconds. They **do not** demonstrate quantum advantage; they serve as transparent, reproducible diagnostics showing how the HF-to-FCI correlation gap and CCSD(T) error evolve as bonds stretch.
- By default, `run_bond_dissociation_scan` computes only the classical PySCF references (HF, FCI/CASCI, CCSD, and CCSD(T)) across the bond-length grid and saves the results to `data/scans/{molecule}_scan.json`.
- VQE is **not** run across every point by default. Users can optionally select individual bond lengths (`vqe_bond_lengths=[...]` in Python or the multiselect in Streamlit Tab 5) to overlay ideal UCCSD VQE against the matched FCI/CASCI reference at specific geometries.
