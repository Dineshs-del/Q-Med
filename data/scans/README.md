# Bond-Dissociation Scan Outputs (`data/scans/`)

This directory stores JSON outputs generated live by `qmed.benchmark.run_bond_dissociation_scan` (or via Tab 5, **Bond-Dissociation Scans**, in `app.py`).

Expected filenames:
- `h2_scan.json` — H2 (H-H bond stretch, 0.30 A to 2.50 A, STO-3G)
- `lih_scan.json` — LiH (Li-H bond stretch, 0.90 A to 3.50 A, STO-3G, frozen Li 1s core)
- `h2o_scan.json` — H2O (symmetric O-H stretch at 104.52 deg, 0.75 A to 2.50 A, STO-3G, frozen O 1s core)

Each file contains per-geometry PySCF Hartree-Fock (HF), exact FCI/CASCI, frozen-core CCSD, frozen-core CCSD(T), the HF-to-FCI correlation gap (in Ha and mHa), and optional single-point ideal UCCSD VQE results when explicitly requested.

To generate all three classical scan files from the command line:

```bash
python -c "from qmed.benchmark import run_bond_dissociation_scan; [run_bond_dissociation_scan(m) for m in ('H2', 'LiH', 'H2O')]"
```
