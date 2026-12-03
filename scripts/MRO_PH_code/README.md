# MRO-PH

Persistent-homology (PH) descriptors of medium-range order for 3D periodic structures, as used in this work. The four scripts run in sequence, and each reads the output of the previous step.

## Requirements

Python ≥ 3.9 with NumPy, pandas, ASE and GUDHI. openpyxl is needed only for `--make_excel`, and scikit-learn only for `--compute_mi`.

```bash
pip install numpy pandas ase gudhi openpyxl
```

Tested with Python 3.13, NumPy 2.5, pandas 3.0, GUDHI 3.13 and ASE 3.30.

## Input

- `structures/`: 3D periodic structure files (`.vasp`, `.cif`, POSCAR/CONTCAR or `.xyz`).
- `sorted_energies_ALL.csv`: columns `name` and `energy`, one row per structure, where `name` is the structure file name. Only the energy ranking is used.

## Usage

```bash
# 1. Weighted alpha persistence diagrams (H1, H2) for each element-pair channel
python MRO_PH_step1.py --in_dir structures --out_dir step1_out --lattice_search_range 1 --force_pbc

# 2. Vectorization: persistence images, Betti and APF curves, summary and hierarchy statistics
python MRO_PH_step2.py --step1_root step1_out --out_root step2/step2_output --include_hierarchy

# 3. Selection of 150 features using the 500 lowest-energy structures
python MRO_PH_step3.py --sorted_energy_csv sorted_energies_ALL.csv --outdir step3_global_sortedE500 --global_corr_prune

# 4. Export of the selected features for all structures
python MRO_PH_step4.py --make_excel
```

All other parameters are the script defaults (see `python <script> --help`), including R_target = 6 Å and δ = 1 Å in Step 1.

## Output

`step4_extract_150/global150_all_structures.csv` (and `.xlsx`): one row per structure with `material_id`, `cif_file` and the 150 selected features. Feature names and selection statistics are written to `step3_global_sortedE500/`.
