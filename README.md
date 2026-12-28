# BFEE-Docking

Author: Haohao Fu (fhh2626@nankai.edu.cn, fhh2626@gmail.com)

## Introduction

BFEE-Docking is an open-source companion platform to BFEE3 for automated structure-based drug discovery workflows. It integrates virtual screening, flexible redocking, MD preparation, MM-GBSA calculations, and BFEE3-based absolute binding free-energy calculations into a single graphical workflow.

Starting from a protein structure in PDB or PDBx/mmCIF format and a ligand database in SMI/SDF/MOL2 format, BFEE-Docking can automate many routine preparation steps, including protein cleaning, pH-dependent protonation-state assignment, ligand preprocessing, binding-site definition, docking/redocking, file-format conversion, and preparation of downstream MD or free-energy calculation files.

BFEE-Docking also interfaces with PyMOL, allowing users to visualize binding pockets, docking boxes, docked ligand conformations, and flexible residues during the workflow.

Main features:
- Automated protein and ligand preprocessing
- pH-dependent protonation-state handling
- Binding-site definition by blind docking, pocket prediction, co-crystallized ligand, or manual input
- Rigid docking and flexible redocking
- Support for BFEE-Docking-Backend (PyDock Torch), DSDP, smina, AutoDock Vina, QVina2, QVinaW and GNINA
- PyMOL-based visualization of intermediate results
- Preparation of MD-ready files for OpenMM simulations
- Support for MM-GBSA calculations
- Connection to BFEE3 for absolute binding free-energy calculations

## Citation

If you use BFEE-Docking in your research, please cite the following article.

Sun, X., Li, Z., Shao, X., Cai, W., Li, Z., and Fu, H. “BFEE-Docking: A User-Friendly and Customizable End-to-End Tool from High-Throughput Virtual Screening to Binding Free-Energy Calculations.” *Journal of Chemical Theory and Computation* **2026**, *22*, 6976–6985. [doi:10.1021/acs.jctc.6c00830](https://doi.org/10.1021/acs.jctc.6c00830).

## License

- Main code: GPL-3.0 or later

This distribution bundles third-party components. Each component remains under its own license. They are distributed as separate works by mere aggregation and are not relicensed by this project.

The bundled third-party programs, except the MIT-licensed pocketeer, are used as independent executables and are invoked via the command line. They are not linked into the main program, and no third-party source code is incorporated into the main codebase.

All third-party license texts are included in the `licenses/` folder.

Bundled third-party components:
- OpenBabel 3.1.1 (binary): GPL-2.0
- smina 2020.12.10 (binary): Apache-2.0
- AutoDock Vina 1.2.7 (binary): Apache-2.0
- QuickVina-W/2 (binary): Apache-2.0
- DSDP-redocking (source code): Apache-2.0
- pocketeer (source code): MIT

Their source code corresponding to the bundled version:
- OpenBabel 3.1.1: https://github.com/openbabel/openbabel/releases/tag/openbabel-3-1-1
- smina 2020.12.10: https://github.com/jaimergp/smina/releases/tag/2020.12.10
- AutoDock Vina 1.2.7: https://github.com/ccsb-scripps/AutoDock-Vina/releases/tag/v1.2.7
- QuickVina-W/2 and classic AutoDock Vina 1.1.2: https://github.com/QVina/qvina/tree/f4bb3b1073a0d50bb2f1fdd14d38594f937602ee
- DSDP-redocking: https://github.com/PKUGaoGroup/DSDP
- pocketeer: https://github.com/cch1999/pocketeer

## Installation and Usage

BFEE-Docking requires Python 3.11 or later.

```bash
pip install bfee-docking
```

### Protein structure input

- **From PDB ID** downloads PDBx/mmCIF from RCSB. Both four-character IDs (e.g., `1BBZ`) and extended IDs (e.g., `pdb_00001bbz`) are accepted.
- **From File** accepts PDB (`.pdb`) and PDBx/mmCIF (`.cif`, `.mmcif`, optionally compressed with gzip).

The receptor preparation workflow converts mmCIF coordinates to PDB internally and leaves local source files unchanged. For structures with multiple models, it uses the first model. Enter the source chain IDs in **Chains**, or leave it empty to use all chains. For mmCIF, the source IDs are the author IDs when available, otherwise the label IDs for unknown chains. The completion message lists any chain IDs mapped to single characters. Use those mapped IDs in the docking and flexible residue controls. Structures that cannot fit the downstream PDB format, such as models with more than 62 named chains or 99,999 atoms, must be reduced to a smaller receptor before import.

Extended chemical component IDs for non-polymer ligands (e.g., `A1IPJ`) are mapped to unique three-character names in the PDB working copy. The ligand selector keeps the original IDs, and the completion message lists the aliases.

### Local PyDock Torch backend

At startup, the GUI selects **BFEE-Docking-Backend** if it detects both `pydock` and `torch` in its Python environment. Otherwise it selects **smina** with Vina scoring, exhaustiveness 32 and the backend-only controls disabled. You can still select **BFEE-Docking-Backend** manually for server jobs. To use it locally, install the backend checkout into the same Python environment as the GUI and restart the GUI. If both projects are in sibling directories, run this from the BFEE-Docking directory:

```bash
python -m pip install -e ../BFEE-Docking-Backend
```

Under **BFEE-Docking Backend Options**, **Compute Device** defaults to CPU and configures PyTorch using joblib’s available CPU count, preferring physical cores when that count is available and accounting for CPU affinity and quota limits. GPU uses the compatible CUDA device with the most total VRAM, and requires a CUDA-enabled PyTorch build in the GUI environment. A GPU request never falls back to CPU. The worker records the actual device in the docking log. The GUI starts with **PSO + BFGS**. Monte Carlo locks the local optimizer to BFGS. Switching to PSO keeps the current local optimizer if compatible; choose **None** to skip final refinement. A gradient-free search scorer disables local optimization and preserves the global optimizer if it can run alone, otherwise the GUI falls back to PSO. Returning to a compatible scorer restores choices changed only by this fallback. Leave **Flexible Residues** blank for rigid docking, or enter residues such as `A:45,A:82`. The other engines remain available in the dropdown. The experimental backend is installed separately from the GUI package.

Switching engines or global optimizers resets the search inputs to the selected preset. In the GUI, PyDock PSO starts with **Exhaustiveness: 640**, **Search Steps: 3000**, and **Sub-swarms: 16**. Monte Carlo starts with **32** and **24**. Other engines start with **32**, except DSDP, which starts with **384**. For PyDock, the selected optimizer's `supported_search_parameters` declaration controls which of **Exhaustiveness**, **Sub-swarms**, and **Search Steps** can be edited. Disabled fields are omitted from local and server jobs, so the backend uses its defaults. On backends with the capability API, optimizers without a declaration do not expose any of these fields. Older backend versions retain the legacy controls. PyDock may use fewer groups than requested depending on the search budget.

The GUI discovers scorers and both global and local optimizers from the installed PyDock registries in a background process. Both scoring menus use the same scorer list. Entry-point names with multiple providers are excluded unless the backend resolves them to a built-in. Global optimizer plugins expose `uses_local_optimizer` through the PyDock interface. A plugin can also declare `requires_gradients` (default `False`), `allowed_local_optimizers` (a list or tuple of local optimizer names, or `None` for all), and `default_local_optimizer` (default `bfgs`) on its optimizer instance. The GUI checks these declarations in a child process. The backend currently requires a differentiable search scorer for any local optimizer. A choice of **None** is available only for global optimizers that do not use a local optimizer during search.

The optional **Rescoring** checkbox below **Search Steps** enables a separate **Rescoring Function** for final pose scoring and ranking. It is off by default. Search and refinement still use **Scoring Function**, so a gradient-free plugin can rescore a Monte Carlo/BFGS search. The same setting is saved in server jobs; install the chosen plugin wherever the job runs. Results show the final scores and their units. Server jobs with rescoring use package format v3 and require a rescoring-aware GUI for import. With rescoring off, jobs still use v2.

The GUI launches a BFEE-Docking worker subprocess that uses PyDock's Python API for one search per ligand. Each run saves a copy of its receptor and publishes each ligand's poses and log in a separate folder under `result/pydock-run-*/`. Unlike the backend CLI's smina-style `--out_flex`, the worker writes matching ligand and flexible poses while preserving original atom names, chain IDs, and residue insertion codes.

**Export to MD Prepper** reads the selected PyDock flexible pose through `read_flexible_pose` and uses those exact identities to update receptor coordinates without guessing atom names. Existing smina exports still use the legacy matching method. PyDock's docking log retains the smina affinity and RMSD table, while the Results page reads the higher-precision scores from the ligand pose file.

To run BFEE-Docking-Backend on a server instead, choose the search settings and target **Compute Device**, then click **Generate Server Inputs**. Copy the entire `result/pydock_job-*/` folder to the server. Activate a Python environment with BFEE-Docking-Backend, PyTorch, joblib and any chosen plugins, then run `sh run_pydock.sh` inside the folder. GPU jobs require a working CUDA PyTorch build on the **server**. The worker is bundled with the job; the GUI is not required there. Each ligand has a log in `results/`. To rerun, move the old `results/` directory aside first.

Copy the whole job folder back, select **BFEE-Docking-Backend** and click **Import Server Results**. Select the folder containing `index.csv`, not the `results/` subfolder. Import matches the current protein and ligand inputs to their packaged copies and verifies the `.done` receipts against the configuration, index, and pose files. Keep the complete package together and copy it without text or line-ending conversion. Packages generated by the earlier experimental runner with empty `.done` files must be regenerated and rerun. Completed poses can be previewed, redocked or exported like local results. Flexible-pose preview and MD export use the backend's `read_flexible_pose` API on the GUI machine.

Other local engines also save a receptor snapshot and per-ligand outputs under `result/<engine>-run-*/`. DSDP and gnina create a new `result/dsdp_job-*/` or `result/gnina_job-*/` folder for each submission. Import the returned folder for the intended run. Include all poses, logs and any required flexible-residue files.

After **Process Protein** succeeds, MD Prepper records the receptor, flexible pose, prepared protein and `fixed_files/protein_final.pqr` charge data. Rerun **Process Protein** before **Generate PSF** if any of these files change or if an older source record lacks the charge data. Externally prepared proteins without a source record remain usable. Verify that they match the exported pose before building the system.

When generating a new system, BFEE-Docking archives any existing `state.xml`, `state_box.json` or `trajectory.dcd` in `previous-state-*/` together with the previous system files. Run equilibration for the new system before starting enhanced sampling or MM-GBSA analysis.

### Ligand preparation for MD

BFEE-Docking uses the CGenFF 5.0 data bundled with [AutoCGENFF](https://github.com/fhh2626/AutoCGENFF) 20261123.1 or later. No force-field directory setup is needed.

After exporting a docking pose, click **Process Ligand**. BFEE-Docking prepares the ligand PDB and MOL2, runs AutoCGENFF locally, and fills **Ligand str File** with the absolute path to `md_prepper/fixed_files/ligand.str`. Review the assigned parameters before running simulations. You can edit the path or browse to a custom CHARMM `.str` or `.top` file. Generate PSF uses the file currently selected in the input box. A GROMACS `.top` file is not a CHARMM topology and cannot be used there.

### Optional tools for docking and simulation

For servers running GPU-based docking, unzip `third_party/DSDP_redocking.zip` and enter the DSDP folder. Then type:

```bash
make
```

For servers running MD simulations:

```bash
pip install parmed mdanalysis
pip install "openmm[cuda13]>=8.5"
```
