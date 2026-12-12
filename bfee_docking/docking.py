# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2025 Haohao Fu <fhh2626@nankai.edu.cn, fhh2626@gmail.com>

# Standard library imports
import collections.abc
import csv
from functools import cache
from importlib.metadata import entry_points
import importlib.util
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

# Third-party imports
import rdkit.Chem
import rdkit.Chem.AllChem
import rdkit.Chem.rdmolfiles
import rdkit.DataStructs
import rdkit.Chem.rdFingerprintGenerator
import rdkit.ML.Cluster.Butina

from . import flexible_pose, pydock_server, third_party_tools
from ._pydock_server_run import digest, worker_args
from .optimizer_policy import BACKEND_REGISTRY_PROBE, GUI_GLOBAL_CAPABILITIES
from .pymol_viewer import launch_pymol as _launch_pymol

DEFAULT_ENGINE = "pydock"
DEFAULT_SEARCH_STEPS = 24
PYDOCK_VINA_SCORERS = ('vina', 'vinardo', 'default')
# Fallback while backend discovery is pending or the optional backend is absent.
_backend_catalog = None
_BACKEND_FALLBACKS = {'global_optimizers': tuple(GUI_GLOBAL_CAPABILITIES), 'local_optimizers': ('bfgs',),
                      'scorers': PYDOCK_VINA_SCORERS}
DOCKING_ENGINES = (DEFAULT_ENGINE, "smina", "vina-new", "qvina2", "qvinaw", "vina-classic", "DSDP", "gnina")
SCORING_ENGINES = frozenset((DEFAULT_ENGINE, "smina", "vina-new", "gnina"))
FLEXIBLE_ENGINES = frozenset((DEFAULT_ENGINE, "smina", "gnina"))


@cache
def _backend_plugins(group):
    return collections.Counter(entry.name for entry in entry_points(group=f'pydock.{group}'))


def backend_options(group, builtins):
    """List built-ins and unambiguous plugins without loading Torch into Qt."""
    return (*builtins, *(name for name, count in sorted(_backend_plugins(group).items())
                         if count == 1 and name not in builtins))


def ambiguous_backend_plugins(group, builtins):
    return tuple(name for name, count in sorted(_backend_plugins(group).items())
                 if count > 1 and name not in builtins)


def _check_backend_choice(group, builtins, choice):
    if choice in ambiguous_backend_plugins(group, builtins):
        raise ValueError(f"Ambiguous PyDock {group} entry point {choice!r}: multiple installed providers.")
    if choice not in backend_options(group, builtins):
        raise ValueError(f"Unsupported PyDock {group} choice {choice!r}")


def set_backend_catalog(catalog):
    if not isinstance(catalog, dict) or catalog.keys() != _BACKEND_FALLBACKS.keys():
        return False
    for names in catalog.values():
        if (not isinstance(names, list) or not names
                or not all(isinstance(name, str) and name for name in names)):
            return False
    global _backend_catalog
    _backend_catalog = {group: tuple(dict.fromkeys(names)) for group, names in catalog.items()}
    return True


def pydock_registered_names(group):
    return (_backend_catalog if _backend_catalog is not None else _BACKEND_FALLBACKS)[group]


def has_backend_catalog():
    return _backend_catalog is not None


def _check_pydock_choice(group, choice):
    registered = pydock_registered_names(group)
    # Direct Python callers can use a new built-in before any Qt tab has loaded its catalog.
    if (not has_backend_catalog() and choice not in backend_options(group, registered)
            and importlib.util.find_spec('pydock') is not None):
        try:
            result = subprocess.run([sys.executable, '-c', BACKEND_REGISTRY_PROBE],
                                    capture_output=True, timeout=30, check=True,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            set_backend_catalog(json.loads(result.stdout))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass  # Keep the established unsupported/ambiguous selection diagnostic.
        registered = pydock_registered_names(group)
    _check_backend_choice(group, registered, choice)


def scoring_options(engine):
    if engine == DEFAULT_ENGINE:
        # PyDock's 'default' is the same potential as vina.
        return tuple(name for name in backend_options('scorers', pydock_registered_names('scorers'))
                     if name != 'default')
    return ('vina', 'vinardo') if engine in SCORING_ENGINES else ('vina',)


class Docking:
    """
    A class for performing molecular docking using AutoDock Vina-compatible engines.
    
    Supports PyDock Torch, smina, gnina, vina, qvina, and DSDP.
    
    Attributes:
        _protein_pdbqt: Path to the protein PDBQT file.
        _ligand_pdbqts: List of paths to ligand PDBQT files.
        _ligand_smiles: List of SMILES strings corresponding to ligand PDBQT files.
        _docking_range: Docking range containing center and size information.
        _exhaustiveness: Exhaustiveness of the global search.
        _num_modes: Maximum number of binding modes to generate.
        _scoring: Scoring function to use ('vina' or 'vinardo').
        _output_dir: Directory to save docking results.
        _energy_range: Maximum energy difference between best and worst binding mode.
        _docking_executable: Path to the docking engine executable.
        _docking_results: List of dictionaries containing docking results (populated after run_docking).
        _affinity_results: List of lists containing parsed affinity values for each ligand (populated after run_docking).
        _engine: Docking engine being used.
    """
    
    def __init__(
        self,
        protein_pdbqt: str | pathlib.Path,
        ligand_pdbqts: collections.abc.Sequence[str | pathlib.Path],
        ligand_smiles: collections.abc.Sequence[str],
        docking_range: collections.abc.Sequence | None,
        exhaustiveness: int | None = 32,
        num_modes: int = 10,
        scoring: str = "vina",
        output_dir: str | pathlib.Path = "docking_results",
        energy_range: float = 3.0,
        engine: str = DEFAULT_ENGINE,
        flexible_residues: str = "",
        cnn_scoring: str = "rescore",
        *, global_optimizer: str = "monte_carlo", local_optimizer: str | None = "bfgs",
        search_steps: int | None = DEFAULT_SEARCH_STEPS, device: str = 'cpu', niches: int | None = None,
        server_job: bool = False, rescoring: str | None = None,
        ligand_chemistry: collections.abc.Sequence[str | pathlib.Path | None] | None = None,
    ):
        """
        Initialize the Docking class.
        
        Args:
            protein_pdbqt: Path to the protein PDBQT file.
            ligand_pdbqts: List of paths to ligand PDBQT files.
            ligand_smiles: List of SMILES strings corresponding to ligand_pdbqts.
            docking_range: Docking range as [center, size] where:
                - center is a sequence of 3 floats [x, y, z]
                - size is a sequence of 3 floats [size_x, size_y, size_z]
            exhaustiveness: Exhaustiveness of the global search (default: 32). None lets PyDock choose.
            num_modes: Maximum number of binding modes to generate (default: 10).
            scoring: Scoring function to use, either 'vina' or 'vinardo' (default: 'vina').
            output_dir: Directory to save docking results (default: 'docking_results').
            energy_range: Maximum energy difference between best and worst binding mode (default: 3.0 kcal/mol).
            engine: A name from DOCKING_ENGINES.
                    - 'pydock' (default): Uses the locally installed PyDock Torch module.
                    - 'smina': Uses the bundled smina executable.
                    - 'vina-new': Uses bundled Vina with custom scoring support.
                    - 'gnina': Generates job package for server submission (supports CNN scoring).
                    - 'DSDP': Generates job package for server submission.
                    - others: Use system installed executables, forced to 'vina' scoring.
            flexible_residues: Flexible residues specification (e.g., "A:45,A:82,B:120").
                             Used by PyDock Torch, smina, and gnina. Empty string means no flexible residues.
            cnn_scoring: CNN scoring mode for gnina ('none', 'rescore', 'refinement', 'all').
                        Default is 'rescore'. Only used when engine is 'gnina'.
            global_optimizer, local_optimizer: PyDock optimizer identifiers. Direct API calls
                retain the Monte Carlo/BFGS defaults. Pass None to skip final refinement
                with a global optimizer that does not use a local optimizer during search.
            search_steps: Number of global search rounds (PyDock only, default: 24). None uses its default.
            device: 'cpu' or 'cuda' for PyDock. 'cuda' uses the compatible GPU with the most total memory.
            niches: Requested sub-swarms for a compatible PyDock optimizer. None uses its default.
            rescoring: Optional PyDock scorer for final pose scoring and ranking.
            ligand_chemistry: Optional per-ligand 3D SDF/MOL/MOL2/PDB sidecars preserving bond orders and stereo.
                None entries mean no sidecar. If omitted, existing sidecars next to the PDBQT files
                are detected using the ligand processor's .sdf naming convention.
        
        Raises:
            FileNotFoundError: If protein PDBQT file doesn't exist.
            ValueError: If ligand_pdbqts is empty, ligand_smiles length doesn't match, or docking_range format is invalid.
        """
        self._protein_pdbqt = pathlib.Path(protein_pdbqt)
        self._ligand_pdbqts = [pathlib.Path(ligand) for ligand in ligand_pdbqts]
        self._ligand_smiles = list(ligand_smiles)
        if ligand_chemistry is None:
            self._ligand_chemistry = [path.with_suffix('.sdf') if path.with_suffix('.sdf').is_file() else None
                                      for path in self._ligand_pdbqts]
        else:
            self._ligand_chemistry = [None if path is None else pathlib.Path(path) for path in ligand_chemistry]
        
        # Legacy result bundles omit the box. Import does not start a search.
        if docking_range is None:
            if not server_job or engine not in ('DSDP', 'gnina'):
                raise ValueError('A docking range is required for this job.')
        else:
            if len(docking_range) != 2:
                raise ValueError(f"docking_range must contain [center, size], got {len(docking_range)} elements")
            center, size = docking_range
            if len(center) != 3:
                raise ValueError(f"Center must have 3 coordinates (x, y, z), got {len(center)}")
            if len(size) != 3:
                raise ValueError(f"Size must have 3 values (size_x, size_y, size_z), got {len(size)}")
            if not all(math.isfinite(value) for value in (*center, *size)) or any(v <= 0 for v in size):
                raise ValueError('Docking box values must be finite and sizes must be positive.')
        self._docking_range = docking_range
        
        # Store docking parameters
        self._exhaustiveness = exhaustiveness
        self._num_modes = num_modes
        self._energy_range = energy_range
        
        # Validate engine
        if engine not in DOCKING_ENGINES:
            raise ValueError(f"engine must be one of {DOCKING_ENGINES}, got '{engine}'")
        self._engine = engine
        self._server_job = server_job
        if rescoring is not None:
            if engine != DEFAULT_ENGINE:
                raise ValueError('Rescoring is only supported with BFEE-Docking-Backend.')
            if not server_job:
                _check_pydock_choice('scorers', rescoring)
        self._rescoring = rescoring

        # Validate and store scoring function based on engine
        if engine == DEFAULT_ENGINE:
            if not server_job:  # Imported results can come from a server-only scoring plugin.
                _check_pydock_choice('scorers', scoring)
            self._scoring = scoring
        elif engine in SCORING_ENGINES:
            if scoring not in scoring_options(engine):
                raise ValueError(f"Unsupported scoring function {scoring!r} for {engine}")
            self._scoring = scoring
        else:
            self._scoring = "vina"

        if exhaustiveness is None and engine != DEFAULT_ENGINE:
            raise ValueError('exhaustiveness is required for this docking engine')
        if engine == DEFAULT_ENGINE and search_steps is not None and (type(search_steps) is not int or search_steps < 1):
            raise ValueError('search_steps must be a positive integer')
        if engine == DEFAULT_ENGINE:
            if device not in ('cpu', 'cuda'):
                raise ValueError("device must be 'cpu' or 'cuda'")
            _check_pydock_choice('global_optimizers', global_optimizer)
            if local_optimizer is None:
                caps = GUI_GLOBAL_CAPABILITIES.get(global_optimizer)
                if caps is not None and caps.requires_local_optimizer:
                    raise ValueError(f'Global optimizer {global_optimizer!r} requires a local optimizer.')
            else:
                _check_pydock_choice('local_optimizers', local_optimizer)
        if niches is not None:
            if engine != DEFAULT_ENGINE:
                raise ValueError('Sub-swarms is only supported with BFEE-Docking-Backend.')
            if type(niches) is not int or niches < 1:
                raise ValueError('niches must be a positive integer')
        self._device = device
        self._search_steps = search_steps
        self._niches = niches
        self._global_optimizer = global_optimizer
        self._local_optimizer = local_optimizer
        self._flexible_residues = flexible_residues if engine in FLEXIBLE_ENGINES else ""
        
        # Validate and store CNN scoring mode (only for gnina)
        valid_cnn_modes = ["none", "rescore", "refinement", "all"]
        if cnn_scoring not in valid_cnn_modes:
            raise ValueError(f"cnn_scoring must be one of {valid_cnn_modes}, got '{cnn_scoring}'")
        self._cnn_scoring = cnn_scoring if engine == "gnina" else "rescore"
        
        # Store output directory as absolute path
        self._output_dir = pathlib.Path(output_dir).resolve()
        
        if engine == DEFAULT_ENGINE:
            if not server_job and (importlib.util.find_spec("pydock") is None or importlib.util.find_spec("torch") is None):
                raise RuntimeError(
                    "PyDock Torch needs pydock-torch and PyTorch installed in this Python environment. "
                    "Install BFEE-Docking-Backend locally or choose another docking engine."
                )
            self._docking_executable = sys.executable
        elif engine in ("DSDP", "gnina"):
            self._docking_executable = engine
        else:
            self._docking_executable = third_party_tools.get_docking_executable(engine)
        
        # Validate inputs
        if not self._protein_pdbqt.exists():
            raise FileNotFoundError(f"Protein PDBQT file not found: {self._protein_pdbqt}")
        
        if not self._ligand_pdbqts:
            raise ValueError("Ligand PDBQT list cannot be empty")
        
        if len(self._ligand_smiles) != len(self._ligand_pdbqts):
            raise ValueError(f"Length of ligand_smiles ({len(self._ligand_smiles)}) must match ligand_pdbqts ({len(self._ligand_pdbqts)})")
        if len(self._ligand_chemistry) != len(self._ligand_pdbqts):
            raise ValueError(f"Length of ligand_chemistry ({len(self._ligand_chemistry)}) must match ligand_pdbqts ({len(self._ligand_pdbqts)})")
        
        for ligand in self._ligand_pdbqts:
            if not ligand.exists():
                raise FileNotFoundError(f"Ligand PDBQT file not found: {ligand}")
        for chemistry in self._ligand_chemistry:
            if chemistry is None:
                continue
            if chemistry.suffix.lower() not in ('.sdf', '.mol', '.mol2', '.pdb'):
                raise ValueError(f"Ligand chemistry file must be SDF, MOL, MOL2 or PDB: {chemistry}")
            if not chemistry.exists():
                raise FileNotFoundError(f"Ligand chemistry file not found: {chemistry}")
        
        # Initialize docking results storage
        self._docking_results = []
        
        # Initialize affinity results storage (list of lists, one per ligand)
        self._affinity_results = []
        
        # Cache for combined results
        self._combined_results = None
        self._clustered_combined_results = None
        
        # Track the last docking type (rigid or flexible)
        self._last_docking_type = None
    
    def cluster_results(self, similarity_threshold: float = 0.7) -> None:
        """
        Cluster results based on chemical structure clustering.
        
        Uses RDKit to generate Morgan fingerprints and performs Butina clustering
        based on Tanimoto similarity.
        
        Args:
            similarity_threshold: Tanimoto similarity threshold for clustering (default: 0.7).
                                 Must be in range (0, 1].
        
        Raises:
            ValueError: If similarity_threshold is not in range (0, 1].
        """
        # Validate similarity_threshold parameter
        if not (0 < similarity_threshold <= 1):
            raise ValueError(
                f"similarity_threshold must be in range (0, 1], got {similarity_threshold}"
            )
        
        if self._combined_results is None:
            return

        # Generate fingerprints for valid molecules
        mols = []
        valid_indices = []
        for idx, item in enumerate(self._combined_results):
            if not item.get('smiles'):
                continue
            mol = rdkit.Chem.MolFromSmiles(item['smiles'])
            if mol:
                mols.append(mol)
                valid_indices.append(idx)
        
        if not mols:
            self._clustered_combined_results = [item.copy() for item in self._combined_results]
            for item in self._clustered_combined_results:
                item['cluster'] = 0
            return

        try:
            # New RDKit API (fixes deprecation warning)
            gen = rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
            fps = [gen.GetFingerprint(x) for x in mols]
        except AttributeError:
            # Fallback for older RDKit versions
            fps = [rdkit.Chem.AllChem.GetMorganFingerprintAsBitVect(x, 2, 1024) for x in mols]
        
        # Calculate distance matrix (1 - similarity) for Butina clustering
        dists = []
        nfps = len(fps)
        
        for i in range(1, nfps):
            sims = rdkit.DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend([1 - x for x in sims])
            
        # Perform clustering
        cutoff = 1.0 - similarity_threshold
        clusters = rdkit.ML.Cluster.Butina.ClusterData(dists, nfps, cutoff, isDistData=True)
        
        # Initialize clustered results with original data
        clustered_results = [item.copy() for item in self._combined_results]
        
        # Default cluster is 0 (unclustered/invalid)
        for item in clustered_results:
            item['cluster'] = 0
        
        # Assign cluster IDs
        for cluster_rank, cluster_indices in enumerate(clusters):
            cluster_id = cluster_rank + 1
            for idx_in_fps in cluster_indices:
                original_idx = valid_indices[idx_in_fps]
                clustered_results[original_idx]['cluster'] = cluster_id
                
        self._clustered_combined_results = clustered_results

    def save_results_to_csv(self, file_path: str) -> None:
        """
        Save the clustered combined results to a CSV file.
        
        Args:
            file_path: Full path to the output CSV file.
        """
        # Use clustered results if available, otherwise fallback to combined results
        data = getattr(self, '_clustered_combined_results', None)
        if data is None:
            data = self._combined_results
            
        if not data:
            return
            
        # Collect all fields
        # Ensure 'cluster' is included if present
        fieldnames = list(data[0].keys())
        
        # Ensure directory exists
        pathlib.Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

    
    def run_docking(
        self, 
        progress_callback: collections.abc.Callable[[int, int], None] | None = None
    ) -> list[dict]:

        """
        Perform docking for all ligands using the selected local engine.
        
        Args:
            progress_callback (callable, optional): A callback function to report progress.
                The callback will be called with (current, total) where:
                - current (int): Current ligand index being processed
                - total (int): Total number of ligands
        
        Returns:
            A list of dictionaries containing docking results for each ligand.
            Each dictionary contains:
                - 'ligand': Path to the input ligand
                - 'output': Path to the output file
                - 'log': Path to the log file
                - 'return_code': Return code from Vina
                - 'success': Boolean indicating if docking succeeded
        
        Raises:
            FileNotFoundError: If Vina executable is not found (checked in __init__).
        """
        if self._server_job:
            raise ValueError('A server job is for packaging or import, not local execution.')
        # Reset both views before any operation that can fail.
        self._combined_results = None
        self._clustered_combined_results = None
        
        # Create output directory
        self._output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract center and size from docking_range
        center, size = self._docking_range
        
        results = []
        affinity_results = []
        total_ligands = len(self._ligand_pdbqts)
        run_dir = pathlib.Path(tempfile.mkdtemp(prefix=f'{self._engine}-run-', dir=self._output_dir))
        receptor = run_dir / self._protein_pdbqt.name
        shutil.copyfile(self._protein_pdbqt, receptor)

        # Run docking for each ligand
        for idx, ligand_pdbqt in enumerate(self._ligand_pdbqts):
            # Report progress
            if progress_callback:
                progress_callback(idx, total_ligands)
            
            if self._engine == DEFAULT_ENGINE:
                result = self._dock_with_pydock(
                    ligand_pdbqt, center, size, run_dir / f"ligand-{idx + 1:04d}",
                    self._energy_range, receptor, self._ligand_chemistry[idx],
                )
            else:
                ligand_dir = run_dir / f'ligand-{idx + 1:04d}'
                ligand_dir.mkdir()
                result = self._dock_single_ligand(
                    ligand_pdbqt, center, size, ligand_dir, self._energy_range, receptor,
                )
                result['receptor'] = receptor
            results.append(result)
            
            affinity_results.append(result['affinities'] if result['success'] else [])
        
        # Report completion
        if progress_callback:
            progress_callback(total_ligands, total_ligands)
        
        # Store results for later retrieval
        self._docking_results = results
        self._affinity_results = affinity_results
        result_types = {result['type'] for result in results if result['success']}
        self._last_docking_type = (
            "flexible" if "flexible" in result_types else "rigid" if result_types else None
        )

        # Update combined results cache
        self._update_combined_results()
        
        return results
    
    def _dock_single_ligand(
        self,
        ligand_pdbqt: pathlib.Path,
        center: collections.abc.Sequence[float],
        size: collections.abc.Sequence[float],
        output_dir: pathlib.Path,
        energy_range: float,
        receptor: pathlib.Path,
    ) -> dict:
        """
        Perform docking for a single ligand.
        
        Args:
            ligand_pdbqt: Path to the ligand PDBQT file.
            center: Center of the search space (x, y, z).
            size: Size of the search space (size_x, size_y, size_z).
            output_dir: Directory to save results.
            energy_range: Energy range parameter for the docking engine.
        
        Returns:
            Dictionary with docking results for this ligand.
        """
        # Prepare output filenames
        ligand_name = ligand_pdbqt.stem
        output_file = output_dir / f"{ligand_name}_out.pdbqt"
        log_file = output_dir / f"{ligand_name}_log.txt"
        
        # Construct docking command
        docking_cmd = [
            str(self._docking_executable),
            "--receptor", str(receptor),
            "--ligand", str(ligand_pdbqt),
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", str(size[0]),
            "--size_y", str(size[1]),
            "--size_z", str(size[2]),
            "--out", str(output_file),
            "--exhaustiveness", str(self._exhaustiveness),
            "--num_modes", str(self._num_modes),
            "--energy_range", str(energy_range)
        ]
        
        if self._engine in SCORING_ENGINES:
            docking_cmd.extend(["--scoring", self._scoring])
        
        # Determine docking type and flexible residue output file
        is_flexible = bool(self._flexible_residues)
        docking_type = "flexible" if is_flexible else "rigid"
        out_flex_file = None
        
        # Add flexible residues parameter for smina/gnina
        if is_flexible:
            docking_cmd.extend(["--flexres", self._flexible_residues])
            out_flex_file = output_dir / f"{ligand_name}_out_flex_res.pdbqt"
            docking_cmd.extend(["--out_flex", str(out_flex_file)])
        
        # Run docking
        try:
            result = subprocess.run(
                docking_cmd,
                capture_output=True,
                text=True,
                check=False,
                env=third_party_tools.get_docking_subprocess_env(self._docking_executable)
            )
            
            output_exists = output_file.exists() and output_file.stat().st_size > 0
            success = result.returncode == 0 and output_exists

            # Manually write a diagnostic log because some docking engines do
            # not support --log.  Keep stdout (which contains the affinity
            # table) and stderr (which contains parse/runtime errors).
            log_text = result.stdout or ""
            if result.stderr:
                if log_text and not log_text.endswith(("\n", "\r")):
                    log_text += "\n"
                log_text += "[stderr]\n" + result.stderr
            if result.returncode == 0 and not output_exists:
                if log_text and not log_text.endswith(("\n", "\r")):
                    log_text += "\n"
                log_text += (
                    "[BFEE-Docking] Docking returned success but did not create "
                    "a non-empty output PDBQT file.\n"
                )
            log_file.write_text(log_text)
            scores = []
            error = None
            if success:
                try:
                    # Some native smina builds only embed minimizedAffinity in the models.
                    if self._engine == 'smina' and not (result.stdout or '').strip():
                        scores = self._pydock_pose_affinities(output_file)
                    else:
                        scores = self._parse_affinity_from_log(log_file)
                    if not scores or len(scores) > self._num_modes:
                        raise ValueError(f'Invalid number of docking scores in {log_file.name}: {len(scores)}.')
                    self._validate_server_poses(output_file, len(scores))
                    if is_flexible:
                        self._validate_server_poses(out_flex_file, len(scores), flexible=True)
                except (OSError, ValueError) as exc:
                    success = False
                    error = str(exc)
                    with log_file.open('a') as stream:
                        stream.write(f'\n[BFEE-Docking] {error}\n')
            elif not result.returncode:
                error = 'Docking produced no non-empty output PDBQT file.'

            return {
                'ligand': ligand_pdbqt,
                'output': output_file if success else None,
                'affinities': scores if success else [],
                'error': error,
                'log': log_file,
                'return_code': result.returncode,
                'success': success,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'type': docking_type,
                'flexible_residue_output': out_flex_file
            }
        
        except Exception as e:
            return {
                'ligand': ligand_pdbqt,
                'output': None,
                'log': log_file,
                'return_code': -1,
                'success': False,
                'error': str(e),
                'type': docking_type,
                'flexible_residue_output': out_flex_file
            }
    
    def _pydock_settings(self, center, size, energy_range):
        settings = dict(docking_range=[[float(v) for v in vector] for vector in (center, size)],
                        flexible_residues=self._flexible_residues, scoring=self._scoring,
                        num_modes=self._num_modes, energy_range=energy_range, device=self._device,
                        global_optimizer=self._global_optimizer, local_optimizer=self._local_optimizer)
        for key in ('exhaustiveness', 'search_steps', 'niches', 'rescoring'):
            value = getattr(self, f'_{key}')
            if value is not None:
                settings[key] = value
        return settings

    def generate_pydock_job_package(self):
        if self._engine != DEFAULT_ENGINE:
            raise ValueError('Select BFEE-Docking-Backend to generate a PyDock job.')
        return pydock_server.generate(self)

    def load_pydock_results(self, directory):
        if self._engine != DEFAULT_ENGINE:
            raise ValueError('Select BFEE-Docking-Backend to import a PyDock job.')
        return pydock_server.load(self, directory)

    def _dock_with_pydock(self, ligand, center, size, output_dir, energy_range, receptor, chemistry=None):
        name = ligand.stem
        log_name = f"{name}_log.txt"
        flexible = bool(self._flexible_residues)
        result = {
            'ligand': ligand, 'receptor': receptor, 'output': None, 'log': None, 'return_code': -1,
            'success': False, 'type': 'flexible' if flexible else 'rigid',
            'flexible_residue_output': None, 'affinities': [], 'engine': DEFAULT_ENGINE,
        }
        try:
            # Publish each job as a complete folder, never individual files over an older run.
            with tempfile.TemporaryDirectory(prefix=".pydock-", dir=output_dir.parent) as temp:
                work = pathlib.Path(temp) / 'result'
                work.mkdir()
                poses = work / f"{name}_out.pdbqt"
                sides = work / f"{name}_out_flex_res.pdbqt"
                cmd = [self._docking_executable, '-m', 'bfee_docking._pydock_worker',
                       *worker_args(self._pydock_settings(center, size, energy_range), receptor, ligand, poses, sides,
                                    chemistry)]
                try:
                    process = subprocess.run(
                        cmd, capture_output=True, encoding="utf-8", errors="replace", check=False,
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    )
                    result.update(return_code=process.returncode, stdout=process.stdout, stderr=process.stderr)
                    if process.returncode != 0:
                        raise RuntimeError("PyDock Torch did not complete successfully.")
                    affinities = self._pydock_pose_affinities(poses)
                    if len(affinities) > self._num_modes:
                        raise ValueError("PyDock Torch returned more poses than requested.")
                    if flexible:
                        flexible_pose.validate_named_models(sides, len(affinities))
                except (OSError, ValueError, RuntimeError) as exc:
                    result['error'] = str(exc)
                    work = pathlib.Path(temp) / 'diagnostic'
                    work.mkdir()
                log_parts = [result.get('stdout', '').rstrip()]
                if result.get('stderr'):
                    log_parts.append("[stderr]\n" + result['stderr'].rstrip())
                if result.get('error'):
                    log_parts.append("[BFEE-Docking] " + result['error'])
                (work / log_name).write_text("\n".join(part for part in log_parts if part) + "\n", encoding="utf-8")
                work.rename(output_dir)
                result['log'] = output_dir / log_name
                if 'error' not in result:
                    result.update(success=True, output=output_dir / poses.name, affinities=affinities)
                    if flexible:
                        result['flexible_residue_output'] = output_dir / sides.name
        except OSError as exc:
            diagnostic = f"Could not publish PyDock result at {output_dir}: {exc}"
            result['error'] = '\n'.join(part for part in (result.get('error'), diagnostic) if part)
        return result

    def _pydock_pose_affinities(self, path):
        """Read one finite score per complete, sequential MODEL in a PyDock output."""
        if not path.is_file():
            raise ValueError(f"PyDock Torch did not write {path.name}.")
        affinities = []
        model = None
        atoms = []
        affinity = None
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith('MODEL '):
                    number = line[6:].strip()
                    if model is not None or number != str(len(affinities) + 1):
                        raise ValueError(f"Unexpected model number in {path.name}.")
                    model = number
                    atoms = []
                    affinity = None
                elif line.startswith('REMARK minimizedAffinity'):
                    fields = line.split()
                    if model is None or affinity is not None or len(fields) != 3:
                        raise ValueError(f"Unexpected affinity record in {path.name}.")
                    affinity = float(fields[2])
                elif line.startswith(('ATOM', 'HETATM')):
                    if model is None:
                        raise ValueError(f"Atom outside a MODEL in {path.name}.")
                    atoms.append(line)
                elif line.startswith('ENDMDL'):
                    if (model is None or affinity is None or not math.isfinite(affinity) or not atoms
                            or len(self._pdbqt_coordinates(atoms)) != len(atoms)):
                        raise ValueError(f"Incomplete or invalid MODEL in {path.name}.")
                    affinities.append(affinity)
                    model = None
        if model is not None or not affinities:
            raise ValueError(f"No complete PyDock Torch poses in {path.name}.")
        return affinities

    def _parse_affinity_from_log(self, log_file_path: str | pathlib.Path) -> list[float]:
        """
        Parse affinity values from a docking log file.
        
        Args:
            log_file_path: Path to the log file to parse.
        
        Returns:
            list[float]: List of affinity values (in kcal/mol).
        """
        try:
            with open(log_file_path, 'r') as f:
                lines = f.readlines()
            
            # Check for Vina/Smina format
            if self._is_vina_format(lines):
                return self._parse_vina_log(lines)
            
            # Check for DSDP format
            if self._is_dsdp_format(lines):
                return self._parse_dsdp_log(lines)
                
            return []
            
        except FileNotFoundError:
            return []
        except Exception as e:
            print(f"Warning: Failed to parse affinity from {log_file_path}: {e}")
            return []

    def _is_vina_format(self, lines: list[str]) -> bool:
        """Check if log lines match Vina/Smina format."""
        for line in lines:
            if 'mode' in line and 'affinity' in line:
                return True
        return False
        
    def _is_dsdp_format(self, lines: list[str]) -> bool:
        """Check if log lines match DSDP format."""
        # DSDP format: check first few non-empty lines
        count = 0
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            # Check if format is: filename.pdbqt float_value
            if len(parts) >= 2 and parts[0].endswith('.pdbqt'):
                try:
                    float(parts[1])
                    return True
                except ValueError:
                    pass
            
            count += 1
            if count >= 5: # Only check first 5 non-empty lines
                break
        return False

    def _parse_vina_log(self, lines: list[str]) -> list[float]:
        """Parse Vina/Smina style log."""
        affinity_values = []
        table_start_idx = -1
        
        for i, line in enumerate(lines):
             if 'mode' in line and 'affinity' in line:
                 table_start_idx = i
                 break
        
        if table_start_idx == -1:
            return []
            
        for line in lines[table_start_idx + 1:]:
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 2 or not parts[0].isascii() or not parts[0].isdecimal():
                if affinity_values:
                    break
                continue
            # Keep the score list aligned with the consecutive pose numbers.
            if int(parts[0]) != len(affinity_values) + 1:
                break
            try:
                affinity = float(parts[1])
            except ValueError:
                break
            if not math.isfinite(affinity):
                break
            affinity_values.append(affinity)
        
        return affinity_values

    def _parse_dsdp_log(self, lines: list[str]) -> list[float]:
        """Parse DSDP style log."""
        affinity_values = []
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].endswith('.pdbqt'):
                try:
                    affinity = float(parts[1])
                except ValueError:
                    continue
                if math.isfinite(affinity):
                    affinity_values.append(affinity)
        
        return affinity_values

    
    def get_output_logs(self) -> list[pathlib.Path]:
        """
        Get the list of output log file paths from docking results.
        
        Returns:
            list[pathlib.Path]: List of paths to log files. Returns empty list if run_docking() hasn't been called.
        """
        if not self._docking_results:
            return []
        return [result['log'] for result in self._docking_results]
    
    def get_output_pdbqts(self) -> list[pathlib.Path]:
        """
        Get the list of output PDBQT file paths from docking results.
        
        Returns:
            list[pathlib.Path]: List of paths to output PDBQT files. Returns empty list if run_docking() hasn't been called.
        """
        if not self._docking_results:
            return []
        return [result['output'] for result in self._docking_results]
    
    def get_ligand_smiles(self) -> list[str]:
        """
        Get the list of input ligand SMILES strings.
        
        Returns:
            list[str]: List of SMILES strings corresponding to the input ligands.
        """
        return self._ligand_smiles.copy()
    
    def get_affinity_values(self) -> list[list[float]]:
        """
        Get the parsed affinity values from docking results.
        
        Returns:
            list[list[float]]: List of affinity value lists, one for each ligand.
                              Each inner list contains affinity values (in kcal/mol) 
                              for all binding modes of that ligand.
                              Returns empty list if run_docking() hasn't been called.
        
        Example:
            [[-1.913, -1.725, -1.721], [-2.5, -2.3]]  # 2 ligands with multiple modes each
        """
        return [affinities.copy() for affinities in self._affinity_results]
    
    def _update_combined_results(self) -> None:
        """Update the internal combined results cache."""
        smiles_list = self.get_ligand_smiles()
        affinity_values = self.get_affinity_values()
        # Get filenames from ligand pdbqt paths
        filenames = [p.name for p in self._ligand_pdbqts]
        
        combined_results = []
        for idx, (smiles, affinities, filename) in enumerate(zip(smiles_list, affinity_values, filenames)):
            best_affinity = min(affinities) if affinities else "N/A"
            
            combined_results.append({
                "number": idx + 1,
                "smiles": smiles,
                "filename": filename,
                "best_affinity": best_affinity,
                "affinity": affinities,
                "molecule_number": idx
            })
            
        self._combined_results = combined_results
        self._clustered_combined_results = None

    def get_combined_results(self) -> list[dict]:
        """
        Get combined results for the Results Groupbox table.
        
        Returns:
            list[dict]: A list of dictionaries, where each dictionary represents a row:
                - 'number': 1-based index (int)
                - 'smiles': Ligand SMILES (str)
                - 'filename': Ligand PDBQT filename (str)
                - 'best_affinity': Best affinity value or "N/A" (float | str)
                - 'affinity': List of affinity values (list[float])
                - 'molecule_number': 0-based index (int)
        """
        if self._combined_results is None:
            return []
        return self._combined_results
    
    def get_sorted_combined_results(self) -> list[dict]:
        """
        Get combined results sorted by best affinity (ascending / most negative first).
        
        Returns:
            list[dict]: Sorted list of combined result dictionaries.
        """
        results = self._combined_results if self._combined_results is not None else []
        
        def get_affinity_key(item):
            val = item['best_affinity']
            if val == "N/A":
                return float('inf')
            return float(val)
            
        return sorted(results, key=get_affinity_key)
    
    def get_score_unit(self) -> str | None:
        # Match PyDock's VINA_NAMES without loading the backend into Qt.
        if self._engine == DEFAULT_ENGINE and (self._rescoring or self._scoring) not in PYDOCK_VINA_SCORERS:
            return None
        return 'kcal/mol'

    def get_last_docking_type(self) -> str | None:
        """
        Get the type of the last docking run.
        
        Returns:
            str | None: "rigid" if no flexible residues were used,
                       "flexible" if flexible residues were specified,
                       None if run_docking() hasn't been called yet.
        """
        return self._last_docking_type

    def get_redocking_range(self, ligand_index: int, pose_index: int) -> tuple[list[float], list[float]]:
        """
        Get the redocking range (center and length) for a specific pose.
        
        This method parses the output PDBQT file to extract atomic coordinates
        for the specified binding mode, then calculates a bounding box suitable
        for redocking.
        
        Args:
            ligand_index: Index of the ligand (0-based, corresponding to ligand_pdbqts).
            pose_index: Index of the pose/binding mode for the ligand (0-based).
        
        Returns:
            tuple[list[float], list[float]]: A tuple containing:
                - center: List of 3 floats [x, y, z] representing the center of the bounding box
                - length: List of 3 floats [size_x, size_y, size_z] representing the dimensions
        
        Raises:
            IndexError: If ligand_index or pose_index is out of range.
            FileNotFoundError: If output PDBQT file doesn't exist.
            RuntimeError: If run_docking() hasn't been called yet.
            ValueError: If no valid coordinates are found in the specified pose.
        
        Example:
            center, length = docking.get_redocking_range(0, 2)
            # Returns: ([10.5, 20.3, 15.7], [5.2, 8.3, 6.1])
        """
        # Check if docking has been run
        if not self._docking_results:
            raise RuntimeError("run_docking() must be called before getting redocking range")
        
        # Validate ligand index
        if ligand_index < 0 or ligand_index >= len(self._docking_results):
            raise IndexError(
                f"ligand_index {ligand_index} out of range [0, {len(self._docking_results) - 1}]"
            )
        
        # Get the output PDBQT file for the specified ligand
        result = self._docking_results[ligand_index]
        pydock_server.verify_imported_files(result, 'output', 'log')
        output_pdbqt = result['output']
        if output_pdbqt is None:
            raise FileNotFoundError(f"No docking poses were produced for ligand {ligand_index}.")

        # Validate pose index
        if pose_index < 0:
            raise IndexError(f"pose_index must be non-negative, got {pose_index}")
        
        # Use shared parsing function to get ATOM lines
        atom_lines = self._parse_pdbqt_model_atoms(output_pdbqt, pose_index)
        
        coordinates = self._pdbqt_coordinates(atom_lines)
        # Check if we have valid positions
        if len(coordinates) == 0:
            raise ValueError(
                f"No atoms found for ligand {ligand_index}, pose {pose_index}"
            )
        
        # Calculate bounding box
        min_x = min(c[0] for c in coordinates)
        min_y = min(c[1] for c in coordinates)
        min_z = min(c[2] for c in coordinates)
        max_x = max(c[0] for c in coordinates)
        max_y = max(c[1] for c in coordinates)
        max_z = max(c[2] for c in coordinates)
        
        # Calculate center and size
        center = [
            (min_x + max_x) / 2.0,
            (min_y + max_y) / 2.0,
            (min_z + max_z) / 2.0
        ]
        length = [
            max_x - min_x,
            max_y - min_y,
            max_z - min_z
        ]
        
        return center, length

    @staticmethod
    def _pdbqt_coordinates(atom_lines):
        coordinates = []
        for line in atom_lines:
            if line.startswith(('ATOM', 'HETATM')) and len(line) >= 54:
                try:
                    xyz = [float(line[start:start + 8]) for start in (30, 38, 46)]
                except ValueError:
                    continue
                if all(math.isfinite(value) for value in xyz):
                    coordinates.append(xyz)
        return coordinates

    def _create_protein_without_flex_residues(
        self, output_path: pathlib.Path, receptor: pathlib.Path, pose_file: pathlib.Path | None = None
    ) -> pathlib.Path:
        """Remove only the sidechains represented by the selected native pose."""
        def residue(line):
            # A hetero residue can reuse a protein's chain and sequence number.
            key = (line[21:22].strip(), line[22:27].strip())
            return (*key, line[17:20].strip()) if pose_file is not None else key

        if pose_file is not None:
            # Native engines can skip requested residues. Old jobs may lack configuration.
            with pose_file.open() as stream:
                selected = {residue(line) for line in stream if line.startswith(('ATOM', 'HETATM'))}
            if not selected:
                raise ValueError('No flexible residue atoms in the selected pose.')
        else:
            selected = {tuple(part.strip() for part in spec.split(':', 1))
                        for spec in self._flexible_residues.split(',') if ':' in spec}
            if not selected:
                return receptor

        missing = selected.copy()
        backbone = {'N', 'CA', 'C', 'O', 'OXT', 'OT1', 'OT2'}
        target = output_path / f'protein_no_flex_sidechain_{receptor.stem}.pdb'
        with receptor.open() as source, target.open('w') as preview:
            for line in source:
                if line.startswith(('ATOM', 'HETATM')):
                    key = residue(line)
                    if key in selected and (pose_file is not None or line.startswith('ATOM')):
                        missing.discard(key)
                        if line[12:16].strip() not in backbone:
                            continue
                    # Omit the PDBQT charge/type columns from the PDB preview.
                    preview.write(line.rstrip('\r\n')[:66] + '\n')
                elif line.startswith(('TER', 'END')):
                    preview.write(line)
        if missing:
            raise ValueError(f'Flexible residues not found in the receptor: {sorted(missing)}')
        return target

    def _parse_pdbqt_model_atoms(
        self, 
        pdbqt_file: pathlib.Path, 
        pose_index: int
    ) -> list[str]:
        """
        Parse a PDBQT file and extract ATOM/HETATM lines for a specific pose.
        
        This method handles PDBQT files where:
        1. MODEL numbering may not start at 1 (e.g., Smina output starts at 1 for ligands but
           may start at different numbers for flexible residues depending on the pose)
        2. Multiple MODEL blocks may share the same ID (for flexible residues, each residue
           gets its own MODEL block with the same pose number)
        
        Args:
            pdbqt_file: Path to the PDBQT file.
            pose_index: Index of the pose to extract (0-based).
        
        Returns:
            list[str]: List of ATOM/HETATM lines for the specified pose.
        """
        if not pdbqt_file.exists():
            raise FileNotFoundError(f"PDBQT file not found: {pdbqt_file}")
        
        # First pass: find the minimum MODEL ID in the file
        min_model_id = None
        found_model_tag = False
        
        with open(pdbqt_file, 'r') as f:
            for line in f:
                if line.startswith('MODEL'):
                    found_model_tag = True
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        model_id = int(parts[1])
                        if min_model_id is None or model_id < min_model_id:
                            min_model_id = model_id
        
        # Handle file with no MODEL tags (single model)
        if not found_model_tag and pose_index == 0:
             with open(pdbqt_file, 'r') as f:
                 return [l for l in f if l.startswith(('ATOM', 'HETATM'))]
        
        if min_model_id is None:
            return []
        
        # Calculate target MODEL ID: min_id + pose_index
        # e.g., if file starts with MODEL 3 and pose_index=0, target is 3
        # if pose_index=1, target is 4, etc.
        target_model_id = min_model_id + pose_index
        
        # Second pass: collect all ATOM/HETATM lines from blocks with target MODEL ID
        lines = []
        in_desired_model = False
        
        with open(pdbqt_file, 'r') as f:
            for line in f:
                if line.startswith('MODEL'):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        model_id = int(parts[1])
                        if model_id == target_model_id:
                            in_desired_model = True
                        elif model_id > target_model_id:
                            # Models are sorted, we can stop
                            break
                        else:
                            in_desired_model = False
                    else:
                        in_desired_model = False
                        
                elif line.startswith('ENDMDL'):
                    # A later block may repeat this model number for another residue.
                    in_desired_model = False
                
                elif in_desired_model:
                    if line.startswith(('ATOM', 'HETATM')):
                        lines.append(line)
                        
        return lines

    @staticmethod
    def _server_ligand_name(index, width, path):
        # Keep ordinary legacy names. The original path is always recorded in index.csv.
        prefix = f'ligand_{index:0{width}d}'
        if re.fullmatch(r'[A-Za-z0-9_.-]+', path.name):
            return f'{prefix}_{path.name}'
        return f'{prefix}.pdbqt'

    def generate_dsdp_job_package(self) -> str:
        """
        Generate a job package for DSDP to be run on Linux.
        
        Creates a directory containing:
        - The receptor PDBQT.
        - All ligand PDBQT files.
        - A shell script (run_dsdp.sh) to run the docking.
        - An index file (index.csv) mapping filenames to SMILES.
        
        Returns:
            str: Path to the generated job directory.
        """
        import shutil
        import csv
        
        # Create job directory
        self._output_dir.mkdir(parents=True, exist_ok=True)
        if self._docking_range is None:
            raise ValueError('Set a docking range before generating a job.')
        job_dir = pathlib.Path(tempfile.mkdtemp(prefix='dsdp_job-', dir=self._output_dir))
        
        # Create ligands subdirectory
        ligands_dir = job_dir / "ligands"
        ligands_dir.mkdir(exist_ok=True)
        
        # Create results subdirectory (to keep root clean)
        results_dir = job_dir / "results"
        results_dir.mkdir(exist_ok=True)
        
        # 1. Copy protein file
        # Use simple name for the script
        new_protein_name = "receptor.pdbqt"
        new_protein_path = job_dir / new_protein_name
        shutil.copy2(self._protein_pdbqt, new_protein_path)
        
        # 2. Prepare script and index
        script_lines = [
            "#!/bin/bash",
            "# Generated by BFEE-Docking for DSDP",
            "# Make sure 'DSDP' is in your PATH",
            "",
            "mkdir -p results",
            ""
        ]
        
        index_rows = [["Filename", "OriginalPath", "SMILES"]]
        
        center, size = self._docking_range
        
        # Calculate box min/max
        box_min = [c - s/2 for c, s in zip(center, size)]
        box_max = [c + s/2 for c, s in zip(center, size)]
        
        # Calculate padding width based on total ligands to ensure correct sorting
        # e.g., if 10000 ligands, padding will be 5 digits (ligand_00001)
        total_ligands = len(self._ligand_pdbqts)
        pad_width = len(str(total_ligands))
        # Ensure at least 4 digits for consistency with small sets
        pad_width = max(pad_width, 4)
        
        for idx, (ligand_path, smiles) in enumerate(zip(self._ligand_pdbqts, self._ligand_smiles)):
            safe_name = self._server_ligand_name(idx + 1, pad_width, ligand_path)
            dest_path = ligands_dir / safe_name
            shutil.copy2(ligand_path, dest_path)
            
            # Record in index
            index_rows.append([safe_name, str(ligand_path), smiles])
            
            # Construct command
            # Using relative paths from the script location
            # Use .stem to safely remove extension
            stem_name = pathlib.Path(safe_name).stem
            out_pdbqt = f"results/{stem_name}_out.pdbqt"
            out_log = f"results/{stem_name}_log.txt"
            
            # DSDP command construction
            # DSDP uses --protein instead of --receptor
            # DSDP uses --box_min/max instead of center/size
            # DSDP uses --top_n instead of --num_modes
            # DSDP has explicit --log argument
            # DSDP does not appear to support --energy_range in the provided help
            # Quote paths to handle spaces
            cmd = (
                f"DSDP "
                f"--protein \"{new_protein_name}\" "
                f"--ligand \"ligands/{safe_name}\" "
                f"--box_min {box_min[0]:.3f} {box_min[1]:.3f} {box_min[2]:.3f} "
                f"--box_max {box_max[0]:.3f} {box_max[1]:.3f} {box_max[2]:.3f} "
                f"--out \"{out_pdbqt}\" "
                f"--log \"{out_log}\" "
                f"--exhaustiveness {self._exhaustiveness} "
                f"--top_n {self._num_modes}"
            )
            
            script_lines.append(f"echo 'Processing {safe_name}...'")
            script_lines.append(cmd)
        
        # 3. Write Shell Script
        script_path = job_dir / "run_dsdp.sh"
        with open(script_path, "w", encoding="utf-8", newline='\n') as f:
            f.write("\n".join(script_lines))
            
        # 4. Write Index CSV
        index_path = job_dir / "index.csv"
        with open(index_path, "w", encoding="utf-8", newline='') as f:
            writer = csv.writer(f)
            writer.writerows(index_rows)
        
        # 5. Write docking configuration file for result loading
        import json
        config_data = {
            "engine": "DSDP",
            "docking_type": "rigid",  # DSDP only supports rigid docking
            "flexible_residues": "",
            "scoring": self._scoring,
            "exhaustiveness": self._exhaustiveness,
            "num_modes": self._num_modes
        }
        config_path = job_dir / "docking_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)
            
        return str(job_dir)

    def generate_gnina_job_package(self) -> str:
        """
        Generate a job package for Gnina to be run on Linux.
        
        Creates a directory containing:
        - The receptor PDBQT.
        - All ligand PDBQT files.
        - A shell script (run_gnina.sh) to run the docking.
        - An index file (index.csv) mapping filenames to SMILES.
        
        Returns:
            str: Path to the generated job directory.
        """
        import shutil
        import csv
        
        # Create job directory
        self._output_dir.mkdir(parents=True, exist_ok=True)
        if self._docking_range is None:
            raise ValueError('Set a docking range before generating a job.')
        job_dir = pathlib.Path(tempfile.mkdtemp(prefix='gnina_job-', dir=self._output_dir))
        
        # Create ligands subdirectory
        ligands_dir = job_dir / "ligands"
        ligands_dir.mkdir(exist_ok=True)
        
        # Create results subdirectory
        results_dir = job_dir / "results"
        results_dir.mkdir(exist_ok=True)
        
        # 1. Copy protein file
        new_protein_name = "receptor.pdbqt"
        new_protein_path = job_dir / new_protein_name
        shutil.copy2(self._protein_pdbqt, new_protein_path)
        
        # 2. Prepare script and index
        script_lines = [
            "#!/bin/bash",
            "# Generated by BFEE-Docking for Gnina",
            "# Make sure 'gnina' is in your PATH",
            "",
            "mkdir -p results",
            ""
        ]
        
        index_rows = [["Filename", "OriginalPath", "SMILES"]]
        
        center, size = self._docking_range
        
        # Calculate padding width
        total_ligands = len(self._ligand_pdbqts)
        pad_width = len(str(total_ligands))
        pad_width = max(pad_width, 4)
        
        # Check for flexible residues
        is_flexible = self._flexible_residues != ""
        
        for idx, (ligand_path, smiles) in enumerate(zip(self._ligand_pdbqts, self._ligand_smiles)):
            safe_name = self._server_ligand_name(idx + 1, pad_width, ligand_path)
            dest_path = ligands_dir / safe_name
            shutil.copy2(ligand_path, dest_path)
            
            # Record in index
            index_rows.append([safe_name, str(ligand_path), smiles])
            
            # Construct filenames
            stem_name = pathlib.Path(safe_name).stem
            out_pdbqt = f"results/{stem_name}_out.pdbqt"
            out_log = f"results/{stem_name}_log.txt"
            
            # Gnina command construction (same as Smina)
            # Using relative paths
            cmd_parts = [
                "gnina",
                "--receptor", f"\"{new_protein_name}\"",
                "--ligand", f"\"ligands/{safe_name}\"",
                "--center_x", str(center[0]),
                "--center_y", str(center[1]),
                "--center_z", str(center[2]),
                "--size_x", str(size[0]),
                "--size_y", str(size[1]),
                "--size_z", str(size[2]),
                "--out", f"\"{out_pdbqt}\"",
                "--exhaustiveness", str(self._exhaustiveness),
                "--num_modes", str(self._num_modes),
                # "--energy_range", str(self._energy_range), # Removed as per requirement
                "--scoring", self._scoring,
                "--cnn_scoring", self._cnn_scoring
            ]
            
            if is_flexible:
                out_flex = f"results/{stem_name}_out_flex_res.pdbqt"
                cmd_parts.extend(["--flexres", shlex.quote(self._flexible_residues)])
                cmd_parts.extend(["--out_flex", f"\"{out_flex}\""])
            
            # Redirect stdout to log file (since gnina/smina prints to stdout)
            cmd = " ".join(cmd_parts) + f" > \"{out_log}\""
            
            script_lines.append(f"echo 'Processing {safe_name}...'")
            script_lines.append(cmd)
        
        # 3. Write Shell Script
        script_path = job_dir / "run_gnina.sh"
        with open(script_path, "w", encoding="utf-8", newline='\n') as f:
            f.write("\n".join(script_lines))
            
        # 4. Write Index CSV
        index_path = job_dir / "index.csv"
        with open(index_path, "w", encoding="utf-8", newline='') as f:
            writer = csv.writer(f)
            writer.writerows(index_rows)
        
        # 5. Write docking configuration file for result loading
        import json
        config_data = {
            "engine": "gnina",
            "docking_type": "flexible" if is_flexible else "rigid",
            "flexible_residues": self._flexible_residues if is_flexible else "",
            "scoring": self._scoring,
            "cnn_scoring": self._cnn_scoring,
            "exhaustiveness": self._exhaustiveness,
            "num_modes": self._num_modes
        }
        config_path = job_dir / "docking_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)
            
        return str(job_dir)

    @classmethod
    def _validate_server_poses(cls, path, count, *, flexible=False):
        """Accept a single unlabelled pose, or consecutive, complete MODELs.

        Native flexible output may repeat a model number for each residue.
        The first model number is not necessarily 1.
        """
        previous = current = None
        models = atoms = 0
        with path.open() as stream:
            for line in stream:
                if line.startswith('MODEL'):
                    fields = line.split()
                    if current is not None or atoms or len(fields) != 2 or not fields[1].isdecimal():
                        raise ValueError(f'Invalid MODEL in {path.name}.')
                    current = int(fields[1])
                    if previous is None or current == previous + 1:
                        models += 1
                    elif not flexible or current != previous:
                        raise ValueError(f'Unexpected MODEL sequence in {path.name}.')
                elif line.startswith(('ATOM', 'HETATM')):
                    if (models and current is None) or not cls._pdbqt_coordinates([line]):
                        raise ValueError(f'Invalid pose coordinates in {path.name}.')
                    atoms += 1
                elif line.startswith('ENDMDL'):
                    if current is None or not atoms:
                        raise ValueError(f'Empty or unmatched MODEL in {path.name}.')
                    previous, current, atoms = current, None, 0
        if current is not None:
            raise ValueError(f'Incomplete MODEL in {path.name}.')
        if not models and atoms:
            models = 1
        if models != count:
            raise ValueError(f'{path.name} contains {models} poses for {count} scores.')

    def load_dsdp_results(self, result_dir: str | pathlib.Path) -> list[dict]:
        """
        Load docking results from a DSDP or Gnina job directory.
        
        This method is used for loading results from server-based engines
        (DSDP, Gnina) after the job has been completed remotely.
        
        Args:
            result_dir: Path to the directory containing results (the folder containing index.csv).
        
        Returns:
            list[dict]: List of docking results.
        """
        import csv
        result_dir = pathlib.Path(result_dir).resolve()
        index_path = result_dir / "index.csv"
        
        packaged_receptor = result_dir / 'receptor.pdbqt'
        print(f"Loading server results from: {result_dir}")
        if not index_path.exists():
            print(f"Error: index.csv not found at {index_path}")
            raise FileNotFoundError(f"index.csv not found in {result_dir}. Cannot Map results safely.")
        
        # Load docking configuration if available
        import json
        config_path = result_dir / "docking_config.json"
        config_data = None
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config_data = json.load(f)
                print(f"Docking config loaded: engine={config_data.get('engine')}, "
                      f"type={config_data.get('docking_type')}, "
                      f"flexible_residues={config_data.get('flexible_residues', '')}")
                
                # Update internal settings from config
                self._flexible_residues = config_data.get('flexible_residues') or ''
                if config_data.get('scoring'):
                    self._scoring = config_data['scoring']
            except (OSError, ValueError, AttributeError) as e:
                raise ValueError(f'Invalid docking configuration: {e}') from e
        else:
            self._flexible_residues = ''
            print("No docking_config.json found, using defaults")
            
        # A copied job can contain paths from another operating system. Match
        # by path and SMILES first, then accept only an unambiguous name match.
        index_map_path = {}
        index_map_name = {}
        with open(index_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                original = row["OriginalPath"].replace('\\', '/')
                name = original.rsplit('/', 1)[-1]
                smiles = row["SMILES"].strip()
                index_map_path.setdefault((original, smiles), []).append(row["Filename"])
                index_map_name.setdefault((name, smiles), []).append(row["Filename"])

        print(f"Index loaded with {sum(map(len, index_map_path.values()))} entries.")
        
        # Older packages may omit the receptor. Pin the actual fallback file too.
        receptor = packaged_receptor if packaged_receptor.is_file() else self._protein_pdbqt.resolve()
        receptor_hash = digest(receptor)
        configured_type = (config_data or {}).get('docking_type')
        if not configured_type and (config_data or {}).get('flexible_residues'):
            configured_type = 'flexible'
        loaded_results = []
        affinity_results = []
        
        # We iterate over the ligands currently configured in this Docking instance
        for ligand_path, smiles in zip(self._ligand_pdbqts, self._ligand_smiles):
            ligand_path_str = ligand_path.as_posix()
            smiles = smiles.strip()
            matches = index_map_path.get((ligand_path_str, smiles)) or index_map_name.get((ligand_path.name, smiles), [])

            result_data = {
                'ligand': ligand_path,
                'output': None,
                'log': None,
                'return_code': 0,
                'success': False,
                'type': 'rigid'
            }
            
            result_data['receptor'] = receptor
            affinities = []
            
            if len(matches) == 1:
                safe_filename = matches[0]
                # safe_filename usually looks like "ligand_0001_name.pdbqt"
                # We need to construct the output filenames carefully
                stem = pathlib.Path(safe_filename).stem
                out_pdbqt_name = f"{stem}_out.pdbqt"
                out_log_name = f"{stem}_log.txt"
                
                # Legacy jobs can split these files across the two supported locations.
                names = (out_pdbqt_name, out_log_name, f'{stem}_out_flex_res.pdbqt')
                locations = [[folder / name for folder in (result_dir / 'results', result_dir)
                              if (folder / name).is_file()] for name in names]
                if any(len(paths) > 1 for paths in locations):
                    result_data['error'] = f'Ambiguous output files for {safe_filename}.'
                elif locations[0] and locations[1]:
                    found_out, found_log, sides = (paths[0] if paths else None for paths in locations)
                    result_data['log'] = found_log
                    flexible = configured_type == 'flexible' or (not configured_type and sides is not None)
                    try:
                        hashes = dict(receptor=receptor_hash, output=digest(found_out), log=digest(found_log))
                        scores = self._parse_affinity_from_log(found_log)
                        if not scores:
                            raise ValueError(f'No docking scores found in {found_log.name}.')
                        self._validate_server_poses(found_out, len(scores))
                        if flexible:
                            if sides is None:
                                raise ValueError(f'Missing flexible residue file: {names[2]}.')
                            hashes['flexible_residue_output'] = digest(sides)
                            self._validate_server_poses(sides, len(scores), flexible=True)
                    except (OSError, ValueError) as exc:
                        result_data['error'] = str(exc)
                    else:
                        result_data.update(output=found_out, success=True, server_hashes=hashes)
                        affinities = scores
                        if flexible:
                            result_data.update(type='flexible', flexible_residue_output=sides)
                else:
                    result_data['error'] = f"Missing output PDBQT or log for {safe_filename}."
            elif matches:
                result_data['error'] = "Multiple matching ligands in index.csv."
            else:
                result_data['error'] = "No matching ligand path or filename and SMILES in index.csv."

            loaded_results.append(result_data)
            affinity_results.append(affinities)
            
        self._docking_results = loaded_results
        self._affinity_results = affinity_results
        
        # Update last docking type based on config or detected flex files
        if config_data and config_data.get('docking_type'):
            self._last_docking_type = config_data['docking_type']
        else:
            # Fallback: check if any result has flexible type
            has_flex = any(r.get('type') == 'flexible' for r in loaded_results)
            self._last_docking_type = 'flexible' if has_flex else 'rigid'
        print(f"Docking type set to: {self._last_docking_type}")
        
        self._update_combined_results()
        
        return loaded_results

    # Alias for clarity when loading gnina results
    load_gnina_results = load_dsdp_results

    def _extract_flex_residues_pose(
        self, 
        flex_res_file: pathlib.Path, 
        ligand_index: int,
        pose_index: int, 
        output_path: pathlib.Path
    ) -> pathlib.Path:
        """
        Extract a specific pose from the flexible residues output file.
        
        Smina's flexible residue output has a unique format where each pose
        has multiple MODEL blocks (one per flexible residue), all sharing the
        same MODEL number. This method extracts all MODEL blocks for the
        specified pose and combines them into a single file.
        
        Args:
            flex_res_file: Path to the flexible residues PDBQT file.
            ligand_index: Index of the ligand (0-based), used for output filename.
            pose_index: Index of the pose to extract (0-based).
            output_path: Directory to save the extracted pose file.
        
        Returns:
            pathlib.Path: Path to the extracted pose PDB file.
        
        Raises:
            IndexError: If pose_index is out of range.
            FileNotFoundError: If flex_res_file doesn't exist.
        """
        # Use shared parsing function
        filtered_lines = self._parse_pdbqt_model_atoms(flex_res_file, pose_index)
        
        # Combine all filtered lines for this pose
        extracted_content = ''.join(filtered_lines)
        
        # Write to a PDB file (0-based indices for both ligand and pose)
        extracted_file = output_path / f"flex_residues_ligand{ligand_index}_pose{pose_index}.pdb"
        with open(extracted_file, 'w') as f:
            f.write(extracted_content)
        
        return extracted_file


    def output_MD_prepper_files(
        self, 
        ligand_index: int, 
        pose_index: int, 
        output_dir: str | pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """
        Output files required for MD preparation (molecular dynamics simulation setup).
        
        This method exports the protein, ligand, and optionally flexible residues
        to the specified directory in formats suitable for MD preprocessing tools.
        
        Args:
            ligand_index: Index of the ligand (0-based, corresponding to ligand_pdbqts).
            pose_index: Index of the pose/binding mode for the ligand (0-based).
            output_dir: Directory to save the output files.
        
        Returns:
            dict[str, pathlib.Path]: Dictionary containing paths to the generated files:
                - 'rigid_protein': Path to rigid_protein.pdb
                - 'ligand': Path to ligand.pdb
                - 'ligand_smi': Path to ligand.smi
                - 'flexible_residue': Path to flexible_residue.pdb (only if flexible docking)
        
        Raises:
            IndexError: If ligand_index or pose_index is out of range.
            RuntimeError: If run_docking() hasn't been called yet.
            FileNotFoundError: If required files don't exist.
        
        Note:
            - rigid_protein.pdb: Copy of the protein PDBQT file
            - ligand.pdb: Extracted ATOM/HETATM lines for the specified pose
            - ligand.smi: SMILES string of the ligand
            - flexible_residue.pdb: Flexible residue atoms (only for flexible docking)
        """
        # Check if docking has been run
        if not self._docking_results:
            raise RuntimeError("run_docking() must be called before outputting MD prepper files")
        
        # Validate ligand index
        if ligand_index < 0 or ligand_index >= len(self._docking_results):
            raise IndexError(
                f"ligand_index {ligand_index} out of range [0, {len(self._docking_results) - 1}]"
            )
        
        # Validate pose index
        if pose_index < 0:
            raise IndexError(f"pose_index must be non-negative, got {pose_index}")
        
        # Check if pose_index is within the valid range for this ligand
        if self._affinity_results and ligand_index < len(self._affinity_results):
            num_poses = len(self._affinity_results[ligand_index])
            if num_poses > 0 and pose_index >= num_poses:
                raise IndexError(
                    f"pose_index {pose_index} out of range for ligand {ligand_index}. "
                    f"Valid range: [0, {num_poses - 1}] ({num_poses} poses available)"
                )
        
        docking_result = self._docking_results[ligand_index]
        pydock_server.verify_imported_files(docking_result, 'output', 'receptor', 'flexible_residue_output', 'log')
        output_pdbqt = docking_result['output']
        if output_pdbqt is None:
            raise FileNotFoundError(f"No docking poses were produced for ligand {ligand_index}.")
        ligand_atom_lines = self._parse_pdbqt_model_atoms(output_pdbqt, pose_index)
        if not ligand_atom_lines:
            raise IndexError(f"Pose {pose_index} is not available for ligand {ligand_index}.")

        # Resolve the flex content before overwriting the prior export. In particular,
        # a missing PyDock pose or an identity mismatch must not silently fall back.
        receptor_path = docking_result.get('receptor', self._protein_pdbqt)
        docking_type = docking_result.get('type', 'rigid')
        flex_res_output = docking_result.get('flexible_residue_output')
        flex_content = None
        if docking_type == 'flexible' and docking_result.get('engine') == DEFAULT_ENGINE:
            if flex_res_output is None or not pathlib.Path(flex_res_output).is_file():
                raise FileNotFoundError(f"PyDock flexible pose file not found: {flex_res_output}")
            flex_content = flexible_pose.export_pydock_pose(
                self._docking_executable, flex_res_output, pose_index, receptor_path
            )
        elif docking_type == 'flexible':
            if not flex_res_output or not pathlib.Path(flex_res_output).is_file():
                raise FileNotFoundError(f'Flexible residue file not found: {flex_res_output}')
            atoms = self._parse_pdbqt_model_atoms(pathlib.Path(flex_res_output), pose_index)
            if not atoms or len(self._pdbqt_coordinates(atoms)) != len(atoms):
                raise ValueError(f'Missing or invalid flexible residues for pose {pose_index}.')
            flex_content = ''.join(atoms)

        output_path = pathlib.Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        result_files = {
            'rigid_protein': output_path / 'rigid_protein.pdb',
            'ligand': output_path / 'ligand.pdb',
            'ligand_smi': output_path / 'ligand.smi',
        }
        sides = output_path / 'flexible_residues.pdb'
        if flex_content is not None:
            result_files['flexible_residue'] = sides
        marker = output_path / flexible_pose.MD_EXPORT_INCOMPLETE
        with tempfile.TemporaryDirectory(prefix='.pose-export-', dir=output_path) as temp:
            stage = pathlib.Path(temp)
            shutil.copyfile(receptor_path, stage / 'rigid_protein.pdb')
            (stage / 'ligand.pdb').write_text(''.join(ligand_atom_lines), encoding='utf-8')
            (stage / 'ligand.smi').write_text(self._ligand_smiles[ligand_index], encoding='utf-8')
            if flex_content is not None:
                (stage / sides.name).write_text(flex_content, encoding='utf-8')

            # Keep the marker on an interrupted publish so MD Prepper cannot mix poses.
            marker.touch()
            if flex_content is None:
                sides.unlink(missing_ok=True)
            for target in result_files.values():
                (stage / target.name).replace(target)
            marker.unlink()
        return result_files

    def open_results(self, ligand_index: int, pose_index: int) -> subprocess.Popen:
        """
        Open docking results in PyMOL with orthoscopic view.
        
        This method opens the protein PDBQT and a specific ligand pose in PyMOL.
        The ligand is displayed as sticks for the specified binding mode.
        
        For flexible docking results, the flexible residues are also loaded and
        displayed, while the corresponding residues are removed from the protein
        to avoid duplication.
        
        Args:
            ligand_index: Index of the ligand (0-based, corresponding to ligand_pdbqts).
            pose_index: Index of the pose/binding mode for the ligand (0-based).
        
        Raises:
            IndexError: If ligand_index or pose_index is out of range.
            FileNotFoundError: If output PDBQT files don't exist.
            RuntimeError: If run_docking() hasn't been called yet.
        
        Note:
            - Both parameters are 0-based in Python convention
            - PyMOL states are 1-based, so pose_index is converted internally
            - PyMOL must be installed and available in system PATH
            - For flexible docking, a temporary protein file is created with
              flexible residues removed
        
        Example:
            docking.open_results(0, 2)  # Opens first ligand, third pose (state 3 in PyMOL)
        """
        # Check if docking has been run
        if not self._docking_results:
            raise RuntimeError("run_docking() must be called before opening results")
        
        # Validate ligand index
        if ligand_index < 0 or ligand_index >= len(self._docking_results):
            raise IndexError(
                f"ligand_index {ligand_index} out of range [0, {len(self._docking_results) - 1}]"
            )
        
        # Get docking result for the specified ligand
        docking_result = self._docking_results[ligand_index]
        pydock_server.verify_imported_files(docking_result, 'output', 'receptor', 'flexible_residue_output', 'log')
        output_pdbqt = docking_result['output']
        docking_type = docking_result.get('type', 'rigid')
        flex_res_output = docking_result.get('flexible_residue_output')
        receptor_path = docking_result.get('receptor', self._protein_pdbqt)
        pydock_flex = docking_type == 'flexible' and docking_result.get('engine') == DEFAULT_ENGINE

        if output_pdbqt is None:
            raise FileNotFoundError(f"No docking poses were produced for ligand {ligand_index}.")
        if not output_pdbqt.exists():
            raise FileNotFoundError(f"Output PDBQT file not found: {output_pdbqt}")
        
        # Convert pose_index from 0-based to 1-based for PyMOL state
        pymol_state = pose_index + 1
        
        # Validate pose index
        if pose_index < 0:
            raise IndexError(f"pose_index must be non-negative, got {pose_index}")
        
        # Check if pose_index is within the valid range for this ligand
        if self._affinity_results and ligand_index < len(self._affinity_results):
            num_poses = len(self._affinity_results[ligand_index])
            if num_poses > 0 and pose_index >= num_poses:
                raise IndexError(
                    f"pose_index {pose_index} out of range for ligand {ligand_index}. "
                    f"Valid range: [0, {num_poses - 1}] ({num_poses} poses available)"
                )
        
        if not pathlib.Path(receptor_path).is_file():
            raise FileNotFoundError(f"Receptor PDBQT file not found: {receptor_path}")
        use_flexible_mode = docking_type == 'flexible'
        if use_flexible_mode:
            if flex_res_output is None or not pathlib.Path(flex_res_output).is_file():
                kind = 'PyDock flexible' if pydock_flex else 'Flexible residue'
                raise FileNotFoundError(f"{kind} pose file not found: {flex_res_output}")
            if not pydock_flex:
                with open(flex_res_output, 'r') as flex:
                    if not any(line.startswith(('ATOM', 'HETATM')) for line in flex):
                        raise ValueError(f"Flexible residue pose file contains no atoms: {flex_res_output}")
        
        # The viewer reads asynchronously. Snapshot inputs per window so another run
        # can replace the originals without changing an already requested preview.
        preview = pathlib.Path(tempfile.mkdtemp(prefix='bfee-pymol-'))
        try:
            ligand = preview / 'bfee_ligand.pdbqt'
            receptor = preview / 'bfee_receptor.pdbqt'
            sides = preview / 'flex_residues.pdb'
            shutil.copyfile(output_pdbqt, ligand)
            if pydock_flex:
                pose_text = flexible_pose.export_pydock_pose(
                    self._docking_executable, flex_res_output, pose_index, receptor_path,
                )
                flexible_pose.write_pydock_preview(receptor_path, pose_text, receptor, sides)
            elif use_flexible_mode:
                self._extract_flex_residues_pose(flex_res_output, ligand_index, pose_index, preview).rename(sides)
                generated = self._create_protein_without_flex_residues(preview, receptor_path, sides)
                receptor = receptor.with_suffix(generated.suffix)
                shutil.copyfile(generated, receptor)
            else:
                shutil.copyfile(receptor_path, receptor)

            # PyMOL loads positional files by basename. Paths are data, never PML.
            command = ['pymol', receptor.name, ligand.name]
            display = ('set orthoscopic, on; set all_states, off; '
                       f'frame {pymol_state}; hide everything, bfee_ligand; show sticks, bfee_ligand; ')
            if use_flexible_mode:
                command.append(sides.name)
                display += 'show sticks, flex_residues; '
            print(f"Opening {output_pdbqt.name} in PyMOL, state {pymol_state}")
            return _launch_pymol([*command, '-d', display + 'zoom'], preview)
        except BaseException:
            shutil.rmtree(preview, ignore_errors=True)
            raise
