# SPDX-License-Identifier: GPL-3.0-or-later
"""Create and import portable BFEE backend jobs without loading Torch into Qt."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

from . import flexible_pose
from ._pydock_server_run import FORMAT, digest, package_format, read_index, receipt


def generate(job):
    job._output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='pydock_job-', dir=job._output_dir))
    try:
        (root / 'ligands').mkdir()
        receptor = root / 'receptor.pdbqt'
        shutil.copyfile(job._protein_pdbqt, receptor)
        worker = root / 'bfee_job'
        worker.mkdir()
        (worker / '__init__.py').touch()
        for filename in ('_pydock_server_run.py', '_pydock_worker.py', 'flexible_pose.py', 'optimizer_policy.py'):
            shutil.copyfile(Path(__file__).with_name(filename), worker / filename)
        config = dict(engine='pydock', job_id=uuid4().hex, receptor_sha256=digest(receptor),
                      **job._pydock_settings(*job._docking_range, job._energy_range))
        config['format'] = package_format(config)
        (root / 'docking_config.json').write_text(json.dumps(config, indent=2, allow_nan=False), encoding='utf-8')
        with (root / 'index.csv').open('w', newline='', encoding='utf-8') as stream:
            index = csv.writer(stream)
            index.writerow(['Filename', 'OriginalPath', 'SMILES', 'SHA256', 'Chemistry', 'ChemistrySHA256'])
            for i, (path, smiles, chemistry) in enumerate(
                    zip(job._ligand_pdbqts, job._ligand_smiles, job._ligand_chemistry, strict=True), 1):
                name = f'ligand_{i:04d}.pdbqt'
                dest = root / 'ligands' / name
                shutil.copyfile(path, dest)
                chemistry_name = chemistry_digest = ''
                if chemistry is not None:
                    chemistry_name = f'ligand_{i:04d}{chemistry.suffix.lower()}'
                    chemistry_dest = root / 'ligands' / chemistry_name
                    shutil.copyfile(chemistry, chemistry_dest)
                    chemistry_digest = digest(chemistry_dest)
                index.writerow([name, str(path), smiles, digest(dest), chemistry_name, chemistry_digest])
        (root / 'run_pydock.sh').write_text('#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
                                           'exec "${PYTHON:-python}" -m bfee_job._pydock_server_run\n',
                                           newline='\n', encoding='utf-8')
        return str(root)
    except Exception:
        shutil.rmtree(root)
        raise


def _match_ligands(job, rows):
    """Prefer verified original paths; use only unique, unclaimed content matches after a move."""
    paths, names = defaultdict(list), defaultdict(list)
    for row in rows:
        path = row['OriginalPath'].replace('\\', '/')
        key = (row['SMILES'].strip(), row['SHA256'])
        paths[path, key].append(row['Filename'])
        names[path.rsplit('/', 1)[-1], key].append(row['Filename'])
    choices = []
    for path, smiles in zip(job._ligand_pdbqts, job._ligand_smiles, strict=True):
        key = (smiles.strip(), digest(path))
        exact = paths.get((path.as_posix(), key), [])
        choices.append((exact, names.get((path.name, key), [])))
    reserved = {name for exact, _ in choices for name in exact}
    candidates = [exact or [n for n in fallback if n not in reserved] for exact, fallback in choices]
    claims = Counter(opts[0] for opts in candidates if len(opts) == 1)
    for opts in candidates:
        if not opts:
            yield None, 'No matching ligand input in index.csv.'
        elif len(opts) != 1 or claims[opts[0]] != 1:
            yield None, 'Ambiguous ligand input in index.csv.'
        else:
            yield opts[0], None


def verify_imported_files(result, *roles):
    """A copied server folder may be replaced while the Results tab still references it."""
    hashes = result.get('server_hashes', {})
    for role in roles:
        if role in hashes and digest(result[role]) != hashes[role]:
            raise ValueError(f'The imported {role} file has changed. Import the server results again.')


def load(job, directory):
    root = Path(directory).resolve()
    cfg_path = root / 'docking_config.json'
    config = json.loads(cfg_path.read_text(encoding='utf-8'))
    # Early rescoring builds used v2; an older v2 runner would ignore the field.
    early_rescore = config.get('format') == FORMAT and config.get('rescoring') is not None
    if config.get('engine') != 'pydock' or (not early_rescore and config.get('format') != package_format(config)):
        raise ValueError('Unsupported BFEE-Docking-Backend package. Generate a new package and rerun the server job.')
    receptor = root / 'receptor.pdbqt'
    if digest(receptor) != config['receptor_sha256'] or digest(job._protein_pdbqt) != config['receptor_sha256']:
        raise ValueError('The server receptor does not match the original and current protein PDBQT.')
    package = [digest(cfg_path), digest(root / 'index.csv')]
    rows = read_index(root)
    inputs = {row['Filename']: row['SHA256'] for row in rows}
    flex = config['flexible_residues']
    results = []
    for path, (name, error) in zip(job._ligand_pdbqts, _match_ligands(job, rows), strict=True):
        result = dict(ligand=path, receptor=receptor, engine='pydock', type='flexible' if flex else 'rigid',
                      output=None, log=None, flexible_residue_output=None, affinities=[], success=False, return_code=-1)
        try:
            if error:
                raise ValueError(error)
            if digest(root / 'ligands' / name) != inputs[name]:
                raise ValueError(f'The packaged input {name} has changed.')
            stem = Path(name).stem
            folder = root / 'results'
            poses = folder / f'{stem}_out.pdbqt'
            sides = folder / f'{stem}_out_flex_res.pdbqt' if flex else None
            log = folder / f'{stem}_log.txt'
            done = folder / f'{stem}.done'
            result['log'] = log
            if not done.is_file() or not log.is_file():
                raise ValueError(f'No completed run for {name}. Check {log.name}.')
            completed = receipt(package, name, poses, sides)
            if json.loads(done.read_text(encoding='utf-8')) != completed:
                raise ValueError(f'The files for {name} do not match the completed server job.')
            if early_rescore:
                with log.open(encoding='utf-8', errors='replace') as stream:
                    expected = f"Final rescoring: {config['rescoring']}"
                    if not any(line.rstrip('\r\n') == expected for line in stream):
                        raise ValueError(f'{log.name} does not confirm the configured rescoring function.')
            scores = job._pydock_pose_affinities(poses)
            if len(scores) > config['num_modes']:
                raise ValueError(f'Too many poses in {poses.name}.')
            if sides is not None:
                flexible_pose.validate_named_models(sides, len(scores))
            hashes = dict(output=completed['poses'], receptor=config['receptor_sha256'])
            if sides is not None:
                hashes['flexible_residue_output'] = completed['sides']
            result.update(output=poses, affinities=scores, flexible_residue_output=sides, server_hashes=hashes,
                          success=True, return_code=0)
        except (OSError, ValueError) as exc:
            result['error'] = str(exc)
        results.append(result)
    job._flexible_residues = flex
    job._scoring = config['scoring']
    job._rescoring = config.get('rescoring')
    job._docking_results = results
    job._affinity_results = [result['affinities'] for result in results]
    job._last_docking_type = next((result['type'] for result in results if result['success']), None)
    job._update_combined_results()
    return results
