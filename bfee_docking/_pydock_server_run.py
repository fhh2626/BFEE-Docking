# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard-library runner bundled with portable BFEE jobs (no GUI imports)."""

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


FORMAT = 'bfee-pydock-2'
RESCORING_FORMAT = 'bfee-pydock-3'


def package_format(config):
    # v2 readers derive final score units from the search function alone.
    return FORMAT if config.get('rescoring') is None else RESCORING_FORMAT


def digest(path):
    checksum = hashlib.sha256()  # The standalone backend also supports Python 3.10.
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read_index(root):
    with (root / 'index.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    chemistry_seen = set()
    for row in rows:
        name = row['Filename']
        if not re.fullmatch(r'ligand_[0-9]{4,}\.pdbqt', name) or name in seen:
            raise ValueError('Invalid or duplicate ligand identifier in index.csv.')
        seen.add(name)
        chemistry = row.get('Chemistry') or ''
        if chemistry:
            if (not re.fullmatch(r'ligand_[0-9]{4,}\.(sdf|mol|mol2|pdb)', chemistry)
                    or chemistry in chemistry_seen):
                raise ValueError('Invalid or duplicate ligand chemistry identifier in index.csv.')
            if not row.get('ChemistrySHA256'):
                raise ValueError('Missing ligand chemistry checksum in index.csv.')
            chemistry_seen.add(chemistry)
    return rows


def worker_args(cfg, receptor, ligand, poses, sides, chemistry=None):
    args = ['--receptor', str(receptor), '--ligand', str(ligand), '--out', str(poses),
            f"--scoring={cfg['scoring']}", f"--global_optimizer={cfg['global_optimizer']}"]
    if chemistry is not None:
        args.append(f'--ligand_chemistry={chemistry}')
    for key in ('device', 'num_modes', 'energy_range'):
        args.extend((f'--{key}', str(cfg[key])))
    for key in ('exhaustiveness', 'search_steps', 'niches'):
        if cfg.get(key) is not None:
            args.extend((f'--{key}', str(cfg[key])))
    if cfg.get('rescoring') is not None:
        args.append(f"--rescoring={cfg['rescoring']}")
    if cfg['local_optimizer'] is not None:
        args.append(f"--local_optimizer={cfg['local_optimizer']}")
    for prefix, values in zip(('center', 'size'), cfg['docking_range'], strict=True):
        args.extend(f'--{prefix}_{axis}={value}' for axis, value in zip('xyz', values, strict=True))
    if cfg['flexible_residues']:
        args.extend(('--flexres', cfg['flexible_residues'], '--out_flex', str(sides)))
    return args


def receipt(package, name, poses, sides):
    return dict(package=package, ligand=name, poses=digest(poses), sides=digest(sides) if sides else None)


def run(root):
    cfg_path = root / 'docking_config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    if cfg.get('format') != package_format(cfg) or cfg.get('engine') != 'pydock':
        raise ValueError('Not a supported BFEE-Docking-Backend server package.')
    rows = read_index(root)
    package = [digest(cfg_path), digest(root / 'index.csv')]
    receptor = root / 'receptor.pdbqt'
    if digest(receptor) != cfg['receptor_sha256']:
        raise ValueError('The packaged receptor has changed.')
    results = root / 'results'
    if results.exists():
        raise ValueError('Move the existing results directory before rerunning this job.')
    results.mkdir()
    failed = False
    for row in rows:
        name = row['Filename']
        stem = Path(name).stem
        ligand = root / 'ligands' / name
        chemistry_name = row.get('Chemistry') or ''
        if chemistry_name and Path(chemistry_name).name != chemistry_name:
            raise ValueError(f'Invalid packaged ligand chemistry file {chemistry_name!r}.')
        chemistry = root / 'ligands' / chemistry_name if chemistry_name else None
        poses = results / f'{stem}_out.pdbqt'
        sides = results / f'{stem}_out_flex_res.pdbqt' if cfg['flexible_residues'] else None
        log = results / f'{stem}_log.txt'
        print(f'Processing {name}', flush=True)
        try:
            if digest(ligand) != row['SHA256']:
                raise ValueError(f'The packaged ligand {name} has changed.')
            if chemistry is not None:
                if not chemistry.is_file():
                    raise ValueError(f'Missing packaged ligand chemistry file {chemistry_name!r}.')
                if digest(chemistry) != row['ChemistrySHA256']:
                    raise ValueError(f'The packaged ligand chemistry {chemistry_name} has changed.')
            with log.open('wb') as stream:
                subprocess.run([sys.executable, '-m', 'bfee_job._pydock_worker',
                                *worker_args(cfg, receptor, ligand, poses, sides, chemistry)], cwd=root,
                               env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            done = results / f'{stem}.done'
            temp = done.with_suffix('.tmp')
            temp.write_text(json.dumps(receipt(package, name, poses, sides)), encoding='utf-8')
            temp.replace(done)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f'{name}: {exc}. See {log.name}', file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(run(Path.cwd()))
