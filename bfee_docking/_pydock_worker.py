# SPDX-License-Identifier: GPL-3.0-or-later

"""Run one frontend PyDock job outside the GUI process."""

import argparse
from contextlib import ExitStack, closing
from dataclasses import replace
import logging
from pathlib import Path
import sys
from time import perf_counter

from .flexible_pose import validate_named_models


def _read_single_chemistry(path):
    from pydock.io.reader import iter_ligands

    with closing(iter_ligands(path, smina=True)) as records:
        record = next(records, None)
        if record is None:
            raise ValueError(f'No ligand structure in {path}.')
        if next(records, None) is not None:
            raise ValueError(f'Expected a single ligand chemistry structure in {path}.')
    return record


def _with_ligand_chemistry(molecule, path):
    """Attach source chemistry to a PDBQT molecule without changing its torsion tree.

    PDBQT carries explicit docking branches but no bond orders or stereo. A scorer may
    optionally use the backend's chemistry metadata; scorers that do not need it ignore it.
    """
    from pydock.core.molecule import RTMLigandData

    try:
        chemistry = _read_single_chemistry(path).molecule
        source = chemistry.rtm_ligand
        if source is None:
            raise ValueError(f'{path} does not provide ligand chemistry metadata.')
        if source.features is None:
            raise ValueError(source.error or f'Could not read ligand chemistry metadata from {path}.')
        ligand_xyz = molecule.coords.detach().cpu().tolist()
        chemistry_xyz = chemistry.coords.detach().cpu().tolist()
        source_heavy = [(index, atom.element, xyz)
                        for index, (atom, xyz) in enumerate(zip(chemistry.atoms, chemistry_xyz))
                        if atom.element != 1]
        ligand_heavy_count = sum(atom.element != 1 for atom in molecule.atoms)
        if len(source_heavy) != ligand_heavy_count:
            raise ValueError('Ligand chemistry and PDBQT heavy atom counts differ.')
        used = set()
        atom_map = []
        for atom, xyz in zip(molecule.atoms, ligand_xyz):
            if atom.element == 1:
                atom_map.append(-1)
                continue
            matches = []
            for source_index, element, source_xyz in source_heavy:
                if source_index in used or element != atom.element:
                    continue
                distance = sum((a - b) ** 2 for a, b in zip(xyz, source_xyz)) ** 0.5
                if distance <= 0.01:
                    matches.append((distance, source_index))
            if not matches:
                raise ValueError('Ligand chemistry coordinates do not match the PDBQT ligand.')
            matches.sort()
            if len(matches) > 1 and matches[1][0] - matches[0][0] < 1e-9:
                raise ValueError('Ligand chemistry coordinates are ambiguous for the PDBQT ligand.')
            source_index = matches[0][1]
            used.add(source_index)
            atom_map.append(source.atom_map[source_index])
        data = RTMLigandData(source.features, tuple(atom_map), source.error)
    except (OSError, RuntimeError, ValueError) as exc:
        # Chemistry is optional for grid/Vina-like scorers. Keep the precise preparation
        # problem in the metadata so a chemistry-aware scorer can reject it when needed.
        data = RTMLigandData(None, tuple(-1 for _ in molecule.atoms), str(exc))
    return replace(molecule, rtm_ligand=data)


def _configure_device(torch, choice):
    if choice == 'cpu':
        from joblib import cpu_count
        torch.set_num_threads(cpu_count(only_physical_cores=True))
        return 'cpu', f'CPU | Torch threads: {torch.get_num_threads()}'
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError('GPU requested, but CUDA is unavailable in this Python environment. '
                           'Install a compatible CUDA build of PyTorch and driver, or select CPU.')
    devices = []
    errors = []
    for index in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(index)
            devices.append((props.total_memory, index, props.name))
        except RuntimeError as exc:
            errors.append(f'cuda:{index}: {exc}')
    for memory, index, name in sorted(devices, key=lambda dev: (-dev[0], dev[1])):
        device = f'cuda:{index}'
        try:
            # Enumeration alone does not guarantee this Torch build can execute kernels here.
            torch.ones(1, device=device).add_(1).item()
            torch.cuda.set_device(index)
        except RuntimeError as exc:
            errors.append(f'{device}: {exc}')
            continue
        return device, f'{device} | {name} | total VRAM: {memory / 2**30:.2f} GiB'
    raise RuntimeError('No usable CUDA device. ' + ' | '.join(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("receptor", "ligand", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--ligand_chemistry", type=Path)
    parser.add_argument("--flexres")
    parser.add_argument("--out_flex", type=Path)
    for prefix in ("center", "size"):
        for axis in "xyz":
            parser.add_argument(f"--{prefix}_{axis}", type=float, required=True)
    parser.add_argument("--scoring", required=True)
    parser.add_argument("--rescoring")
    parser.add_argument("--device", choices=('cpu', 'cuda'), required=True)
    parser.add_argument("--global_optimizer", required=True)
    parser.add_argument("--local_optimizer")
    parser.add_argument("--search_steps", type=int)
    parser.add_argument("--niches", type=int)
    parser.add_argument("--exhaustiveness", type=int)
    parser.add_argument("--num_modes", type=int, required=True)
    parser.add_argument("--energy_range", type=float, required=True)
    args = parser.parse_args(argv)

    if args.niches is not None and args.niches < 1:
        parser.error('--niches must be a positive integer')

    import torch
    from pydock.api import prepare_receptor
    from pydock.cli import _report_docking  # Reuse the smina-style table, not the CLI search.
    from pydock.config import DockingConfig, SearchSpace
    from pydock.docking import DockingEngine
    from pydock.io.reader import iter_ligands
    from pydock.io.writer import PoseWriter

    device, device_description = _configure_device(torch, args.device)
    print(f'Compute device: {device_description}', flush=True)
    use_local = args.local_optimizer is not None
    space = SearchSpace((args.center_x, args.center_y, args.center_z),
                        (args.size_x, args.size_y, args.size_z))
    global_optimizer = args.global_optimizer
    from pydock.optimization import describe_global_optimizer

    capabilities = describe_global_optimizer(global_optimizer)
    if not use_local and capabilities.requires_local_optimizer:
        raise ValueError(f'Global optimizer {args.global_optimizer!r} requires a local optimizer.')
    extra = {key: getattr(args, key) for key in ('exhaustiveness', 'search_steps', 'niches')
             if getattr(args, key) is not None}
    if args.rescoring is not None:
        from inspect import signature
        if 'rescoring' not in signature(DockingConfig).parameters:
            raise RuntimeError('Update BFEE-Docking-Backend to a version that supports rescoring.')
        extra['rescoring'] = args.rescoring
    config = DockingConfig(**extra, scoring=args.scoring,
                           num_modes=args.num_modes, energy_range=args.energy_range,
                           global_optimizer=global_optimizer,
                           use_local_optimizer=use_local,
                           # DockingConfig validates the name even if no local optimizer is constructed.
                           local_optimizer=args.local_optimizer if use_local else 'bfgs')
    with closing(iter_ligands(args.ligand, seed=config.seed, smina=True)) as records:
        ligand = next(records, None)
        if ligand is None:
            raise ValueError(f"No ligand structure in {args.ligand}.")
        if next(records, None) is not None:
            raise ValueError(f"Expected a single ligand structure in {args.ligand}.")
    if args.ligand_chemistry is not None:
        ligand = replace(ligand, molecule=_with_ligand_chemistry(ligand.molecule, args.ligand_chemistry))
    receptor = prepare_receptor(args.receptor, flexres=args.flexres)
    if args.flexres and not receptor.flex:
        raise ValueError("None of the selected residues has a rotatable side chain.")
    engine = DockingEngine(receptor, config, space, device=device)

    report = logging.Logger(__name__, logging.INFO)
    report.addHandler(logging.StreamHandler(sys.stdout))
    report.info("Scoring: %s | Global optimizer: %s | Local optimizer: %s | Search steps: %d",
                config.scoring, args.global_optimizer, args.local_optimizer if use_local else '(none)',
                config.search_steps)
    if args.rescoring is not None:
        report.info('Final rescoring: %s', args.rescoring)
    if args.niches is not None:
        report.info('%s sub-swarms: %d requested', 'PSO' if args.global_optimizer == 'pso' else args.global_optimizer,
                    args.niches)
    if receptor.skipped:
        report.info("Skipped non-rotatable residues: %s", ", ".join(receptor.skipped))
    loop_start = perf_counter()
    report.info("Using random seed: %d\n", config.seed)
    run_start = perf_counter()
    results = engine.run(ligand.molecule)
    elapsed = perf_counter() - run_start
    _report_docking(report, ligand.molecule, receptor.flex, results)
    with ExitStack() as stack:
        poses = stack.enter_context(PoseWriter(args.out))
        sides = stack.enter_context(PoseWriter(args.out_flex, flex=True)) if args.out_flex else None
        for result in results:
            poses.write(ligand, result)
            if sides is not None and receptor.flex:
                # Serialize the prepared atom names with this same pose's coordinates.
                # The CLI's write_smina_flex deliberately discards these names.
                sides.write_flex(receptor.flex, result, ligand_name=ligand.output_title)
    if args.out_flex and receptor.flex:
        validate_named_models(
            args.out_flex, len(results),
            expected_atoms=((atom.residue, atom.name) for component in receptor.flex for atom in component.atoms),
        )
    report.info("Refine time %.5f", elapsed)
    report.info("Loop time %.5f", perf_counter() - loop_start)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"PyDock worker: {exc}")
