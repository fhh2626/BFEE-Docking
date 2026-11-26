# SPDX-License-Identifier: GPL-3.0-or-later

"""Run one frontend PyDock job outside the GUI process."""

import argparse
from contextlib import ExitStack, closing
import logging
from pathlib import Path
import sys
from time import perf_counter

from .flexible_pose import validate_named_models
from .optimizer_policy import GUI_GLOBAL_CAPABILITIES, build_global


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
    parser.add_argument("--search_steps", type=int, required=True)
    parser.add_argument("--niches", type=int)
    parser.add_argument("--exhaustiveness", type=int, required=True)
    parser.add_argument("--num_modes", type=int, required=True)
    parser.add_argument("--energy_range", type=float, required=True)
    args = parser.parse_args(argv)

    if args.niches is not None and (args.global_optimizer != 'pso' or args.niches < 1):
        parser.error('--niches requires PSO and a positive integer')

    import torch
    from pydock.api import prepare_receptor
    from pydock.cli import _report_docking  # Reuse the smina-style table, not the CLI search.
    from pydock.config import DockingConfig, SearchSpace
    from pydock.docking import DockingEngine
    from pydock.io.reader import iter_ligands
    from pydock.io.writer import PoseWriter

    device, device_description = _configure_device(torch, args.device)
    print(f'Compute device: {device_description}', flush=True)
    refine = args.local_optimizer is not None
    space = SearchSpace((args.center_x, args.center_y, args.center_z),
                        (args.size_x, args.size_y, args.size_z))
    global_optimizer = args.global_optimizer
    capabilities = GUI_GLOBAL_CAPABILITIES.get(global_optimizer)
    if capabilities is None:
        global_optimizer, capabilities = build_global(global_optimizer)
        if capabilities.requires_gradients:
            from pydock.scoring import scoring_supports_gradients
            if not scoring_supports_gradients(args.scoring):
                raise ValueError(f'Global optimizer {args.global_optimizer!r} requires coordinate gradients.')
        if refine and args.local_optimizer not in capabilities.local_choices(True, (args.local_optimizer,)):
            raise ValueError(f'Global optimizer {args.global_optimizer!r} cannot use {args.local_optimizer!r}.')
    if not refine and capabilities.uses_local_optimizer:
        raise ValueError(f'Global optimizer {args.global_optimizer!r} requires a local optimizer.')
    if args.niches is not None:
        from pydock.search.pso import PSOOptimizer

        try:
            global_optimizer = PSOOptimizer(niches=args.niches)
        except TypeError as exc:
            raise RuntimeError('This PyDock version does not support PSO Sub-swarms. Update BFEE-Docking-Backend.') from exc
    extra = {}
    if args.rescoring is not None:
        from inspect import signature
        if 'rescoring' not in signature(DockingConfig).parameters:
            raise RuntimeError('Update BFEE-Docking-Backend to a version that supports rescoring.')
        extra['rescoring'] = args.rescoring
    config = DockingConfig(**extra, scoring=args.scoring, exhaustiveness=args.exhaustiveness,
                           num_modes=args.num_modes, energy_range=args.energy_range, search_steps=args.search_steps,
                           global_optimizer=global_optimizer, refine=refine,
                           # DockingConfig validates the name even if no local optimizer is constructed.
                           local_optimizer=args.local_optimizer if refine else 'bfgs')
    with closing(iter_ligands(args.ligand, seed=config.seed, smina=True)) as records:
        ligand = next(records, None)
        if ligand is None:
            raise ValueError(f"No ligand structure in {args.ligand}.")
        if next(records, None) is not None:
            raise ValueError(f"Expected a single ligand structure in {args.ligand}.")
    receptor = prepare_receptor(args.receptor, flexres=args.flexres)
    if args.flexres and not receptor.flex:
        raise ValueError("None of the selected residues has a rotatable side chain.")
    engine = DockingEngine(receptor, config, space, device=device)

    report = logging.Logger(__name__, logging.INFO)
    report.addHandler(logging.StreamHandler(sys.stdout))
    report.info("Scoring: %s | Global optimizer: %s | Local optimizer: %s | Search steps: %d",
                config.scoring, args.global_optimizer, args.local_optimizer if refine else '(none)',
                config.search_steps)
    if args.rescoring is not None:
        report.info('Final rescoring: %s', args.rescoring)
    if args.niches is not None:
        report.info('PSO sub-swarms: %d requested', args.niches)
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
