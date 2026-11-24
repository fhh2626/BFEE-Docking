# SPDX-License-Identifier: GPL-3.0-or-later

"""Run one frontend PyDock job outside the GUI process."""

import argparse
from contextlib import ExitStack, closing
import logging
from pathlib import Path
import sys
from time import perf_counter

from .flexible_pose import validate_named_models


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
    parser.add_argument("--exhaustiveness", type=int, required=True)
    parser.add_argument("--num_modes", type=int, required=True)
    parser.add_argument("--energy_range", type=float, required=True)
    args = parser.parse_args(argv)

    import torch
    from pydock.api import prepare_receptor
    from pydock.cli import _report_docking  # Reuse the smina-style table, not the CLI search.
    from pydock.config import DockingConfig, SearchSpace
    from pydock.docking import DockingEngine
    from pydock.io.reader import iter_ligands
    from pydock.io.writer import PoseWriter

    torch.set_num_threads(1)  # Match the backend CLI CPU default.
    space = SearchSpace((args.center_x, args.center_y, args.center_z),
                        (args.size_x, args.size_y, args.size_z))
    config = DockingConfig(scoring=args.scoring, exhaustiveness=args.exhaustiveness,
                           num_modes=args.num_modes, energy_range=args.energy_range)
    with closing(iter_ligands(args.ligand, seed=config.seed, smina=True)) as records:
        ligand = next(records, None)
        if ligand is None:
            raise ValueError(f"No ligand structure in {args.ligand}.")
        if next(records, None) is not None:
            raise ValueError(f"Expected a single ligand structure in {args.ligand}.")
    receptor = prepare_receptor(args.receptor, flexres=args.flexres)
    if args.flexres and not receptor.flex:
        raise ValueError("None of the selected residues has a rotatable side chain.")
    engine = DockingEngine(receptor, config, space, device="cpu")

    report = logging.Logger(__name__, logging.INFO)
    report.addHandler(logging.StreamHandler(sys.stdout))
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
