"""Cross-stage regressions using temporary files, not external docking or MD programs."""

import csv
import gc
import runpy
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from bfee_docking import third_party_tools
from bfee_docking.docking import Docking
from bfee_docking.md_prepper import MDPrepper
from bfee_docking.pdb_parser import PDBParser
from bfee_docking.tabs.docking_tab import DockingTab


def atom(name='CA', x=1, *, chain='A', code=' ', number=82, residue='ALA', serial=1, het=False):
    tag = 'HETATM' if het else 'ATOM'
    return (f'{tag:<6}{serial:5d} {name:^4s} {residue:>3s} {chain}{number:4d}{code}   '
            f'{x:8.3f}{2.:8.3f}{3.:8.3f}  1.00  0.00          {name[0]:>2s}\n')


class ReviewRegressions(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(gc.collect)  # Close MDAnalysis readers before Windows deletes their inputs.
        self.root = Path(temp.name)
        self.rec = self.root / 'receptor.pdbqt'
        self.lig = self.root / 'lig.pdbqt'
        self.rec.write_text(atom())
        self.lig.write_text(atom())

    def job(self, engine, flex=''):
        with patch.object(third_party_tools, 'get_docking_executable', return_value='smina'):
            return Docking(self.rec, [self.lig], ['CC'], [[0, 0, 0], [10, 10, 10]],
                           engine=engine, flexible_residues=flex, output_dir=self.root)

    def test_native_flex_keeps_unselected_insertion(self):
        self.rec.write_text(''.join(atom(name, x + i, code=code, serial=x + i + 1)
                                    for code, x in [('A', 0), ('B', 10)]
                                    for i, name in enumerate(('N', 'CA', 'C', 'O', 'CB'))))
        sides = self.root / 'flex.pdb'
        sides.write_text(atom('CB', 5, code='A'))
        prep = MDPrepper(str(self.rec), '', str(sides), '', 7, str(self.root), None)
        lines = prep.fix_pdb().read_text().splitlines()
        self.assertEqual([(s[26], float(s[30:38])) for s in lines if s[12:16].strip() == 'CB'],
                         [('A', 5), ('B', 14)])

    def test_native_flex_preserves_atom_order_serials_and_terminal_oxygen(self):
        sides = self.root / 'flex.pdb'
        sides.write_text(atom('CB', 9, code='A'))
        for names in (('N', 'CA', 'C', 'CB'), ('N', 'CA', 'CB', 'C', 'O'), ('N', 'CA', 'C', 'O', 'CB', 'OXT')):
            with self.subTest(names=names):
                original = ''.join(atom(name, i, serial=i, code='A') for i, name in enumerate(names, 1))
                original += atom('N', 7, number=83, serial=len(names) + 1)
                self.rec.write_text(original)
                prep = MDPrepper(str(self.rec), '', str(sides), '', 7, str(self.root), None)
                merged = prep.fix_pdb().read_text().splitlines()
                self.assertEqual([s[:30] for s in merged], [s[:30] for s in original.splitlines()])
                self.assertEqual(float(merged[names.index('CB')][30:38]), 9)

    def test_preview_uses_only_the_residues_in_the_selected_native_pose(self):
        self.rec.write_text(''.join(atom(name, chain=chain, serial=i)[:66] + '     0.000 C\n'
                                    for i, (chain, name) in enumerate(
                                        [('A', 'CA'), ('A', 'CB'), ('B', 'CA'), ('B', 'CB')], 1)))
        with self.rec.open('a') as receptor:
            receptor.write(atom('ZN', serial=5, residue='ZN', het=True)[:66] + '     0.000 Zn\n')
        job = self.job('gnina', 'A:82,B:82')
        package = Path(job.generate_gnina_job_package())
        folder = package / 'results'
        (folder / 'ligand_0001_lig_out.pdbqt').write_text(atom())
        (folder / 'ligand_0001_lig_log.txt').write_text('mode | affinity\n1 -9\n')
        (folder / 'ligand_0001_lig_out_flex_res.pdbqt').write_text(atom('CB', 7))
        for legacy in (False, True):
            if legacy:
                (package / 'docking_config.json').unlink()
            with self.subTest(legacy=legacy), patch('bfee_docking.docking._launch_pymol') as launch:
                self.assertTrue(job.load_dsdp_results(package)[0]['success'])
                job.open_results(0, 0)
                command, preview = launch.call_args.args
                self.addCleanup(shutil.rmtree, preview)
                atoms = [s for name in (command[1], 'flex_residues.pdb')
                         for s in (preview / name).read_text().splitlines() if s[12:16].strip() == 'CB']
                self.assertCountEqual([(s[21], float(s[30:38])) for s in atoms], [('B', 1), ('A', 7)])
                self.assertIn(' ZN A  82', (preview / command[1]).read_text())

    def test_preview_does_not_remove_the_same_number_on_another_chain(self):
        self.rec.write_text(''.join(atom(name, chain=chain, serial=i)[:66] + '     0.000 C\n'
                                    for i, (chain, name) in enumerate(
                                        [('A', 'CA'), ('A', 'CB'), ('B', 'CA'), ('B', 'CB')], 1)))
        job = self.job('smina', 'A:82')
        preview = job._create_protein_without_flex_residues(self.root, self.rec)
        self.assertEqual([(s[21], s[12:16].strip()) for s in preview.read_text().splitlines()
                          if s.startswith('ATOM')], [('A', 'CA'), ('B', 'CA'), ('B', 'CB')])

    def test_blank_chain_ligands_use_the_original_residue_number(self):
        src = self.root / 'original.pdb'
        src.write_text(''.join(atom(chain=' ', residue='LIG', het=True, number=n, x=n) for n in (4, 8)))
        parser = PDBParser(str(src), str(self.root / 'out.pdb'))
        self.assertCountEqual(parser.get_hetatm_labels(), ['(LIG:@4)', '(LIG:@8)'])
        parser.set_known_ligand_range('(LIG:@8)', margin=6)
        self.assertEqual(list(parser.get_generated_docking_range()[0]), [8, 2, 3])

    def test_blank_chain_ligands_preserve_insertion_codes_and_ignore_named_chain(self):
        src = self.root / 'original.pdb'
        src.write_text(''.join(atom('C', x, residue='LIG', het=True, chain=chain, code=code, serial=i)
                               for i, (x, chain, code) in enumerate([(1, ' ', 'A'), (2, ' ', 'B'), (3, 'D', 'B')], 1)))
        parser = PDBParser(str(src), str(self.root / 'out.pdb'))
        for label, x in [('(LIG:@82A)', 1), ('(LIG:@82B)', 2), ('(LIG:D)', 3)]:
            parser.set_known_ligand_range(label, margin=6)
            self.assertEqual(list(parser.get_generated_docking_range()[0]), [x, 2, 3])

    def test_overlapping_water_filters_add_each_residue_once(self):
        src, out = self.root / 'original.pdb', self.root / 'out.pdb'
        out.write_text(atom('N', -2.8) + atom('O', 2.8, serial=2) +
                       atom('ZN', 2.2, residue='ZN', number=5, het=True, serial=3))
        src.write_text(out.read_text() + atom('O', 0, residue='HOH', number=9, het=True, serial=4))
        parser = PDBParser(str(src), str(out))
        self.assertEqual(parser.readd_metal_coor_waters(), 1)
        self.assertEqual(parser.readd_waters(hydrogens=2), 0)
        self.assertEqual(out.read_text().count('HOH'), 1)

    def test_empty_external_conversion_cannot_reuse_old_protein_files(self):
        src, out = self.root / 'original.pdb', self.root / 'out.pdb'
        src.write_text(atom())
        out.write_text(atom())
        parser = PDBParser(str(src), str(out))
        for suffix, target, method in [('.pqr', 'bfee_docking.third_party_tools.run_pdb2pqr',
                                         lambda: parser._add_hydrogens_with_ph(7)),
                                        ('.pdbqt', 'bfee_docking.pdb_parser.subprocess.run', parser._convert_to_pdbqt)]:
            old = out.with_suffix(suffix)
            old.write_text('previous output')
            with self.subTest(suffix=suffix), patch(target):
                with self.assertRaises(RuntimeError):
                    method()
                self.assertEqual(old.read_text(), 'previous output')
                self.assertIsNone(parser.get_generated_pdbqt_path())

    def test_atomless_receptor_does_not_replace_previous_output(self):
        out = self.root / 'receptor.pdb'
        out.write_text(atom())
        parser = PDBParser(str(out), str(out))
        previous = self.rec.read_bytes()

        def fake(cmd, **kwargs):
            Path(cmd[cmd.index('-O') + 1]).write_text('REMARK no structure\nEND\n')

        with patch('bfee_docking.pdb_parser.subprocess.run', side_effect=fake):
            with self.assertRaisesRegex(RuntimeError, 'No atoms'):
                parser._convert_to_pdbqt()
        self.assertIsNone(parser.get_generated_pdbqt_path())
        self.assertEqual(self.rec.read_bytes(), previous)

    def test_legacy_import_detects_replaced_files(self):
        for engine in ('gnina', 'DSDP'):
            job = self.job(engine, 'A:82')
            package = Path(job.generate_gnina_job_package() if engine == 'gnina' else job.generate_dsdp_job_package())
            folder = package / 'results'
            pose = folder / 'ligand_0001_lig_out.pdbqt'
            log = folder / 'ligand_0001_lig_log.txt'
            pose.write_text(atom())
            log.write_text('mode | affinity\n1 -9\n')
            files = [pose, log, package / 'receptor.pdbqt']
            if engine == 'gnina':
                sides = folder / 'ligand_0001_lig_out_flex_res.pdbqt'
                sides.write_text(atom('CB'))
                files.append(sides)
            self.assertTrue(job.load_dsdp_results(package)[0]['success'])
            self.assertEqual(job.get_redocking_range(0, 0)[0], [1, 2, 3])
            for path in files:
                with self.subTest(engine=engine, path=path.name):
                    content = path.read_bytes()
                    path.write_text(atom(x=7))
                    with self.assertRaisesRegex(ValueError, 'changed'):
                        job.output_MD_prepper_files(0, 0, self.root / 'export')
                    if path == pose:
                        with self.assertRaisesRegex(ValueError, 'changed'):
                            job.get_redocking_range(0, 0)
                    path.write_bytes(content)

    def test_server_scripts_accept_quoted_filenames(self):
        self.lig = self.lig.rename(self.root / "O'Neil.pdbqt")
        for engine in ('gnina', 'DSDP'):
            job = self.job(engine)
            package = Path(job.generate_gnina_job_package() if engine == 'gnina' else job.generate_dsdp_job_package())
            with (package / 'index.csv').open(encoding='utf-8', newline='') as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(Path(row['OriginalPath']), self.lig)
            self.assertTrue((package / 'ligands' / row['Filename']).is_file())
            script, = package.glob('*.sh')
            self.assertNotIn("O'Neil", script.read_text(encoding='utf-8'))
            if shell := shutil.which('sh'):
                subprocess.run([shell, '-n', script.name], cwd=package, check=True)

    def test_local_results_are_validated_before_publication(self):
        pose = 'MODEL 1\n' + atom() + 'ENDMDL\n'
        for output, scores, flex, success in [(pose, '1 -9\n', '', True), (pose, '1 -9\n2 -8\n', '', False),
                                               (pose, '', '', False), ('MODEL 1\n', '1 -9\n', '', False),
                                               (pose, '1 -9\n', 'A:82', False)]:
            def run(cmd, **kwargs):
                Path(cmd[cmd.index('--out') + 1]).write_text(output)
                return subprocess.CompletedProcess(cmd, 0, 'mode | affinity\n' + scores, '')

            job = self.job('smina', flex)
            with self.subTest(output=output, scores=scores, flex=flex), patch('subprocess.run', side_effect=run):
                result, = job.run_docking()
                self.assertEqual(result['success'], success)
                self.assertEqual(job.get_affinity_values(), [[-9.0]] if success else [[]])
                if not success:
                    self.assertIn(result['error'], result['log'].read_text())
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        job.output_MD_prepper_files(0, 0, self.root / 'export')

    def test_completion_uses_actual_local_run_directory(self):
        result = dict(receptor=self.root / 'smina-run-example' / 'receptor.pdbqt', success=True)
        for changed in (None, self.root / 'other'):
            window = SimpleNamespace(_output_directory=changed, _show_info=Mock())
            DockingTab._on_docking_finished(SimpleNamespace(main_window=window), [result])
            self.assertIn(str(result['receptor'].parent), window._show_info.call_args.args[1])

    def build_system(self, system):
        prep = MDPrepper('', '', '', '', 7, str(self.root), None)
        prep.generate_psf = Mock(return_value=('protein.psf', 'protein.pdb'))
        prep.solvate_system = Mock(return_value=('water.psf', 'water.pdb'))

        def ionize(**kwargs):
            for key in ('output_psf_path', 'output_pdb_path'):
                Path(kwargs[key]).write_text('current')

        prep.ionize_system = ionize
        prep.generate_system_psf('protein.pdb', '', None, 10, 'NaCl', 0.1, str(self.root / 'tmp'), str(system))

    def test_archives_trajectory_even_without_checkpoint(self):
        (self.root / 'trajectory.dcd').write_text('previous')
        self.build_system(self.root)
        self.assertFalse((self.root / 'trajectory.dcd').exists())
        archived, = self.root.glob('previous-state-*/trajectory.dcd')
        self.assertEqual(archived.read_text(), 'previous')

    def test_interrupted_system_publish_rolls_back(self):
        system = self.root / 'md_files'
        system.mkdir()
        previous = {'ionized.psf': 'old psf', 'ionized.pdb': 'old pdb', 'trajectory.dcd': 'old trajectory',
                    'state.xml': 'old state', 'ligand.str': 'old ligand'}
        for name, text in previous.items():
            (system / name).write_text(text)
        replace = Path.replace
        failed = False

        def interrupt(path, target):
            nonlocal failed
            if not failed and target == system / 'ionized.pdb':
                failed = True
                raise PermissionError('file in use')
            return replace(path, target)

        with patch.object(Path, 'replace', interrupt), self.assertRaises(PermissionError):
            self.build_system(system)
        self.assertTrue(failed)
        self.assertEqual({p.name: p.read_text() for p in system.iterdir() if p.is_file()}, previous)

    def test_mmgbsa_rejects_short_or_fully_filtered_trajectories(self):
        script = third_party_tools.get_third_party_dir() / 'openmm_scripts' / 'MMGBSA.py'
        modules = {key: ModuleType(key) for key in ('parmed', 'parmed.charmm', 'openmm', 'openmm.app',
                                                     'openmm.unit', 'pandas', 'MDAnalysis.analysis',
                                                     'MDAnalysis.transformations')}
        modules['parmed.charmm'].CharmmParameterSet = Mock()
        modules['MDAnalysis.analysis'].align = Mock()
        transforms = modules['MDAnalysis.transformations']
        transforms.unwrap = transforms.center_in_box = transforms.wrap = Mock()
        with patch.dict(sys.modules, modules):
            analysis = runpy.run_path(str(script))
        with self.assertRaisesRegex(ValueError, 'START_FRAME'):
            analysis['analysis_frames'](1000)
        self.assertEqual(list(analysis['analysis_frames'](1001)), [1000])
        with self.assertRaisesRegex(ValueError, 'No valid frames'):
            analysis['results_table']([])
