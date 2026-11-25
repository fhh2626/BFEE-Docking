import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from bfee_docking.docking import DEFAULT_ENGINE, Docking, _launch_pymol
from bfee_docking.tabs.docking_tab import DockingTab


def pdbqt_atom(serial, name, xyz, atom_type='C', residue='LIG', number=1):
    coords = ''.join(f'{value:8.3f}' for value in xyz)
    return (f'ATOM  {serial:5d} {name:^4s} {residue:>3s} A{number:4d}    '
            f'{coords}  1.00  0.00     0.000 {atom_type}\n')


def pose_model(index, affinity, atom_lines):
    return f'MODEL     {index:4d}\nREMARK minimizedAffinity {affinity:.6f}\n{atom_lines}ENDMDL\n'


class PyDockBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory(prefix='bfee pydock ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.receptor = self.root / 'receptor.pdbqt'
        self.atom = pdbqt_atom(1, 'C1', (4, 0, 0))
        self.receptor.write_text(pdbqt_atom(1, 'C1', (0, 0, 0)) + pdbqt_atom(2, 'C2', (0, 6, 0)), encoding='ascii')
        self.ligand = self.root / 'ligand.pdbqt'
        self.ligand.write_text('ROOT\n' + self.atom + 'ENDROOT\nTORSDOF 0\n', encoding='ascii')
        self.output = self.root / 'results'

    def docking(self, **kwargs):
        return Docking(self.receptor, [self.ligand], ['C'], [[3, 0, 0], [6, 6, 6]],
                       exhaustiveness=2, num_modes=2, output_dir=self.output, **kwargs)

    def test_gui_defaults_to_backend_with_scoring_and_flexible_controls(self):
        tab = DockingTab(SimpleNamespace(_docking_worker=None))
        self.addCleanup(tab.close)
        self.assertEqual(tab._engine_combo.currentText(), 'BFEE-Docking-Backend')
        self.assertEqual(tab._engine_combo.currentData(), DEFAULT_ENGINE)
        self.assertTrue(tab._scoring_combo.isEnabled())
        self.assertTrue(tab._flexible_residues_input.isEnabled())
        self.assertFalse(tab._cnn_mode_combo.isEnabled())
        self.assertFalse(tab._load_results_btn.isEnabled())
        tab._engine_combo.setCurrentText('smina')
        self.assertTrue(tab._scoring_combo.isEnabled())
        self.assertTrue(tab._flexible_residues_input.isEnabled())
        tab._engine_combo.setCurrentText('vina-classic')
        self.assertFalse(tab._scoring_combo.isEnabled())
        self.assertFalse(tab._flexible_residues_input.isEnabled())

    def test_backend_missing_leaves_native_engines_available(self):
        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'needs pydock-torch and PyTorch'):
                self.docking()
            with patch('bfee_docking.docking.third_party_tools.get_docking_executable', return_value='smina') as executable:
                self.docking(engine='smina')
            executable.assert_called_once_with('smina')

    def test_pymol_exit_is_logged_outside_the_launch_call(self):
        command = ['pymol', '-d', 'zoom']
        with patch('bfee_docking.docking.subprocess.Popen') as spawn, patch('bfee_docking.docking.threading.Thread') as thread:
            viewer = spawn.return_value
            viewer.wait.return_value = 3221225477
            preview = self.root / 'viewer'
            preview.mkdir()
            _launch_pymol(command, preview)
            spawn.assert_called_once_with(command, stdin=subprocess.DEVNULL)
            self.assertTrue(preview.is_dir())
            viewer.wait.assert_not_called()
            thread.return_value.start.assert_called_once_with()
            with self.assertLogs('bfee_docking.docking', level='WARNING') as log:
                thread.call_args.kwargs['target']()
            self.assertIn('0xC0000005' if os.name == 'nt' else '3221225477', log.output[0])
            self.assertFalse(preview.exists())
        with patch('bfee_docking.docking.subprocess.Popen', side_effect=FileNotFoundError):
            with self.assertRaisesRegex(FileNotFoundError, 'PyMOL executable not found'):
                _launch_pymol(command, preview)

    def test_simultaneous_previews_snapshot_inputs_and_report_missing_receptor(self):
        poses = self.root / 'name with spaces, and; punctuation.pdbqt'
        poses.write_text(pose_model(1, -1, self.atom), encoding='ascii')
        docking = Docking.__new__(Docking)
        docking._docking_results = [dict(output=poses)]
        docking._protein_pdbqt = self.receptor
        docking._affinity_results = [[-1]]
        with patch('bfee_docking.docking._launch_pymol') as launch:
            for coordinate in (1, 2):
                self.receptor.write_text(pdbqt_atom(1, 'CA', (coordinate, 0, 0)), encoding='ascii')
                docking.open_results(0, 0)
                argv, preview = launch.call_args.args
                self.addCleanup(shutil.rmtree, preview)
                self.assertEqual(argv[1:3], [str(preview / 'bfee_receptor.pdbqt'), str(preview / 'bfee_ligand.pdbqt')])
                self.assertNotIn(poses.stem, argv[-1])
                self.assertEqual(Path(argv[2]).read_bytes(), poses.read_bytes())
            first, second = [call.args[1] for call in launch.call_args_list]
            self.assertNotEqual(first, second)
            self.assertNotEqual((first / 'bfee_receptor.pdbqt').read_bytes(), (second / 'bfee_receptor.pdbqt').read_bytes())
            self.receptor.unlink()
            failed = self.root / 'failed-preview'
            failed.mkdir()
            with patch('bfee_docking.docking.tempfile.mkdtemp', return_value=str(failed)), self.assertRaises(FileNotFoundError):
                docking.open_results(0, 0)
            self.assertFalse(failed.exists())
            self.assertEqual(launch.call_count, 2)

    def test_matches_pose_scores_by_model_not_stdout(self):
        def fake_backend(cmd, **kwargs):
            self.assertEqual(cmd[:3], [sys.executable, '-m', 'bfee_docking._pydock_worker'])
            receptor = Path(cmd[cmd.index('--receptor') + 1])
            self.assertNotEqual(receptor, self.receptor)
            self.assertEqual(receptor.read_bytes(), self.receptor.read_bytes())
            for flag, value in [('--ligand', str(self.ligand)), ('--scoring', 'vinardo'),
                                ('--exhaustiveness', '2'), ('--num_modes', '2'), ('--energy_range', '3.0')]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertIn('--center_x=-1e-05', cmd)
            self.assertIn('--size_z=6', cmd)
            self.assertNotIn('--flexres', cmd)
            second = pdbqt_atom(1, 'C1', (2, 1, 0))
            Path(cmd[cmd.index('--out') + 1]).write_text(
                pose_model(1, -4.25, self.atom) + pose_model(2, -3.5, second), encoding='ascii'
            )
            return subprocess.CompletedProcess(cmd, 0, 'diagnostic text, not a score table', 'worker warning')

        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=object()):
            docking = Docking(self.receptor, [self.ligand], ['C'], [[-1e-5, 0, 0], [6, 6, 6]],
                              scoring='vinardo', exhaustiveness=2, num_modes=2, output_dir=self.output)
        with patch('bfee_docking.docking.subprocess.run', side_effect=fake_backend):
            result, = docking.run_docking()
        self.assertTrue(result['success'])
        self.assertEqual(docking.get_affinity_values(), [[-4.25, -3.5]])
        self.assertEqual(docking.get_redocking_range(0, 1), ([2, 1, 0], [0, 0, 0]))
        self.assertEqual(docking.get_last_docking_type(), 'rigid')
        self.assertEqual(result['log'].read_text(encoding='utf-8'),
                         'diagnostic text, not a score table\n[stderr]\nworker warning\n')

    def test_smina_still_runs_native_executable_with_flex_options(self):
        with patch('bfee_docking.docking.third_party_tools.get_docking_executable', return_value='smina.exe'):
            docking = self.docking(engine='smina', flexible_residues='A:82')

        def fake_smina(cmd, **kwargs):
            self.assertEqual(cmd[0], 'smina.exe')
            self.assertNotIn('-m', cmd)
            self.assertEqual(cmd[cmd.index('--flexres') + 1], 'A:82')
            self.assertEqual(Path(cmd[cmd.index('--out_flex') + 1]), self.output / 'ligand_out_flex_res.pdbqt')
            Path(cmd[cmd.index('--out') + 1]).write_text(pose_model(1, -1.25, self.atom), encoding='ascii')
            return subprocess.CompletedProcess(cmd, 0, '', '')

        with patch('bfee_docking.docking.subprocess.run', side_effect=fake_smina):
            result, = docking.run_docking()
        self.assertTrue(result['success'])

    def test_success_without_pose_or_mismatched_flex_does_not_reuse_old_results(self):
        self.output.mkdir()
        previous = self.output / 'ligand_out.pdbqt'
        previous.write_text(pose_model(1, -2.5, self.atom), encoding='ascii')
        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=object()):
            docking = self.docking(flexible_residues='A:82')

        def fake_backend(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index('--flexres') + 1], 'A:82')
            if mismatch:
                Path(cmd[cmd.index('--out') + 1]).write_text(pose_model(1, -3.5, self.atom), encoding='ascii')
                Path(cmd[cmd.index('--out_flex') + 1]).write_text(
                    f'MODEL        2\n{self.atom}ENDMDL\nMODEL        3\n{self.atom}ENDMDL\n', encoding='ascii'
                )
            return subprocess.CompletedProcess(cmd, 0, '', '')

        for mismatch in (False, True):
            with self.subTest(mismatch=mismatch), patch('bfee_docking.docking.subprocess.run', side_effect=fake_backend):
                result, = docking.run_docking()
                self.assertFalse(result['success'])
                self.assertIsNone(result['output'])
                self.assertEqual(previous.read_text(encoding='ascii'), pose_model(1, -2.5, self.atom))
                self.assertEqual(docking.get_affinity_values(), [[]])
                self.assertIn('[BFEE-Docking]', result['log'].read_text(encoding='utf-8'))
                with self.assertRaises(FileNotFoundError):
                    docking.get_redocking_range(0, 0)

    def test_rejects_duplicate_flexible_residue_that_would_shift_pose_indices(self):
        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=object()):
            docking = self.docking(flexible_residues='A:82')

        def fake_backend(cmd, **kwargs):
            Path(cmd[cmd.index('--out') + 1]).write_text(
                pose_model(1, -3.5, self.atom) + pose_model(2, -2.5, self.atom), encoding='ascii'
            )
            side = pdbqt_atom(1, 'CG1', (1, 2, 0), residue='VAL', number=82)
            Path(cmd[cmd.index('--out_flex') + 1]).write_text(
                f'MODEL        2\n{side}ENDMDL\n' * 2 + f'MODEL        3\n{side}ENDMDL\n', encoding='ascii'
            )
            return subprocess.CompletedProcess(cmd, 0, '', '')

        with patch('bfee_docking.docking.subprocess.run', side_effect=fake_backend):
            result, = docking.run_docking()
        self.assertFalse(result['success'])
        self.assertIn('Duplicate flexible residue', result['error'])
        self.assertFalse(list(self.output.rglob('ligand_out.pdbqt')))

    def test_pydock_same_stem_jobs_and_prior_runs_stay_separate(self):
        other = self.root / 'other' / self.ligand.name
        other.parent.mkdir()
        other.write_bytes(self.ligand.read_bytes())
        original_receptor = self.receptor.read_bytes()

        def fake_backend(cmd, **kwargs):
            first = Path(cmd[cmd.index('--ligand') + 1]) == self.ligand
            atom = pdbqt_atom(1, 'C1', (1 if first else 8, 0, 0))
            Path(cmd[cmd.index('--out') + 1]).write_text(
                pose_model(1, -7 if first else -4, atom), encoding='ascii',
            )
            return subprocess.CompletedProcess(cmd, 0, 'first' if first else 'second', '')

        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=object()):
            docking = Docking(self.receptor, [self.ligand, other], ['C', 'CC'],
                              [[3, 0, 0], [6, 6, 6]], output_dir=self.output)
        with patch('bfee_docking.docking.subprocess.run', side_effect=fake_backend):
            first, second = docking.run_docking()
        self.assertNotEqual(first['output'], second['output'])
        self.assertEqual(docking.get_affinity_values(), [[-7.0], [-4.0]])
        self.assertEqual(docking.get_redocking_range(0, 0)[0], [1, 0, 0])
        self.assertEqual(docking.get_redocking_range(1, 0)[0], [8, 0, 0])
        self.assertEqual(first['log'].read_text(encoding='utf-8').strip(), 'first')
        self.assertEqual(second['log'].read_text(encoding='utf-8').strip(), 'second')
        self.receptor.write_text(self.atom, encoding='ascii')
        exported = docking.output_MD_prepper_files(0, 0, self.root / 'md_export')
        self.assertEqual(exported['rigid_protein'].read_bytes(), original_receptor)

        original_rename = Path.rename

        def deny_first_publish(path, target):
            if target.name == 'ligand-0001':
                raise PermissionError('result folder is locked')
            return original_rename(path, target)

        with patch('bfee_docking.docking.subprocess.run', side_effect=fake_backend), \
                patch.object(Path, 'rename', deny_first_publish):
            failed, retried = docking.run_docking()
        self.assertFalse(failed['success'])
        self.assertIsNone(failed['output'])
        self.assertIn('result folder is locked', failed['error'])
        self.assertTrue(retried['success'])
        self.assertNotEqual(second['output'], retried['output'])
        self.assertTrue(first['output'].is_file())
        self.assertTrue(second['output'].is_file())
        self.assertEqual(first['receptor'].read_bytes(), original_receptor)

    def test_gui_reports_invalid_worker_output_even_with_stderr_warning(self):
        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=object()):
            docking = self.docking()
        with patch('bfee_docking.docking.subprocess.run', return_value=
                   subprocess.CompletedProcess([], 0, '', 'unrelated worker warning')):
            results = docking.run_docking()
        result, = results
        self.assertFalse(result['success'])
        self.assertIn(result['error'], result['log'].read_text(encoding='utf-8'))
        window = SimpleNamespace(_output_directory=self.root, _show_warning=Mock())
        DockingTab._on_docking_finished(SimpleNamespace(main_window=window), results)
        self.assertIn(result['error'], window._show_warning.call_args.args[1])

    def test_rejects_unscored_atom_outside_model(self):
        path = self.root / 'poses.pdbqt'
        path.write_text(pose_model(1, -3.5, self.atom) + pdbqt_atom(2, 'C2', (1, 2, 3)), encoding='ascii')
        docking = Docking.__new__(Docking)
        with self.assertRaisesRegex(ValueError, 'Atom outside a MODEL'):
            docking._pydock_pose_affinities(path)
        self.assertEqual(len(docking._parse_pdbqt_model_atoms(path, 0)), 1)

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_worker_rejects_multi_model_pdbqt_ligand(self):
        tree = self.ligand.read_text(encoding='ascii')
        self.ligand.write_text(f'MODEL 1\n{tree}ENDMDL\nMODEL 2\n{tree}ENDMDL\n', encoding='ascii')
        result, = self.docking().run_docking()
        self.assertFalse(result['success'])
        self.assertIn('split the ligand into individual poses', result['log'].read_text(encoding='utf-8'))
        self.assertIsNone(result['output'])

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_real_backend_rigid_and_flexible_docking_and_export(self):
        docking = self.docking()
        result, = docking.run_docking()
        self.assertTrue(result['success'], result['log'].read_text(encoding='utf-8'))
        self.assertTrue(docking.get_affinity_values()[0])
        self.assertEqual(docking.get_last_docking_type(), 'rigid')

        valine = (
            ('N', (-1.28, 0.65, 0), 'N'), ('CA', (0, 0, 0), 'C'), ('C', (-0.10, -1.51, 0), 'C'),
            ('O', (-1.15, -2.16, 0), 'OA'), ('CB', (1.39, 0.59, 0), 'C'),
            ('CG1', (2.37, -0.47, 0.44), 'C'), ('CG2', (1.43, 1.76, 1.04), 'C'),
        )
        atoms = ''.join(pdbqt_atom(i, name, xyz, kind, 'VAL', 82)
                        for i, (name, xyz, kind) in enumerate(valine, 1))
        atoms += pdbqt_atom(8, 'CB', (12, 0, 0), 'C', 'ALA', 83)
        self.receptor.write_text(atoms, encoding='ascii')
        flexible = self.docking(flexible_residues='A:82,A:83')
        result, = flexible.run_docking()
        self.assertTrue(result['success'], result['log'].read_text(encoding='utf-8'))
        self.assertEqual(flexible.get_last_docking_type(), 'flexible')
        self.assertTrue(flexible.get_affinity_values()[0])
        self.assertEqual(len(flexible.get_redocking_range(0, 0)[0]), 3)
        exported = flexible.output_MD_prepper_files(0, 0, self.root / 'md_prepper')
        self.assertIn('CG1', exported['flexible_residue'].read_text(encoding='ascii'))
        with patch('bfee_docking.docking._launch_pymol') as commands:
            flexible.open_results(0, 0)
            command, preview = commands.call_args.args
            self.addCleanup(shutil.rmtree, preview)
            self.assertIn(str(preview / 'flex_residues.pdb'), command)
        render = preview / 'bfee_receptor.pdbqt'
        remaining = render.read_text(encoding='ascii')
        self.assertIn('ALA A  83', remaining)
        self.assertNotIn('CG1', remaining)
        self.assertIn(' CA ', remaining)
        displayed_sidechains = (preview / 'flex_residues.pdb').read_text(encoding='ascii')
        self.assertIn('CG1', displayed_sidechains)
        self.assertNotIn(' CA ', displayed_sidechains)
