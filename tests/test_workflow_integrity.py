"""Regression tests for file identity across GUI actions and repeated runs."""

import csv
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from bfee_docking import main_gui, third_party_tools
from bfee_docking.docking import Docking
from bfee_docking.drug_file_parser import DrugFileParser
from bfee_docking.md_prepper import MDPrepper
from bfee_docking.pdb_parser import PDBParser
from bfee_docking.tabs.protein_tab import ProteinTab


def atom(name='CA', residue='ALA', chain='A', insertion=' '):
    return (f'ATOM      1 {name:^4s} {residue:>3s} {chain}  82{insertion}   '
            f'{1.:8.3f}{2.:8.3f}{3.:8.3f}  1.00  0.00           C\n')


class WorkflowIntegrityTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.receptor = self.root / 'receptor.pdbqt'
        self.receptor.write_text(atom())
        self.ligand = self.root / 'lig.pdbqt'
        self.ligand.write_text(atom())
        obabel = patch.object(third_party_tools, 'get_obabel_executable', return_value='obabel')
        obabel.start()
        self.addCleanup(obabel.stop)

    def job(self, engine='DSDP', flex=''):
        return Docking(self.receptor, [self.ligand], ['CC'], [[0, 0, 0], [10, 10, 10]],
                       engine=engine, flexible_residues=flex, output_dir=self.root)

    def package(self, job):
        generate = job.generate_dsdp_job_package if job._engine == 'DSDP' else job.generate_gnina_job_package
        root = Path(generate())
        output = root / 'results' / 'ligand_0001_lig_out.pdbqt'
        output.write_text('MODEL 1\n' + atom() + 'ENDMDL\n')
        log = root / 'results' / 'ligand_0001_lig_log.txt'
        log.write_text('mode | affinity\n1 -9\n')
        return root, output, log

    def test_new_packages_are_empty_and_preserve_previous_runs(self):
        for engine in ('DSDP', 'gnina'):
            job = self.job(engine)
            old, _, _ = self.package(job)
            self.receptor.write_text(atom(chain='B'))
            generate = job.generate_dsdp_job_package if engine == 'DSDP' else job.generate_gnina_job_package
            fresh = Path(generate())
            self.assertNotEqual(fresh, old)
            self.assertFalse(job.load_dsdp_results(fresh)[0]['success'])
            self.assertTrue(job.load_dsdp_results(old)[0]['success'])

    def test_validate_all_poses_before_exposing_scores(self):
        job = self.job()
        root, output, log = self.package(job)
        log.write_text('mode | affinity\n1 -9\n2 -8\n')
        first = output.read_text()
        for tail in ('', 'MODEL 2\n' + atom(), 'MODEL 3\n' + atom() + 'ENDMDL\n',
                     'MODEL 2\nATOM   bad\nENDMDL\n'):
            output.write_text(first + tail)
            self.assertFalse(job.load_dsdp_results(root)[0]['success'])
            self.assertEqual(job.get_affinity_values(), [[]])
        output.write_text(first + 'MODEL 2\n' + atom() + 'ENDMDL\n')
        self.assertTrue(job.load_dsdp_results(root)[0]['success'])
        self.assertEqual(job.get_affinity_values(), [[-9, -8]])

    def test_flexible_server_requires_sidechains_on_import_and_export(self):
        job = self.job('gnina', 'A:82')
        root, output, _ = self.package(job)
        self.assertFalse(job.load_dsdp_results(root)[0]['success'])
        sides = output.with_name('ligand_0001_lig_out_flex_res.pdbqt')
        sides.write_text(('MODEL 3\n' + atom() + 'ENDMDL\n') * 2)
        self.assertTrue(job.load_dsdp_results(root)[0]['success'])
        sides.unlink()
        with self.assertRaises(FileNotFoundError):
            job.output_MD_prepper_files(0, 0, self.root / 'md')

    def test_split_legacy_files_keep_flexible_poses(self):
        job = self.job('gnina', 'A:82')
        root, output, log = self.package(job)
        sides = root / 'ligand_0001_lig_out_flex_res.pdbqt'
        sides.write_text(atom('CB'))
        self.assertTrue(job.load_dsdp_results(root)[0]['success'])
        (root / 'docking_config.json').unlink()
        log.rename(root / log.name)
        result, = job.load_dsdp_results(root)
        self.assertTrue(result['success'])
        self.assertEqual(result['type'], 'flexible')
        files = job.output_MD_prepper_files(0, 0, self.root / 'export')
        self.assertEqual(files['flexible_residue'].read_text(), atom('CB'))
        (output.parent / sides.name).write_text(atom('CG'))
        self.assertFalse(job.load_dsdp_results(root)[0]['success'])

    def test_csv_cache_and_write_errors(self):
        job = self.job()
        root, _, log = self.package(job)
        job.load_dsdp_results(root)
        with patch('bfee_docking.docking.rdkit.Chem.MolFromSmiles', return_value=None):
            job.cluster_results()
        log.write_text('lig.pdbqt -5\n')
        job.load_dsdp_results(root)
        saved = self.root / 'scores.csv'
        job.save_results_to_csv(saved)
        with saved.open() as stream:
            self.assertEqual(float(next(csv.DictReader(stream))['best_affinity']), -5)
        with self.assertRaises(OSError):
            job.save_results_to_csv(self.root)

    def test_ligand_stems_and_total_conversion_failure(self):
        files = [self.root / name for name in ('sample.sdf', 'sample.smi')]
        for path in files:
            path.touch()
        with patch.object(DrugFileParser, '_load_molecules_from_file', return_value=[Mock()]):
            parser = DrugFileParser([str(p) for p in files], str(self.root))
        with patch.object(parser, '_execute_conversion_tasks', return_value=[]) as execute:
            with self.assertRaisesRegex(RuntimeError, 'No ligand PDBQT'):
                parser.process_ligand_naive_pipeline()
            tasks = execute.call_args.args[0]
            self.assertEqual(len({t['base_name'] for t in tasks}), 2)
            parser._processed_data = [dict(protonated_smiles=['CC']) for _ in files]
            with self.assertRaisesRegex(RuntimeError, 'No ligand PDBQT'):
                parser._convert_to_pdbqt()
            self.assertEqual(len({t['base_name'] for t in execute.call_args.args[0]}), 2)

    def test_no_previous_mol2_and_chains_added_before_conversion(self):
        old = self.root / 'original_ligand.mol2'
        old.write_text('previous')
        source = self.root / 'source.pdb'
        source.write_text(atom())
        parser = PDBParser(str(source), str(self.root / 'receptor.pdb'))
        parser._run_pdb_tool = Mock()
        parser.has_chain_identifiers = Mock(return_value=False)
        parser._remove_useless_lines = Mock()
        parser._add_hydrogens_with_ph = Mock()
        calls = Mock()
        parser.add_chain_identifiers = calls.add_chain
        parser._convert_to_pdbqt = calls.convert
        with patch('bfee_docking.pdb_parser.MDAnalysis.Universe') as universe:
            universe.return_value.select_atoms.return_value.n_atoms = 0
            parser.process_protein_pipeline(ligand_mol2=old)
        self.assertIsNone(parser._add_hydrogens_with_ph.call_args.kwargs['ligand_mol2'])
        self.assertEqual([c[0] for c in calls.method_calls], ['add_chain', 'convert'])

    def test_invalid_edit_clears_previous_box(self):
        parser = object.__new__(PDBParser)
        tab = Mock()
        tab.main_window._protein_parser = parser
        tab._radio_specify_manually.isChecked.return_value = True
        for field in ('center_x', 'center_y', 'center_z', 'length_x', 'length_y', 'length_z'):
            getattr(tab, '_' + field + '_input').text.return_value = '10'
        for value in ('0', 'abc', ''):
            parser._docking_region = [[0, 0, 0], [10, 10, 10]]
            tab._length_x_input.text.return_value = value
            ProteinTab._on_manual_range_changed(tab)
            self.assertIsNone(parser.get_generated_docking_range())

    def test_degenerate_computed_boxes_clear_previous_range(self):
        parser = object.__new__(PDBParser)
        parser._input_pdb = parser._output_pdb = self.receptor
        parser._hetatm_labels = ['LIG']
        parser._hetatm_selections = ['resname LIG']
        atoms = SimpleNamespace(positions=np.array([[1., 2., 3.]]), n_atoms=1)
        with patch('bfee_docking.pdb_parser.MDAnalysis.Universe') as universe:
            universe.return_value.atoms = atoms
            universe.return_value.select_atoms.return_value = atoms
            for method, args in ((parser.set_blind_docking_range, ()), (parser.set_known_ligand_range, ('LIG',))):
                method(*args, margin=6)
                with self.assertRaises(ValueError):
                    method(*args, margin=0)
                self.assertIsNone(parser.get_generated_docking_range())

    def test_protein_identifiers(self):
        prep = MDPrepper('', '', '', '', 7, str(self.root), None)
        pdb = self.root / 'input.pdb'
        pdb.write_text(atom(chain=' '))
        self.assertIn('PROT', prep._analyze_pdb_structure(str(pdb)))
        pdb.write_text(atom('HD1', 'HIS', insertion='A') + atom('HE2', 'HIS', insertion='B'))
        prep.fix_histidine_names(str(pdb))
        self.assertEqual([line[17:20] for line in pdb.read_text().splitlines()], ['HSD', 'HSE'])

    def test_pdb2pqr_releases_only_its_own_log(self):
        root = logging.getLogger()
        log = self.root / 'protein.log'
        original = logging.FileHandler(log)
        root.addHandler(original)
        self.addCleanup(original.close)
        self.addCleanup(root.removeHandler, original)
        for exit_code in (0, 1):
            handler = logging.FileHandler(log)
            self.addCleanup(handler.close)
            self.addCleanup(root.removeHandler, handler)
            def run():
                root.addHandler(handler)
                raise SystemExit(exit_code)
            with patch.object(third_party_tools, '_get_pdb2pqr_main_callable', return_value=run):
                if exit_code:
                    with self.assertRaises(third_party_tools.PDB2PQRError):
                        third_party_tools.run_pdb2pqr('input.pdb', str(log.with_suffix('.pqr')))
                else:
                    third_party_tools.run_pdb2pqr('input.pdb', str(log.with_suffix('.pqr')))
            self.assertNotIn(handler, root.handlers)
            self.assertIsNone(handler.stream)
            self.assertIn(original, root.handlers)
            self.assertIsNotNone(original.stream)

    def test_protein_charge_record_survives_new_prepper(self):
        def add_hydrogens(input_pdb_path, output_pdb_path, cleanup_temp_files):
            self.assertFalse(cleanup_temp_files)
            path = Path(output_pdb_path)
            path.write_text(atom(residue='ASP'))
            path.with_suffix('.pqr').write_text(atom(residue='ASP')[:54] + ' 0.0 1.5\n')
            return path

        first = MDPrepper(str(self.receptor), '', '', '', 7, str(self.root), None)
        with patch.object(first, 'add_hydrogens', side_effect=add_hydrogens):
            pdb = Path(first.process_protein())
        second = MDPrepper(str(pdb), '', '', '', 7, str(self.root), None)
        second.analyze_protonation_states(str(pdb.with_suffix('.pqr')))
        script = self.root / 'psf.tcl'
        second._generate_psfgen_tcl(str(script), 'protein.rtf', {'A': str(pdb)}, 'out.psf', 'out.pdb',
                                    second._analyze_pdb_structure(str(pdb)))
        self.assertIn('patch ASPP A:82', script.read_text())

    def test_patch_targets_preserve_insertions_and_ignore_terminal_charges(self):
        prep = MDPrepper('', '', '', '', 7, str(self.root), None)
        pqr = self.root / 'charges.pqr'
        rows = [('N', 'ASP', ' ', 1), ('CB', 'ASP', ' ', -1),
                ('CB', 'ASP', 'A', -1), ('CB', 'ASP', 'B', 0), ('SG', 'CYS', 'C', -1)]
        pqr.write_text(''.join(atom(name, residue, insertion=code)[:54] + f' {q} 1.5\n'
                               for name, residue, code, q in rows))
        prep.analyze_protonation_states(pqr)
        script = self.root / 'psf.tcl'
        prep._generate_psfgen_tcl(str(script), 'protein.rtf', {'A': 'a.pdb'}, 'out.psf', 'out.pdb',
                                  {'A': {'chain': 'A'}})
        commands = [line for line in script.read_text().splitlines() if line.startswith('patch ')]
        self.assertCountEqual(commands, ['patch ASPP A:82B', 'patch CYSD A:82C'])

    def test_old_checkpoint_is_archived_when_system_changes(self):
        prep = MDPrepper('', '', '', '', 7, str(self.root), None)
        prep.generate_psf = Mock(return_value=('p.psf', 'p.pdb'))
        prep.solvate_system = Mock(return_value=('s.psf', 's.pdb'))
        def ionize(**kwargs):
            for name in ('output_psf_path', 'output_pdb_path'):
                Path(kwargs[name]).write_text('new')
        prep.ionize_system = ionize
        system = self.root / 'system'
        system.mkdir()
        (system / 'state.xml').write_text('old')
        prep.generate_system_psf('p.pdb', '', None, 10, 'NaCl', 0.1, str(self.root / 'temp'), str(system))
        self.assertFalse((system / 'state.xml').exists())
        self.assertEqual([p.read_text() for p in system.glob('previous-state-*/state.xml')], ['old'])

    def test_invalid_settings_do_not_break_default_theme(self):
        path = self.root / 'settings.ini'
        path.write_text('invalid')
        window = SimpleNamespace()
        window._save_settings = lambda: main_gui.MainWindow._save_settings(window)
        with patch.object(main_gui, '_get_settings_path', return_value=path), patch.object(main_gui, 'QApplication'):
            main_gui.MainWindow._load_settings(window)
            main_gui.MainWindow._apply_theme(window, 'Default')
        self.assertEqual(path.read_text(), 'invalid')

    def test_close_is_deferred_during_work(self):
        window = Mock()
        window._docking_worker.isRunning.return_value = True
        window._ligand_processing_worker = None
        event = Mock()
        main_gui.MainWindow.closeEvent(window, event)
        event.ignore.assert_called_once()
        main_gui.MainWindow._wait_for_workers(window)
        window._docking_worker.wait.assert_called_once()
