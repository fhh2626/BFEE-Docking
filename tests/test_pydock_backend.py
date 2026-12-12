import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QCoreApplication, QEvent, QProcess, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from bfee_docking import docking as docking_module
from bfee_docking.docking import DEFAULT_ENGINE, Docking
from bfee_docking.tabs.docking_tab import DockingTab
from bfee_docking.tabs.results_tab import ResultsTab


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

    def choose_local(self, tab, text):
        combo = tab._local_optimizer_combo
        index = combo.findText(text)
        self.assertGreaterEqual(index, 0, text)
        combo.setCurrentIndex(index)

    def make_chemistry_ligand(self, smiles='CCO', base_name='ethanol'):
        from bfee_docking.drug_file_parser import DrugFileParser
        from bfee_docking import third_party_tools

        output = self.root / f'prepared-{base_name}'
        output.mkdir()
        result = DrugFileParser._convert_task_to_pdbqt({
            'smiles': smiles, 'mol_idx': 0, 'prot_idx': 0, 'base_name': base_name,
            'output_dir': str(output), 'obabel_path': str(third_party_tools.get_obabel_executable()),
            'task_id': 0,
        })
        self.assertTrue(result['success'], result['error'])
        pdbqt = Path(result['pdbqt_path'])
        chemistry = pdbqt.with_suffix('.sdf')
        self.assertTrue(chemistry.is_file())
        return pdbqt, chemistry

    def write_rtm_receptor(self):
        receptor = self.root / 'rtm_receptor.pdbqt'
        receptor.write_text(pdbqt_atom(1, 'CA', (1, 0, 0), 'C', 'ALA')
                            + pdbqt_atom(2, 'CB', (2, 1, 0), 'C', 'ALA')
                            + pdbqt_atom(3, 'O', (3, 0, 0), 'O', 'ALA'), encoding='ascii')
        return receptor

    def test_server_format_and_imported_units_follow_final_scorer(self):
        from bfee_docking._pydock_server_run import digest, receipt

        for search, final, version, unit in [('vinardo', None, 2, 'kcal/mol'),
                                              ('vina', 'server-plugin', 3, None),
                                              ('server-plugin', 'vinardo', 3, 'kcal/mol')]:
            with self.subTest(search=search, final=final):
                root = Path(self.docking(server_job=True, scoring=search, rescoring=final).generate_pydock_job_package())
                config_path = root / 'docking_config.json'
                cfg = json.loads(config_path.read_text())
                self.assertEqual(cfg['format'], f'bfee-pydock-{version}')
                self.assertEqual('rescoring' in cfg, final is not None)
                out = root / 'results'
                out.mkdir()
                ligand = 'ligand_0001'
                pose = out / f'{ligand}_out.pdbqt'
                pose.write_text(pose_model(1, 17.25, self.atom))
                (out / f'{ligand}_log.txt').write_text('test log')
                (out / f'{ligand}.done').write_text(json.dumps(receipt(
                    [digest(config_path), digest(root / 'index.csv')], f'{ligand}.pdbqt', pose, None)))
                reader = self.docking(server_job=True)
                result, = reader.load_pydock_results(root)
                self.assertTrue(result['success'], result)
                self.assertEqual(reader.get_score_unit(), unit)
                if final == 'server-plugin':
                    # An interim v2 package is ambiguous: old runners ignored rescoring.
                    config_path.write_text(json.dumps(dict(cfg, format='bfee-pydock-2')))
                    (out / f'{ligand}.done').write_text(json.dumps(receipt(
                        [digest(config_path), digest(root / 'index.csv')], f'{ligand}.pdbqt', pose, None)))
                    result, = reader.load_pydock_results(root)
                    self.assertFalse(result['success'])
                    self.assertIn('does not confirm', result['error'])
                    (out / f'{ligand}_log.txt').write_text(f'Final rescoring: {final}\n')
                    result, = reader.load_pydock_results(root)
                    self.assertTrue(result['success'], result)
                    self.assertIsNone(reader.get_score_unit())

    def test_legacy_server_index_without_chemistry_columns_still_imports(self):
        from bfee_docking._pydock_server_run import digest, receipt

        root = Path(self.docking(server_job=True).generate_pydock_job_package())
        index = root / 'index.csv'
        with index.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        with index.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, ['Filename', 'OriginalPath', 'SMILES', 'SHA256'])
            writer.writeheader()
            writer.writerows({key: row[key] for key in writer.fieldnames} for row in rows)
        out = root / 'results'
        out.mkdir()
        pose = out / 'ligand_0001_out.pdbqt'
        pose.write_text(pose_model(1, 17.25, self.atom))
        (out / 'ligand_0001_log.txt').write_text('test log')
        (out / 'ligand_0001.done').write_text(json.dumps(receipt(
            [digest(root / 'docking_config.json'), digest(index)], 'ligand_0001.pdbqt', pose, None)))
        result, = self.docking(server_job=True).load_pydock_results(root)
        self.assertTrue(result['success'], result)

    def test_server_index_rejects_invalid_chemistry_entries(self):
        from bfee_docking._pydock_server_run import read_index

        def rows(chemistry, checksum='0' * 64, repeat=False):
            row = 'ligand_0001.pdbqt,original,C,' + '1' * 64 + f',{chemistry},{checksum}\n'
            if repeat:
                row += row.replace('ligand_0001.pdbqt', 'ligand_0002.pdbqt', 1)
            return 'Filename,OriginalPath,SMILES,SHA256,Chemistry,ChemistrySHA256\n' + row

        index = self.root / 'index.csv'
        index.write_text(rows('ligand_0001.sdf'), encoding='utf-8')
        self.assertEqual(len(read_index(self.root)), 1)
        for text in (rows('../ligand_0001.sdf'), rows('ligand_0001.sdf', ''), rows('ligand_0001.sdf', repeat=True)):
            with self.subTest(text=text):
                index.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError):
                    read_index(self.root)

    def test_gui_defaults_to_smina_without_local_backend(self):
        for missing in ('pydock', 'torch'):
            with (self.subTest(missing=missing),
                  patch.object(importlib.util, 'find_spec', side_effect=lambda name: None if name == missing else object())):
                tab = DockingTab(SimpleNamespace(_docking_worker=None))
                self.addCleanup(self.destroy_probe_tab, tab)
                self.assertEqual(tab._engine_combo.currentData(), 'smina')
                self.assertEqual(tab._scoring_combo.currentText(), 'vina')
                self.assertEqual([tab._scoring_combo.itemText(i) for i in range(tab._scoring_combo.count())],
                                 ['vina', 'vinardo'])
                self.assertTrue(tab._scoring_combo.isEnabled())
                self.assertEqual(tab._exhaustiveness_input.text(), '32')
                self.assertTrue(tab._exhaustiveness_input.isEnabled())
                self.assertTrue(tab._start_docking_btn.isEnabled())
                self.assertFalse(tab._generate_server_inputs_btn.isEnabled())
                self.assertFalse(tab._load_results_btn.isEnabled())
                self.assertFalse(tab._backend_options.isEnabled())
                for combo in (tab._global_optimizer_combo, tab._local_optimizer_combo):
                    self.assertEqual(combo.currentIndex(), -1)
                for field in (tab._search_steps_input, tab._sub_swarms_input):
                    self.assertEqual(field.text(), '')
                for widget in (tab._global_optimizer_combo, tab._local_optimizer_combo, tab._search_steps_input,
                               tab._sub_swarms_input, tab._device_combo, tab._rescoring_check, tab._rescoring_combo):
                    self.assertFalse(widget.isEnabled())

    def test_gui_defaults_to_pydock_with_local_backend(self):
        with (patch.object(importlib.util, 'find_spec', return_value=object()),
              patch.object(docking_module, '_backend_catalog', docking_module._BACKEND_FALLBACKS),
              patch('bfee_docking.tabs.docking_tab._OPTIMIZER_PROBE_SCRIPT',
                    'print(\'{"requires_local_optimizer": false, "default_niches": 16, '
                    '"supported_search_parameters": ["exhaustiveness", "search_steps", "niches"]}\')')):
            tab = DockingTab(SimpleNamespace(_docking_worker=None))
            self.addCleanup(self.destroy_probe_tab, tab)
            self.wait_for_probes(tab)
        self.assertEqual(tab._engine_combo.currentData(), 'pydock')
        self.assertEqual(tab._scoring_combo.currentText(), 'vina')
        self.assertTrue(tab._backend_options.isEnabled())
        self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
        self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
        self.assertEqual(tab._device_combo.currentData(), 'cpu')
        self.assertEqual([field.text() for _, _, field in tab._search_fields()], ['640', '3000', '16'])

    def test_return_to_backend_keeps_optimizer_visible_during_failed_check(self):
        with (patch.object(importlib.util, 'find_spec', return_value=object()),
              patch.object(docking_module, '_backend_catalog', docking_module._BACKEND_FALLBACKS),
              patch('bfee_docking.tabs.docking_tab._OPTIMIZER_PROBE_SCRIPT', 'print(\'"unavailable"\')')):
            tab = DockingTab(SimpleNamespace(_docking_worker=None))
            self.addCleanup(self.destroy_probe_tab, tab)
            tab._global_optimizer_combo.setCurrentText('Monte Carlo')
            tab._engine_combo.setCurrentText('smina')
            self.assertEqual(tab._global_optimizer_combo.currentIndex(), -1)
            tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'monte_carlo')
            self.assertFalse(tab._start_docking_btn.isEnabled())
            self.wait_for_probes(tab)
            self.assertIn('unavailable', tab._gradient_note.text())
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'monte_carlo')
            self.assertTrue(tab._global_optimizer_combo.isEnabled())
            self.assertFalse(tab._start_docking_btn.isEnabled())

    def test_server_generation_without_local_torch(self):
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'],
                                 _show_warning=Mock(), _show_error=Mock(), _show_info=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        with (patch.object(docking_module, '_backend_catalog', None),
              patch('bfee_docking.tabs.docking_tab.importlib.util.find_spec',
                    side_effect=lambda name: Mock() if name == 'pydock' else None)):
            tab = DockingTab(window)
            self.addCleanup(self.destroy_probe_tab, tab)
            self.assertEqual(tab._engine_combo.currentData(), 'smina')
            tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
            self.assertTrue(tab._generate_server_inputs_btn.isEnabled())
            tab._generate_server_inputs_btn.click()
        window._show_error.assert_not_called()
        package, = self.output.glob('result/pydock_job-*')
        self.assertTrue((package / 'docking_config.json').is_file())

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_chemistry_sidecar_reaches_rtmscore_local_and_server_workers(self):
        from pydock.scoring import scoring_names
        if 'rtmscore' not in scoring_names():
            self.skipTest('RTMScore is not installed')

        ligand, chemistry = self.make_chemistry_ligand()
        receptor = self.write_rtm_receptor()
        kwargs = dict(protein_pdbqt=receptor, ligand_pdbqts=[ligand], ligand_smiles=['CCO'],
                      docking_range=[[1, 0, 0], [6, 6, 6]], exhaustiveness=1, num_modes=1,
                      scoring='rtmscore', output_dir=self.output / 'local', energy_range=3,
                      global_optimizer='pso', local_optimizer=None, search_steps=1, niches=1)
        local_job = Docking(**kwargs)
        local, = local_job.run_docking()
        self.assertTrue(local['success'], local)
        self.assertIn('Scoring: rtmscore | Global optimizer: pso | Local optimizer: (none)', local['stdout'])
        self.assertEqual(len(local['affinities']), 1)
        self.assertTrue(math.isfinite(local['affinities'][0]))
        self.assertIsNone(local_job.get_score_unit())

        server_job = Docking(**{**kwargs, 'output_dir': self.output / 'server', 'server_job': True,
                                'scoring': 'vina', 'rescoring': 'rtmscore'})
        package = Path(server_job.generate_pydock_job_package())
        packaged = package / 'ligands' / 'ligand_0001.sdf'
        self.assertTrue(packaged.is_file())
        self.assertEqual(packaged.read_bytes(), chemistry.read_bytes())
        with (package / 'index.csv').open(encoding='utf-8', newline='') as stream:
            row, = list(csv.DictReader(stream))
        self.assertEqual(row['Chemistry'], packaged.name)
        run = subprocess.run([sys.executable, '-m', 'bfee_job._pydock_server_run'], cwd=package,
                             capture_output=True, timeout=60)
        log = package / 'results/ligand_0001_log.txt'
        self.assertEqual(run.returncode, 0, log.read_text(encoding='utf-8', errors='replace'))
        self.assertIn('Final rescoring: rtmscore', log.read_text(encoding='utf-8', errors='replace'))
        imported, = server_job.load_pydock_results(package)
        self.assertTrue(imported['success'], imported)
        self.assertEqual(len(imported['affinities']), 1)
        self.assertIsNone(server_job.get_score_unit())

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_chemistry_sidecars_stay_aligned_for_multiple_ligands(self):
        from pydock.scoring import scoring_names
        if 'rtmscore' not in scoring_names():
            self.skipTest('RTMScore is not installed')

        ethanol, ethanol_sdf = self.make_chemistry_ligand()
        caffeine, caffeine_sdf = self.make_chemistry_ligand('Cn1c(=O)c2c(ncn2C)n(C)c1=O', 'caffeine')
        receptor = self.write_rtm_receptor()
        kwargs = dict(protein_pdbqt=receptor, ligand_pdbqts=[ethanol, caffeine],
                      ligand_smiles=['CCO', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'],
                      docking_range=[[1, 0, 0], [6, 6, 6]], exhaustiveness=1, num_modes=1,
                      scoring='vina', rescoring='rtmscore', output_dir=self.output / 'multi-local',
                      energy_range=3, global_optimizer='pso', local_optimizer=None, search_steps=1, niches=1)
        job = Docking(**kwargs)
        rows = job.run_docking()
        self.assertEqual([row['success'] for row in rows], [True, True], rows)
        self.assertTrue(all(len(row['affinities']) == 1 and math.isfinite(row['affinities'][0]) for row in rows))

        package = Path(Docking(**{**kwargs, 'output_dir': self.output / 'multi-server',
                                  'server_job': True}).generate_pydock_job_package())
        with (package / 'index.csv').open(encoding='utf-8', newline='') as stream:
            first, second = list(csv.DictReader(stream))
        self.assertEqual((package / 'ligands' / first['Chemistry']).read_bytes(), ethanol_sdf.read_bytes())
        self.assertEqual((package / 'ligands' / second['Chemistry']).read_bytes(), caffeine_sdf.read_bytes())

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_discovered_builtin_local_optimizer_reaches_local_and_server_workers(self):
        from pydock.optimization.registry import local_optimizers

        if 'trust_sr1' not in local_optimizers.factories:
            self.skipTest('Trust-Region SR1 is not installed')
        # Cover headless Docking construction before any Qt discovery has run.
        with patch.object(docking_module, '_backend_catalog', None):
            direct = self.docking(global_optimizer='pso', local_optimizer='trust_sr1', server_job=True)
            self.assertEqual(direct._local_optimizer, 'trust_sr1')

        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock(), _show_error=Mock(), _show_info=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        with (patch.object(docking_module, '_backend_catalog', None),
              patch.object(self.app, '_bfee_backend_registry_discovery', None, create=True)):
            tab = DockingTab(window)
            discovery = self.app._bfee_backend_registry_discovery
            try:
                self.wait_for_registry()
                self.wait_for_probes(tab)
                self.assertTrue(tab._start_docking_btn.isEnabled(), tab._gradient_note.text())
                sr1 = tab._local_optimizer_combo.findData('trust_sr1')
                self.assertGreaterEqual(sr1, 0)
                tab._exhaustiveness_input.setText('4')
                tab._search_steps_input.setText('3')
                tab._sub_swarms_input.setText('1')
                self.choose_local(tab, 'Trust-Region SR1')
                self.assertEqual(tab._search_steps_input.text(), '3')
                with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                    tab._start_docking_btn.click()
                window._show_error.assert_not_called()
                job = window._docking_worker.docking_instance
                row, = job.run_docking()
                self.assertTrue(row['success'], row)
                self.assertIn('Local optimizer: trust_sr1 | Search steps: 3', row['stdout'])
                tab._on_local_worker_stopped()
                tab._generate_server_inputs_btn.click()
                window._show_error.assert_not_called()
                package, = self.output.glob('result/pydock_job-*')
                cfg = json.loads((package / 'docking_config.json').read_text(encoding='utf-8'))
                self.assertEqual(cfg['local_optimizer'], 'trust_sr1')
                run = subprocess.run([sys.executable, '-m', 'bfee_job._pydock_server_run'], cwd=package,
                                     capture_output=True, timeout=45)
                log = (package / 'results/ligand_0001_log.txt').read_text(encoding='utf-8')
                self.assertEqual(run.returncode, 0, log)
                self.assertIn('Local optimizer: trust_sr1 | Search steps: 3', log)
                row, = job.load_pydock_results(package)
                self.assertTrue(row['success'], row)
            finally:
                self.destroy_probe_tab(tab)
                self.destroy_probe_tab(discovery)

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_discovered_builtin_global_optimizer_reaches_local_and_server_workers(self):
        from pydock.optimization.registry import global_optimizers

        if 'shade_cmaes' not in global_optimizers.factories:
            self.skipTest('SHADE/CMA-ES is not installed')
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock(), _show_error=Mock(), _show_info=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        with (patch.object(docking_module, '_backend_catalog', None),
              patch.object(self.app, '_bfee_backend_registry_discovery', None, create=True)):
            tab = DockingTab(window)
            discovery = self.app._bfee_backend_registry_discovery
            try:
                self.wait_for_registry()
                self.wait_for_probes(tab)
                index = tab._global_optimizer_combo.findData('shade_cmaes')
                self.assertGreaterEqual(index, 0)
                fields = (tab._exhaustiveness_input, tab._search_steps_input, tab._sub_swarms_input)
                for field in fields:
                    field.setText('5')
                for optimizer_index in (index, tab._global_optimizer_combo.findData('pso'), index):
                    tab._global_optimizer_combo.setCurrentIndex(optimizer_index)
                    self.wait_for_probes(tab)
                    self.assertTrue(tab._start_docking_btn.isEnabled(), tab._gradient_note.text())
                    self.assertEqual(tuple(field.text() for field in fields), ('640', '3000', '16'))
                    for field in fields:
                        field.setText('5')
                self.choose_local(tab, 'None')
                tab._exhaustiveness_input.setText('1')
                tab._search_steps_input.setText('1')
                tab._sub_swarms_input.setText('1')
                with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                    tab._start_docking_btn.click()
                window._show_error.assert_not_called()
                job = window._docking_worker.docking_instance
                row, = job.run_docking()
                self.assertTrue(row['success'], row)
                self.assertIn('Global optimizer: shade_cmaes | Local optimizer: (none) | Search steps: 1',
                              row['stdout'])
                tab._on_local_worker_stopped()
                old = set(self.output.glob('result/pydock_job-*'))
                tab._generate_server_inputs_btn.click()
                window._show_error.assert_not_called()
                package, = set(self.output.glob('result/pydock_job-*')) - old
                cfg = json.loads((package / 'docking_config.json').read_text(encoding='utf-8'))
                self.assertEqual(cfg['global_optimizer'], 'shade_cmaes')
                self.assertIsNone(cfg['local_optimizer'])
                self.assertEqual(cfg['niches'], 1)
                run = subprocess.run([sys.executable, '-m', 'bfee_job._pydock_server_run'], cwd=package,
                                     capture_output=True, timeout=45)
                log = (package / 'results/ligand_0001_log.txt').read_text(encoding='utf-8')
                self.assertEqual(run.returncode, 0, log)
                self.assertIn('Global optimizer: shade_cmaes | Local optimizer: (none) | Search steps: 1', log)
                row, = job.load_pydock_results(package)
                self.assertTrue(row['success'], row)
            finally:
                self.destroy_probe_tab(tab)
                self.destroy_probe_tab(discovery)

    def test_delayed_local_discovery_does_not_save_an_automatic_none(self):
        from bfee_docking.optimizer_policy import GlobalCapabilities
        from bfee_docking.tabs import docking_tab

        name = 'sr1-search'
        for found in (True, False):
            with (self.subTest(found=found), patch.object(docking_module, '_backend_catalog', None),
                  patch.object(self.app, '_bfee_backend_registry_discovery', None, create=True),
                  patch.object(docking_module, '_backend_plugins',
                               side_effect=lambda group: {name: 1} if group == 'global_optimizers' else {}),
                  patch.object(docking_tab.importlib.util, 'find_spec', return_value=Mock()),
                  patch.object(docking_tab, 'BACKEND_REGISTRY_PROBE', 'import time; time.sleep(60)'),
                  patch.object(docking_tab, '_OPTIMIZER_PROBE_SCRIPT',
                               'print({"requires_local_optimizer": False})')):
                tab = DockingTab(SimpleNamespace(_docking_worker=None))
                discovery = self.app._bfee_backend_registry_discovery
                try:
                    tab._global_capabilities[name] = GlobalCapabilities(False)
                    tab._global_optimizer_combo.setCurrentIndex(tab._global_optimizer_combo.findData(name))
                    self.assertTrue(tab._start_docking_btn.isEnabled())
                    self.assertTrue(tab._generate_server_inputs_btn.isEnabled())
                    discovery.stop()
                    if found:
                        discovery._complete(dict(global_optimizers=['pso', 'monte_carlo'],
                                                 local_optimizers=['bfgs', 'trust_sr1'],
                                                 scorers=['vina', 'vinardo', 'default']), '')
                    else:
                        discovery._complete(None, 'Capability check timed out.')
                    self.wait_for_probes(tab)
                    self.assertTrue(tab._start_docking_btn.isEnabled(), tab._gradient_note.text())
                    self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
                    self.assertEqual(tab._preferred_local, 'bfgs')
                    self.assertEqual(tab._local_optimizer_combo.findData('trust_sr1') >= 0, found)
                finally:
                    self.destroy_probe_tab(tab)
                    self.destroy_probe_tab(discovery)

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_discovered_builtin_scorer_reaches_search_and_rescoring_workers(self):
        from pydock.scoring import scoring_names

        if 'rfscore_v3' not in scoring_names():
            self.skipTest('RF-Score V3 is not installed')
        with patch.object(docking_module, '_backend_catalog', None):
            self.docking(global_optimizer='pso', local_optimizer=None, scoring='rfscore_v3', rescoring='rfscore_v3')

        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock(), _show_error=Mock(), _show_info=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        with (patch.object(docking_module, '_backend_catalog', None),
              patch.object(self.app, '_bfee_backend_registry_discovery', None, create=True)):
            tab = DockingTab(window)
            discovery = self.app._bfee_backend_registry_discovery
            try:
                tab._scoring_combo.setCurrentText('vinardo')
                tab._rescoring_combo.setCurrentText('vinardo')
                self.wait_for_registry()
                self.wait_for_probes(tab)
                for combo in (tab._scoring_combo, tab._rescoring_combo):
                    self.assertEqual(combo.currentText(), 'vinardo')
                    self.assertGreaterEqual(combo.findText('rfscore_v3'), 0)

                tab._scoring_combo.setCurrentText('rfscore_v3')
                self.wait_for_probes(tab)
                self.assertIsNone(tab._local_optimizer_combo.currentData())
                tab._exhaustiveness_input.setText('3')
                tab._search_steps_input.setText('2')
                tab._sub_swarms_input.setText('1')
                with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                    tab._start_docking_btn.click()
                window._show_error.assert_not_called()
                job = window._docking_worker.docking_instance
                result, = job.run_docking()
                self.assertTrue(result['success'], result)
                self.assertIn('Scoring: rfscore_v3 | Global optimizer: pso | Local optimizer: (none)', result['stdout'])
                self.assertIsNone(job.get_score_unit())
                tab._on_local_worker_stopped()

                tab._scoring_combo.setCurrentText('vina')
                tab._rescoring_check.click()
                tab._rescoring_combo.setCurrentText('rfscore_v3')
                self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
                tab._generate_server_inputs_btn.click()
                window._show_error.assert_not_called()
                package, = self.output.glob('result/pydock_job-*')
                run = subprocess.run([sys.executable, '-m', 'bfee_job._pydock_server_run'], cwd=package,
                                     capture_output=True, timeout=45)
                log = (package / 'results/ligand_0001_log.txt').read_text(encoding='utf-8')
                self.assertEqual(run.returncode, 0, log)
                self.assertIn('Local optimizer: bfgs', log)
                self.assertIn('Final rescoring: rfscore_v3', log)
                result, = job.load_pydock_results(package)
                self.assertTrue(result['success'], result)
                self.assertIsNone(job.get_score_unit())
            finally:
                self.destroy_probe_tab(tab)
                self.destroy_probe_tab(discovery)

    def test_optional_backend_rescoring_controls(self):
        tab = DockingTab(SimpleNamespace(_docking_worker=None))
        self.addCleanup(self.destroy_probe_tab, tab)
        tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
        tab._scoring_combo.setCurrentText('vina')
        tab._rescoring_check.setChecked(False)
        self.assertFalse(tab._rescoring_combo.isEnabled())
        tab._rescoring_check.click()
        self.assertTrue(tab._rescoring_combo.isEnabled())
        self.assertEqual(tab._rescoring_combo.findText('default'), -1)
        tab._rescoring_combo.setCurrentText('vinardo')
        self.assertEqual(tab._rescoring_combo.currentText(), 'vinardo')
        self.assertEqual(tab._scoring_combo.currentText(), 'vina')
        tab._engine_combo.setCurrentText('gnina')
        self.assertFalse(tab._rescoring_check.isEnabled())
        self.assertFalse(tab._rescoring_combo.isEnabled())
        tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
        self.assertTrue(tab._rescoring_combo.isEnabled())
        self.assertEqual(tab._rescoring_combo.currentText(), 'vinardo')
        tab._rescoring_check.click()
        self.assertFalse(tab._rescoring_combo.isEnabled())

    def test_switching_methods_updates_search_profile_without_resetting_on_scorer_change(self):
        tab = DockingTab(SimpleNamespace(_docking_worker=None))
        self.addCleanup(self.destroy_probe_tab, tab)
        tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
        tab._global_optimizer_combo.setCurrentText('Monte Carlo')
        self.wait_for_probes(tab)
        fields = (tab._exhaustiveness_input, tab._search_steps_input, tab._sub_swarms_input)

        def budget():
            return tuple(field.text() for field in fields)

        monte_carlo_budget = budget()
        tab._global_optimizer_combo.setCurrentText('PSO')
        self.wait_for_probes(tab)
        self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
        self.assertTrue(tab._sub_swarms_input.isEnabled())
        pso_budget = budget()
        self.assertNotEqual(pso_budget, monte_carlo_budget)
        edited_budget = tuple(str(int(value) + 1) for value in pso_budget)
        for field, value in zip(fields, edited_budget):
            field.setText(value)
        tab._scoring_combo.setCurrentText('vina')
        tab._scoring_combo.setCurrentText('vinardo')
        self.assertEqual(budget(), edited_budget)

        self.choose_local(tab, 'None')
        tab._global_optimizer_combo.setCurrentText('Monte Carlo')
        self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
        self.assertEqual(tab._local_optimizer_combo.findText('None'), -1)
        self.assertFalse(tab._local_optimizer_combo.isEnabled())
        self.assertFalse(tab._sub_swarms_input.isEnabled())
        self.assertEqual(budget(), monte_carlo_budget)

        tab._global_optimizer_combo.setCurrentText('PSO')
        self.assertIsNone(tab._local_optimizer_combo.currentData())
        for field, value in zip(fields, edited_budget):
            field.setText(value)
        tab._engine_combo.setCurrentText('DSDP')
        self.assertFalse(tab._scoring_combo.isEnabled())
        self.assertFalse(tab._search_steps_input.isEnabled())
        self.assertFalse(tab._sub_swarms_input.isEnabled())
        tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
        self.assertEqual(tab._scoring_combo.currentText(), 'vinardo')
        self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
        self.assertEqual(budget(), pso_budget)

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_gui_validates_search_inputs_and_passes_settings_to_real_worker(self):
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        tab = DockingTab(window)
        self.addCleanup(self.destroy_probe_tab, tab)
        tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
        tab._global_optimizer_combo.setCurrentText('PSO')
        self.wait_for_probes(tab)
        self.choose_local(tab, 'BFGS')
        tab._device_combo.setCurrentText('CPU')
        for field in (tab._search_steps_input, tab._sub_swarms_input):
            old_value = field.text()
            field.clear()
            tab.start_docking()
            self.assertIn('must be a positive integer', window._show_warning.call_args.args[1])
            self.assertIsNone(window._docking_worker)
            field.setText(old_value)
        tab._exhaustiveness_input.setText('48')
        tab._search_steps_input.setText('7')
        tab._sub_swarms_input.setText('2')
        tab._scoring_combo.setCurrentText('vinardo')
        with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
            tab._start_docking_btn.click()
        result, = window._docking_worker.docking_instance.run_docking()
        self.assertTrue(result['success'], result)
        from joblib import cpu_count
        self.assertIn(f'Compute device: CPU | Torch threads: {cpu_count(only_physical_cores=True)}', result['stdout'])
        self.assertIn('Scoring: vinardo | Global optimizer: pso | Local optimizer: bfgs | Search steps: 7', result['stdout'])
        self.assertIn('PSO sub-swarms: 2 requested', result['stdout'])
        results_tab = ResultsTab(SimpleNamespace(_docking_instance=window._docking_worker.docking_instance))
        self.addCleanup(results_tab.close)
        self.assertTrue(results_tab._pose_combo.currentText().endswith(' kcal/mol)'))

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_declared_search_parameters_control_gui_and_both_worker_paths(self):
        site = self.root / 'plugins'
        meta = site / 'search_demo-1.0.dist-info'
        meta.mkdir(parents=True)
        (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: search-demo\nVersion: 1.0\n')
        (meta / 'entry_points.txt').write_text(
            '[pydock.global_optimizers]\n'
            'niches-only = search_demo:NichesOnly\n'
            'defaults-only = search_demo:DefaultsOnly\n'
        )
        (site / 'search_demo.py').write_text('''\
import torch
from pydock.config import DockingConfig
from pydock.optimization import GlobalOptimizer, SearchResult

class DefaultsOnly(GlobalOptimizer):
    requires_local_optimizer = False
    supported_search_parameters = ()
    niches = 5  # An internal parameter is not a GUI override.

    def search(self, objective, space, config, *, local_optimizer):
        assert local_optimizer is None
        assert config.exhaustiveness != 91
        assert config.search_steps == DockingConfig().search_steps
        q = space.input_q[None]
        return SearchResult(q, objective.energy(q))

class NichesOnly(DefaultsOnly):
    supported_search_parameters = ('niches',)
    default_niches = 5

    def search(self, objective, space, config, *, local_optimizer):
        assert config.niches == 3
        return super().search(objective, space, config, local_optimizer=local_optimizer)
''')
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock(), _show_error=Mock(), _show_info=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        docking_module._backend_plugins.cache_clear()
        self.addCleanup(docking_module._backend_plugins.cache_clear)
        with patch.object(sys, 'path', [str(site), *sys.path]), patch.dict(os.environ, {'PYTHONPATH': str(site)}):
            tab = DockingTab(window)
            self.addCleanup(self.destroy_probe_tab, tab)
            for name, overrides in (('niches-only', {'niches': 3}), ('defaults-only', {})):
                with self.subTest(optimizer=name):
                    tab._global_optimizer_combo.setCurrentIndex(tab._global_optimizer_combo.findData(name))
                    self.wait_for_probes(tab)
                    self.assertTrue(tab._start_docking_btn.isEnabled(), tab._gradient_note.text())
                    self.choose_local(tab, 'None')
                    for key, label, field in tab._search_fields():
                        self.assertEqual(field.isEnabled(), key in overrides, key)
                        self.assertEqual(label.isEnabled(), field.isEnabled(), key)
                        field.setText(str(overrides.get(key, 91)))  # Stale values must be ignored.
                    with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                        tab._start_docking_btn.click()
                    window._show_error.assert_not_called()
                    job = window._docking_worker.docking_instance
                    local, = job.run_docking()
                    self.assertTrue(local['success'], local)
                    tab._on_local_worker_stopped()
                    old = set(self.output.glob('result/pydock_job-*'))
                    tab._generate_server_inputs_btn.click()
                    window._show_error.assert_not_called()
                    package, = set(self.output.glob('result/pydock_job-*')) - old
                    cfg = json.loads((package / 'docking_config.json').read_text())
                    self.assertEqual({key: cfg[key] for key in ('exhaustiveness', 'search_steps', 'niches')
                                      if key in cfg}, overrides)
                    run = subprocess.run([sys.executable, '-m', 'bfee_job._pydock_server_run'], cwd=package,
                                         capture_output=True, timeout=45)
                    log = package / 'results/ligand_0001_log.txt'
                    self.assertEqual(run.returncode, 0, log.read_text(encoding='utf-8'))
                    imported, = job.load_pydock_results(package)
                    self.assertTrue(imported['success'], imported)

    def wait_for_registry(self):
        discovery = getattr(self.app, '_bfee_backend_registry_discovery', None)
        if discovery is not None:
            deadline = time.monotonic() + 35
            while discovery.pending and time.monotonic() < deadline:
                QTest.qWait(20)
            self.assertFalse(discovery.pending)

    def wait_for_probes(self, tab):
        deadline = time.monotonic() + 35
        while tab._gradient_probes and time.monotonic() < deadline:
            QTest.qWait(20)
        self.assertFalse(tab._gradient_probes)

    def make_probe_tab(self, *scorers):
        get_options = docking_module.scoring_options
        with patch.object(docking_module, 'scoring_options', side_effect=lambda engine: (
                ('vina', *scorers) if engine == DEFAULT_ENGINE else get_options(engine))):
            tab = DockingTab(SimpleNamespace(_docking_worker=None))
            self.addCleanup(self.destroy_probe_tab, tab)
            tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
            self.wait_for_registry()
            self.wait_for_probes(tab)
        return tab

    @staticmethod
    def destroy_probe_tab(tab):
        if isValid(tab):
            tab.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_live_probe_cancellation_and_worker_gate(self):
        tab = self.make_probe_tab('slow', 'fast')
        module = 'bfee_docking.tabs.docking_tab'
        with patch(f'{module}._GRADIENT_PROBE_SCRIPT', 'import time; time.sleep(60)'):
            tab._scoring_combo.setCurrentText('slow')
            old, = tab._gradient_probes
            self.assertTrue(old.waitForStarted(5000))
        # Switch away and back without waiting for the original process's finished signal.
        with patch(f'{module}._GRADIENT_PROBE_SCRIPT', 'print("true")'):
            tab._scoring_combo.setCurrentText('fast')
            tab._scoring_combo.setCurrentText('slow')
            tab.main_window._docking_worker = Mock()
            tab._on_local_worker_stopped()
            self.assertFalse(tab._start_docking_btn.isEnabled())
            tab.main_window._output_directory = None
            tab.main_window._show_warning = Mock()
            tab.start_docking()
            tab.main_window._show_warning.assert_not_called()
            tab.main_window._docking_worker = Mock()
            self.wait_for_probes(tab)
        self.assertTrue(tab._gradient_cache['slow'])
        self.assertNotIn('fast', tab._gradient_cache)
        self.assertFalse(tab._start_docking_btn.isEnabled())
        tab._on_local_worker_stopped()
        self.assertTrue(tab._start_docking_btn.isEnabled())

    def test_probe_blocks_edits_until_search_profile_is_known(self):
        tab = self.make_probe_tab('probe')
        tab._global_optimizer_combo.setCurrentText('Monte Carlo')
        self.wait_for_probes(tab)
        tab._exhaustiveness_input.setText('9')
        with patch('bfee_docking.tabs.docking_tab._GRADIENT_PROBE_SCRIPT', 'print("false")'):
            tab._scoring_combo.setCurrentText('probe')
            self.assertFalse(tab._exhaustiveness_input.isEnabled())
            self.assertFalse(tab._search_steps_input.isEnabled())
            self.assertFalse(tab._sub_swarms_input.isEnabled())
            self.wait_for_probes(tab)
        self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
        self.assertTrue(tab._exhaustiveness_input.isEnabled())
        self.assertTrue(tab._search_steps_input.isEnabled())
        self.assertTrue(tab._sub_swarms_input.isEnabled())
        self.assertNotEqual(tab._exhaustiveness_input.text(), '9')

    def test_pso_keeps_search_budget_and_restores_only_automatic_local_fallback(self):
        tab = self.make_probe_tab('gradless')
        tab._gradient_cache['gradless'] = False
        tab._global_optimizer_combo.setCurrentText('PSO')
        tab._search_steps_input.setText('73')
        tab._exhaustiveness_input.setText('51')
        tab._sub_swarms_input.setText('3')
        for chosen in ('BFGS', 'None'):
            with self.subTest(chosen=chosen):
                self.choose_local(tab, chosen)
                tab._scoring_combo.setCurrentText('gradless')
                self.wait_for_probes(tab)
                self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
                self.assertEqual(tab._local_optimizer_combo.currentText(), 'None')
                self.assertFalse(tab._local_optimizer_combo.isEnabled())
                tab._scoring_combo.setCurrentText('vina')
                self.assertEqual(tab._local_optimizer_combo.currentText(), chosen)
                self.assertEqual(tab._search_steps_input.text(), '73')
                self.assertEqual(tab._exhaustiveness_input.text(), '51')
                self.assertEqual(tab._sub_swarms_input.text(), '3')

    def test_switching_global_during_gradient_fallback_preserves_local_preference(self):
        from bfee_docking.optimizer_policy import GlobalCapabilities

        tab = self.make_probe_tab('gradless')
        tab._global_capabilities['independent'] = GlobalCapabilities(False)
        tab._global_optimizer_combo.addItem('Independent', 'independent')
        tab._gradient_cache['gradless'] = False
        for preferred in ('BFGS', 'None'):
            with self.subTest(preferred=preferred):
                tab._global_optimizer_combo.setCurrentText('PSO')
                self.choose_local(tab, preferred)
                tab._scoring_combo.setCurrentText('gradless')
                self.wait_for_probes(tab)
                tab._global_optimizer_combo.setCurrentText('Independent')
                self.assertEqual(tab._local_optimizer_combo.currentText(), 'None')
                tab._scoring_combo.setCurrentText('vina')
                self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
                self.assertEqual(tab._local_optimizer_combo.currentText(), preferred)

    def test_local_choice_during_global_fallback_does_not_claim_the_fallback(self):
        tab = self.make_probe_tab('gradless')
        tab._gradient_cache['gradless'] = False
        tab._global_optimizer_combo.setCurrentText('Monte Carlo')
        tab._scoring_combo.setCurrentText('gradless')
        self.wait_for_probes(tab)
        self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
        self.choose_local(tab, 'None')
        tab._scoring_combo.setCurrentText('vina')
        self.assertEqual(tab._global_optimizer_combo.currentData(), 'monte_carlo')

    def test_switching_during_optimizer_probe_does_not_save_temporary_none(self):
        tab = self.make_probe_tab('gradless')
        tab._gradient_cache['gradless'] = False
        tab._global_optimizer_combo.addItem('Slow', 'slow')
        tab._global_optimizer_combo.setCurrentText('PSO')
        self.choose_local(tab, 'BFGS')
        tab._scoring_combo.setCurrentText('gradless')
        self.wait_for_probes(tab)
        with patch('bfee_docking.tabs.docking_tab._OPTIMIZER_PROBE_SCRIPT', 'import time; time.sleep(60)'):
            tab._global_optimizer_combo.setCurrentText('Slow')
        self.assertFalse(tab._start_docking_btn.isEnabled())
        tab._scoring_combo.setCurrentText('vina')
        self.assertFalse(tab._start_docking_btn.isEnabled())
        tab._global_optimizer_combo.setCurrentText('PSO')
        self.wait_for_probes(tab)
        self.assertTrue(tab._start_docking_btn.isEnabled())
        self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')

    def test_live_probe_timeout_and_failed_start_allow_retry(self):
        tab = self.make_probe_tab('probe')
        module = 'bfee_docking.tabs.docking_tab'
        with patch(f'{module}.sys.executable', str(self.root / 'missing-python.exe')):
            tab._scoring_combo.setCurrentText('probe')
            self.wait_for_probes(tab)
        self.assertIn('Cannot check gradients for probe:', tab._gradient_note.text())
        self.assertFalse(tab._start_docking_btn.isEnabled())
        tab._scoring_combo.setCurrentText('vina')
        with patch(f'{module}._GRADIENT_PROBE_TIMEOUT_MS', 100), \
                patch(f'{module}._GRADIENT_PROBE_SCRIPT', 'import time; time.sleep(60)'):
            tab._scoring_combo.setCurrentText('probe')
            self.wait_for_probes(tab)
        self.assertIn('timed out', tab._gradient_note.text())
        self.assertFalse(tab._start_docking_btn.isEnabled())
        tab._scoring_combo.setCurrentText('vina')
        with patch(f'{module}._GRADIENT_PROBE_SCRIPT', 'print("false")'):
            tab._scoring_combo.setCurrentText('probe')
            self.wait_for_probes(tab)
        self.assertTrue(tab._start_docking_btn.isEnabled())
        self.assertIsNone(tab._local_optimizer_combo.currentData())

    def test_exit_status_without_completed_response_never_enables_start(self):
        tab = self.make_probe_tab('premature')
        module = 'bfee_docking.tabs.docking_tab'
        for code in (0, 10, 11):
            with self.subTest(code=code), patch(f'{module}._GRADIENT_PROBE_SCRIPT', f'import os; os._exit({code})'):
                tab._scoring_combo.setCurrentText('premature')
                self.wait_for_probes(tab)
                self.assertNotIn('premature', tab._gradient_cache)
                self.assertFalse(tab._start_docking_btn.isEnabled())
                tab._scoring_combo.setCurrentText('vina')

    def test_registry_probe_reaped_when_owner_destroyed_before_app_quit(self):
        from bfee_docking.tabs import docking_tab

        with patch.object(docking_tab, 'BACKEND_REGISTRY_PROBE', 'import time; time.sleep(60)'):
            discovery = docking_tab._BackendRegistryDiscovery(self.app)
        self.addCleanup(self.destroy_probe_tab, discovery)
        process, = discovery._probes
        self.assertTrue(process.waitForStarted(5000))
        states = []
        discovery.destroyed.connect(lambda: states.append(process.state()))
        with patch.object(sys, 'excepthook') as excepthook:
            self.destroy_probe_tab(discovery)
            excepthook.assert_not_called()
        self.assertEqual(states, [QProcess.NotRunning])

    def test_live_probe_is_reaped_on_tab_destruction_and_app_quit(self):
        for app_quit in (False, True):
            with self.subTest(app_quit=app_quit), patch.object(sys, 'excepthook') as excepthook:
                tab = self.make_probe_tab('slow')
                with patch('bfee_docking.tabs.docking_tab._GRADIENT_PROBE_SCRIPT', 'import time; time.sleep(60)'):
                    tab._scoring_combo.setCurrentText('slow')
                    process, = tab._gradient_probes
                    self.assertTrue(process.waitForStarted(5000))
                if app_quit:
                    states = []
                    def record_state():
                        states.append(process.state())
                    self.app.aboutToQuit.connect(record_state)
                    try:
                        QTimer.singleShot(0, self.app.quit)
                        self.app.exec()
                    finally:
                        self.app.aboutToQuit.disconnect(record_state)
                    self.assertEqual(states, [QProcess.NotRunning])
                else:
                    self.destroy_probe_tab(tab)
                    self.assertFalse(isValid(process))
                self.assertFalse(tab._gradient_probes)
                excepthook.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_gradient_free_scorer_uses_real_capability_api_and_runs_without_refinement(self):
        site = self.root / 'plugins'
        meta = site / 'probe_demo-1.0.dist-info'
        meta.mkdir(parents=True)
        (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: probe-demo\nVersion: 1.0\n')
        (meta / 'entry_points.txt').write_text(
            '[pydock.scorers]\ngradless = probe_demo:factory\n-rank = probe_demo:rank\nbroken = broken_probe:factory\n'
            '[pydock.global_optimizers]\nindependent = probe_demo:Independent\n'
            'requires-gradients = probe_demo:GradientSearch\n')
        (site / 'broken_probe.py').write_text(
            'import atexit, sys\natexit.register(lambda: print("cleanup noise", file=sys.stderr))\n'
            'raise RuntimeError("<b>capacité 检查</b>" + "X" * 1000)\n', encoding='utf-8')
        (site / 'probe_demo.py').write_text(
            'import atexit\n'
            'print("plugin stdout", end="")\n'
            'atexit.register(print, "grad=1")\n'
            'import torch\n'
            'from pydock.scoring import Scorer\n'
            'class Score(Scorer):\n'
            '    @classmethod\n'
            '    def supports_gradients(cls): return False\n'
            '    def batch_score(self, ligand_coords, flex_coords=None):\n'
            '        value = ligand_coords.detach().square().sum((-1, -2))\n'
            '        return {"affinity": value, "objective": value}\n'
            '    def energy(self): return self._ligand_coords.detach().square().sum((-1, -2))\n'
            'def factory(system, space=None): return Score(system)\nfactory.supports_gradients = False\n'
            'class Rank(Score):\n    def batch_score(self, ligand_coords, flex_coords=None):\n'
            '        value = ligand_coords.new_full((len(ligand_coords),), 17.25)\n'
            '        return {"affinity": value, "objective": value}\n'
            'def rank(system, space=None): return Rank(system)\nrank.supports_gradients = False\n'
            'from pydock.optimization.base import GlobalOptimizer\n'
            'from pydock.optimization import SearchResult\n'
            'class Independent(GlobalOptimizer):\n'
            '    requires_local_optimizer = False\n'
            '    supported_search_parameters = ("search_steps",)\n'
            '    def search(self, objective, space, config, *, local_optimizer):\n'
            '        assert local_optimizer is None\n'
            '        q = space.input_q[None]\n'
            '        return SearchResult(q, objective.energy(q))\n'
            'class GradientSearch(Independent): pass\n')
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        docking_module._backend_plugins.cache_clear()
        self.addCleanup(docking_module._backend_plugins.cache_clear)
        with patch.object(sys, 'path', [str(site), *sys.path]), patch.dict(os.environ, {
                'PYTHONPATH': str(site), 'PYTHONIOENCODING': 'ascii'}):
            tab = DockingTab(window)
            self.addCleanup(self.destroy_probe_tab, tab)
            tab._global_optimizer_combo.setCurrentText('Monte Carlo')
            self.wait_for_probes(tab)
            tab._exhaustiveness_input.setText('2')
            tab._search_steps_input.setText('3')
            tab._rescoring_check.click()
            tab._rescoring_combo.setCurrentText('-rank')
            self.assertFalse(tab._gradient_probes)
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'monte_carlo')
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
            with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                tab._start_docking_btn.click()
            instance = window._docking_worker.docking_instance
            rescored, = instance.run_docking()
            self.assertTrue(rescored['success'], rescored)
            self.assertEqual(set(rescored['affinities']), {17.25})
            self.assertIsNone(instance.get_score_unit())
            self.assertIn('Final rescoring: -rank', rescored['stdout'])
            tab._on_local_worker_stopped()
            tab._rescoring_check.click()
            tab._scoring_combo.setCurrentText('gradless')
            self.assertFalse(tab._start_docking_btn.isEnabled())
            self.wait_for_probes(tab)
            self.assertTrue(tab._start_docking_btn.isEnabled(), tab._gradient_note.text())
            self.assertFalse(tab._local_optimizer_combo.isEnabled())
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
            tab._exhaustiveness_input.setText('2')
            tab._search_steps_input.setText('2')
            tab._sub_swarms_input.setText('1')
            with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                tab.start_docking()
            result, = window._docking_worker.docking_instance.run_docking()
            self.assertTrue(result['success'], result)
            self.assertIn('Scoring: gradless | Global optimizer: pso | Local optimizer: (none)', result['stdout'])
            tab._engine_combo.setCurrentText('gnina')
            self.assertFalse(tab._start_docking_btn.isEnabled())
            self.assertFalse(tab._generate_server_inputs_btn.isEnabled())
            self.assertFalse(tab._load_results_btn.isEnabled())
            tab._on_local_worker_stopped()
            self.assertFalse(tab._start_docking_btn.isEnabled())
            self.assertTrue(tab._generate_server_inputs_btn.isEnabled())
            self.assertTrue(tab._load_results_btn.isEnabled())
            tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
            self.assertEqual(tab._scoring_combo.currentText(), 'gradless')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            width_before_failure = tab.minimumSizeHint().width()
            tab._scoring_combo.setCurrentText('broken')
            self.wait_for_probes(tab)
            self.assertLessEqual(tab.minimumSizeHint().width(), width_before_failure)
            self.assertNotIn('cleanup noise', tab._gradient_note.text())
            self.assertFalse(tab._start_docking_btn.isEnabled())
            self.assertIn('Cannot check gradients', tab._gradient_note.text())
            self.assertIn('<b>capacité 检查</b>', tab._gradient_note.text())
            self.assertEqual(tab._gradient_note.textFormat(), Qt.PlainText)
            tab._scoring_combo.setCurrentText('vinardo')
            self.assertFalse(tab._local_optimizer_combo.isEnabled())
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'monte_carlo')
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')

            # Selecting a compatible plugin while in fallback supersedes the saved choice.
            tab._global_optimizer_combo.setCurrentText('independent (plugin)')
            self.wait_for_probes(tab)
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
            with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                tab._start_docking_btn.click()
            result, = window._docking_worker.docking_instance.run_docking()
            self.assertTrue(result['success'], result)
            self.assertIn('Global optimizer: independent | Local optimizer: bfgs', result['stdout'])
            tab._on_local_worker_stopped()
            tab._scoring_combo.setCurrentText('vina')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
            self.choose_local(tab, 'BFGS')
            tab._search_steps_input.setText('57')
            tab._scoring_combo.setCurrentText('gradless')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            tab._scoring_combo.setCurrentText('vina')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
            self.assertEqual(tab._search_steps_input.text(), '57')

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_custom_local_optimizer_plugin_reaches_real_worker(self):
        site = self.root / 'local_plugins'
        meta = site / 'local_demo-1.0.dist-info'
        meta.mkdir(parents=True)
        (meta / 'METADATA').write_text('Metadata-Version: 2.1\nName: local-demo\nVersion: 1.0\n')
        (meta / 'entry_points.txt').write_text(
            '[pydock.scorers]\ngradless-local-demo = local_demo:scorer_factory\n'
            '[pydock.local_optimizers]\nfree-local = local_demo:NoOpLocal\n'
            'broken-local = missing_local_demo:NoOpLocal\n')
        (site / 'local_demo.py').write_text(
            'import torch\n'
            'from pydock.scoring import Scorer\n'
            'class Score(Scorer):\n'
            '    @classmethod\n'
            '    def supports_gradients(cls): return False\n'
            '    def batch_score(self, ligand_coords, flex_coords=None):\n'
            '        value = ligand_coords.detach().square().sum((-1, -2))\n'
            '        return {"affinity": value, "objective": value}\n'
            '    def energy(self): return self._ligand_coords.detach().square().sum((-1, -2))\n'
            'def scorer_factory(system, space=None): return Score(system)\n'
            'scorer_factory.supports_gradients = False\n'
            'from pydock.optimization.base import LocalOptimizer\n'
            'from pydock.optimization import OptimizationResult\n'
            'class NoOpLocal(LocalOptimizer):\n'
            '    requires_gradients = False\n'
            '    def prepare(self, objective, space, *, max_iters, batch_size=None):\n'
            '        def run(initial_q):\n'
            '            converged = torch.ones(len(initial_q), dtype=torch.bool, device=initial_q.device)\n'
            '            return OptimizationResult(initial_q.detach().clone(), objective.energy(initial_q),\n'
            '                                      converged=converged)\n'
            '        return run\n')
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock(), _show_error=Mock(), _show_info=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        docking_module._backend_plugins.cache_clear()
        self.addCleanup(docking_module._backend_plugins.cache_clear)
        with patch.object(sys, 'path', [str(site), *sys.path]), patch.dict(os.environ, {'PYTHONPATH': str(site)}):
            tab = DockingTab(window)
            self.addCleanup(self.destroy_probe_tab, tab)
            tab._scoring_combo.setCurrentText('gradless-local-demo')
            self.wait_for_probes(tab)
            self.assertTrue(tab._start_docking_btn.isEnabled(), tab._gradient_note.text())
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            self.assertEqual(tab._local_optimizer_combo.findData('bfgs'), -1)
            self.assertEqual(tab._local_optimizer_combo.findData('broken-local'), -1)
            self.assertGreaterEqual(tab._local_optimizer_combo.findData('free-local'), 0)
            self.choose_local(tab, 'free-local (plugin)')
            tab._exhaustiveness_input.setText('2')
            tab._search_steps_input.setText('2')
            tab._sub_swarms_input.setText('1')
            with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                tab.start_docking()
            job = window._docking_worker.docking_instance
            result, = job.run_docking()
            self.assertTrue(result['success'], result)
            self.assertIn('Scoring: gradless-local-demo | Global optimizer: pso | Local optimizer: free-local',
                          result['stdout'])
            tab._on_local_worker_stopped()
            old = set(self.output.glob('result/pydock_job-*'))
            tab._generate_server_inputs_btn.click()
            window._show_error.assert_not_called()
            package, = set(self.output.glob('result/pydock_job-*')) - old
            cfg = json.loads((package / 'docking_config.json').read_text(encoding='utf-8'))
            self.assertEqual(cfg['scoring'], 'gradless-local-demo')
            self.assertEqual(cfg['local_optimizer'], 'free-local')
            run = subprocess.run([sys.executable, '-m', 'bfee_job._pydock_server_run'], cwd=package,
                                 capture_output=True, timeout=45)
            log = (package / 'results/ligand_0001_log.txt').read_text(encoding='utf-8')
            self.assertEqual(run.returncode, 0, log)
            self.assertIn('Scoring: gradless-local-demo | Global optimizer: pso | Local optimizer: free-local', log)
            row, = job.load_pydock_results(package)
            self.assertTrue(row['success'], row)

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_registry_probe_keeps_builtin_scorers_and_filters_duplicate_entry_points(self):
        from pydock.scoring import scoring_names
        from bfee_docking.optimizer_policy import BACKEND_REGISTRY_PROBE

        installed = scoring_names()
        # Use real metadata in the subprocess. Factories need not be imported to list names.
        for index in (1, 2):
            meta = self.root / f'registry_demo{index}-1.0.dist-info'
            meta.mkdir()
            (meta / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: registry-demo{index}\nVersion: 1.0\n')
            (meta / 'entry_points.txt').write_text(
                '[pydock.scorers]\nregistry_duplicate = absent_plugin:factory\n'
                'vina = absent_plugin:factory\nrfscore_v3 = absent_plugin:factory\n'
                + ('registry_unique = absent_plugin:factory\n' if index == 1 else ''))
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(filter(None, (str(self.root), os.getenv('PYTHONPATH'))))}
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                prelude = ('import pydock.scoring as scoring\n'
                           'if hasattr(scoring, "scoring_supports_gradients"):\n'
                           '    del scoring.scoring_supports_gradients\n') if legacy else ''
                result = subprocess.run([sys.executable, '-c', prelude + BACKEND_REGISTRY_PROBE],
                                        env=env, capture_output=True, check=True, timeout=30)
                registry = json.loads(result.stdout)
                self.assertIn('pso', registry['global_optimizers'])
                self.assertIn('bfgs', registry['local_optimizers'])
                self.assertIn('vina', registry['scorers'])
                self.assertIn('registry_unique', registry['scorers'])
                self.assertNotIn('registry_duplicate', registry['scorers'])
                if not legacy:
                    self.assertEqual('rfscore_v3' in registry['scorers'], 'rfscore_v3' in installed)

    def test_duplicate_plugins_are_excluded_with_an_explanation(self):
        def metadata(*, group):
            return [SimpleNamespace(name='duplicate'), SimpleNamespace(name='duplicate')]

        docking_module._backend_plugins.cache_clear()
        self.addCleanup(docking_module._backend_plugins.cache_clear)
        with (patch.object(docking_module, 'entry_points', side_effect=metadata),
              patch.object(importlib.util, 'find_spec', return_value=None)):
            tab = DockingTab(SimpleNamespace(_docking_worker=None))
            self.addCleanup(self.destroy_probe_tab, tab)
            tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
            for combo, kwarg in ((tab._scoring_combo, 'scoring'),
                                 (tab._rescoring_combo, 'rescoring'),
                                 (tab._local_optimizer_combo, 'local_optimizer'),
                                 (tab._global_optimizer_combo, 'global_optimizer')):
                self.assertEqual(combo.findText('duplicate'), -1)
                self.assertIn('multiple installed PyDock providers', combo.toolTip())
                with self.assertRaisesRegex(ValueError, 'Ambiguous PyDock .*duplicate.*multiple installed providers'):
                    self.docking(**{kwarg: 'duplicate'})

    def test_gpu_selection_uses_largest_compatible_card_and_never_falls_back_to_cpu(self):
        from bfee_docking._pydock_worker import _configure_device
        torch = Mock()
        torch.cuda.device_count.return_value = 3
        torch.cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(name=f'GPU {i}', total_memory=(8, 32, 16)[i]*2**30)
        dev, _ = _configure_device(torch, 'cuda')
        self.assertEqual(dev, 'cuda:1')
        torch.cuda.set_device.assert_called_once_with(1)
        torch.ones.side_effect = [RuntimeError('unsupported architecture'), Mock()]
        dev, _ = _configure_device(torch, 'cuda')
        self.assertEqual(dev, 'cuda:2')
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, 'CUDA is unavailable'):
            _configure_device(torch, 'cuda')
        torch.set_num_threads.assert_not_called()

    def test_backend_missing_leaves_native_engines_available(self):
        with patch('bfee_docking.docking.importlib.util.find_spec', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'needs pydock-torch and PyTorch'):
                self.docking()
            with patch('bfee_docking.docking.third_party_tools.get_docking_executable', return_value='smina') as executable:
                self.docking(engine='smina')
            executable.assert_called_once_with('smina')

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
                self.assertEqual(argv[1:3], ['bfee_receptor.pdbqt', 'bfee_ligand.pdbqt'])
                self.assertNotIn(poses.stem, argv[-1])
                self.assertEqual((preview / argv[2]).read_bytes(), poses.read_bytes())
            first, second = [call.args[1] for call in launch.call_args_list]
            self.assertNotEqual(first, second)
            self.assertNotEqual((first / 'bfee_receptor.pdbqt').read_bytes(), (second / 'bfee_receptor.pdbqt').read_bytes())
            self.receptor.unlink()
            with patch('bfee_docking.docking.tempfile.mkdtemp') as create, self.assertRaises(FileNotFoundError):
                docking.open_results(0, 0)
            create.assert_not_called()
            self.assertEqual(launch.call_count, 2)

    def test_matches_pose_scores_by_model_not_stdout(self):
        def fake_backend(cmd, **kwargs):
            self.assertEqual(cmd[:3], [sys.executable, '-m', 'bfee_docking._pydock_worker'])
            receptor = Path(cmd[cmd.index('--receptor') + 1])
            self.assertNotEqual(receptor, self.receptor)
            self.assertEqual(receptor.read_bytes(), self.receptor.read_bytes())
            self.assertIn('--scoring=vinardo', cmd)
            for flag, value in [('--ligand', str(self.ligand)),
                                ('--exhaustiveness', '2'), ('--num_modes', '2')]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertIn('--center_x=-1e-05', cmd)
            self.assertEqual(float(next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--size_z='))), 6)
            self.assertNotIn('--flexres', cmd)
            self.assertFalse(any(arg.startswith('--rescoring') for arg in cmd))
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
            self.assertNotIn('--search_steps', cmd)
            self.assertNotIn('-m', cmd)
            self.assertEqual(cmd[cmd.index('--flexres') + 1], 'A:82')
            run = Path(cmd[cmd.index('--receptor') + 1]).parent
            self.assertEqual(run.parent, self.output)
            self.assertEqual(Path(cmd[cmd.index('--out_flex') + 1]), run / 'ligand-0001' / 'ligand_out_flex_res.pdbqt')
            Path(cmd[cmd.index('--out_flex') + 1]).write_text(pose_model(1, -1.25, self.atom), encoding='ascii')
            Path(cmd[cmd.index('--out') + 1]).write_text(pose_model(1, -1.25, self.atom), encoding='ascii')
            return subprocess.CompletedProcess(cmd, 0, '', '')

        with patch('bfee_docking.docking.subprocess.run', side_effect=fake_smina):
            result, = docking.run_docking()
        self.assertTrue(result['success'])
        original = self.receptor.read_bytes()
        self.receptor.write_bytes(b'new protein')
        files = docking.output_MD_prepper_files(0, 0, self.root / 'export')
        self.assertEqual(files['rigid_protein'].read_bytes(), original)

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
    def test_real_flexible_docking_preview_keeps_backbone_and_skipped_residues(self):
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
        with patch('bfee_docking.docking._launch_pymol') as commands:
            flexible.open_results(0, 0)
            command, preview = commands.call_args.args
            self.addCleanup(shutil.rmtree, preview)
            self.assertIn('flex_residues.pdb', command)
        render = preview / 'bfee_receptor.pdbqt'
        remaining = render.read_text(encoding='ascii')
        self.assertIn('ALA A  83', remaining)
        self.assertNotIn('CG1', remaining)
        self.assertIn(' CA ', remaining)
        displayed_sidechains = (preview / 'flex_residues.pdb').read_text(encoding='ascii')
        self.assertIn('CG1', displayed_sidechains)
        self.assertNotIn(' CA ', displayed_sidechains)
