import importlib.util
import json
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

    def test_gui_defaults_to_backend_with_scoring_and_flexible_controls(self):
        tab = DockingTab(SimpleNamespace(_docking_worker=None))
        self.addCleanup(tab.close)
        self.assertEqual(tab._engine_combo.currentText(), 'BFEE-Docking-Backend')
        self.assertEqual(tab._engine_combo.currentData(), DEFAULT_ENGINE)
        self.assertTrue(tab._scoring_combo.isEnabled())
        self.assertTrue(tab._flexible_residues_input.isEnabled())
        self.assertFalse(tab._cnn_mode_combo.isEnabled())
        self.assertTrue(tab._generate_server_inputs_btn.isEnabled())
        self.assertTrue(tab._load_results_btn.isEnabled())
        tab._engine_combo.setCurrentText('smina')
        self.assertTrue(tab._scoring_combo.isEnabled())
        self.assertTrue(tab._flexible_residues_input.isEnabled())
        tab._engine_combo.setCurrentText('vina-classic')
        self.assertFalse(tab._scoring_combo.isEnabled())
        self.assertFalse(tab._flexible_residues_input.isEnabled())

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

    def test_optional_backend_rescoring_controls(self):
        tab = DockingTab(SimpleNamespace(_docking_worker=None))
        self.addCleanup(tab.close)
        self.assertFalse(tab._rescoring_check.isChecked())
        self.assertFalse(tab._rescoring_combo.isEnabled())
        self.assertFalse(tab._rescoring_label.isEnabled())
        tab._rescoring_check.click()
        self.assertTrue(tab._rescoring_combo.isEnabled())
        self.assertEqual(tab._rescoring_combo.findText('default'), -1)
        self.assertEqual([tab._rescoring_combo.itemText(i) for i in range(tab._rescoring_combo.count())],
                         list(docking_module.scoring_options(DEFAULT_ENGINE)))
        tab._rescoring_combo.setCurrentText('vinardo')
        self.assertEqual(tab._scoring_combo.currentText(), 'vina')
        tab._engine_combo.setCurrentText('gnina')
        self.assertFalse(tab._rescoring_check.isEnabled())
        self.assertFalse(tab._rescoring_combo.isEnabled())
        tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
        self.assertTrue(tab._rescoring_combo.isEnabled())
        self.assertEqual(tab._rescoring_combo.currentText(), 'vinardo')
        tab._rescoring_check.click()
        self.assertFalse(tab._rescoring_combo.isEnabled())

    def test_engine_round_trips_restore_valid_scoring_and_optimizer_controls(self):
        tab = DockingTab(SimpleNamespace(_docking_worker=None))
        self.addCleanup(tab.close)
        self.assertEqual(tab._global_optimizer_combo.currentText(), 'Monte Carlo')
        self.assertEqual(tab._local_optimizer_combo.currentText(), 'BFGS')
        self.assertEqual(tab._local_optimizer_combo.findText('None'), -1)
        self.assertFalse(tab._local_optimizer_combo.isEnabled())
        self.assertEqual(tab._device_combo.currentData(), 'cpu')
        tab._device_combo.setCurrentText('GPU')
        tab._global_optimizer_combo.setCurrentText('PSO')
        self.assertEqual(tab._local_optimizer_combo.currentText(), 'BFGS')
        self.assertTrue(tab._local_optimizer_combo.isEnabled())
        self.assertEqual(tab._exhaustiveness_input.text(), '640')
        self.assertEqual(tab._search_steps_input.text(), '3000')
        self.assertEqual(tab._sub_swarms_input.text(), '16')
        self.assertTrue(tab._sub_swarms_input.isEnabled())
        tab._search_steps_input.setText('37')
        tab._sub_swarms_input.setText('3')
        tab._scoring_combo.setCurrentText('vinardo')
        self.assertEqual(tab._search_steps_input.text(), '37')
        self.assertEqual(tab._sub_swarms_input.text(), '3')
        tab._local_optimizer_combo.setCurrentText('None')
        tab._global_optimizer_combo.setCurrentText('Monte Carlo')
        self.assertEqual(tab._local_optimizer_combo.currentText(), 'BFGS')
        self.assertEqual(tab._local_optimizer_combo.count(), 1)
        self.assertEqual(tab._exhaustiveness_input.text(), '32')
        self.assertEqual(tab._search_steps_input.text(), '24')
        self.assertFalse(tab._sub_swarms_input.isEnabled())
        tab._exhaustiveness_input.setText('16')
        for engine in ('DSDP', 'gnina', 'vina-new', 'qvina2', 'smina', 'qvinaw', 'vina-classic'):
            with self.subTest(engine=engine):
                tab._engine_combo.setCurrentText(engine)
                self.assertFalse(tab._global_optimizer_combo.isEnabled())
                self.assertFalse(tab._local_optimizer_combo.isEnabled())
                self.assertFalse(tab._search_steps_input.isEnabled())
                self.assertFalse(tab._sub_swarms_input.isEnabled())
                self.assertFalse(tab._device_combo.isEnabled())
                self.assertEqual(tab._cnn_mode_combo.isEnabled(), engine == 'gnina')
                variable = engine in ('gnina', 'vina-new', 'smina')
                self.assertEqual(tab._scoring_combo.isEnabled(), variable)
                self.assertEqual([tab._scoring_combo.itemText(i) for i in range(tab._scoring_combo.count())],
                                 ['vina', 'vinardo'] if variable else ['vina'])
                self.assertEqual(tab._exhaustiveness_input.text(), '384' if engine == 'DSDP' else '32')
                tab._exhaustiveness_input.setText('19')
                tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
                self.assertTrue(tab._scoring_combo.isEnabled())
                self.assertEqual(tab._scoring_combo.currentText(), 'vinardo')
                self.assertEqual(tab._exhaustiveness_input.text(), '32')
                self.assertTrue(tab._global_optimizer_combo.isEnabled())
                self.assertFalse(tab._local_optimizer_combo.isEnabled())
                self.assertTrue(tab._search_steps_input.isEnabled())
                self.assertTrue(tab._device_combo.isEnabled())
                self.assertEqual(tab._device_combo.currentData(), 'cuda')
                self.assertEqual(tab._search_steps_input.text(), '24')
                self.assertFalse(tab._sub_swarms_input.isEnabled())
                self.assertEqual(tab._global_optimizer_combo.currentData(), 'monte_carlo')
        tab._global_optimizer_combo.setCurrentText('PSO')
        for _ in range(2):
            tab._exhaustiveness_input.setText('50')
            tab._search_steps_input.setText('17')
            tab._sub_swarms_input.setText('4')
            tab._engine_combo.setCurrentText('DSDP')
            self.assertEqual(tab._exhaustiveness_input.text(), '384')
            self.assertFalse(tab._sub_swarms_input.isEnabled())
            tab._exhaustiveness_input.setText('7')
            tab._engine_combo.setCurrentIndex(tab._engine_combo.findData(DEFAULT_ENGINE))
            self.assertEqual(tab._exhaustiveness_input.text(), '640')
            self.assertEqual(tab._search_steps_input.text(), '3000')
            self.assertEqual(tab._sub_swarms_input.text(), '16')
            self.assertTrue(tab._sub_swarms_input.isEnabled())

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_gui_start_passes_selected_pso_and_refinement_to_real_worker(self):
        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock(),
                                 _show_warning=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        tab = DockingTab(window)
        self.addCleanup(tab.close)
        tab._global_optimizer_combo.setCurrentText('PSO')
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
    def test_metadata_plugins_reach_worker_and_keep_score_unitless(self):
        from bfee_docking import _pydock_worker
        from pydock.optimization import registry as optimizers
        from pydock.scoring import registry as scorers
        from pydock.scoring.base import ScoringModel

        class CustomScore(ScoringModel):
            supports_gradients = True

            def forward(self, batch):
                return batch.coords.square().sum(dim=(-1, -2))

        scorer = Mock(side_effect=lambda system: CustomScore(), supports_gradients=True)
        global_opt = Mock(side_effect=optimizers._pso)
        local_opt = Mock(side_effect=optimizers.BFGSOptimizer)
        entries = {
            'pydock.scorers': [Mock(load=Mock(return_value=scorer))],
            'pydock.global_optimizers': [Mock(load=Mock(return_value=global_opt))],
            'pydock.local_optimizers': [Mock(load=Mock(return_value=local_opt)),
                                        Mock(load=Mock(return_value=local_opt))],
        }
        for group in entries.values():
            group[0].name = '-plugin'
        entries['pydock.local_optimizers'][1].name = 'None'

        def metadata(*, group, name=None):
            return tuple(ep for ep in entries[group] if name is None or ep.name == name)

        def run_worker(cmd, **kwargs):
            self.assertEqual('--niches' in cmd, '--global_optimizer=pso' in cmd)
            with patch.object(_pydock_worker, '_configure_device', return_value=('cpu', 'CPU')):
                _pydock_worker.main(cmd[3:])
            return subprocess.CompletedProcess(cmd, 0, '', '')

        window = SimpleNamespace(_output_directory=self.output, _protein_parser=Mock(), _docking_worker=None,
                                 _ligand_pdbqt_files=[self.ligand], _ligand_smiles_list=['C'], _results_tab=Mock())
        window._protein_parser.get_generated_pdbqt_path.return_value = self.receptor
        window._protein_parser.get_generated_docking_range.return_value = [[3, 0, 0], [6, 6, 6]]
        docking_module._backend_plugins.cache_clear()
        self.addCleanup(docking_module._backend_plugins.cache_clear)
        with (patch.object(docking_module, 'entry_points', side_effect=metadata),
              patch.object(optimizers, 'entry_points', side_effect=metadata),
              patch.object(scorers, 'entry_points', side_effect=metadata),
              patch('bfee_docking.tabs.docking_tab.DockingWorker.start'),
              patch('bfee_docking.docking.subprocess.run', side_effect=run_worker)):
            tab = DockingTab(window)
            self.addCleanup(tab.close)
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
            self.assertEqual(tab._local_optimizer_combo.findText('None (plugin)'), -1)
            tab._global_optimizer_combo.setCurrentText('PSO')
            self.assertGreaterEqual(tab._local_optimizer_combo.findData('None'), 0)
            self.assertGreaterEqual(tab._local_optimizer_combo.findText('None (plugin)'), 0)
            # This optimizer's entry point also exists only in the mocked process.
            tab._global_capabilities['-plugin'] = tab._global_capabilities['pso']
            # This test registers its plugin only in-process; the probe normally runs in another interpreter.
            tab._gradient_cache['-plugin'] = scorers.scoring_supports_gradients('-plugin')
            tab._scoring_combo.setCurrentText('-plugin')
            for local_name in ('None', '-plugin'):
                with self.subTest(local_name=local_name):
                    if local_name == '-plugin':
                        tab._global_optimizer_combo.setCurrentIndex(tab._global_optimizer_combo.findData('-plugin'))
                    tab._local_optimizer_combo.setCurrentIndex(tab._local_optimizer_combo.findData(local_name))
                    tab._exhaustiveness_input.setText('1')
                    tab._search_steps_input.setText('1')
                    window._docking_worker = None
                    tab.start_docking()
                    instance = window._docking_worker.docking_instance
                    result, = instance.run_docking()
                    self.assertTrue(result['success'], result)
                    results_tab = ResultsTab(SimpleNamespace(_docking_instance=instance))
                    self.addCleanup(results_tab.close)
                    self.assertRegex(results_tab._pose_combo.currentText(), r'^0 \(-?\d+\.\d\d\)$')
                    local_opt.assert_called_once_with()
                    local_opt.reset_mock()
        global_opt.assert_called_once_with()
        self.assertEqual(scorer.call_count, 2)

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
        self.assertFalse(tab._local_optimizer_combo.isEnabled())  # Monte Carlo stays bound to BFGS.
        self.assertFalse(tab._start_docking_btn.isEnabled())
        tab._on_local_worker_stopped()
        self.assertTrue(tab._start_docking_btn.isEnabled())

    def test_probe_blocks_edits_until_search_profile_is_known(self):
        tab = self.make_probe_tab('probe')
        tab._global_optimizer_combo.setCurrentText('Monte Carlo')
        tab._exhaustiveness_input.setText('9')
        with patch('bfee_docking.tabs.docking_tab._GRADIENT_PROBE_SCRIPT', 'print("false")'):
            tab._scoring_combo.setCurrentText('probe')
            self.assertFalse(tab._exhaustiveness_input.isEnabled())
            self.assertFalse(tab._search_steps_input.isEnabled())
            self.assertFalse(tab._sub_swarms_input.isEnabled())
            self.wait_for_probes(tab)
        self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
        for field, value in ((tab._exhaustiveness_input, '640'), (tab._search_steps_input, '3000'),
                             (tab._sub_swarms_input, '16')):
            self.assertTrue(field.isEnabled())
            self.assertEqual(field.text(), value)
        tab._engine_combo.setCurrentText('DSDP')
        self.assertTrue(tab._exhaustiveness_input.isEnabled())
        self.assertFalse(tab._search_steps_input.isEnabled())
        self.assertFalse(tab._sub_swarms_input.isEnabled())

    def test_pso_keeps_search_budget_and_restores_only_automatic_local_fallback(self):
        tab = self.make_probe_tab('gradless')
        tab._gradient_cache['gradless'] = False
        tab._global_optimizer_combo.setCurrentText('PSO')
        tab._search_steps_input.setText('73')
        tab._exhaustiveness_input.setText('51')
        tab._sub_swarms_input.setText('3')
        for chosen in ('BFGS', 'None'):
            with self.subTest(chosen=chosen):
                tab._local_optimizer_combo.setCurrentText(chosen)
                tab._scoring_combo.setCurrentText('gradless')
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
                tab._local_optimizer_combo.setCurrentText(preferred)
                tab._scoring_combo.setCurrentText('gradless')
                tab._global_optimizer_combo.setCurrentText('Independent')
                self.assertEqual(tab._local_optimizer_combo.currentText(), 'None')
                tab._scoring_combo.setCurrentText('vina')
                self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
                self.assertEqual(tab._local_optimizer_combo.currentText(), preferred)

    def test_switching_during_optimizer_probe_does_not_save_temporary_none(self):
        tab = self.make_probe_tab('gradless')
        tab._gradient_cache['gradless'] = False
        tab._global_optimizer_combo.addItem('Slow', 'slow')
        tab._scoring_combo.setCurrentText('gradless')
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
            'from pydock.scoring import ScoringModel\n'
            'class Score(ScoringModel):\n'
            '    supports_gradients = False\n'
            '    def forward(self, batch): return batch.coords.detach().square().sum((-1, -2))\n'
            'def factory(system): return Score()\nfactory.supports_gradients = False\n'
            'class Rank(Score):\n    def forward(self, batch): return batch.coords.new_full((len(batch.coords),), 17.25)\n'
            'def rank(system): return Rank()\nrank.supports_gradients = False\n'
            'from pydock.optimization.base import GlobalOptimizer\n'
            'class Independent(GlobalOptimizer):\n'
            '    uses_local_optimizer = False\n'
            '    def search(self, objective, context, *, local_optimizer):\n'
            '        assert local_optimizer is None\n'
            '        return context.kinematics.initial()\n'
            'class GradientSearch(Independent):\n'
            '    requires_gradients = True\n'
            '    allowed_local_optimizers = ()\n')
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
            self.assertEqual(tab._exhaustiveness_input.text(), '640')
            self.assertEqual(tab._search_steps_input.text(), '3000')
            self.assertEqual(tab._sub_swarms_input.text(), '16')
            self.assertTrue(tab._sub_swarms_input.isEnabled())
            tab._exhaustiveness_input.setText('2')
            tab._search_steps_input.setText('2')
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

            # A plugin can reject gradient-free scoring even without local refinement.
            tab._global_optimizer_combo.setCurrentText('requires-gradients (plugin)')
            self.assertFalse(tab._start_docking_btn.isEnabled())
            self.wait_for_probes(tab)
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            tab._scoring_combo.setCurrentText('gradless')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'pso')
            index = tab._global_optimizer_combo.findData('requires-gradients')
            self.assertFalse(tab._global_optimizer_combo.model().item(index).isEnabled())

            # Selecting a compatible plugin while in fallback supersedes the saved choice.
            tab._global_optimizer_combo.setCurrentText('independent (plugin)')
            self.wait_for_probes(tab)
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            with patch('bfee_docking.tabs.docking_tab.DockingWorker.start'):
                tab._start_docking_btn.click()
            result, = window._docking_worker.docking_instance.run_docking()
            self.assertTrue(result['success'], result)
            self.assertIn('Global optimizer: independent | Local optimizer: (none)', result['stdout'])
            tab._on_local_worker_stopped()
            tab._scoring_combo.setCurrentText('vina')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            tab._local_optimizer_combo.setCurrentText('BFGS')
            tab._search_steps_input.setText('57')
            tab._scoring_combo.setCurrentText('gradless')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertIsNone(tab._local_optimizer_combo.currentData())
            tab._scoring_combo.setCurrentText('vina')
            self.assertEqual(tab._global_optimizer_combo.currentData(), 'independent')
            self.assertEqual(tab._local_optimizer_combo.currentData(), 'bfgs')
            self.assertEqual(tab._search_steps_input.text(), '57')

    def test_duplicate_plugins_are_excluded_with_an_explanation(self):
        def metadata(*, group):
            return [SimpleNamespace(name='duplicate'), SimpleNamespace(name='duplicate')]

        docking_module._backend_plugins.cache_clear()
        self.addCleanup(docking_module._backend_plugins.cache_clear)
        with patch.object(docking_module, 'entry_points', side_effect=metadata):
            tab = DockingTab(SimpleNamespace(_docking_worker=None))
            self.addCleanup(tab.close)
            for combo, kwarg in ((tab._scoring_combo, 'scoring'),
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
                                ('--exhaustiveness', '2'), ('--num_modes', '2'), ('--energy_range', '3.0')]:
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
            self.assertIn('flex_residues.pdb', command)
        render = preview / 'bfee_receptor.pdbqt'
        remaining = render.read_text(encoding='ascii')
        self.assertIn('ALA A  83', remaining)
        self.assertNotIn('CG1', remaining)
        self.assertIn(' CA ', remaining)
        displayed_sidechains = (preview / 'flex_residues.pdb').read_text(encoding='ascii')
        self.assertIn('CG1', displayed_sidechains)
        self.assertNotIn(' CA ', displayed_sidechains)
