import bz2
import gzip
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from bfee_docking import pymol_viewer
from bfee_docking.pdb_parser import PDBParser
from bfee_docking.tabs.protein_tab import ProteinTab


class ProteinPreviewTests(unittest.TestCase):
    def test_protein_and_box_previews_are_isolated_and_leave_project_files_alone(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parser = PDBParser.__new__(PDBParser)
            parser._output_pdb = root / 'receptor.pdb'
            parser._output_pdb.write_bytes(b'protein one')
            existing_script = root / 'receptor_view.pml'
            existing_script.write_text('user script')
            with patch('bfee_docking.pdb_parser.launch_pymol') as launch:
                parser._docking_region = ([1, 2, 3], [2, 4, 6])
                parser.open_output_pdb_with_box(line_width=5)
                cmd, first = launch.call_args.args
                self.addCleanup(shutil.rmtree, first)
                self.assertIn("cmd.load_cgo(obj, 'box')", (first / cmd[2]).read_text())
                self.assertIn('(0.0, 0.0, 0.0)', (first / cmd[2]).read_text())
                parser._output_pdb.write_bytes(b'protein two')
                parser._docking_region = None
                parser.open_output_pdb_with_box()
                plain, second = launch.call_args.args
                self.addCleanup(shutil.rmtree, second)
                self.assertNotEqual(first, second)
                self.assertEqual((first / cmd[1]).read_bytes(), b'protein one')
                self.assertEqual((second / plain[1]).read_bytes(), b'protein two')
                self.assertNotIn('load_cgo', (second / plain[2]).read_text())
                self.assertEqual(existing_script.read_text(), 'user script')

    def test_launch_failure_is_reported_and_removes_only_the_preview(self):
        with TemporaryDirectory() as tmp:
            parser = PDBParser.__new__(PDBParser)
            parser._output_pdb = Path(tmp) / 'receptor.pdb'
            parser._output_pdb.touch()
            with patch('bfee_docking.pdb_parser.launch_pymol', side_effect=FileNotFoundError('PyMOL missing')) as launch:
                with self.assertRaisesRegex(FileNotFoundError, 'PyMOL missing'):
                    parser.open_output_pdb_only()
            self.assertFalse(launch.call_args.args[1].exists())
            self.assertTrue(parser._output_pdb.exists())

    def test_compressed_formats_keep_suffixes_for_input_output_and_box(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parser = PDBParser.__new__(PDBParser)
            parser._input_pdb = root / 'input.test.pdb.gz'
            parser._input_pdb.write_bytes(gzip.compress(b'input'))
            parser._output_pdb = root / 'output.test.pdb.bz2'
            parser._output_pdb.write_bytes(bz2.compress(b'output'))
            parser._docking_region = ([1, 2, 3], [2, 4, 6])
            with patch('bfee_docking.pdb_parser.launch_pymol') as launch:
                for method, suffix, decompress, content in (
                    (parser.open_input_pdb, 'gz', gzip.decompress, b'input'),
                    (parser.open_output_pdb_only, 'bz2', bz2.decompress, b'output'),
                    (parser.open_output_pdb_with_box, 'bz2', bz2.decompress, b'output'),
                ):
                    method()
                    argv, preview = launch.call_args.args
                    self.addCleanup(shutil.rmtree, preview)
                    self.assertEqual(argv, ['pymol', f'receptor.pdb.{suffix}', 'view.pml'])
                    self.assertEqual(decompress((preview / argv[1]).read_bytes()), content)

    def test_viewer_shutdown_is_not_shown_as_failure_for_protein_and_box(self):
        self.app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as tmp:
            parser = PDBParser.__new__(PDBParser)
            parser._output_pdb = Path(tmp) / 'receptor.pdb'
            parser._output_pdb.touch()
            parser._docking_region = ([1, 2, 3], [2, 4, 6])
            window = SimpleNamespace(_protein_parser=parser, _show_error=Mock())
            tab = ProteinTab(window)
            self.addCleanup(tab.close)
            with patch('bfee_docking.pdb_parser.launch_pymol',
                       side_effect=lambda argv, path: pymol_viewer.launch_pymol(
                           [sys.executable, '-c', 'raise SystemExit(7)'], path)) as launch:
                tab._radio_blind_docking.blockSignals(True)
                tab._radio_blind_docking.setChecked(True)
                for action in (tab._view_in_pymol, tab._view_docking_region_in_pymol):
                    action()
                    window._show_error.assert_not_called()
                    preview = launch.call_args.args[1]
                    deadline = time.monotonic() + 10
                    while preview.exists() and time.monotonic() < deadline:
                        QTest.qWait(25)
                    self.assertFalse(preview.exists())
                    QTest.qWait(300)
                    window._show_error.assert_not_called()

    def test_gui_monitor_start_failure_cannot_delete_a_live_snapshot(self):
        with TemporaryDirectory() as tmp:
            parser = PDBParser.__new__(PDBParser)
            parser._output_pdb = Path(tmp) / 'receptor.pdb'
            parser._output_pdb.write_text('snapshot')
            gate = Path(tmp) / 'finished'
            viewer = ('import sys, time; from pathlib import Path\n'
                      'deadline = time.monotonic() + 10\n'
                      'while not Path(sys.argv[1]).exists() and time.monotonic() < deadline: time.sleep(.02)\n'
                      'assert Path(sys.argv[2]).read_text() == "snapshot"\n')
            processes = []

            def launch(argv, preview):
                process = pymol_viewer.launch_pymol([sys.executable, '-c', viewer, str(gate), str(preview / 'receptor.pdb')], preview)
                processes.append((process, preview))
                return process

            window = SimpleNamespace(_protein_parser=parser, _show_error=Mock())
            with (patch('bfee_docking.pdb_parser.launch_pymol', side_effect=launch),
                  patch('PySide6.QtCore.QTimer') as timer):
                timer.return_value.start.side_effect = RuntimeError('monitor unavailable')
                ProteinTab._view_in_pymol(SimpleNamespace(main_window=window))
            process, preview = processes[0]
            try:
                self.assertIn('monitor unavailable', window._show_error.call_args.args[1])
                self.assertIsNone(process.poll())
                self.assertTrue((preview / 'receptor.pdb').is_file())
            finally:
                gate.touch()
                self.assertEqual(process.wait(timeout=10), 0)
            self.assertFalse(preview.exists())

    def test_live_previews_survive_gui_exit_and_clean_up_individually(self):
        script = '''
import sys, time
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from bfee_docking.pymol_viewer import launch_pymol
root = Path(sys.argv[1])
app = QApplication([])
viewer = """import sys, time
from pathlib import Path
assert Path(sys.argv[2]).read_text() == 'snapshot'
gate = Path(sys.argv[1])
deadline = time.monotonic() + 15
while not gate.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
"""
processes = []
for name in ('first', 'second'):
    preview = root / name
    preview.mkdir()
    (preview / 'receptor.pdb').write_text('snapshot')
    processes.append(launch_pymol([sys.executable, '-c', viewer, str(preview / 'open'), str(preview / 'receptor.pdb')], preview))
(root / 'first' / 'open').touch()
assert processes[0].wait(timeout=10) == 0
assert not (root / 'first').exists() and (root / 'second').is_dir()
QTimer.singleShot(0, app.quit)
app.exec()
'''
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / '%BFEE_PREVIEW_VAR% with spaces'
            root.mkdir()
            subprocess.run([sys.executable, '-c', script, str(root)], check=True, timeout=15,
                           env={**os.environ, 'BFEE_PREVIEW_VAR': 'not-the-snapshot'},
                           cwd=Path(pymol_viewer.__file__).resolve().parents[1])
            pending = root / 'second'
            self.assertTrue((pending / 'receptor.pdb').is_file())
            (pending / 'open').touch()
            deadline = time.monotonic() + 10
            while pending.exists() and time.monotonic() < deadline:
                time.sleep(0.025)
            self.assertFalse(pending.exists())
