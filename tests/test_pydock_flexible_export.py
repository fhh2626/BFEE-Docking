import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bfee_docking.docking import DEFAULT_ENGINE, Docking
from bfee_docking.flexible_pose import MD_EXPORT_INCOMPLETE, PYDOCK_IDENTITY_REMARK, validate_named_models
from bfee_docking.md_prepper import MDPrepper
from bfee_docking.tabs.md_prepper_tab import MDPrepperTab


def _atom(serial, name, xyz, *, residue='VAL', chain='A', number=82, icode='', kind='C', alt='', eol='\n'):
    return (f'ATOM  {serial:5d} {name:^4s}{alt:1s}{residue:>3s} {chain:1s}{number:4d}{icode:1s}   '
            + ''.join(f'{v:8.3f}' for v in xyz) + f'  0.75 24.10    -0.030 {kind}{eol}')


def _model(index, atom):
    return f'MODEL     {index:4d}\nREMARK minimizedAffinity -1.25\n{atom}ENDMDL\n'


class PyDockFlexibleExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='bfee flex pose ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.receptor = self.root / 'receptor.pdbqt'
        self.ligand = self.root / 'ligand.pdbqt'
        self.ligand_atom = _atom(1, 'C1', (4, 0, 0), residue='LIG', number=1)
        self.ligand.write_text(f'ROOT\n{self.ligand_atom}ENDROOT\nTORSDOF 0\n', encoding='ascii')
        self.export_dir = self.root / 'md_prepper'

    def _prepper(self, receptor, flex):
        return MDPrepper(str(receptor), '', str(flex), '', 7.0, str(self.root), None)

    def _fake_results(self, flex, engine=DEFAULT_ENGINE):
        # Exercise the public export on a completed result without launching docking.
        docking = Docking.__new__(Docking)
        docking._docking_executable = sys.executable
        docking._engine = 'smina'  # A changed engine must not override result provenance.
        docking._protein_pdbqt = self.receptor
        docking._ligand_smiles = ['C']
        docking._affinity_results = [[-1.25, -1.25]]
        poses = self.root / 'poses.pdbqt'
        poses.write_text(_model(1, self.ligand_atom) + _model(2, self.ligand_atom), encoding='ascii')
        docking._docking_results = [dict(output=poses, type='flexible', engine=engine, flexible_residue_output=flex)]
        return docking

    def _fake_reader_env(self):
        # An isolated stub catches passing the wrong path/index or parsing PDBQT in the GUI.
        package = self.root / 'stub' / 'pydock'
        package.mkdir(parents=True)
        (package / '__init__.py').touch()
        (package / 'api.py').write_text(
            'import json\nfrom types import SimpleNamespace as Obj\n'
            'def read_flexible_pose(path, pose_index=0):\n'
            '    rows = json.loads(path.read_text())[pose_index]\n'
            '    return (Obj(atoms=[Obj(residue=r, name=n) for r,n,_ in rows],\n'
            '                coords=Obj(tolist=lambda: [p for _,_,p in rows])),)\n', encoding='ascii',
        )
        return patch.dict(os.environ, {'PYTHONPATH': str(package.parent)})

    def test_selected_model_preserves_swapped_symmetric_names_and_exact_records(self):
        # Names, not nearest coordinates/elements or flexible/model record order, win.
        lines = [
            'HEADER    ORIGINAL\r\n',
            _atom(7, 'CG2', (2, 0, 0), icode='B', eol='\r\n'),
            _atom(8, 'CG1', (1, 0, 0), icode='B', eol='\r\n'),
            _atom(9, 'CG1', (3, 0, 0), icode='A', eol='\n'),
            _atom(10, 'CG1', (3, 1, 0), chain='B', icode='B', eol='\r\n'),
            _atom(11, 'CG1', (3, 2, 0), residue='LEU', icode='B', eol='\r\n'),
            _atom(12, 'CA', (0, 0, 0), icode='B', eol='\r\n'),
            _atom(13, 'CB', (4, 0, 0), icode='B', eol='\r\n'),
            _atom(14, 'OXT', (5, 0, 0), icode='B', eol='\r\n'),
            _atom(15, 'HB', (6, 0, 0), icode='B', kind='HD', eol='\r\n'),
            _atom(16, 'CB', (7, 0, 0), residue='ALA', number=83, eol='\r\n'),
            'TER\r\n', 'END',
        ]
        self.receptor.write_bytes(''.join(lines).encode('ascii'))
        identity = ['A', '82B', 'VAL']
        native_flex = self.root / 'native flex.pdbqt'
        native_flex.write_text(json.dumps([
            [[identity, 'CG1', [0, 6, 0]]],
            [[identity, 'CG1', [2, 0, 0]], [identity, 'CG2', [1, 0, 0]],
             *[[identity, name, [9, 9, 9]] for name in ('CA', 'CB', 'OXT')]],
        ]), encoding='ascii')
        docking = self._fake_results(native_flex)
        with self._fake_reader_env():
            files = docking.output_MD_prepper_files(0, 1, self.export_dir)
        self.assertEqual(set(files), {'rigid_protein', 'ligand', 'ligand_smi', 'flexible_residue'})
        self.assertEqual(files['rigid_protein'].read_bytes(), self.receptor.read_bytes())
        marked = files['flexible_residue'].read_text(encoding='ascii')
        self.assertEqual(marked.splitlines()[0], PYDOCK_IDENTITY_REMARK)
        prepper = self._prepper(files['rigid_protein'], files['flexible_residue'])
        with patch.object(prepper, '_match_atoms_and_assign_names', side_effect=AssertionError('legacy matcher called')):
            merged = prepper.fix_pdb()
        expected = lines[:]
        expected[1] = lines[1][:30] + lines[2][30:54] + lines[1][54:]
        expected[2] = lines[2][:30] + lines[1][30:54] + lines[2][54:]
        self.assertEqual(merged.read_bytes(), ''.join(expected).encode('ascii'))

        docking._docking_results[0]['type'] = 'rigid'
        rigid_files = docking.output_MD_prepper_files(0, 0, self.export_dir)
        self.assertNotIn('flexible_residue', rigid_files)
        self.assertFalse(files['flexible_residue'].exists())

    def test_failed_export_is_not_consumed_and_can_be_retried(self):
        self.receptor.write_text(_atom(1, 'CG1', (0, 0, 0)), encoding='ascii')
        flex = self.root / 'native.pdbqt'
        docking = self._fake_results(flex)
        docking._docking_results[0]['type'] = 'rigid'
        files = docking.output_MD_prepper_files(0, 0, self.export_dir)
        old_flex = self.export_dir / 'flexible_residues.pdb'
        old_flex.write_text(PYDOCK_IDENTITY_REMARK + '\n' + _atom(1, 'CG1', (4, 0, 0)), encoding='ascii')
        original_unlink = Path.unlink

        def locked(path, *args, **kwargs):
            if path == old_flex:
                raise PermissionError('old sidechain file is locked')
            return original_unlink(path, *args, **kwargs)

        with patch.object(Path, 'unlink', locked), self.assertRaisesRegex(PermissionError, 'is locked'):
            docking.output_MD_prepper_files(0, 1, self.export_dir)
        self.assertTrue((self.export_dir / MD_EXPORT_INCOMPLETE).is_file())
        with self.assertRaisesRegex(ValueError, 'export is incomplete'):
            self._prepper(files['rigid_protein'], old_flex).fix_pdb()
        window = SimpleNamespace(_output_directory=self.root, _vmd_path='vmd', _show_warning=Mock())
        tab = SimpleNamespace(main_window=window)
        with patch('bfee_docking.tabs.md_prepper_tab.md_prepper.MDPrepper') as constructor:
            MDPrepperTab._md_process_protein(tab)
        constructor.assert_not_called()
        window._show_warning.assert_called_once()
        docking.output_MD_prepper_files(0, 1, self.export_dir)
        self.assertFalse((self.export_dir / MD_EXPORT_INCOMPLETE).exists())
        self.assertFalse(old_flex.exists())

    def test_valid_named_models_cannot_move_a_different_prepared_residue(self):
        flex = self.root / 'named.pdbqt'
        flex.write_text(_model(2, _atom(1, 'CG1', (0, 0, 0), number=83)), encoding='ascii')
        with self.assertRaisesRegex(ValueError, 'do not match the prepared flexible residues'):
            validate_named_models(flex, 1, expected_atoms=[(('A', '82', 'VAL'), 'CG1')])

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_preview_reads_logical_model_order_and_rejects_ambiguous_receptor(self):
        original = _atom(1, 'CG1', (0, 0, 0))
        self.receptor.write_text(original, encoding='ascii')
        flex = self.root / 'named.pdbqt'
        flex.write_text(''.join(f'MODEL {number}\nROOT\n{_atom(1, "CG1", (x, 0, 0))}ENDROOT\nTORSDOF 0\nENDMDL\n'
                                for number, x in ((10, 1), (12, 7))), encoding='ascii')
        docking = self._fake_results(flex)
        import subprocess
        real_run = subprocess.run
        pymol = Mock()

        def dispatch(cmd, **kwargs):
            return pymol(cmd, **kwargs) if cmd[0] == 'pymol' else real_run(cmd, **kwargs)

        with patch('bfee_docking.docking.subprocess.run', side_effect=dispatch):
            docking.open_results(0, 1)
            preview = (self.root / 'flex_residues_ligand0_pose1.pdb').read_text(encoding='ascii')
            self.assertEqual(float(preview[30:38]), 7.0)
            pymol.assert_called_once()
            self.receptor.write_text(original + _atom(2, 'CG1', (0, 0, 0), alt='B'), encoding='ascii')
            with self.assertRaisesRegex(ValueError, 'Duplicate receptor atom identity'):
                docking.open_results(0, 1)
            pymol.assert_called_once()

    def test_marked_file_rejects_missing_and_duplicate_identities(self):
        original = _atom(1, 'CG1', (0, 0, 0), icode='B')
        moved = _atom(11, 'CG1', (2, 0, 0), icode='B')
        flex = self.root / 'flexible_residues.pdb'
        for receptor_lines, flex_lines, error in [
            (original, '', 'contains no atoms'),
            (original, _atom(2, 'CG1', (2, 0, 0), icode='A'), 'missing from receptor'),
            (original, moved * 2, 'Duplicate PyDock pose'),
            (original + _atom(3, 'CG1', (0, 0, 0), icode='B', alt='B'), moved, 'Duplicate receptor'),
        ]:
            with self.subTest(error=error):
                self.receptor.write_text(receptor_lines, encoding='ascii')
                flex.write_text(PYDOCK_IDENTITY_REMARK + '\n' + flex_lines, encoding='ascii')
                output = self.root / 'protein_fixed.pdb'
                with self.assertRaisesRegex(ValueError, error):
                    self._prepper(self.receptor, flex).fix_pdb()
                self.assertFalse(output.exists())

    def test_unmarked_native_export_still_uses_legacy_matcher(self):
        self.receptor.write_text(_atom(1, 'O', (0, 0, 0)) + _atom(2, 'CG1', (0, 1, 0)), encoding='ascii')
        native_flex = self.root / 'native.pdbqt'
        native_flex.write_text(_model(1, _atom(1, 'C', (0, 2, 0))), encoding='ascii')
        docking = self._fake_results(native_flex, engine='smina')
        files = docking.output_MD_prepper_files(0, 0, self.export_dir)
        self.assertNotIn(PYDOCK_IDENTITY_REMARK, files['flexible_residue'].read_text(encoding='ascii'))
        prepper = self._prepper(files['rigid_protein'], files['flexible_residue'])
        with patch.object(prepper, '_match_atoms_and_assign_names', wraps=prepper._match_atoms_and_assign_names) as legacy:
            prepper.fix_pdb()
        legacy.assert_called_once()

    def test_md_tab_uses_persisted_file_without_a_docking_instance(self):
        self.export_dir.mkdir()
        (self.export_dir / 'rigid_protein.pdb').touch()
        flex = self.export_dir / 'flexible_residues.pdb'
        flex.write_text(PYDOCK_IDENTITY_REMARK + '\n', encoding='ascii')
        final_pdb = self.export_dir / 'fixed_files' / 'protein_final.pdb'
        final_pdb.parent.mkdir()
        final_pdb.write_bytes(b'prepared protein')
        window = SimpleNamespace(_output_directory=self.root, _vmd_path='vmd', _show_info=Mock(), _show_error=Mock())
        tab = SimpleNamespace(main_window=window, _md_ph_spinbox=SimpleNamespace(value=lambda: 7.0))
        with patch('bfee_docking.tabs.md_prepper_tab.md_prepper.MDPrepper') as constructor:
            constructor.return_value.process_protein.return_value = str(final_pdb)
            MDPrepperTab._md_process_protein(tab)
        self.assertEqual(constructor.call_args.kwargs['flex_res_pdb_path'], str(flex))
        window._show_error.assert_not_called()

    def test_psf_requires_reprocessing_changed_protein_exports(self):
        self.receptor.write_text(_atom(1, 'CG1', (0, 0, 0)), encoding='ascii')
        flex = self.root / 'native.pdbqt'
        identity = ['A', '82', 'VAL']
        flex.write_text(json.dumps([[[identity, 'CG1', [x, 0, 0]]] for x in (1, 2)]), encoding='ascii')
        docking = self._fake_results(flex)
        window = SimpleNamespace(_output_directory=self.root, _vmd_path='vmd', _show_info=Mock(),
                                 _show_warning=Mock(), _show_error=Mock())
        tab = SimpleNamespace(main_window=window, _md_ph_spinbox=Mock(), _ligand_str_edit=Mock(),
                              _water_edge_spin=Mock(), _ion_type_combo=Mock(), _ion_concentration_spin=Mock())
        tab._ligand_str_edit.text.return_value = 'manual.str'
        fixed = self.export_dir / 'fixed_files'
        fixed.mkdir(parents=True)
        final_pdb = fixed / 'protein_final.pdb'
        final_pdb.write_bytes(b'externally prepared protein')
        with self._fake_reader_env(), patch('bfee_docking.tabs.md_prepper_tab.md_prepper.MDPrepper') as cls:
            cls.return_value.process_protein.return_value = str(final_pdb)
            cls.return_value.generate_system_psf.return_value = ('system.psf', 'system.pdb')
            (fixed / 'ligand.pdb').write_bytes(b'externally prepared ligand')
            MDPrepperTab._generate_charmm_psf(tab)
            cls.return_value.generate_system_psf.assert_called_once()

            files = docking.output_MD_prepper_files(0, 0, self.export_dir)
            (fixed / 'ligand.pdb').write_bytes(files['ligand'].read_bytes())
            (fixed / 'ligand_input.smi').write_bytes(files['ligand_smi'].read_bytes())
            MDPrepperTab._md_process_protein(tab)
            for pose, kind, receptor in (
                (1, 'flexible', None),  # different coordinates in the marked flex file
                (1, 'rigid', None),     # removed flex file
                (1, 'rigid', _atom(1, 'CG1', (3, 0, 0))),  # different receptor
                (1, 'flexible', None),  # added flex file
            ):
                with self.subTest(pose=pose, kind=kind, receptor=receptor):
                    docking._docking_results[0]['type'] = kind
                    if receptor:
                        self.receptor.write_text(receptor, encoding='ascii')
                    docking.output_MD_prepper_files(0, pose, self.export_dir)
                    cls.return_value.generate_system_psf.reset_mock()
                    MDPrepperTab._generate_charmm_psf(tab)
                    cls.return_value.generate_system_psf.assert_not_called()
                    self.assertIn('Run Process Protein again', window._show_warning.call_args.args[1])
                    MDPrepperTab._md_process_protein(tab)
                    docking.output_MD_prepper_files(0, pose, self.export_dir)
                    MDPrepperTab._generate_charmm_psf(tab)
                    cls.return_value.generate_system_psf.assert_called_once()

            final_pdb.write_bytes(b'prepared protein restored from another pose')
            cls.return_value.generate_system_psf.reset_mock()
            MDPrepperTab._generate_charmm_psf(tab)
            cls.return_value.generate_system_psf.assert_not_called()
            self.assertIn('Run Process Protein again', window._show_warning.call_args.args[1])
            window._show_error.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec('pydock') and importlib.util.find_spec('torch'),
                         'PyDock Torch is not installed')
    def test_real_cpu_docking_export_and_merge(self):
        valine = (
            ('N', (-1.28, 0.65, 0), 'N'), ('CA', (0, 0, 0), 'C'), ('C', (-0.10, -1.51, 0), 'C'),
            ('O', (-1.15, -2.16, 0), 'OA'), ('CB', (1.39, 0.59, 0), 'C'),
            ('CG1', (2.37, -0.47, 0.44), 'C'), ('CG2', (1.43, 1.76, 1.04), 'C'),
        )
        receptor_lines = [_atom(i, name, xyz, kind=kind, icode='B') for i, (name, xyz, kind) in enumerate(valine, 1)]
        receptor_lines.append(_atom(8, 'CB', (12, 0, 0), residue='ALA', number=83))
        self.receptor.write_bytes(''.join(receptor_lines).encode('ascii'))
        docking = Docking(self.receptor, [self.ligand], ['C'], [[3, 0, 0], [6, 6, 6]],
                          exhaustiveness=2, num_modes=2, output_dir=self.root / 'results', flexible_residues='A:82B,A:83')
        result, = docking.run_docking()
        log = result['log'].read_text(encoding='utf-8')
        self.assertTrue(result['success'], log)
        expected_log = result['stdout'].rstrip() + '\n'
        if result['stderr']:
            expected_log += '[stderr]\n' + result['stderr'].rstrip() + '\n'
        self.assertEqual(log, expected_log)
        self.assertIn('Skipped non-rotatable residues: A:83', log)
        self.assertIn('mode |   affinity | dist from best mode', log)
        self.assertEqual(len(result['affinities']), 2)
        self.assertEqual(docking._parse_affinity_from_log(result['log']),
                         [float(f'{value:.1f}') for value in docking.get_affinity_values()[0]])

        def model_columns(pose_index):
            ligand_atom, = docking._parse_pdbqt_model_atoms(result['output'], pose_index)
            flex_atoms = docking._parse_pdbqt_model_atoms(result['flexible_residue_output'], pose_index)
            self.assertCountEqual([line[12:16].strip() for line in flex_atoms], ('CA', 'CB', 'CG1', 'CG2'))
            self.assertTrue(all(line[21:27] == 'A  82B' for line in flex_atoms))
            return ligand_atom[30:54], {line[12:16].strip(): line[30:54] for line in flex_atoms}

        first_ligand, first_flex = model_columns(0)
        selected_ligand, selected_flex = model_columns(1)
        self.assertNotEqual(first_ligand, selected_ligand)
        self.assertNotEqual(first_flex['CG1'], selected_flex['CG1'])

        # The logged upper RMSD compares matched ligand and movable flex atoms
        # against the first pose. Check the real table against both pose files.
        first = (first_ligand, first_flex['CG1'], first_flex['CG2'])
        selected = (selected_ligand, selected_flex['CG1'], selected_flex['CG2'])
        squared_displacements = [(float(a[i:i + 8]) - float(b[i:i + 8])) ** 2
                                 for a, b in zip(first, selected) for i in (0, 8, 16)]
        rmsd = math.sqrt(sum(squared_displacements) / len(first))
        rows = [line.split() for line in log.splitlines() if line.split()[:1] in (['1'], ['2'])]
        self.assertEqual([row[0] for row in rows], ['1', '2'])
        self.assertEqual([float(value) for value in rows[0][2:]], [0.0, 0.0])
        self.assertLess(0, float(rows[1][2]))
        self.assertLessEqual(float(rows[1][2]), float(rows[1][3]))
        self.assertAlmostEqual(float(rows[1][3]), rmsd, delta=0.003)

        files = docking.output_MD_prepper_files(0, 1, self.export_dir)
        self.assertEqual(files['ligand'].read_text(encoding='ascii')[30:54], selected_ligand)
        flex_records = files['flexible_residue'].read_text(encoding='ascii').splitlines()
        self.assertEqual(flex_records[0], PYDOCK_IDENTITY_REMARK)
        self.assertTrue(all(line[21:27] == 'A  82B' for line in flex_records[1:]))
        self.assertEqual({line[12:16].strip(): line[30:54] for line in flex_records[1:]}, selected_flex)
        merged = self._prepper(files['rigid_protein'], files['flexible_residue']).fix_pdb()
        merged_records = merged.read_bytes().decode('ascii').splitlines(keepends=True)
        self.assertEqual(len(merged_records), len(receptor_lines))
        expected_positions = {line[12:16].strip(): line[30:54] for line in flex_records[1:]}
        for i, (before, after) in enumerate(zip(receptor_lines, merged_records)):
            if i in (5, 6):  # Rotating methyl carbons, retaining the exact identity and all other columns.
                self.assertEqual(after, before[:30] + expected_positions[before[12:16].strip()] + before[54:])
            else:
                self.assertEqual(before, after)
        self.assertNotEqual(merged.read_bytes(), self.receptor.read_bytes())
