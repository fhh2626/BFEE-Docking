import gc
import gzip
import io
from http.client import HTTPResponse, IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from PySide6.QtWidgets import QApplication, QFileDialog

from bfee_docking.mmcif import mmcif_to_pdb
from bfee_docking.pdb_parser import PDBParser
from bfee_docking.tabs.protein_tab import ProteinTab


MMCIF = """data_example
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA A ALA X 1 B 1 2 3 0.60 20.00 82 LONG 1
ATOM 2 C CA B ALA X 1 B 2 2 3 0.40 21.00 82 LONG 1
ATOM 3 N N . GLY Y 1 ? 4 5 6 1.00 10.00 1 A 1
HETATM 4 C "C'1" . LIG Z . ? 8 9 10 1.00 25.00 201 LONG 1
HETATM 5 O O . HOH W . ? 2 3 4 1.00 25.00 202 LONG 1
ATOM 6 C CA A ALA X 1 B 50 51 52 0.60 20.00 82 LONG 2
#
"""

PYMOL_MMCIF = (
    MMCIF.split("ATOM 1 ", 1)[0].replace("_atom_site.auth_seq_id\n", "")
    + "_atom_site.label_entity_id\n"
    "ATOM 1 C CA . ALA X 82 B 1 2 3 1.00 20.00 A 1 1\n"
    "HETATM 2 C C1 . A1IPJ Z 701 ? 8 9 10 1.00 25.00 A 1 2\n"
)


class MMCIFInputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(gc.collect)
        self.root = Path(temp.name)
        self.output = self.root / "receptor.pdb"

    def test_local_formats_keep_original_and_support_ligand_and_chain_selection(self):
        for ext in (".cif", ".MMCIF", ".cif.gz", ".mmcif.gz"):
            with self.subTest(ext=ext):
                source = self.root / f"source{ext}"
                content = MMCIF.encode()
                if ext.endswith(".gz"):
                    content = gzip.compress(content)
                source.write_bytes(content)
                parser = PDBParser(str(source), str(self.output))
                self.addCleanup(parser._normalized_input.cleanup)
                self.addCleanup(gc.collect)
                parser.renew_output()

                coords = self.output.read_text().splitlines()[:-1]
                self.assertEqual(len(coords), 5)
                self.assertEqual([line[21] for line in coords], ["B", "B", "A", "B", "B"])
                self.assertEqual([line[16:27] for line in coords[:2]], ["AALA B  82B", "BALA B  82B"])
                self.assertEqual(coords[0][54:66], "  0.60 20.00")
                self.assertEqual(coords[3][12:16].strip(), "C'1")
                self.assertEqual(coords[3][:6], "HETATM")
                self.assertEqual(parser.get_hetatm_labels(), ["(LIG:B)"])
                parser.set_known_ligand_range("(LIG:B)", margin=6)
                self.assertEqual(parser.get_generated_docking_range()[0].tolist(), [8, 9, 10])
                self.assertIn("Only the first", parser.get_input_notes()[0])
                self.assertIn("LONG → B", parser.get_input_notes()[1])
                with patch.object(parser, "_run_pdb_tool") as run:
                    parser._select_chains("LONG")
                self.assertEqual(run.call_args.args[:2], ("pdb_selchain", ["-B"]))
                self.assertEqual(source.read_bytes(), content)

    def test_local_format_uses_selected_suffix_for_symbolic_links(self):
        resolve = Path.resolve
        target = self.root / "cache_blob"
        for ext in (".cif", ".cif.gz"):
            with self.subTest(ext=ext):
                source = self.root / f"receptor{ext}"
                content = gzip.compress(MMCIF.encode()) if ext.endswith(".gz") else MMCIF.encode()
                source.write_bytes(content)
                target.write_bytes(content)

                # Simulate the same resolution on Windows without requiring
                # administrator privileges to create a real symbolic link.
                def resolve_link(path, *args, **kwargs):
                    return target if path == source else resolve(path, *args, **kwargs)

                with patch.object(Path, "resolve", autospec=True, side_effect=resolve_link):
                    parser = PDBParser(str(source), str(self.output))
                self.addCleanup(parser._normalized_input.cleanup)
                self.assertEqual(parser.get_hetatm_labels(), ["(LIG:B)"])

    def test_rcsb_download_uses_mmcif_for_standard_extended_and_assembly_ids(self):
        for entry, assembly, filename in (
            ("1ABC", False, "1abc.cif"),
            ("PDB_00001ABC", False, "pdb_00001abc.cif"),
            ("1ABC", True, "1abc-assembly1.cif"),
        ):
            with self.subTest(entry=entry, assembly=assembly):
                downloaded = self.root / "downloaded.pdb"
                with patch("bfee_docking.mmcif.urllib.request.urlopen", return_value=io.BytesIO(MMCIF.encode())) as fetch:
                    parser = PDBParser(str(downloaded), str(self.output), pdb_id=entry, unit_structure=assembly)
                fetch.assert_called_once_with(f"https://files.rcsb.org/download/{filename}", timeout=30)
                self.assertTrue(downloaded.read_text().startswith("ATOM"))
                self.assertEqual(parser.get_hetatm_labels(), ["(LIG:B)"])
                # Reuse the same download path on the next iteration, including on Windows.
                parser.set_known_ligand_range("(LIG:B)", margin=6)

    def test_altloc_selection_keeps_the_highest_occupancy_per_chain(self):
        source = self.root / "two_chains.cif"
        source.write_text(
            MMCIF.replace(
                "ATOM 3 N N . GLY Y 1 ? 4 5 6 1.00 10.00 1 A 1",
                "ATOM 3 C CA A GLY Y 1 ? 4 5 6 0.40 10.00 1 A 1\n"
                "ATOM 7 C CA B GLY Y 1 ? 5 5 6 0.60 10.00 1 A 1",
            ),
            encoding="utf-8",
        )
        parser = PDBParser(str(source), str(self.output))
        self.addCleanup(parser._normalized_input.cleanup)
        parser.renew_output()
        parser._select_altloc()
        atoms = [line for line in self.output.read_text().splitlines() if line.startswith("ATOM")]
        self.assertEqual([(line[21], float(line[30:38])) for line in atoms], [("B", 1), ("A", 5)])

    def test_altloc_selection_separates_protein_and_ligand_on_one_chain(self):
        for polymer_label, ligand_label in (("X", "Z"), (".", ".")):
            with self.subTest(labels=(polymer_label, ligand_label)):
                source = self.root / "protein_with_ligand.cif"
                header = MMCIF.split("ATOM 1 ", 1)[0]
                source.write_text(header + (
                    f"ATOM 1 C CA A ALA {polymer_label} 1 ? 1 2 3 0.60 20.00 82 A 1\n"
                    f"ATOM 2 C CA B ALA {polymer_label} 1 ? 2 2 3 0.40 20.00 82 A 1\n"
                    f"HETATM 3 C C1 A LIG {ligand_label} . ? 3 9 10 0.40 25.00 83 A 1\n"
                    f"HETATM 4 C C1 B LIG {ligand_label} . ? 4 9 10 0.60 25.00 83 A 1\n"
                ), encoding="utf-8")
                parser = PDBParser(str(source), str(self.output))
                self.addCleanup(parser._normalized_input.cleanup)
                parser.renew_output()
                parser._select_altloc()
                atoms = [line for line in self.output.read_text().splitlines()
                         if line.startswith(("ATOM", "HETATM"))]
                self.assertEqual([(line[21], float(line[30:38])) for line in atoms], [("A", 1), ("A", 4)])

    def test_altloc_selection_keeps_residues_with_different_insertion_codes(self):
        source = self.root / "insertions.cif"
        header = MMCIF.split("ATOM 1 ", 1)[0]
        source.write_text(header + (
            "ATOM 1 N N . ALA X 1 B 0 2 3 1.00 20.00 82 A 1\n"
            "ATOM 2 C CA A ALA X 1 B 1 2 3 0.60 20.00 82 A 1\n"
            "ATOM 3 C CA B ALA X 1 B 2 2 3 0.40 20.00 82 A 1\n"
            "ATOM 4 N N . ALA X 2 C 3 2 3 1.00 20.00 82 A 1\n"
            "ATOM 5 C CA A ALA X 2 C 4 2 3 0.40 20.00 82 A 1\n"
            "ATOM 6 C CA B ALA X 2 C 5 2 3 0.60 20.00 82 A 1\n"
        ), encoding="utf-8")
        parser = PDBParser(str(source), str(self.output))
        self.addCleanup(parser._normalized_input.cleanup)
        parser.renew_output()
        parser._select_altloc()
        atoms = [line for line in self.output.read_text().splitlines() if line.startswith("ATOM")]
        self.assertEqual([(line[26], float(line[30:38])) for line in atoms],
                         [("B", 0), ("B", 1), ("C", 3), ("C", 5)])

    def test_chain_filter_does_not_treat_default_a_as_a_generated_alias(self):
        source = self.root / "no_a.cif"
        source.write_text(MMCIF.replace("1 A 1", "1 OTHER 1"), encoding="utf-8")
        parser = PDBParser(str(source), str(self.output))
        self.addCleanup(parser._normalized_input.cleanup)
        parser.renew_output()
        with patch.object(parser, "_run_pdb_tool") as tool:
            parser._select_chains("A")
            tool.assert_not_called()
            parser._select_chains("LONG")
            self.assertEqual(tool.call_args.args[:2], ("pdb_selchain", ["-A"]))

    def test_unknown_author_chains_do_not_rename_or_merge_known_chains(self):
        source = self.root / "unknown_chain.cif"
        # One row can recover LONG by label X. The other unknown row uses
        # label A, which belongs to a different chain in the author namespace.
        source.write_text(
            MMCIF.replace("82 LONG 1\nATOM 3", "82 ? 1\nATOM 3")
            .replace("HOH W .", "HOH A .").replace("202 LONG 1", "202 ? 1"),
            encoding="utf-8",
        )
        receptor = mmcif_to_pdb(source)
        self.assertEqual([line[21] for line in receptor.pdb.splitlines()[:-1]], ["B", "B", "A", "B", "C"])
        self.assertEqual(receptor.chain_aliases, {"LONG": "B", "label:A": "C"})

    def test_exported_blank_chains_preserve_ligand_identity(self):
        # Bio.PDB exports blank auth chains with separate label IDs for the
        # polymer and ligand. PyMOL can export '.' in both columns.
        for ligand_label in ("Z", "."):
            with self.subTest(ligand_label=ligand_label):
                source = self.root / "blank_auth.cif"
                source.write_text(
                    MMCIF.replace("LIG Z .", f"LIG {ligand_label} .")
                    .replace("201 LONG 1", "201 . 1").replace("82 LONG", "82 ."),
                    encoding="utf-8",
                )
                parser = PDBParser(str(source), str(self.output))
                self.addCleanup(parser._normalized_input.cleanup)
                parser.renew_output()
                lines = self.output.read_text().splitlines()
                self.assertEqual([line[21] for line in lines[:-1]], [" ", " ", "A", " ", "B"])
                self.assertEqual(parser.get_hetatm_labels(), ["(LIG:@201)"])
                parser.set_known_ligand_range("(LIG:@201)", margin=6)
                self.assertEqual(parser.get_generated_docking_range()[0].tolist(), [8, 9, 10])

    def test_invalid_id_and_failed_download_leave_previous_input_intact(self):
        downloaded = self.root / "downloaded.pdb"
        downloaded.write_bytes(b"previous input")
        with patch("bfee_docking.mmcif.urllib.request.urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "Enter a PDB ID"):
                PDBParser(str(downloaded), str(self.output), pdb_id="../1abc")
            fetch.assert_not_called()
            fetch.side_effect = HTTPError("", 404, "Not Found", {}, None)
            with self.assertRaisesRegex(RuntimeError, "1abc.*HTTP 404"):
                PDBParser(str(downloaded), str(self.output), pdb_id="1abc")
            fetch.side_effect = None
            fetch.return_value = io.BytesIO(b"data_header_only\n")
            with self.assertRaisesRegex(ValueError, "no ATOM/HETATM"):
                PDBParser(str(downloaded), str(self.output), pdb_id="1abc")
        self.assertEqual(downloaded.read_bytes(), b"previous input")

    def test_truncated_http_response_cannot_publish_partial_coordinates(self):
        downloaded = self.root / "downloaded.pdb"
        downloaded.write_bytes(b"previous input")
        # This prefix ends at a complete ATOM row and can be parsed as mmCIF.
        prefix = MMCIF.split("ATOM 3 ", 1)[0].encode()
        wire = f"HTTP/1.1 200 OK\r\nContent-Length: {len(MMCIF.encode())}\r\n\r\n".encode() + prefix
        response = HTTPResponse(SimpleNamespace(makefile=lambda *_: io.BytesIO(wire)))
        response.begin()
        with patch("bfee_docking.mmcif.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "Could not download mmCIF") as failure:
                PDBParser(str(downloaded), str(self.output), pdb_id="1abc")
        self.assertIsInstance(failure.exception.__cause__, IncompleteRead)
        self.assertEqual(downloaded.read_bytes(), b"previous input")

    def test_extended_ligand_ids_keep_distinct_names_and_docking_centers(self):
        content = MMCIF.replace(". LIG Z", ". A1IPJ Z").replace(
            "ATOM 6 C",
            "HETATM 7 N N1 . A1IPJ Z . ? 8 9 10 1.00 25.00 201 LONG 1\n"
            "HETATM 8 C C1 . A1IPK V . ? 11 12 13 1.00 25.00 203 LONG 1\n"
            "HETATM 9 C C1 . Z00 U . ? 14 15 16 1.00 25.00 204 LONG 1\n"
            "ATOM 6 C",
        )
        source = self.root / "extended.cif"
        source.write_text(content, encoding="ascii")
        for online in (False, True):
            with self.subTest(online=online):
                if online:
                    with patch("bfee_docking.mmcif.urllib.request.urlopen", return_value=io.BytesIO(content.encode())):
                        parser = PDBParser(str(self.root / "downloaded.pdb"), str(self.output), pdb_id="9gu4")
                else:
                    parser = PDBParser(str(source), str(self.output))
                    self.addCleanup(parser._normalized_input.cleanup)
                parser.renew_output()
                names = [line[17:20].strip() for line in self.output.read_text().splitlines()
                         if line.startswith("HETATM")]
                self.assertEqual(names, ["Z01", "HOH", "Z01", "Z02", "Z00"])
                centers = {"(A1IPJ:B)": [8, 9, 10], "(A1IPK:B)": [11, 12, 13], "(Z00:B)": [14, 15, 16]}
                self.assertCountEqual(parser.get_hetatm_labels(), centers)
                for label, center in centers.items():
                    parser.set_known_ligand_range(label, margin=6)
                    self.assertEqual(parser.get_generated_docking_range()[0].tolist(), center)
                self.assertIn("A1IPJ → Z01", " ".join(parser.get_input_notes()))
                self.assertEqual(source.read_text(encoding="ascii"), content)

    def test_pymol_export_can_use_a_sequence_number_for_an_extended_ligand(self):
        source = self.root / "pymol.cif"
        source.write_text(PYMOL_MMCIF, encoding="ascii")
        parser = PDBParser(str(source), str(self.output))
        self.addCleanup(parser._normalized_input.cleanup)
        self.assertEqual(parser.get_hetatm_labels(), ["(A1IPJ:A)"])
        parser.set_known_ligand_range("(A1IPJ:A)", margin=6)
        self.assertEqual(parser.get_generated_docking_range()[0].tolist(), [8, 9, 10])
        parser.renew_output()
        line = next(line for line in self.output.read_text().splitlines() if line.startswith("HETATM"))
        self.assertEqual(line[17:26], "Z00 A 701")

    def test_nonpolymer_entity_type_takes_precedence_over_label_seq_id(self):
        source = self.root / "entity.cif"
        content = PYMOL_MMCIF.replace("ATOM 1 C CA . ALA X 82 B 1 2 3 1.00 20.00 A 1 1\n", "")
        source.write_text(content + "#\nloop_\n_entity.id\n_entity.type\n2 non-polymer\n", encoding="ascii")
        self.assertEqual(mmcif_to_pdb(source).component_aliases, {"A1IPJ": "Z00"})

    def test_polymer_entities_and_multiresidue_groups_are_not_aliased(self):
        entity_metadata = "#\nloop_\n_entity.id\n_entity.type\n1 polymer\n2 polymer\n"
        polymer_sequence = "#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n2 'polypeptide(L)'\n"
        second_residue = "HETATM 3 C C1 . A1IPJ Z 702 ? 11 12 13 1.00 25.00 A 1 2\n"
        for content in (
            PYMOL_MMCIF + entity_metadata,
            PYMOL_MMCIF + polymer_sequence,
            PYMOL_MMCIF.replace("25.00 A 1 2", "25.00 A 1 1"),
            PYMOL_MMCIF + second_residue,
        ):
            with self.subTest(content=content):
                source = self.root / "polymer.cif"
                source.write_text(content, encoding="ascii")
                with self.assertRaisesRegex(ValueError, "identifier 'A1IPJ'"):
                    mmcif_to_pdb(source)

    def test_unrepresentable_fields_raise_instead_of_truncating(self):
        source = self.root / "invalid.cif"
        for old, new, message in (
            ("82 LONG 1", "10000 LONG 1", "residue number 10000"),
            ("B 1 2 3", "B -1000 2 3", "number '-1000'"),
            ("A ALA X", "A LONG5 X", "identifier 'LONG5'"),
            (". LIG Z .", ". LONG5 Z 3", "identifier 'LONG5'"),
        ):
            with self.subTest(message=message):
                source.write_text(MMCIF.replace(old, new), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    mmcif_to_pdb(source)

    def test_too_many_chains_does_not_reuse_pdb_chain_ids(self):
        source = self.root / "many.cif"
        header = MMCIF.split("ATOM 1 ", 1)[0]
        atoms = [f"ATOM {i} C CA . ALA L{i} 1 ? 1 2 3 1 20 1 LONG{i} 1\n" for i in range(63)]
        source.write_text(header + "".join(atoms), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "more than 62 chains"):
            mmcif_to_pdb(source)

    def test_file_dialog_accepts_mmcif_and_processes_the_selected_file(self):
        self.app = QApplication.instance() or QApplication([])
        source = self.root / "protein.cif"
        source.write_text(MMCIF.replace(". LIG Z", ". A1IPJ Z"), encoding="utf-8")
        window = SimpleNamespace(
            _last_dir=str(self.root), _output_directory=str(self.root),
            _docking_tab=Mock(), _show_info=Mock(), _show_error=Mock(),
        )
        tab = ProteinTab(window)
        self.addCleanup(tab.close)
        tab._radio_from_file.setChecked(True)
        with patch("PySide6.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(source), "")) as dialog:
            tab._browse_protein_file()
        self.assertIn("*.pdb *.cif *.mmcif", dialog.call_args.args[3])
        self.assertEqual(dialog.call_args.kwargs["options"], QFileDialog.Option.DontResolveSymlinks)
        self.assertEqual(tab._protein_file_input.text(), str(source))
        with patch.object(PDBParser, "process_protein_pipeline", autospec=True) as process:
            tab.process_protein()
        self.addCleanup(window._protein_parser._normalized_input.cleanup)
        self.addCleanup(gc.collect)
        window._show_error.assert_not_called()
        self.assertIs(process.call_args.args[0], window._protein_parser)
        self.assertEqual(tab._ligand_combo.currentText(), "(A1IPJ:B)")
        self.assertIn("LONG → B", window._show_info.call_args.args[1])
        self.assertIn("A1IPJ → Z00", window._show_info.call_args.args[1])
