# SPDX-License-Identifier: GPL-3.0-or-later

"""The persisted identity handoff from local PyDock to MD Prepper."""

import json
import math
import os
from pathlib import Path
import re
import subprocess


PYDOCK_IDENTITY_REMARK = "REMARK BFEE-DOCKING PYDOCK ATOM IDENTITY V1"
MD_EXPORT_INCOMPLETE = ".pose-export-incomplete"
_BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT", "OT1", "OT2"})
# The local split has a fixed CA root and rotates about the CA-CB axis.
_FIXED_NAMES = _BACKBONE_NAMES | {"CB"}
_ATOM_RECORDS = {"ATOM", "HETATM"}

# Import PyDock/PyTorch only in a child process, as with the docking CLI.
_READ_PYDOCK_POSE = """
import json
import sys
from pathlib import Path
from pydock.api import read_flexible_pose

pose = read_flexible_pose(Path(sys.argv[1]), pose_index=int(sys.argv[2]))
rows = [(atom.residue, atom.name, xyz)
        for component in pose
        for atom, xyz in zip(component.atoms, component.coords.tolist(), strict=True)]
print(json.dumps(rows, allow_nan=False))
"""


def _atom_key(residue, atom_name):
    if residue is None:
        raise ValueError(f"PyDock pose atom {atom_name!r} has no residue identity")
    chain, residue_id, residue_name = residue
    match = re.fullmatch(r"(-?\d+)([A-Za-z]?)", residue_id)
    if (len(chain) > 1 or match is None or len(match[1]) > 4
            or not residue_name or not atom_name):
        raise ValueError(f"Invalid PyDock atom identity: {residue!r}, {atom_name!r}")
    return chain, match[1], match[2], residue_name, atom_name


def _record_key(line):
    # Keep chain and insertion code; never infer these from geometry or segid.
    return (line[21:22].strip(), line[22:26].strip(), line[26:27].strip(),
            line[17:20].strip(), line[12:16].strip())


def _coordinate_columns(xyz):
    if len(xyz) != 3 or not all(math.isfinite(value) for value in xyz):
        raise ValueError(f"Invalid PyDock pose coordinates: {xyz!r}")
    columns = [f"{value:8.3f}" for value in xyz]
    if any(len(column) != 8 for column in columns):
        raise ValueError(f"PyDock pose coordinates exceed PDB field width: {xyz!r}")
    return "".join(columns)


def _add_atom(atoms, key, columns):
    if key in atoms:
        raise ValueError(f"Duplicate PyDock pose atom identity: {key!r}")
    atoms[key] = columns


def validate_named_models(path, pose_count, *, expected_atoms=None):
    """Check the worker's one-residue-per-MODEL format without importing PyDock."""
    expected = None
    if expected_atoms is not None:
        expected = {}
        for residue, name in expected_atoms:
            key = _atom_key(residue, name)
            _add_atom(expected, key, None)
        expected = set(expected)
    model = None
    previous = None
    atoms = {}
    poses = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            tag = line[:6].strip()
            if tag == "MODEL":
                label = line[6:].strip()
                if model is not None or not label.isascii() or not label.isdecimal():
                    raise ValueError("Invalid MODEL in PyDock flexible output.")
                model = int(label)
                if model < 1 or (previous is not None and model not in (previous, previous + 1)):
                    raise ValueError("Unexpected MODEL sequence in PyDock flexible output.")
                atoms = {}
            elif tag in _ATOM_RECORDS:
                if model is None or len(line.rstrip("\r\n")) < 54:
                    raise ValueError("Invalid atom record in PyDock flexible output.")
                key = _record_key(line)
                chain, number, insertion, residue, name = key
                if _atom_key((chain, number + insertion, residue), name) != key:
                    raise ValueError(f"Invalid PyDock flexible output identity: {key!r}")
                _coordinate_columns([float(line[i:i + 8]) for i in (30, 38, 46)])
                _add_atom(atoms, key, None)
            elif tag == "ENDMDL":
                residues = {key[:-1] for key in atoms}
                if model is None or len(residues) != 1:
                    raise ValueError("Expected one complete residue per MODEL in PyDock flexible output.")
                residue, = residues
                blocks = poses.setdefault(model, {})
                if residue in blocks:
                    raise ValueError(f"Duplicate flexible residue {residue!r} in PyDock MODEL {model}.")
                blocks[residue] = set(atoms)
                previous, model = model, None
    if model is not None or len(poses) != pose_count:
        raise ValueError("PyDock Torch ligand and flexible residue poses do not match.")
    for blocks in poses.values():
        identities = set().union(*blocks.values())
        if expected is None:
            expected = identities
        elif identities != expected:
            raise ValueError("PyDock output atom identities do not match the prepared flexible residues.")


def _place_atoms(receptor_lines, atoms):
    """Return replacement records at original indices; include fixed atoms unchanged."""
    matched = set()
    replacements = {}
    for index, line in enumerate(receptor_lines):
        if line[:6].strip() not in _ATOM_RECORDS:
            continue
        key = _record_key(line)
        if key not in atoms:
            continue
        if key in matched:
            raise ValueError(f"Duplicate receptor atom identity for PyDock pose: {key!r}")
        if len(line.rstrip("\r\n")) < 54:
            raise ValueError(f"Incomplete receptor coordinate record for PyDock pose: {key!r}")
        matched.add(key)
        replacements[index] = line if key[-1] in _FIXED_NAMES else line[:30] + atoms[key] + line[54:]
    if missing := atoms.keys() - matched:
        raise ValueError(f"PyDock pose atom identity missing from receptor: {sorted(missing)!r}")
    return replacements


def export_pydock_pose(python_executable, pose_path, pose_index, receptor_path):
    """Read selected PyDock pose and render a marked file in receptor record order."""
    process = subprocess.run(
        [str(python_executable), "-c", _READ_PYDOCK_POSE, str(pose_path), str(pose_index)],
        capture_output=True, encoding="utf-8", errors="replace", check=False,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if process.returncode:
        raise RuntimeError(f"Could not read PyDock flexible pose {pose_index}:\n{process.stderr.strip()}")
    atoms = {}
    for residue, name, xyz in json.loads(process.stdout):
        _add_atom(atoms, _atom_key(residue, name), _coordinate_columns(xyz))
    if not atoms:
        raise ValueError(f"PyDock flexible pose {pose_index} contains no atoms")
    with Path(receptor_path).open(encoding="utf-8", newline="") as receptor:
        records = _place_atoms(receptor, atoms).values()
    return PYDOCK_IDENTITY_REMARK + "\n" + "\n".join(line.rstrip("\r\n") for line in records) + "\n"


def _read_named_pose_atoms(pose_lines):
    atoms = {}
    for line in pose_lines:
        if line[:6].strip() not in _ATOM_RECORDS:
            continue
        key = _record_key(line)
        chain, number, insertion, residue, name = key
        if _atom_key((chain, number + insertion, residue), name) != key:
            raise ValueError(f"Misaligned PyDock pose atom identity: {key!r}")
        if len(line.rstrip("\r\n")) < 54:
            raise ValueError(f"Incomplete PyDock pose coordinate record: {key!r}")
        xyz = [float(line[i:i + 8]) for i in (30, 38, 46)]
        _coordinate_columns(xyz)  # Validate; copy the original coordinate columns verbatim.
        _add_atom(atoms, key, line[30:54])
    if not atoms:
        raise ValueError("PyDock flexible pose contains no atoms")
    return atoms


def merge_pydock_pose(receptor_path, pose_lines, output_path):
    """Apply a marked export without reformatting any other receptor columns."""
    atoms = _read_named_pose_atoms(pose_lines)
    with Path(receptor_path).open(encoding="utf-8", newline="") as receptor:
        lines = receptor.readlines()
    for index, line in _place_atoms(lines, atoms).items():
        lines[index] = line
    with Path(output_path).open("w", encoding="utf-8", newline="") as output:
        output.writelines(lines)
    return output_path


def write_pydock_preview(receptor_path, pose_text, receptor_out, sidechains_out):
    """Split one validated pose for PyMOL while leaving the backbone connected."""
    atoms = _read_named_pose_atoms(pose_text.splitlines())
    with Path(receptor_path).open(encoding="utf-8", newline="") as receptor:
        lines = receptor.readlines()
    moved = {index: line for index, line in _place_atoms(lines, atoms).items()
             if line[12:16].strip() not in _BACKBONE_NAMES}
    if not moved:
        raise ValueError("PyDock flexible pose contains no side-chain atoms")
    with receptor_out.open("w", encoding="utf-8", newline="") as output:
        output.writelines(line for index, line in enumerate(lines) if index not in moved)
    with sidechains_out.open("w", encoding="utf-8", newline="") as output:
        output.writelines(moved.values())
