# SPDX-License-Identifier: GPL-3.0-or-later

"""Read PDBx/mmCIF coordinates for the PDB-based receptor pipeline."""

import gzip
import math
import pathlib
import re
import string
import urllib.request
from http.client import HTTPException
from typing import NamedTuple
from urllib.error import HTTPError

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


MMCIF_SUFFIXES = (".cif", ".mmcif", ".cif.gz", ".mmcif.gz")
_MISSING = {"?", "."}
_PDB_CHAIN_IDS = string.ascii_uppercase + string.ascii_lowercase + string.digits


class MMCIFReceptor(NamedTuple):
    pdb: str
    chain_aliases: dict[str, str]
    component_aliases: dict[str, str]
    notes: list[str]
    altloc_groups: list[int]  # Indexed by the normalized atom serial minus one.


def normalize_pdb_id(pdb_id: str) -> str:
    """Accept the legacy and extended RCSB accession forms."""
    pdb_id = pdb_id.strip().lower()
    if not re.fullmatch(r"(?:[0-9][a-z0-9]{3}|pdb_[a-z0-9]{8})", pdb_id):
        raise ValueError("Enter a PDB ID such as 1BBZ or pdb_00001bbz.")
    return pdb_id


def download_mmcif(pdb_id: str, destination: pathlib.Path, unit_structure: bool) -> None:
    pdb_id = normalize_pdb_id(pdb_id)
    suffix = "-assembly1.cif" if unit_structure else ".cif"
    url = f"https://files.rcsb.org/download/{pdb_id}{suffix}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response, destination.open("wb") as target:
            # An HTTPResponse only guarantees checking for premature EOF on
            # an unbounded read. A truncated CIF can still end at a valid row.
            target.write(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"RCSB could not download mmCIF for '{pdb_id}' (HTTP {exc.code}).") from exc
    except (OSError, HTTPException) as exc:
        raise RuntimeError(f"Could not download mmCIF for '{pdb_id}': {exc}") from exc


def _pdb_number(value: str, width: int, precision: int) -> str:
    number = float(value)
    field = f"{number:{width}.{precision}f}"
    if not math.isfinite(number) or len(field) > width:
        raise ValueError(f"number {value!r} does not fit in a PDB field")
    return field


def _pdb_name(value: str, width: int) -> str:
    if value in _MISSING or not re.fullmatch(rf"[!-~]{{1,{width}}}", value):
        raise ValueError(f"identifier {value!r} does not fit in a PDB field of width {width}")
    return value


def _source_chains(sites: dict[str, list[str]], rows: list[int]) -> list[str]:
    """Resolve chain IDs without changing known author IDs or merging chains."""
    def chain_id(value: str) -> str:
        value = value.strip()
        return "" if value in _MISSING else value

    authors = sites.get("auth_asym_id")
    labels = sites.get("label_asym_id")
    if authors is None:
        if labels is None:
            raise ValueError("missing _atom_site.auth_asym_id and _atom_site.label_asym_id")
        return [chain_id(labels[i]) for i in rows]

    names = [chain_id(authors[i]) for i in rows]
    unknown = [authors[i].strip() == "?" for i in rows]
    if not any(unknown) or labels is None:
        return names

    label_ids = [chain_id(labels[i]) for i in rows]
    known_by_label: dict[str, set[str]] = {}
    for author, label in zip(names, label_ids):
        if author and label:
            known_by_label.setdefault(label, set()).add(author)

    author_ids = set(names)
    reserved = author_ids | set(label_ids)
    fallback = {"": ""}
    for needs_label, label in zip(unknown, label_ids):
        if not needs_label or label in fallback:
            continue
        known = known_by_label.get(label)
        if known:
            if len(known) != 1:
                raise ValueError(f"label chain {label!r} has ambiguous author chain IDs")
            fallback[label] = next(iter(known))
        else:
            name = label
            if label in author_ids:
                name = f"label:{name}"
                while name in reserved:
                    name = f"label:{name}"
            fallback[label] = name
            reserved.add(name)
    # A not-applicable author chain (".") represents a blank PDB chain.
    return [fallback[label] if needs_label else author
            for author, label, needs_label in zip(names, label_ids, unknown)]


def _extended_ligand_rows(
    columns: dict[str, list[str]], sites: dict[str, list[str]], rows: list[int]
) -> set[int]:
    records, components = sites["group_pdb"], sites["label_comp_id"]
    candidates = [i for i in rows if records[i] == "HETATM" and len(components[i]) > 3
                  and re.fullmatch(r"[A-Za-z0-9]+", components[i])]
    if not candidates:
        return set()

    absent = ["."] * len(records)
    entities = sites.get("label_entity_id", absent)
    subchains = sites.get("label_asym_id", absent)
    seq_ids = sites.get("label_seq_id", absent)
    entity_types = {entity: kind.lower() for entity, kind in
                    zip(columns.get("_entity.id", []), columns.get("_entity.type", []))}
    atom_entities = {entities[i] for i in rows if records[i] == "ATOM"} - _MISSING - {""}
    atom_subchains = {subchains[i] for i in rows if records[i] == "ATOM"} - _MISSING - {""}
    polymer_entities = atom_entities | set(columns.get("_entity_poly.entity_id", []))

    # PyMOL can copy author residue numbers into label_seq_id, without
    # exporting entity types. Infer a ligand only for an isolated HETATM
    # entity/subchain with one residue, separate from the ATOM records.
    groups = {(entities[i], subchains[i]): set() for i in candidates
              if atom_entities and atom_subchains and entities[i] not in atom_entities
              and subchains[i] not in atom_subchains
              and entities[i] not in _MISSING and subchains[i] not in _MISSING
              and entities[i] and subchains[i]}
    resids = sites.get("auth_seq_id", seq_ids)
    icodes = sites.get("pdbx_pdb_ins_code", absent)
    if groups:
        for i in rows:
            group = groups.get((entities[i], subchains[i]))
            if group is not None:
                group.add((seq_ids[i], resids[i], icodes[i], components[i]))

    eligible = set()
    for i in candidates:
        if entities[i] in polymer_entities or subchains[i] in atom_subchains:
            continue
        kind = entity_types.get(entities[i], "?")
        if kind in ("non-polymer", "branched"):
            eligible.add(i)
        elif kind in _MISSING and (
            seq_ids[i] in _MISSING or len(groups.get((entities[i], subchains[i]), ())) == 1
        ):
            eligible.add(i)
    return eligible


def _convert_atom_sites(cif: MMCIF2Dict) -> MMCIFReceptor:
    columns = {key.lower(): values for key, values in cif.items()}
    sites = {key.removeprefix("_atom_site."): values
             for key, values in columns.items() if key.startswith("_atom_site.")}
    records = sites.get("group_pdb")
    if not records:
        raise ValueError("no ATOM/HETATM coordinates found")
    if any(len(values) != len(records) for values in sites.values()):
        raise ValueError("inconsistent number of values in the atom_site table")

    def column(name, default=None):
        if name in sites:
            return sites[name]
        if default is None:
            raise ValueError(f"missing _atom_site.{name}")
        return [default] * len(records)

    models = column("pdbx_pdb_model_num", "1")
    rows = [i for i, model in enumerate(models) if model == models[0]]
    if len(rows) > 99999:
        raise ValueError("the first model has more than 99,999 atoms")

    chains = _source_chains(sites, rows)
    original_chains = dict.fromkeys(chain for chain in chains if chain)
    if len(original_chains) > len(_PDB_CHAIN_IDS):
        raise ValueError("the first model has more than 62 chains")
    # Reserve all existing one-character IDs before assigning new ones.
    available = iter(c for c in _PDB_CHAIN_IDS if c not in original_chains)
    remapped = {c: next(available) for c in original_chains if len(c) != 1 or c not in _PDB_CHAIN_IDS}

    resids = sites.get("auth_seq_id")
    if resids is None:
        resids = column("label_seq_id")
    names = column("label_atom_id")
    residues = column("label_comp_id")
    extended_ligands = _extended_ligand_rows(columns, sites, rows)
    # Keep existing names, including differently cased spellings, reserved.
    used_names = {residues[i].upper() for i in rows if len(residues[i]) <= 3}
    candidates = (f"{letter}{number:02d}" for letter in reversed(string.ascii_uppercase)
                  for number in range(100))
    available_names = (name for name in candidates if name not in used_names)
    component_aliases = {}
    elements = column("type_symbol")
    altlocs = column("label_alt_id", ".")
    icodes = column("pdbx_pdb_ins_code", "?")
    x, y, z = (column(f"cartn_{axis}") for axis in "xyz")
    occupancy = column("occupancy", "1")
    bfactor = column("b_iso_or_equiv", "0")
    charges = column("pdbx_formal_charge", "?")
    labels = column("label_asym_id", ".")

    lines = []
    altloc_groups = []
    group = 0
    previous_segment = previous_resid = previous_icode = None
    for serial, (i, source_chain) in enumerate(zip(rows, chains), 1):
        record = records[i]
        if record not in ("ATOM", "HETATM"):
            raise ValueError(f"unexpected coordinate record {record!r}")
        atom = _pdb_name(names[i], 4)
        component = residues[i]
        if i in extended_ligands:
            # Extended CCD IDs are valid for ligands but cannot be written
            # verbatim to PDB. Do not alias polymer residues needing a topology.
            if component not in component_aliases:
                alias = next(available_names, None)
                if alias is None:
                    raise ValueError("no free PDB names for extended chemical component IDs")
                component_aliases[component] = alias
            residue = component_aliases[component]
        else:
            residue = _pdb_name(component, 3)
        element = _pdb_name(elements[i], 2).upper()
        if len(atom) < 4 and atom[0].isalpha() and len(element) == 1:
            atom = " " + atom
        altloc = " " if altlocs[i] in _MISSING else _pdb_name(altlocs[i], 1)
        icode = " " if icodes[i] in _MISSING else _pdb_name(icodes[i], 1)
        chain = remapped.get(source_chain, source_chain) or " "
        if not re.fullmatch(r"[+-]?[0-9]+", resids[i]):
            raise ValueError(f"residue number {resids[i]!r} in chain {source_chain!r} is not an integer")
        resid = int(resids[i])
        if not -999 <= resid <= 9999:
            raise ValueError(f"residue number {resid} in chain {source_chain!r} does not fit in PDB")

        # Several mmCIF entities (e.g. a polymer and a ligand) can share an
        # author chain ID. For exports without labels, keep ATOM and HETATM
        # blocks separate. The PDB altloc tool also ignores insertion codes.
        label = labels[i].strip()
        segment = (chain, label, "") if label and label not in _MISSING else (chain, "", record)
        if segment != previous_segment or (resid == previous_resid and icode != previous_icode):
            group += 1
        altloc_groups.append(group)
        previous_segment, previous_resid, previous_icode = segment, resid, icode

        coords = "".join(_pdb_number(axis[i], 8, 3) for axis in (x, y, z))
        occ = _pdb_number(occupancy[i] if occupancy[i] not in _MISSING else "1", 6, 2)
        temp = _pdb_number(bfactor[i] if bfactor[i] not in _MISSING else "0", 6, 2)
        charge = 0 if charges[i] in _MISSING else int(charges[i])
        if abs(charge) > 9:
            raise ValueError(f"formal charge {charge} does not fit in a PDB field")
        charge_field = f"{abs(charge)}{'+' if charge > 0 else '-'}" if charge else "  "
        lines.append(f"{record:<6}{serial:5d} {atom:<4}{altloc}{residue:>3} {chain}{resid:4d}{icode}   "
                     f"{coords}{occ}{temp}          {element:>2}{charge_field}\n")

    notes = []
    if len(rows) < len(records):
        notes.append(f"The mmCIF file contains multiple models. Only the first (model {models[0]}) was used.")
    if remapped:
        ids = ", ".join(f"{old} → {new}" for old, new in remapped.items())
        notes.append(f"mmCIF chain IDs in the PDB and docking outputs: {ids}")
    if component_aliases:
        ids = ", ".join(f"{old} → {new}" for old, new in component_aliases.items())
        notes.append(f"mmCIF chemical component IDs in the PDB working copy: {ids}")
    return MMCIFReceptor("".join(lines) + "END\n", remapped, component_aliases, notes, altloc_groups)


def mmcif_to_pdb(source: pathlib.Path) -> MMCIFReceptor:
    """Return first-model PDB coordinates and associated conversion metadata."""
    opener = gzip.open if source.suffix.lower() == ".gz" else open
    try:
        with opener(source, "rt", encoding="utf-8") as handle:
            return _convert_atom_sites(MMCIF2Dict(handle))
    except FileNotFoundError:
        raise
    except (ValueError, OSError, EOFError) as exc:
        raise ValueError(
            f"Cannot convert mmCIF '{source.name}' for the PDB-based receptor pipeline: {exc}."
        ) from exc
