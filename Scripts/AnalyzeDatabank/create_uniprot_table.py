#!/usr/bin/env python3
"""Create Data/uniprot_systems.csv from the UniProt cross-links of each entry.

Every simulation folder holds a ``cross_link_data.yaml`` written by
``Scripts/BuildDatabank/connect_to_Uniprot_and_pdb.py`` with the best UniProt
and PDB hits for its protein sequence. This script groups the entries by their
best UniProt hit, records which experiment types are matched for the group, and
names the group's best simulation.

"Best" is taken from ``Data/quality_table.csv``, which
``create_quality_table.py`` writes sorted by ``Spin_relaxation_quality``
(lower is better). This table is therefore downstream of the quality table: if
the quality table is older than the cross-link files the result is stale, and
the script says so.

The spin-relaxation, chemical-shift and SAXS qualities in a row are the three
scores of that one best simulation, so they can be compared with each other.
A simulation ranked on spin relaxation often has no chemical-shift or SAXS
score; those cells, and every cell of a group with no ranked simulation at
all, are written as ``NA``.

Previously this lived in cell 12 of ``Scripts/AnalyzeDatabank/stats.ipynb``.

Examples
--------
Rebuild the table in place::

    python3 create_uniprot_table.py

Write it somewhere else, without touching Data::

    python3 create_uniprot_table.py --output /tmp/uniprot_systems.csv
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

if __package__:
    from .databank_tables import (
        add_common_arguments, configure_logging, default_output,
        load_systems, simulation_folder, write_table,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from databank_tables import (  # noqa: E402
        add_common_arguments, configure_logging, default_output,
        load_systems, simulation_folder, write_table,
    )

LOGGER = logging.getLogger(__name__)

CROSS_LINK_FILE = "cross_link_data.yaml"

# The qualities are those of the best simulation named in the same row, so
# the three columns describe one simulation across the three observables.
# "System IDs" lists every entry of the group and goes last, being the widest.
COLUMNS = [
    "UniProt ID", "Protein name", "Similarity (%)", "Best simulation ID",
    "Spin relaxation quality", "Chemical shift quality", "SAXS quality",
    "System IDs",
]

# Columns of quality_table.csv holding the three scores.
QUALITY_COLUMNS = {
    "Spin relaxation quality": "Spin_relaxation_quality",
    "Chemical shift quality": "Chemical_shift_quality",
    "SAXS quality": "SAXS_quality",
}

# Written for every value that is not available.
MISSING = "NA"


def parse_uniprot(hit: dict):
    """Return (UniProt accession, protein name) for a UniProt hit.

    Supports the two title formats found in ``cross_link_data.yaml``:

      * BLAST/NCBI: ``sp|P60877.1| RecName: Full=Name; ...``
      * UniProt:    ``TONB_HELPY Protein TonB OS=... OX=...`` with the
        accession in a separate ``accession`` field.

    Version suffixes (``.1``) are removed so that the same protein gets the
    same identifier regardless of the format.
    """
    title = " ".join(str(hit.get("title", "")).split())

    uid = hit.get("accession") or ""
    if not uid:
        match = re.search(r"\|([^|]+)\|", title)
        uid = match.group(1) if match else ""
    uid = re.sub(r"\.\d+$", "", str(uid).strip())

    match = re.search(r"RecName: Full=([^;]+)", title)
    if not match:
        match = re.match(r"^\S+\s+(.*?)\s+OS=", title)
    name = match.group(1).strip() if match else ""

    # Keep only the first protein of merged BLAST titles ('... >sp|...')
    # and drop a trailing organism ('Name [Homo sapiens]').
    name = re.split(r"\s+>", name)[0]
    name = re.sub(r"\s*\[[^\]]*\]$", "", name).strip()

    return uid, name


def group_by_uniprot(systems) -> dict:
    """Group the entries by their best UniProt hit."""
    groups = defaultdict(lambda: {"system_ids": []})
    without_id = 0
    for system in systems:
        if "ID" not in system:
            # AddData.py does not number the entry; Scripts/BuildDatabank/
            # create_IDs.py does, in a later step. An unnumbered entry cannot
            # appear in the quality table either, so leave it out.
            without_id += 1
            continue
        path = simulation_folder(system) / CROSS_LINK_FILE
        try:
            with path.open() as stream:
                data = yaml.safe_load(stream)
        except Exception:
            continue

        hits = (data or {}).get("uniprot", [])
        if not hits:
            continue

        best = max(hits, key=lambda hit: hit["similarity_%"])
        uid, name = parse_uniprot(best)
        key = (uid, name, best["similarity_%"])

        groups[key]["system_ids"].append(system["ID"])
    if without_id:
        LOGGER.warning(
            "Skipped %d entries that carry no ID yet; run "
            "Scripts/BuildDatabank/create_IDs.py to number them.", without_id,
        )
    return groups


def quality_ranking(quality_table: Path):
    """Rank and score per simulation ID, from the quality table's own order."""
    quality = pd.read_csv(quality_table)
    quality = quality[quality["Spin_relaxation_quality"].notna()]
    rank, score = {}, {}
    for position, row in enumerate(quality.itertuples(index=False)):
        sim_id = int(getattr(row, "ID"))
        # Keep the better rank if an ID appears twice.
        if sim_id not in rank:
            rank[sim_id] = position
            score[sim_id] = {
                name: getattr(row, column)
                for name, column in QUALITY_COLUMNS.items()
            }
    return rank, score


def warn_if_stale(quality_table: Path, systems) -> None:
    """Point out a quality table older than the cross-link files it ranks."""
    if not quality_table.is_file():
        return
    newest = 0.0
    for system in systems:
        path = simulation_folder(system) / CROSS_LINK_FILE
        if path.is_file():
            newest = max(newest, path.stat().st_mtime)
    if newest and quality_table.stat().st_mtime < newest:
        LOGGER.warning(
            "%s is older than the newest %s; the best-simulation columns may "
            "not cover recently added entries. Re-run create_quality_table.py "
            "first.", quality_table, CROSS_LINK_FILE,
        )


def build_uniprot_table(systems, quality_table: Path) -> pd.DataFrame:
    groups = group_by_uniprot(systems)
    if not groups:
        raise ValueError(f"No {CROSS_LINK_FILE} with UniProt hits was found")

    frame = pd.DataFrame([
        {
            "UniProt ID": uid,
            "Protein name": name,
            "Similarity (%)": similarity,
            "System IDs": ", ".join(map(str, value["system_ids"])),
        }
        for (uid, name, similarity), value in groups.items()
    ])

    rank, score = quality_ranking(quality_table)

    def best_simulation(system_ids):
        ranked = [i for i in system_ids if int(i) in rank]
        if not ranked:
            return None
        return min(ranked, key=lambda i: rank[int(i)])

    best_ids = [best_simulation(value["system_ids"]) for value in groups.values()]
    frame["Best simulation ID"] = pd.array(best_ids, dtype="Int64")

    # The three scores of that one simulation. A simulation can be ranked on
    # spin relaxation and still have no chemical-shift or SAXS score, in which
    # case the cell is left missing and written as NA.
    for name in QUALITY_COLUMNS:
        frame[name] = [
            None if i is None else score[int(i)][name] for i in best_ids
        ]

    # Sort by spin-relaxation quality (lower is better); rows without a score
    # come last, ordered by protein name and similarity.
    return frame.sort_values(
        ["Spin relaxation quality", "Protein name", "Similarity (%)"],
        ascending=[True, True, False],
        na_position="last",
    )[COLUMNS]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Data/uniprot_systems.csv from the UniProt cross-links."
    )
    add_common_arguments(parser, "uniprot_systems.csv")
    parser.add_argument(
        "--quality-table", type=Path, default=default_output("quality_table.csv"),
        help="Quality table giving the ranking (default: Data/quality_table.csv)",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Fail instead of warning when the quality table is out of date",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)
    if not args.quality_table.is_file():
        LOGGER.error("Quality table not found: %s. Run create_quality_table.py "
                     "first.", args.quality_table)
        return 2

    systems = load_systems(args.simulations)
    if args.strict:
        # Turn the staleness warning into a failure.
        newest = max(
            (simulation_folder(s) / CROSS_LINK_FILE).stat().st_mtime
            for s in systems
            if (simulation_folder(s) / CROSS_LINK_FILE).is_file()
        )
        if args.quality_table.stat().st_mtime < newest:
            LOGGER.error("%s is out of date; re-run create_quality_table.py.",
                         args.quality_table)
            return 3
    else:
        warn_if_stale(args.quality_table, systems)

    table = build_uniprot_table(systems, args.quality_table)
    write_table(table, args.output, na_rep=MISSING)
    LOGGER.info("Wrote %d UniProt entries to %s", len(table), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
