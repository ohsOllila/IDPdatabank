#!/usr/bin/env python3
"""Create Data/spin_relaxation_systems.csv from the spin-relaxation experiments.

One row per spin-relaxation dataset: every ``BMRBidXXXXX`` folder under
``Data/Experiments/spin_relaxation`` plus every dataset referenced from a
simulation's ``EXPERIMENT`` block (which is where the DOI datasets come from).
For BMRB entries the title and the sequence length are parsed out of the
NMR-STAR file; for DOI datasets the title comes from Crossref and the length
from the matching simulations.

This script reaches the network and, unless ``--no-download`` is given, writes
missing NMR-STAR files into ``Data/Experiments/spin_relaxation/BMRBidXXXXX/``.
That is why it is separate from ``create_quality_table.py`` and
``create_uniprot_table.py``, which are offline and read-only with respect to
the experiment tree.

Previously this lived in cell 6 of ``Scripts/AnalyzeDatabank/stats.ipynb``.

Examples
--------
Rebuild the table, fetching whatever is missing::

    python3 create_spin_relaxation_table.py

Rebuild it offline from the files already present::

    python3 create_spin_relaxation_table.py --no-download --no-doi-titles
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

if __package__:
    from .databank_tables import (
        add_common_arguments, configure_logging, DATA_DIR, load_systems,
        write_table,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from databank_tables import (  # noqa: E402
        add_common_arguments, configure_logging, DATA_DIR, load_systems,
        write_table,
    )

LOGGER = logging.getLogger(__name__)

SPIN_RELAXATION_DIR = DATA_DIR / "Experiments" / "spin_relaxation"

REQUEST_TIMEOUT = 30
BMRB_URL = "https://bmrb.io/rest/bmrb/{bmrb_id}/nmr-star3"
CROSSREF_URL = "https://api.crossref.org/works/{doi}"


# ---------------------------------------------------------------------
# Dataset identifier handling
# ---------------------------------------------------------------------

def normalize_path(path):
    return str(path).replace("\\", "/").rstrip("/")


def extract_bmrb_number(text):
    """
    Extract the numeric part of a BMRB identifier.

    Examples
    --------
    BMRBid16845 -> 16845
    /path/BMRBid16845/example.str -> 16845
    """
    match = re.search(
        r"BMRBid(\d+)",
        str(text),
        flags=re.IGNORECASE,
    )

    return match.group(1) if match else None


def format_bmrb_id(bmrb_number):
    return f"BMRBid{bmrb_number}"


def experiment_identifier(path):
    """
    Convert an experiment path into BMRBidXXXXX or DOI.

    Examples
    --------
    ../../Data/Experiments/spin_relaxation/BMRBid16845
        -> BMRBid16845

    ../../Data/Experiments/spin_relaxation/10.1016/example
        -> 10.1016/example
    """
    path = normalize_path(path)
    marker = "/spin_relaxation/"

    if marker in path:
        identifier = path.split(marker, 1)[1]
    else:
        identifier = path

    identifier = identifier.strip("/")

    bmrb_number = extract_bmrb_number(identifier)

    if bmrb_number:
        return format_bmrb_id(bmrb_number)

    return identifier


# ---------------------------------------------------------------------
# Information from systems
# ---------------------------------------------------------------------

def get_spin_relaxation_paths(system):
    try:
        paths = system["EXPERIMENT"]["spin_relaxation"]["path"]
    except (KeyError, TypeError):
        return []

    if paths is None:
        return []

    if isinstance(paths, (list, tuple, set)):
        return [
            str(path)
            for path in paths
            if path is not None
        ]

    return [str(paths)]


def get_system_sequence(system):
    try:
        return system["COMPOSITION"]["PROTEIN"]["SEQUENCE"]
    except (KeyError, TypeError):
        return None


def sequence_length(sequence):
    """
    Calculate sequence length.

    Supports strings, FASTA-formatted strings, lists, tuples,
    sets, and dictionaries. Lengths of multiple chains are summed.
    """
    if sequence is None:
        return None

    if isinstance(sequence, str):
        sequence_lines = [
            line.strip()
            for line in sequence.splitlines()
            if line.strip() and not line.lstrip().startswith(">")
        ]

        sequence = "".join(sequence_lines)
        sequence = re.sub(r"[^A-Za-z]", "", sequence)

        return len(sequence) if sequence else None

    if isinstance(sequence, dict):
        lengths = [
            sequence_length(value)
            for value in sequence.values()
        ]
    elif isinstance(sequence, (list, tuple, set)):
        lengths = [
            sequence_length(value)
            for value in sequence
        ]
    else:
        return sequence_length(str(sequence))

    lengths = [
        length
        for length in lengths
        if length is not None
    ]

    return sum(lengths) if lengths else None


def collect_simulation_information(systems):
    """
    Determine which datasets have simulations.

    For DOI datasets, also collect sequence lengths from systems.
    BMRB sequence lengths are not taken from systems.
    """
    simulation_identifiers = set()
    doi_lengths = defaultdict(set)

    for system in systems:
        paths = get_spin_relaxation_paths(system)

        if not paths:
            continue

        system_length = sequence_length(
            get_system_sequence(system)
        )

        for path in paths:
            identifier = experiment_identifier(path)

            if not identifier:
                continue

            simulation_identifiers.add(identifier)

            # DOI sequence lengths come from systems.
            if extract_bmrb_number(identifier) is None:
                if system_length is not None:
                    doi_lengths[identifier].add(system_length)

    resolved_doi_lengths = {}

    for identifier, lengths in doi_lengths.items():
        sorted_lengths = sorted(lengths)

        if len(sorted_lengths) > 1:
            LOGGER.warning(
                f"{identifier} is associated with "
                f"multiple sequence lengths: {sorted_lengths}. "
                f"Using the shortest length."
            )

        resolved_doi_lengths[identifier] = (
            sorted_lengths[0] if sorted_lengths else None
        )

    return simulation_identifiers, resolved_doi_lengths


# ---------------------------------------------------------------------
# BMRB file handling
# ---------------------------------------------------------------------

def find_bmrb_directories(root_directory):
    """
    Find top-level BMRBidXXXXX directories.
    """
    directories = {}

    for directory in root_directory.iterdir():
        if not directory.is_dir():
            continue

        bmrb_number = extract_bmrb_number(directory.name)

        if bmrb_number:
            directories[
                format_bmrb_id(bmrb_number)
            ] = directory

    return directories


def find_local_str_file(bmrb_directory):
    bmrb_number = extract_bmrb_number(
        bmrb_directory.name
    )

    preferred_files = [
        bmrb_directory / f"bmr{bmrb_number}_3.str",
        bmrb_directory / f"bmr{bmrb_number}.str",
    ]

    for candidate in preferred_files:
        if candidate.is_file():
            return candidate

    str_files = sorted(bmrb_directory.rglob("*.str"))

    return str_files[0] if str_files else None


def download_bmrb_str(bmrb_number, bmrb_directory):
    bmrb_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        bmrb_directory / f"bmr{bmrb_number}_3.str"
    )

    url = BMRB_URL.format(bmrb_id=bmrb_number)

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "spin-relaxation-table/1.0"
        },
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=REQUEST_TIMEOUT,
        ) as response:
            content = response.read()

        if not content.strip():
            LOGGER.warning(
                "Empty response for "
                f"BMRBid{bmrb_number}"
            )
            return None

        output_file.write_bytes(content)

        LOGGER.info("Downloaded BMRBid%s", bmrb_number)

        return output_file

    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
    ) as error:
        LOGGER.warning(
            "Could not download "
            f"BMRBid{bmrb_number}: {error}"
        )
        return None


def get_bmrb_str_file(
    bmrb_directory,
    download_missing=True,
):
    str_file = find_local_str_file(bmrb_directory)

    if str_file is not None:
        return str_file

    if not download_missing:
        return None

    bmrb_number = extract_bmrb_number(
        bmrb_directory.name
    )

    if bmrb_number is None:
        return None

    return download_bmrb_str(
        bmrb_number,
        bmrb_directory,
    )


# ---------------------------------------------------------------------
# Basic NMR-STAR parser
# ---------------------------------------------------------------------

def tokenize_star_file(str_file):
    """
    Tokenize the parts of an NMR-STAR file needed for this table.

    Handles:
      * quoted fields
      * comments
      * semicolon-delimited multiline fields
      * loop_ blocks
    """
    text = str_file.read_text(
        encoding="utf-8",
        errors="replace",
    )

    lines = text.splitlines()
    tokens = []
    line_index = 0

    while line_index < len(lines):
        line = lines[line_index]

        # Semicolon-delimited multiline field.
        if line.startswith(";"):
            value_lines = []

            if len(line) > 1:
                value_lines.append(line[1:])

            line_index += 1

            while line_index < len(lines):
                if lines[line_index].startswith(";"):
                    break

                value_lines.append(lines[line_index])
                line_index += 1

            tokens.append(
                "\n".join(value_lines).strip()
            )

            line_index += 1
            continue

        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            line_index += 1
            continue

        lexer = shlex.shlex(
            stripped,
            posix=True,
        )

        lexer.whitespace_split = True
        lexer.commenters = "#"

        try:
            tokens.extend(list(lexer))
        except ValueError:
            tokens.extend(stripped.split())

        line_index += 1

    return tokens


def clean_star_value(value):
    if value is None:
        return ""

    value = str(value).strip()

    if value in {"", ".", "?"}:
        return ""

    return " ".join(value.split())


def get_star_scalar(tokens, tag_name):
    """
    Get the value following a scalar NMR-STAR tag.
    """
    tag_name = tag_name.lower()

    for index, token in enumerate(tokens[:-1]):
        if token.lower() == tag_name:
            return clean_star_value(tokens[index + 1])

    return ""


def read_star_loops(tokens):
    """
    Yield each NMR-STAR loop as:

        tags, rows
    """
    index = 0

    while index < len(tokens):
        if tokens[index].lower() != "loop_":
            index += 1
            continue

        index += 1
        tags = []

        while (
            index < len(tokens)
            and tokens[index].startswith("_")
        ):
            tags.append(tokens[index])
            index += 1

        if not tags:
            continue

        values = []

        while index < len(tokens):
            token = tokens[index]
            token_lower = token.lower()

            if token_lower in {"stop_", "loop_", "save_"}:
                break

            if token_lower.startswith("save_"):
                break

            values.append(token)
            index += 1

        number_of_columns = len(tags)

        rows = []

        for start in range(
            0,
            len(values),
            number_of_columns,
        ):
            row = values[
                start:start + number_of_columns
            ]

            if len(row) == number_of_columns:
                rows.append(row)

        yield tags, rows

        if (
            index < len(tokens)
            and tokens[index].lower() == "stop_"
        ):
            index += 1


# ---------------------------------------------------------------------
# BMRB title and sequence extraction
# ---------------------------------------------------------------------

def extract_bmrb_metadata(str_file):
    """
    Extract the BMRB entry title and protein sequence length.

    Sequence lengths are calculated from _Entity_poly_seq loops.
    Residues are grouped by Entity_ID to avoid mixing different
    polymer entities.
    """
    tokens = tokenize_star_file(str_file)

    title = get_star_scalar(
        tokens,
        "_Entry.Title",
    )

    entity_residues = defaultdict(set)

    for tags, rows in read_star_loops(tokens):
        lower_tags = [
            tag.lower()
            for tag in tags
        ]

        if "_entity_poly_seq.num" not in lower_tags:
            continue

        residue_number_index = lower_tags.index(
            "_entity_poly_seq.num"
        )

        if "_entity_poly_seq.entity_id" in lower_tags:
            entity_id_index = lower_tags.index(
                "_entity_poly_seq.entity_id"
            )
        else:
            entity_id_index = None

        for row in rows:
            residue_number = clean_star_value(
                row[residue_number_index]
            )

            if not residue_number:
                continue

            if entity_id_index is None:
                entity_id = "1"
            else:
                entity_id = clean_star_value(
                    row[entity_id_index]
                ) or "1"

            entity_residues[entity_id].add(
                residue_number
            )

    entity_lengths = {
        entity_id: len(residue_numbers)
        for entity_id, residue_numbers
        in entity_residues.items()
    }

    total_sequence_length = (
        sum(entity_lengths.values())
        if entity_lengths
        else None
    )

    return {
        "title": title,
        "sequence_length": total_sequence_length,
        "entity_lengths": entity_lengths,
    }


# ---------------------------------------------------------------------
# DOI article titles
# ---------------------------------------------------------------------

def normalize_doi(identifier):
    doi = str(identifier).strip().strip("/")

    doi = re.sub(
        r"^https?://(?:dx\.)?doi\.org/",
        "",
        doi,
        flags=re.IGNORECASE,
    )

    return doi


def doi_candidates(doi):
    """
    Yield the DOI and shorter versions of it with trailing
    path segments removed.

    Dataset folders may have extra subfolders after the DOI,
    e.g. 10.1021/acs.jctc.5c00854/2. A DOI always contains at
    least one slash (prefix/suffix), so trimming stops there.
    """
    while doi.count("/") >= 1:
        yield doi
        doi = doi.rsplit("/", 1)[0]


def fetch_doi_title(doi):
    """
    Try to fetch the article title from Crossref.

    If the full identifier is not found, trailing subfolders are
    removed one at a time until a matching DOI is found.

    Returns an empty string if no title can be retrieved.
    """
    doi = normalize_doi(doi)

    if not doi:
        return ""

    last_error = None

    for candidate in doi_candidates(doi):
        encoded_doi = urllib.parse.quote(
            candidate,
            safe="",
        )

        url = CROSSREF_URL.format(doi=encoded_doi)

        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "spin-relaxation-table/1.0"
            },
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT,
            ) as response:
                result = json.load(response)

        except urllib.error.HTTPError as error:
            last_error = error

            # Not found: try a shorter DOI.
            if error.code == 404:
                continue

            break

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
        ) as error:
            last_error = error
            break

        titles = (
            result
            .get("message", {})
            .get("title", [])
        )

        if not titles:
            return ""

        return clean_star_value(titles[0])

    LOGGER.warning(
        "Could not retrieve title "
        f"for {doi}: {last_error}"
    )
    return ""


# ---------------------------------------------------------------------
# Build the table
# ---------------------------------------------------------------------

def build_spin_relaxation_table(
    systems,
    spin_relaxation_directory=None,
    download_missing_bmrb_files=True,
    fetch_doi_titles=True,
):
    spin_relaxation_directory = Path(
        spin_relaxation_directory or SPIN_RELAXATION_DIR
    )
    if not spin_relaxation_directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: "
            f"{spin_relaxation_directory}"
        )

    (
        simulation_identifiers,
        doi_sequence_lengths,
    ) = collect_simulation_information(systems)

    bmrb_directories = find_bmrb_directories(
        spin_relaxation_directory
    )

    # Include all local BMRB datasets and all datasets referenced
    # by systems. The latter also includes DOI datasets.
    all_identifiers = (
        set(bmrb_directories)
        | simulation_identifiers
    )

    rows = []

    for identifier in all_identifiers:
        simulation_available = (
            identifier in simulation_identifiers
        )

        bmrb_number = extract_bmrb_number(identifier)

        if bmrb_number is not None:
            identifier = format_bmrb_id(bmrb_number)

            bmrb_directory = bmrb_directories.get(
                identifier,
                spin_relaxation_directory / identifier,
            )

            str_file = get_bmrb_str_file(
                bmrb_directory,
                download_missing=(
                    download_missing_bmrb_files
                ),
            )

            title = ""
            length = None

            if str_file is not None:
                try:
                    metadata = extract_bmrb_metadata(
                        str_file
                    )

                    title = metadata["title"]
                    length = metadata["sequence_length"]

                    if len(metadata["entity_lengths"]) > 1:
                        LOGGER.info(
                            f"{identifier}: polymer entity "
                            f"lengths "
                            f"{metadata['entity_lengths']}; "
                            f"total = {length}"
                        )

                except Exception as error:
                    LOGGER.warning(
                        "Could not parse "
                        f"{str_file}: {error}"
                    )

        else:
            # DOI dataset
            length = doi_sequence_lengths.get(identifier)

            if fetch_doi_titles:
                title = fetch_doi_title(identifier)
                time.sleep(0.1)
            else:
                title = ""

        rows.append(
            {
                "BMRBid or DOI": identifier,
                "Title": title,
                "Simulation available": (
                    "Yes"
                    if simulation_available
                    else "No"
                ),
                "Sequence length": length,
            }
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "BMRBid or DOI",
            "Title",
            "Simulation available",
            "Sequence length",
        ],
    )

    # Allow integer values and missing values in the same column.
    df["Sequence length"] = pd.to_numeric(
        df["Sequence length"],
        errors="coerce",
    ).astype("Int64")

    # Yes = 0 and No = 1, so simulation systems come first.
    df["_simulation_order"] = (
        df["Simulation available"]
        .map({"Yes": 0, "No": 1})
    )

    df = (
        df.sort_values(
            by=[
                "_simulation_order",
                "Sequence length",
                "BMRBid or DOI",
            ],
            ascending=[
                True,
                True,
                True,
            ],
            na_position="last",
        )
        .drop(columns="_simulation_order")
        .reset_index(drop=True)
    )

    return df


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Data/spin_relaxation_systems.csv from the experiments."
    )
    add_common_arguments(parser, "spin_relaxation_systems.csv")
    parser.add_argument(
        "--experiments", type=Path, default=SPIN_RELAXATION_DIR,
        help="Spin-relaxation experiment folder "
             "(default: Data/Experiments/spin_relaxation in this repository)",
    )
    parser.add_argument(
        "--no-download", action="store_true",
        help="Do not fetch missing NMR-STAR files from BMRB; use what is on disk",
    )
    parser.add_argument(
        "--no-doi-titles", action="store_true",
        help="Do not query Crossref for the titles of the DOI datasets",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)
    systems = load_systems(args.simulations)

    table = build_spin_relaxation_table(
        systems=systems,
        spin_relaxation_directory=args.experiments.resolve(),
        download_missing_bmrb_files=not args.no_download,
        fetch_doi_titles=not args.no_doi_titles,
    )
    write_table(table, args.output)

    with_simulations = int((table["Simulation available"] == "Yes").sum())
    LOGGER.info(
        "Wrote %d datasets to %s (%d with simulations, %d without, "
        "%d with a known sequence length)",
        len(table), args.output, with_simulations,
        len(table) - with_simulations, int(table["Sequence length"].notna().sum()),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
