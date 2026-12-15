"""Small helpers for matching BMRB metadata to NMR-STAR experiments."""

import re
import shlex


SPIN_RELAXATION_LOOP_PREFIXES = {
    "T1": "Heteronucl_T1_experiment",
    "T2": "Heteronucl_T2_experiment",
    "hetNOE": "Heteronucl_NOE_experiment",
}


def _has_experiment_token(name, token):
    """Return whether an experiment name contains a standalone token."""

    return re.search(rf"(?<![A-Z0-9]){token}(?![A-Z0-9])", name.upper()) is not None


def _relaxation_types_from_experiment_name(name):
    """Conservatively classify a relaxation experiment name."""

    name = str(name).upper()
    relaxation_types = set()

    if _has_experiment_token(name, "T1") or _has_experiment_token(name, "R1"):
        relaxation_types.add("T1")
    if _has_experiment_token(name, "T2") or _has_experiment_token(name, "R2"):
        relaxation_types.add("T2")

    # NOESY is a different experiment from the steady-state heteronuclear NOE
    # measurement stored by this databank. A bare "NOE" is also too ambiguous
    # to use as a legacy metadata fallback.
    compact_name = re.sub(r"[^A-Z0-9]", "", name)
    heteronuclear_noe_markers = (
        "HETNOE",
        "HETERONOE",
        "HETERONUCLEARNOE",
        "HSQCNOE",
        "15NNOE",
        "NOE15N",
        "1H15NNOE",
        "15N1HNOE",
    )
    if "NOESY" not in compact_name and any(
        marker in compact_name for marker in heteronuclear_noe_markers
    ):
        relaxation_types.add("hetNOE")

    return relaxation_types


def is_experiment_name_compatible(data_type, name):
    """Reject names that clearly contradict a STAR relaxation reference."""

    compact_name = re.sub(r"[^A-Z0-9]", "", str(name).upper())
    if "NOESY" in compact_name:
        return False

    named_types = _relaxation_types_from_experiment_name(name)
    return not named_types or data_type in named_types


def _experiment_ids_from_star_loop(star_lines, loop_prefix):
    """Return experiment IDs from one type of NMR-STAR experiment loop."""

    experiment_id_tag = f"_{loop_prefix}.Experiment_ID"
    experiment_ids = []

    for line_number, line in enumerate(star_lines):
        if line.strip() != "loop_":
            continue

        tags = []
        data_line_number = line_number + 1
        while data_line_number < len(star_lines):
            stripped = star_lines[data_line_number].strip()
            if not stripped:
                data_line_number += 1
                continue
            if not stripped.startswith("_"):
                break
            tags.append(stripped.split()[0])
            data_line_number += 1

        if experiment_id_tag not in tags:
            continue

        experiment_id_column = tags.index(experiment_id_tag)
        while data_line_number < len(star_lines):
            stripped = star_lines[data_line_number].strip()
            if stripped == "stop_" or stripped.startswith("save_"):
                break
            if stripped and not stripped.startswith("#"):
                values = shlex.split(stripped)
                if len(values) > experiment_id_column:
                    experiment_id = values[experiment_id_column]
                    if (
                        experiment_id not in (".", "?")
                        and experiment_id not in experiment_ids
                    ):
                        experiment_ids.append(str(experiment_id))
            data_line_number += 1

    return experiment_ids


def _spin_relaxation_ids_from_experiment_list(star_lines):
    """Use the global experiment list when relaxation loops omit their IDs."""

    experiment_ids = {"T1": [], "T2": [], "hetNOE": []}

    for line_number, line in enumerate(star_lines):
        if line.strip() != "loop_":
            continue

        tags = []
        data_line_number = line_number + 1
        while data_line_number < len(star_lines):
            stripped = star_lines[data_line_number].strip()
            if not stripped:
                data_line_number += 1
                continue
            if not stripped.startswith("_"):
                break
            tags.append(stripped.split()[0])
            data_line_number += 1

        if "_Experiment.ID" not in tags or "_Experiment.Name" not in tags:
            continue

        id_column = tags.index("_Experiment.ID")
        name_column = tags.index("_Experiment.Name")
        while data_line_number < len(star_lines):
            stripped = star_lines[data_line_number].strip()
            if stripped == "stop_" or stripped.startswith("save_"):
                break
            if stripped and not stripped.startswith("#"):
                values = shlex.split(stripped)
                if len(values) > max(id_column, name_column):
                    experiment_id = values[id_column]
                    name = values[name_column]
                    for data_type in _relaxation_types_from_experiment_name(name):
                        if experiment_id not in experiment_ids[data_type]:
                            experiment_ids[data_type].append(experiment_id)
            data_line_number += 1

        return experiment_ids

    return experiment_ids


def spin_relaxation_types_explicitly_marked_15n(star_data):
    """Return relaxation types whose global STAR experiment name says 15N."""

    star_lines = star_data.splitlines()
    experiment_types = set()

    for line_number, line in enumerate(star_lines):
        if line.strip() != "loop_":
            continue

        tags = []
        data_line_number = line_number + 1
        while data_line_number < len(star_lines):
            stripped = star_lines[data_line_number].strip()
            if not stripped:
                data_line_number += 1
                continue
            if not stripped.startswith("_"):
                break
            tags.append(stripped.split()[0])
            data_line_number += 1

        if "_Experiment.Name" not in tags:
            continue

        name_column = tags.index("_Experiment.Name")
        while data_line_number < len(star_lines):
            stripped = star_lines[data_line_number].strip()
            if stripped == "stop_" or stripped.startswith("save_"):
                break
            if stripped and not stripped.startswith("#"):
                values = shlex.split(stripped)
                if len(values) > name_column:
                    name = values[name_column]
                    compact_name = re.sub(r"[^A-Z0-9]", "", name.upper())
                    if "15N" in compact_name:
                        experiment_types.update(
                            _relaxation_types_from_experiment_name(name)
                        )
            data_line_number += 1

        return experiment_types

    return experiment_types


def is_backbone_15n_measurement(
    atom_type,
    isotope,
    atom_id=None,
    allow_missing=False,
):
    """Return whether atom annotations identify a backbone 15N measurement."""

    missing_values = (".", "?")
    if atom_id is not None and atom_id not in ("N", *missing_values):
        return False
    if atom_type == "N" and isotope in ("15", *missing_values):
        return True
    if isotope == "15" and atom_type in ("N", *missing_values):
        return True
    if atom_type in missing_values and isotope in missing_values:
        return allow_missing
    return False


def extract_spin_relaxation_experiment_ids_from_star(star_file_path):
    """Read the experiment IDs referenced by relaxation data in NMR-STAR."""

    with open(star_file_path, encoding="utf-8") as star_file:
        star_lines = star_file.readlines()

    experiment_ids = {
        data_type: _experiment_ids_from_star_loop(star_lines, loop_prefix)
        for data_type, loop_prefix in SPIN_RELAXATION_LOOP_PREFIXES.items()
    }

    fallback_ids = _spin_relaxation_ids_from_experiment_list(star_lines)
    for data_type, referenced_ids in experiment_ids.items():
        if not referenced_ids:
            experiment_ids[data_type] = fallback_ids[data_type]

    return experiment_ids


def match_spin_relaxation_experiments(bmrb_experiments, experiment_ids):
    """Match BMRB API experiment records to IDs referenced by NMR-STAR."""

    experiments_by_id = {
        str(experiment.get("Experiment_ID")): experiment
        for experiment in bmrb_experiments
    }

    return {
        data_type: [
            experiments_by_id[experiment_id]
            for experiment_id in referenced_ids
            if experiment_id in experiments_by_id
            and is_experiment_name_compatible(
                data_type,
                experiments_by_id[experiment_id].get("Name", ""),
            )
        ]
        for data_type, referenced_ids in experiment_ids.items()
    }


def extract_entity_sequences_from_star(star_data):
    """Extract inline and semicolon-delimited entity sequences from NMR-STAR."""

    lines = star_data.splitlines()
    sequence_tag = "_Entity.Polymer_seq_one_letter_code"
    sequences = []

    for line_number, line in enumerate(lines):
        parts = line.strip().split(maxsplit=1)
        if not parts or parts[0] != sequence_tag:
            continue

        if len(parts) == 2:
            raw_sequence = parts[1]
        else:
            value_line_number = line_number + 1
            while value_line_number < len(lines) and not lines[value_line_number].strip():
                value_line_number += 1

            if value_line_number >= len(lines):
                continue

            if lines[value_line_number].strip() == ";":
                value_line_number += 1
                sequence_lines = []
                while (
                    value_line_number < len(lines)
                    and lines[value_line_number].strip() != ";"
                ):
                    sequence_lines.append(lines[value_line_number])
                    value_line_number += 1
                raw_sequence = "".join(sequence_lines)
            else:
                raw_sequence = lines[value_line_number].strip()

        sequence = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", raw_sequence.upper())
        if len(sequence) > 5:
            sequences.append(sequence)

    return sequences
