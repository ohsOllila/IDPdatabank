#!/usr/bin/env python3
"""Create the reduced-chi-squared quality table from existing analysis results."""

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd
import yaml

from fairmd.idp import NMLDB_SIMU_PATH

if __package__:
    from .water_model import get_water_model
else:
    from water_model import get_water_model

LOGGER = logging.getLogger(__name__)

# Data folder of this repository (Scripts/AnalyzeDatabank/ -> repo root -> Data).
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "Data" / "quality_table.csv"

# Curated folding classes are stored in each simulation's README.yaml
# (see Scripts/BuildDatabank/add_protein_class.py).
CURATED_CLASS_FIELD = "PROTEIN_CLASS"
CURATED_CLASSES = {"folded", "partially_folded", "unfolded"}

COLUMNS = [
    "System", "ID", "Force field", "Protein_class",
    "Spin_relaxation_quality", "Chemical_shift_quality", "SAXS_quality",
]


def load_optional_yaml(path: Path):
    """Missing analysis files represent unavailable quality scores."""
    try:
        with path.open() as stream:
            data = yaml.safe_load(stream)
    except FileNotFoundError:
        return None
    if data is None:
        LOGGER.warning("Empty analysis file: %s", path)
    return data


def cache_water_model(readme: Path, system: dict, gmx: str) -> None:
    """Detect water only when the persisted field is absent (null means no water)."""
    if "water_model" not in system:
        tpr = readme.parent / system["TPR"][0][0]
        if not tpr.is_file():
            raise FileNotFoundError(f"Cannot identify water model: {tpr}")
        model = get_water_model(str(tpr), gmx=gmx)
        # Append just the new field, preserving existing YAML formatting and comments.
        original = readme.read_text()
        separator = "" if original.endswith("\n") else "\n"
        with readme.open("a") as stream:
            stream.write(separator + yaml.safe_dump({"water_model": model}, sort_keys=False))
        system["water_model"] = model
    model = system["water_model"]
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError(f"Invalid water_model in {readme}: {model!r}")
    if model is None or model.startswith("unknown"):
        LOGGER.warning("Water model for %s: %s", readme, model)


def protein_class(system: dict, folder: Path, relative_path: str) -> str | None:
    path = folder / "stable_contacts.json"
    try:
        with path.open() as stream:
            results = json.load(stream)
        stable = results[str(system.get("ID", relative_path))]["frac_residues_stable"]
    except FileNotFoundError:
        return None
    except KeyError as error:
        LOGGER.warning("Classification unavailable in %s: missing %s", path, error)
        return None
    # As in the notebook, curated labels also require stable-contact data.
    curated = system.get(CURATED_CLASS_FIELD)
    if curated in CURATED_CLASSES:
        return f"{curated}_curated"
    if curated is not None:
        LOGGER.warning("Unknown %s %r for simulation %s", CURATED_CLASS_FIELD, curated, system.get("ID"))
    if stable >= 0.8:
        return "folded"
    if stable <= 0.3:
        return "unfolded"
    return "partially_folded"


def quality_row(system: dict, folder: Path, relative_path: str) -> dict:
    model = system["water_model"]
    if not isinstance(system["FF"], str):
        LOGGER.warning("Force field is not a string for simulation %s: %r", system["ID"], system["FF"])
        model = None
    row = {
        "System": system["SYSTEM"],
        "ID": system["ID"],
        "Force field": f'{system["FF"]} ({model or "unknown"})',
        "Protein_class": protein_class(system, folder, relative_path),
    }
    spin = load_optional_yaml(folder / "spin_relaxation_chi2.yaml")
    if spin is not None:
        row["Spin_relaxation_quality"] = sum(spin["reduced"][key] for key in ("R1", "R2", "hetNOE")) / 3

    shift_path = folder / "chemical_shift_chi2.yaml"
    shift = load_optional_yaml(shift_path)
    if shift is not None:
        try:
            values = [
                shift["reduced"][key] for key in ("C", "CA", "CB", "H", "N")
                if key in shift["reduced"] and shift["reduced"][key] is not None
            ]
            if values:
                row["Chemical_shift_quality"] = sum(values) / len(values)
        except (TypeError, KeyError) as error:
            LOGGER.warning("Chemical-shift quality unavailable in %s: %s", shift_path, error)

    saxs_path = folder / "SAXS_quality.yaml"
    saxs = load_optional_yaml(saxs_path)
    if saxs is not None:
        try:
            values = [
                entry["SAXS_chi2_bift"] for entry in saxs
                if isinstance(entry, dict) and "SAXS_chi2_bift" in entry
            ]
            if values:
                row["SAXS_quality"] = sum(values) / len(values)
        except (TypeError, KeyError) as error:
            LOGGER.warning("SAXS quality unavailable in %s: %s", saxs_path, error)

    return row


def create_quality_table(simulations: Path, output: Path, gmx: str = "gmx") -> pd.DataFrame:
    if not simulations.is_dir():
        raise NotADirectoryError(simulations)
    rows = []
    for subdir, _, files in os.walk(simulations):
        if "README.yaml" not in files:
            continue
        folder = Path(subdir)
        readme = folder / "README.yaml"
        with readme.open() as stream:
            system = yaml.safe_load(stream)
        cache_water_model(readme, system, gmx)
        rows.append(quality_row(system, folder, str(folder.relative_to(simulations))))
    if not rows:
        raise ValueError(f"No simulation README.yaml files found in {simulations}")
    table = pd.DataFrame(rows, columns=COLUMNS).sort_values("Spin_relaxation_quality").reset_index(drop=True)
    table.to_csv(output, index=False, float_format="%.2f")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=Path, default=Path(NMLDB_SIMU_PATH),
                        help="Simulation tree containing README.yaml files (default: databank simulation path)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output CSV file (default: Data/quality_table.csv in this repository)")
    parser.add_argument("--gmx", default="gmx", help="GROMACS executable, used only for uncached water models")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    table = create_quality_table(args.simulations, args.output, args.gmx)
    LOGGER.info("Wrote %d simulations to %s", len(table), args.output)


if __name__ == "__main__":
    main()
