"""
Fetch a SAXS entry from SASBDB and store it in the IDP databank.

Given a SASBDB ID (e.g. SASDQJ7), this script creates
``Data/Experiments/saxs/<SASBDB_ID>/`` containing:

* ``<SASBDB_ID>.dat``   -- the original scattering intensity file from SASBDB
* ``saxs.dat``          -- copy of the intensity file under the generic name
* ``fasta.yaml``        -- protein sequence(s) of the sample
* ``saxs_metadata.yaml``-- sample components and conditions

Usage:
    python create_saxs_data_file.py -SASBDB SASDQJ7
"""

import argparse
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml

SASBDB_API_URL = "https://www.sasbdb.org/rest-api/entry/summary/{code}/"

# Map common buffer abbreviations to the component names used by
# buffer_molecule_data.py / BufferManager.
BUFFER_NAME_MAP = {
    "nacl": "sodium chloride",
    "kcl": "potassium chloride",
    "mgcl2": "magnesium chloride",
    "cacl2": "calcium chloride",
    "nan3": "sodium azide",
    "sodium phosphate": "sodium phosphate",
    "potassium phosphate": "potassium phosphate",
    "tris": "TRIS",
    "tris-hcl": "Tris-HCl",
    "hepes": "HEPES",
}

# value + unit + molecule name, e.g. "10 mM HEPES" or "5 % v/v glycerol"
BUFFER_COMPONENT_RE = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>mM|uM|µM|nM|M|mg/ml|%(?:\s*[wv]/[wv])?)\s+"
    r"(?P<name>[^,;]+)",
    re.IGNORECASE,
)


def fetch_sasbdb_entry(code: str) -> Dict[str, Any]:
    """Download the summary JSON of a SASBDB entry."""
    response = requests.get(SASBDB_API_URL.format(code=code), timeout=60)
    response.raise_for_status()
    return response.json()


def download_file(url: str, destination: Path) -> None:
    """Download a file from SASBDB to the given destination."""
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    destination.write_bytes(response.content)


def format_number(value: float) -> str:
    """Format a number as string without a trailing '.0'."""
    return str(int(value)) if float(value) == int(value) else str(value)


def normalize_component_name(name: str) -> str:
    """Map buffer component abbreviations to databank component names."""
    return BUFFER_NAME_MAP.get(name.strip().lower(), name.strip())


def parse_buffer_components(buffer_description: str) -> List[Dict[str, Any]]:
    """
    Parse a SASBDB buffer description such as '10 mM HEPES, 50 mM NaCl'
    into Sample_component entries.
    """
    components = []
    segments = re.split(r"[,;]|\band\b", buffer_description)
    matches = [BUFFER_COMPONENT_RE.search(segment) for segment in segments]
    for match in matches:
        if match is None:
            continue
        name = match.group("name").strip()
        # Skip pH specifications that may appear in the buffer string
        if name.lower().startswith("ph"):
            continue
        unit = match.group("unit")
        if unit.startswith("%"):
            unit = re.sub(r"%\s*", "% ", unit)
        components.append(
            {
                "Concentration_val": match.group("value"),
                "Concentration_val_units": unit,
                "Isotopic_labeling": "natural abundance",
                "Mol_common_name": normalize_component_name(name),
                "Type": None,
            }
        )
    return components


def build_metadata(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Build the saxs_metadata.yaml content from a SASBDB entry."""
    experiment = entry.get("experiment", {}) or {}
    sample = experiment.get("sample", {}) or {}
    buffer_info = sample.get("buffer", {}) or {}

    sample_components: List[Dict[str, Any]] = []

    # Protein (or other macromolecule) components
    concentration = experiment.get("concentration_max")
    if concentration is None:
        concentration = experiment.get("concentration_min")
    concentration_unit = experiment.get("concentration_unit") or "mg/ml"
    for molecule in sample.get("molecule", []) or []:
        name = molecule.get("long_name") or molecule.get("short_name")
        component = {
            "Concentration_val": (
                format_number(concentration) if concentration is not None else None
            ),
            "Concentration_val_units": concentration_unit,
            "Mol_common_name": name,
            "Type": None,
        }
        sample_components.append(component)

    # Buffer components parsed from the free-text buffer description
    buffer_name = buffer_info.get("name") or ""
    sample_components.extend(parse_buffer_components(buffer_name))

    conditions: Dict[str, Any] = {}
    ph = buffer_info.get("ph")
    if ph is not None:
        conditions["ph"] = format_number(ph)
    cell_temperature = experiment.get("cell_temperature")
    if cell_temperature is not None:
        # SASBDB reports the cell temperature in Celsius; store Kelvin
        conditions["temperature"] = str(round(float(cell_temperature) + 273.15))

    return {
        "Sample_component": sample_components,
        "Sample_condition_variable": conditions,
    }


def extract_sequences(entry: Dict[str, Any]) -> List[str]:
    """Extract the molecule sequences of a SASBDB entry."""
    sample = (entry.get("experiment", {}) or {}).get("sample", {}) or {}
    sequences = []
    for molecule in sample.get("molecule", []) or []:
        sequence = molecule.get("sequence")
        if sequence:
            sequences.append(sequence)
    return sequences


def create_saxs_experiment(code: str, output_dir: Optional[str] = None) -> Path:
    """
    Fetch a SASBDB entry and write the experiment folder.

    Args:
        code: SASBDB ID, e.g. 'SASDQJ7'
        output_dir: Optional override of the experiment folder location.
            By default Data/Experiments/saxs/<code> in the repository.

    Returns:
        Path of the created experiment folder.
    """
    code = code.strip().upper()
    entry = fetch_sasbdb_entry(code)

    if output_dir is None:
        repo_root = Path(__file__).resolve().parents[2]
        experiment_path = repo_root / "Data" / "Experiments" / "saxs" / code
    else:
        experiment_path = Path(output_dir)
    experiment_path.mkdir(parents=True, exist_ok=True)

    # Scattering intensities: original file name and generic saxs.dat
    intensities_url = entry.get("intensities_data")
    if not intensities_url:
        raise ValueError(f"No intensities data available for SASBDB entry {code}")
    dat_file = experiment_path / f"{code}.dat"
    download_file(intensities_url, dat_file)
    shutil.copyfile(dat_file, experiment_path / "saxs.dat")
    print(f"Scattering data written to {dat_file} and saxs.dat")

    # Sequence(s)
    sequences = extract_sequences(entry)
    if not sequences:
        print(f"Warning: no sequence found for SASBDB entry {code}")
    fasta_file = experiment_path / "fasta.yaml"
    with open(fasta_file, "w") as file:
        yaml.dump({"sequence": sequences}, file, default_flow_style=False, indent=4)
    print(f"Sequence written to {fasta_file}")

    # Sample components and conditions
    metadata = build_metadata(entry)
    metadata_file = experiment_path / "saxs_metadata.yaml"
    with open(metadata_file, "w") as file:
        yaml.dump(metadata, file, default_flow_style=False, indent=4)
    print(f"Metadata written to {metadata_file}")

    return experiment_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch a SAXS entry from SASBDB and store it in the databank."
    )
    parser.add_argument(
        "-SASBDB",
        type=str,
        required=True,
        help="SASBDB identifier, e.g. SASDQJ7",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Optional output folder (default: Data/Experiments/saxs/<SASBDB_ID>)",
    )
    args = parser.parse_args()

    print(f"Received SASBDB input: {args.SASBDB}")
    try:
        experiment_path = create_saxs_experiment(args.SASBDB, args.outdir)
        print(f"SAXS experiment data created in {experiment_path}")
    except Exception as e:
        print(e)
        print("SAXS data fetching failed")


if __name__ == "__main__":
    main()
