"""Shared plumbing for the scripts that build the CSV tables in ``Data``.

``create_quality_table.py``, ``create_uniprot_table.py`` and
``create_spin_relaxation_table.py`` each turn one view of the databank into a
CSV under ``Data``. The parts they have in common live here so the three stay
consistent:

* output paths anchored to this file rather than to the working directory, so
  a script writes to the right place whatever directory it is started from;
* loading the simulation entries through
  :func:`fairmd.idp.core.initialize_databank`;
* the ``--simulations`` / ``--output`` option pair and the logging setup.

The table logic itself stays in the individual scripts: they read different
inputs, need different external resources, and are refreshed at different
times.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

# Scripts/AnalyzeDatabank/ -> repository root -> Data
DATA_DIR = Path(__file__).resolve().parents[2] / "Data"
REPO_ROOT = DATA_DIR.parent

LOGGER = logging.getLogger(__name__)


def default_output(filename: str) -> Path:
    """Path of a table in the ``Data`` folder of this repository."""
    return DATA_DIR / filename


def add_common_arguments(parser: argparse.ArgumentParser,
                         output_filename: str) -> argparse.ArgumentParser:
    """Add the ``--simulations`` / ``--output`` pair shared by the scripts."""
    parser.add_argument(
        "--simulations", type=Path, default=None,
        help="Simulation tree containing README.yaml files "
             "(default: the Data/Simulations folder of this repository)",
    )
    parser.add_argument(
        "--output", type=Path, default=default_output(output_filename),
        help=f"Output CSV file (default: Data/{output_filename} in this repository)",
    )
    return parser


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def load_systems(simulations: Path | None = None):
    """Return the databank entries, optionally from a different tree.

    ``fairmd.idp`` reads its paths from the environment at import time, so an
    alternative tree has to be exported before the package is imported.
    """
    os.environ.setdefault("NMLDB_ROOT_PATH", str(REPO_ROOT))
    if simulations is not None:
        os.environ["NMLDB_SIMU_PATH"] = str(Path(simulations).resolve())
    from fairmd.idp.core import initialize_databank

    return initialize_databank()


def simulations_root() -> Path:
    """Folder the entry ``path`` fields are relative to."""
    from fairmd.idp import NMLDB_SIMU_PATH

    return Path(NMLDB_SIMU_PATH).resolve()


def simulation_folder(system) -> Path:
    """Absolute folder of one databank entry."""
    return simulations_root() / system["path"]


def write_table(frame, output: Path, **to_csv_kwargs) -> Path:
    """Write a table, creating the folder if necessary."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, **to_csv_kwargs)
    return output
