#!/usr/bin/env python3
"""Rebuild the CSV tables in ``Data`` in dependency order.

Three scripts write the tables, and one depends on another:

* ``create_quality_table.py``  -> ``Data/quality_table.csv``
* ``create_uniprot_table.py``  -> ``Data/uniprot_systems.csv``
  (reads the quality table, so it must run after it)
* ``create_spin_relaxation_table.py`` -> ``Data/spin_relaxation_systems.csv``
  (independent of the other two)

The first two are offline and read only the simulation tree, so they run by
default. The third queries BMRB and Crossref and writes missing NMR-STAR files
into ``Data/Experiments``; it runs only with ``--with-experiments``, so a
routine table refresh never touches the network or the experiment tree.

Examples
--------
Refresh the tables the manuscript's numbers come from::

    python3 create_tables.py

Refresh everything, including the experiment inventory::

    python3 create_tables.py --with-experiments
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

if __package__:
    from .databank_tables import configure_logging
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from databank_tables import configure_logging  # noqa: E402

LOGGER = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent


def run(script: str, extra, python: str, dry_run: bool) -> int:
    command = [python, str(HERE / script), *extra]
    printable = " ".join(command)
    if dry_run:
        print(f"[dry run] {printable}")
        return 0
    LOGGER.info("Running %s", script)
    completed = subprocess.run(command)
    if completed.returncode != 0:
        LOGGER.error("%s failed with exit code %d", script, completed.returncode)
    return completed.returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulations", type=Path, default=None,
                        help="Simulation tree to read (passed to each script)")
    parser.add_argument("--gmx", default=None,
                        help="GROMACS executable for uncached water models")
    parser.add_argument("--with-experiments", action="store_true",
                        help="Also rebuild spin_relaxation_systems.csv, which "
                             "queries BMRB and Crossref and may write into "
                             "Data/Experiments")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the commands instead of running them")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    configure_logging(args.verbose)
    shared = []
    if args.simulations is not None:
        shared += ["--simulations", str(args.simulations)]

    quality_options = list(shared)
    if args.gmx:
        quality_options += ["--gmx", args.gmx]

    steps = [
        ("create_quality_table.py", quality_options),
        ("create_uniprot_table.py", shared),
    ]
    if args.with_experiments:
        steps.append(("create_spin_relaxation_table.py", shared))

    for script, options in steps:
        code = run(script, options, sys.executable, args.dry_run)
        if code != 0:
            LOGGER.error("Stopping; later tables would be built on stale input.")
            return code

    if not args.dry_run:
        LOGGER.info("All tables rebuilt.")
        if not args.with_experiments:
            LOGGER.info("spin_relaxation_systems.csv was not touched; "
                        "use --with-experiments to rebuild it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
