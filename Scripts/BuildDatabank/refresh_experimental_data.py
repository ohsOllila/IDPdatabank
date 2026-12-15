"""Refresh BMRB spin-relaxation experiments already listed in the databank."""

import argparse
import csv
from pathlib import Path

from fairmd.idp import NMLDB_ROOT_PATH

from create_experimental_data_file import import_spin_relaxation


DEFAULT_INVENTORY = Path(NMLDB_ROOT_PATH) / "Data" / "spin_relaxation_systems.csv"


def read_bmrb_ids(inventory_path):
    """Read BMRB IDs from the existing spin-relaxation inventory."""

    with open(inventory_path, newline="", encoding="utf-8") as inventory_file:
        rows = csv.DictReader(inventory_file)
        identifiers = [row["BMRBid or DOI"] for row in rows]

    return [
        identifier.removeprefix("BMRBid")
        for identifier in identifiers
        if identifier.startswith("BMRBid")
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Refresh spin-relaxation data for BMRB experiments."
    )
    parser.add_argument(
        "bmrb_ids",
        nargs="*",
        help="BMRB IDs to refresh. By default, read all IDs from the inventory.",
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=DEFAULT_INVENTORY,
        help=f"Experiment inventory (default: {DEFAULT_INVENTORY}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected BMRB IDs without downloading or writing data.",
    )
    args = parser.parse_args()

    bmrb_ids = args.bmrb_ids or read_bmrb_ids(args.inventory)
    if args.dry_run:
        print("BMRB IDs that would be refreshed:")
        print("\n".join(bmrb_ids))
        return 0

    failed = []
    for bmrb_id in bmrb_ids:
        print(f"\n--- Processing BMRB {bmrb_id} ---")
        try:
            import_spin_relaxation(bmrb_id)
        except Exception as error:
            failed.append((bmrb_id, str(error)))
            print(f"Failed BMRB {bmrb_id}: {error}")

    if failed:
        print("\nFailed BMRB entries:")
        for bmrb_id, error in failed:
            print(f"{bmrb_id}: {error}")
        return 1

    print(f"\nSuccessfully refreshed {len(bmrb_ids)} BMRB entries.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
