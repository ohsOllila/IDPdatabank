from fairmd.idp.protein_functions import *
from fairmd.idp import NMLDB_EXP_PATH


#get_data_from_BMRB('50115')

import argparse
import os

import yaml


def import_spin_relaxation(bmrb_id):
    """Fetch spin-relaxation data, metadata, and sequence for one BMRB entry."""

    star_file = download_NMR_star_file(bmrb_id)
    experiment_ids = extract_spin_relaxation_experiment_ids_from_star(star_file)
    measured_types = get_spin_relaxations_from_BMRB(bmrb_id)
    get_spin_relaxation_conditions_from_BMRB(
        bmrb_id,
        experiment_ids,
        measured_types,
    )
    extract_fasta_from_bmrb(bmrb_id, "spin_relaxation")
    print("Spin relaxations fetched")


def import_chemical_shifts(bmrb_id):
    """Fetch chemical-shift data, metadata, and sequence for one BMRB entry."""

    extract_fasta_from_bmrb(bmrb_id, "chemical_shift")
    star_file = download_NMR_star_file(bmrb_id)
    exp_data_path = os.path.join(
        NMLDB_EXP_PATH,
        "chemical_shift",
        "BMRBid" + bmrb_id,
    )
    print("Analysing " + star_file)
    exp_data = parse_star_file(star_file)
    chemical_shift_file = os.path.join(exp_data_path, "chemical_shifts.yaml")
    with open(chemical_shift_file, "w") as output_file:
        yaml.dump(
            exp_data,
            output_file,
            sort_keys=False,
            default_flow_style=False,
            indent=4,
        )

    experiment_names = extract_chemical_shift_experiment_name_from_star(star_file)
    if not experiment_names:
        raise ValueError(f"No chemical-shift experiment found for BMRB {bmrb_id}")
    get_chemical_shift_conditions_from_BMRB(bmrb_id, experiment_names[0])
    print("Chemical shifts fetched")


def main():
    parser = argparse.ArgumentParser(description="Process -BMRB argument.")
    
    # Add a -BMRB argument that expects a string value
    parser.add_argument('-BMRB', type=str, help='Specify the BMRB identifier or file.')
    parser.add_argument(
        "--experiment-type",
        choices=("spin_relaxation", "chemical_shift", "both"),
        default="both",
        help="Select which experimental data to fetch (default: both).",
    )

    args = parser.parse_args()

    if args.BMRB:
        print(f"Received BMRB input: {args.BMRB}")
        if args.experiment_type in ("spin_relaxation", "both"):
            import_spin_relaxation(args.BMRB)
        if args.experiment_type in ("chemical_shift", "both"):
            import_chemical_shifts(args.BMRB)
    else:
        print("No BMRB input provided.")

if __name__ == "__main__":
    main()
