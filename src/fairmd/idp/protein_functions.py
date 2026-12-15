import os
import subprocess
import numpy as np
import pandas as pd
import MDAnalysis as mda
import mdtraj
from MDAnalysis.analysis import distances
from scipy import optimize
import requests
from pathlib import Path
import yaml
import requests
import re
import maicos
from typing import List, Dict, Optional
from collections import defaultdict
import matplotlib.pyplot as plt
import math
import json

import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap


import glob

import matplotlib.image as mpimg


from fairmd.idp import NMLDB_SIMU_PATH, NMLDB_EXP_PATH, NMLDB_ROOT_PATH
from fairmd.idp.bmrb_metadata import (
    extract_entity_sequences_from_star,
    extract_spin_relaxation_experiment_ids_from_star,
    is_backbone_15n_measurement,
    match_spin_relaxation_experiments,
    spin_relaxation_types_explicitly_marked_15n,
)


def calculate_contact_probabilities(gro_file, xtc_file, cutoff):
    u = mda.Universe(gro_file, xtc_file)
    CAatoms = u.select_atoms("name CA")
    num_residues = len(CAatoms)

    within_cutoff_count = np.zeros((num_residues, num_residues))
    num_frames = 0

    for ts in u.trajectory:
        distances_array = distances.distance_array(CAatoms.positions, CAatoms.positions)
        within_cutoff_count += distances_array <= cutoff
        num_frames += 1

    probabilities = within_cutoff_count / num_frames

    df = pd.DataFrame(probabilities)
    df.columns = [f"{i+1}" for i in range(num_residues)]
    df.index = [f"{i+1}" for i in range(num_residues)]

    csv_filename = f"CA_prob_within_{cutoff}A.csv"
    df.to_csv(csv_filename)
    #print(f"Saved {csv_filename} in current directory.")

    return df


# Function to create and save contact map plot
def create_contact_map_plot(probabilities_df, output_file):
    color_map = plt.imshow(
        probabilities_df.values, cmap="jet", vmin=0, vmax=1, origin="lower"
    )

    cbar = plt.colorbar(color_map)
    cbar.ax.tick_params(labelsize=16)
    cbar.set_label(
        "Probability of contact (≤ 15.0 Å)", rotation=270, labelpad=25, fontsize=18
    )

    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.xlabel("Residue", fontsize=16)
    plt.ylabel("Residue", fontsize=16)

    plt.tight_layout()
    plt.savefig(output_file, dpi=600)
    plt.close()

    print(f"Contact map saved as {output_file}.")


def calculate_distances(gro_file, xtc_file, csv_file=None, stride=1):
    """Mean CA-CA distance map, averaged over the trajectory.

    :param gro_file: structure file
    :param xtc_file: trajectory file
    :param csv_file: if given, the map is written there (0.001 A precision,
        which is far below the statistical uncertainty of the mean).  Earlier
        versions wrote a fixed ``CA_avg_distances.csv`` into the *current
        working directory*, so every system overwrote the previous one; pass an
        absolute path inside the simulation folder instead.
    :param stride: use every ``stride``-th frame (default: every frame)

    :return: DataFrame of mean distances in A, residues numbered from 1
    """
    u = mda.Universe(gro_file, xtc_file)
    CAatoms = u.select_atoms("name CA")

    num_residues = len(CAatoms)
    sum_distances = np.zeros((num_residues, num_residues))
    num_frames = 0

    # Iterate through all frames
    for ts in u.trajectory[::stride]:
        distances_array = distances.distance_array(CAatoms.positions, CAatoms.positions)
        sum_distances += distances_array
        num_frames += 1

    if num_frames == 0:
        raise ValueError(f"No frames read from {xtc_file}")

    # Calculate average distances
    avg_distances = sum_distances / num_frames

    # Create a DataFrame from the average distances
    df = pd.DataFrame(avg_distances)

    # Add column and index names
    df.columns = [f"{i+1}" for i in range(num_residues)]
    df.index = [f"{i+1}" for i in range(num_residues)]
    df.attrs["frames_used"] = num_frames

    if csv_file is not None:
        df.to_csv(csv_file, float_format="%.3f")
        print(f"Saved {csv_file} ({num_frames} frames)")

    return df


# Function to create and save contact map plot
def create_distance_map_plot(probabilities_df, output_file):
    #    vmin = np.floor(np.min(values.probabilities_df) / 10) * 10
    #    vmax = np.ceil(np.max(values.probabilities_df) / 10) * 10
    vmin = 0
    vmax = 20

    color_map = plt.imshow(
        probabilities_df.values, vmin=vmin, vmax=vmax, cmap="jet", origin="lower"
    )

    cbar = plt.colorbar(color_map)
    cbar.ax.tick_params(labelsize=16)
    cbar.set_label("Distance (Å)", rotation=270, labelpad=25, fontsize=18)

    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.xlabel("Residue", fontsize=16)
    plt.ylabel("Residue", fontsize=16)

    plt.tight_layout()

    plt.savefig(output_file, dpi=600)
    plt.close()
    print(f"Distance map saved as {output_file}.")


## ---------------------------------------------------------------------------
## Flory scaling exponent from the mean CA-CA distance map
## ---------------------------------------------------------------------------

#: expected mean distance between consecutive CA atoms, A
CA_BOND = 3.8
CA_BOND_TOL = 0.3
#: shortest sequence separation entering the fit
FLORY_SMIN = 5


def internal_scaling_profile(distance_map):
    """Condense a mean CA-CA distance map to the internal scaling profile.

    :param distance_map: (N, N) array or DataFrame of mean distances in A

    :return: (s, R_s) with s = |i - j| = 1 ... N-1 and R_s the mean distance
        between residue pairs separated by s
    """
    mean = np.asarray(
        distance_map.values if hasattr(distance_map, "values") else distance_map,
        dtype=float,
    )
    if mean.ndim != 2 or mean.shape[0] != mean.shape[1]:
        raise ValueError(f"distance map must be square, got {mean.shape}")
    s = np.arange(1, mean.shape[0])
    rs = np.array([np.diagonal(mean, k).mean() for k in s])
    return s, rs


def _fit_powerlaw(s, rs, lo, hi):
    """Least-squares fit of R_s = b s^nu in log-log space over lo <= s <= hi."""
    m = (s >= lo) & (s <= hi)
    if m.sum() < 4:
        return np.nan, np.nan, np.nan, int(m.sum())
    x, y = np.log(s[m]), np.log(rs[m])
    nu, lnb = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (nu * x + lnb)) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(nu), float(np.exp(lnb)), float(r2), int(m.sum())


def flory_from_distance_map(distance_map, smin=FLORY_SMIN):
    """Flory scaling exponent of an ensemble from its mean CA-CA distance map.

    The internal scaling profile <R_s> = b s^nu, s = |i - j|, is fitted by
    linear least squares in log-log space for s >= ``smin``.  nu is the Flory
    scaling exponent: 0.33 for a collapsed globule, 0.5 for a theta chain,
    ~0.588 for a self-avoiding walk in a good solvent.

    A chain that is broken across periodic boundaries gives a meaningless,
    often negative, exponent, so the mean distance between consecutive CA atoms
    is reported as ``ca_bond_A`` and gated against 3.8 +- 0.3 A; entries with
    ``ok = False`` must not be used.

    :param distance_map: (N, N) array or DataFrame of mean distances in A
    :param smin: shortest sequence separation entering the fit

    :return: dict with the fit, the connectivity check and the profile
    """
    s, rs = internal_scaling_profile(distance_map)
    n = len(s) + 1

    bond = float(rs[0])
    nu, b, r2, npts = _fit_powerlaw(s, rs, smin, n - 1)
    nu_h, b_h, r2_h, _ = _fit_powerlaw(s, rs, smin, max(smin + 3, n // 2))

    mean = np.asarray(
        distance_map.values if hasattr(distance_map, "values") else distance_map,
        dtype=float,
    )

    return {
        "N": int(n),
        "smin": int(smin),
        "ca_bond_A": round(bond, 3),
        "ok": bool(abs(bond - CA_BOND) <= CA_BOND_TOL),
        "nu": nu,
        "b_A": b,
        "r2": r2,
        "n_separations": npts,
        "nu_short": nu_h,
        "b_short_A": b_h,
        "r2_short": r2_h,
        "Ree_A": float(mean[0, -1]),
        "Rs_profile_A": [round(float(v), 3) for v in rs],
    }


def calculate_flory_scaling(distance_map_csv, output_file=None, smin=FLORY_SMIN,
                            extra=None):
    """Flory scaling exponent of a databank entry from its stored distance map.

    :param distance_map_csv: ``Distance_map.csv`` written by
        :func:`calculate_distances`
    :param output_file: if given, the result is written there as YAML
    :param smin: shortest sequence separation entering the fit
    :param extra: additional keys to record (e.g. which trajectory was used)

    :return: the dict described in :func:`flory_from_distance_map`
    """
    df = pd.read_csv(distance_map_csv, index_col=0)
    result = flory_from_distance_map(df, smin=smin)
    if extra:
        result.update(extra)
    if output_file is not None:
        with open(output_file, "w") as f:
            yaml.dump(result, f, sort_keys=False, default_flow_style=False)
        print(f"Saved {output_file}: nu = {result['nu']:.3f} "
              f"(R2 = {result['r2']:.3f}, ok = {result['ok']})")
    return result


def calculate_backbone_correlations(gro_file, xtc_file, output_file):

    outfile_png = output_file
    outfile_csv = output_file.replace(".png", ".csv")

    u = mda.Universe(gro_file, xtc_file)
    CAatoms = u.select_atoms("name CA")

    num_atoms = len(CAatoms.ix)
    num_vectors = num_atoms - 1
    vec = np.zeros((num_vectors, 3))
    matrix = np.zeros((num_vectors, num_vectors))

    for frame in u.trajectory:
        for i in range(num_vectors):
            vec[i] = CAatoms[i + 1].position - CAatoms[i].position
            vec[i] /= np.linalg.norm(vec[i])
        matrix += np.dot(vec, vec.T)
    matrix /= len(u.trajectory)

    np.savetxt(outfile_csv, matrix, delimiter=",")

    color_map = plt.imshow(matrix, vmin=-1, vmax=1, cmap="seismic", origin="lower")

    cbar = plt.colorbar(color_map)
    cbar.ax.tick_params(labelsize=16)

    plt.tick_params(axis="both", which="major", labelsize=12)
    plt.xlabel(r"C$_{\alpha}$ Pair Index", fontsize=16)
    plt.ylabel(r"C$_{\alpha}$ Pair Index", fontsize=16)

    plt.tight_layout()

    plt.savefig(outfile_png, dpi=600)
    plt.close("all")


def calculate_backbone_NH_correlation_functions(
    gro_file, trj_fname, top_fname, sim_folder
):
    NHindex_file = sim_folder + "NH.ndx"
    correlation_function_folder = sim_folder + "/correlation_functions/"
    if not os.path.isdir(correlation_function_folder):
        execStr = f"mkdir {correlation_function_folder}"
    try:
        os.system(execStr)
    except:
        pass
    #print(gro_file, NHindex_file)
    resids = make_index_file_for_backbone_nh_pairs(gro_file, NHindex_file)
    list_of_correlation_functions = []
    for resname in resids:
        correlation_function = (
            sim_folder + "/correlation_functions/NHrotaCF_" + resname + ".xvg"
        )
        list_of_correlation_functions.append(correlation_function)
        if not os.path.isfile(correlation_function):
            execStr = f"echo {resids[resname]} | gmx rotacf -f {trj_fname} -s {top_fname} -n {NHindex_file} -o {correlation_function} -P 2 -d -xvg none"
            os.system(execStr)
    return list_of_correlation_functions


def make_index_file_for_backbone_nh_pairs(gro_file, output_ndx):
    # Load the structure
    u = mda.Universe(gro_file)

    # Ensure hydrogens are present
    if not any(atom.name == "H" for atom in u.atoms) and not any(atom.name == "HN" for atom in u.atoms):
        raise ValueError(
            "Hydrogen atoms not found. Ensure the gro file includes hydrogens."
        )

    resids_with_nh = {}

    with open(output_ndx, "w") as ndx:
        pair_count = 0


        for res in u.select_atoms("protein").residues:
            try:
                N_atom = res.atoms.select_atoms("name N")[0]
                H_atom = res.atoms.select_atoms("name H")[0]
            except IndexError:
                #pass #continue  # Skip residues without N or H (e.g., termini or incomplete)
                try:
                    N_atom = res.atoms.select_atoms("name N")[0]
                    H_atom = res.atoms.select_atoms("name HN")[0]
                except IndexError:
                    continue  # Skip residues without N or H (e.g., termini or incomplete)

            resid = res.resid
            resname = str(res.resid) + res.resname
            resids_with_nh[resname] = pair_count  # .append(resname)

            # group_name = f"N_H_pair_{pair_count}"
            ndx.write(f"[ {resname} ]\n")
            ndx.write(
                f"{N_atom.index + 1} {H_atom.index + 1}\n\n"
            )  # GROMACS uses 1-based indexing
            pair_count += 1

    return resids_with_nh


def read_correlation_function(input_data):
    # for reading the correlation function data
    opf = open(input_data, "r")
    lines = opf.readlines()
    data_times = []
    data_F = []
    for i, line in enumerate(lines):
        if "#" in line:
            continue
        if "&" in line:
            continue
        if "@" in line:
            continue
        if "label" in line:
            continue
        if line == "":
            continue
        parts = line.split()
        if np.shape(parts)[0] == 2:
            try:
                data_F.append(float(parts[1]))
                data_times.append(float(parts[0]))
            except:
                print(i)
                break

    data_Fout = np.array(data_F)
    times_out = np.array(data_times)
    return data_Fout, times_out


def calc_relax_time(
    correlation_function,
    magnetic_field,
    biggest_corr_time,
    smallest_corr_time,
    N_exp_to_fit,
):

    # normalized correlation fuction
    ## NcorrF = (self.org_corrF - self.OP ** 2) / (1 - self.OP ** 2);

    correlation_function_data = read_correlation_function(correlation_function)

    # Create correlation times from the times and number of exponential specified by the user
    step_exp = (biggest_corr_time - smallest_corr_time) / N_exp_to_fit
    Ctimes = 10 ** np.arange(smallest_corr_time, biggest_corr_time, step_exp)

    # First, no forcing the plateou
    # create exponential functions and put them into a matrix, individual exponentials in columns
    # the lengthe of correlationd data to be used is specified by the user
    NcorrF, times_out = correlation_function_data
    n = len(times_out)
    m = len(Ctimes)
    Cexp_mat = np.zeros((n, m))

    for i in range(0, n):
        for j in range(0, m):
            Cexp_mat[i, j] = np.exp(-times_out[i] / Ctimes[j])

    # least square solution
    Coeffs, res = optimize.nnls(Cexp_mat, NcorrF[0:n])

    # Effective correlation time from components, in units of sec

    Teff = sum(Coeffs * Ctimes * 0.001 * 10 ** (-9))

    # calculate t_eff from area
    dt = times_out[2] - times_out[1]
    pos = np.argmax(NcorrF[0:n] < 0)

    if pos > 0:
        tau_eff_area = sum(NcorrF[0:pos]) * dt * 0.001 * 10 ** (-9)
        conv = 1
    else:
        tau_eff_area = sum(NcorrF[0:n]) * dt * 0.001 * 10 ** (-9)
        conv = 0

    # changin the unit of time permanently
    Ctimes = Ctimes * 0.001 * 10 ** (-9)
    # self.Coeffs=Coeffs
    # self.Ctimes=Ctimes
    Ctimes_ns = Ctimes * 10 ** (9)

    # Calculate the relaxation times for chosen nuclei
    T1, T2, NOE = get_relaxation_N(magnetic_field, Coeffs, Ctimes)

    # get the reconstucted correlation function
    # self.rec_corrF=Cexp_mat.dot(Coeffs)
    # self.plot_fit(self.rec_corrF)
    # self.plot_exp_hist(Ctimes,Coeffs)

    return Teff, tau_eff_area, T1, T2, NOE, Coeffs, Ctimes_ns


def calc_dynamic_landscape(
    correlation_function, biggest_corr_time, smallest_corr_time, N_exp_to_fit
):

    # normalized correlation fuction
    ## NcorrF = (self.org_corrF - self.OP ** 2) / (1 - self.OP ** 2);

    correlation_function_data = read_correlation_function(correlation_function)

    # Create correlation times from the times and number of exponential specified by the user
    step_exp = (biggest_corr_time - smallest_corr_time) / N_exp_to_fit
    Ctimes = 10 ** np.arange(smallest_corr_time, biggest_corr_time, step_exp)

    # First, no forcing the plateou
    # create exponential functions and put them into a matrix, individual exponentials in columns
    # the lengthe of correlationd data to be used is specified by the user
    NcorrF, times_out = correlation_function_data
    n = len(times_out)
    m = len(Ctimes)
    Cexp_mat = np.zeros((n, m))

    for i in range(0, n):
        for j in range(0, m):
            Cexp_mat[i, j] = np.exp(-times_out[i] / Ctimes[j])

    # least square solution
    Coeffs, res = optimize.nnls(Cexp_mat, NcorrF[0:n])

    # Effective correlation time from components, in units of sec

    Teff = sum(Coeffs * Ctimes * 0.001 * 10 ** (-9))

    # calculate t_eff from area
    dt = times_out[2] - times_out[1]
    pos = np.argmax(NcorrF[0:n] < 0)

    if pos > 0:
        tau_eff_area = sum(NcorrF[0:pos]) * dt * 0.001 * 10 ** (-9)
        conv = 1
    else:
        tau_eff_area = sum(NcorrF[0:n]) * dt * 0.001 * 10 ** (-9)
        conv = 0

    # changin the unit of time permanently
    Ctimes = Ctimes * 0.001 * 10 ** (-9)
    # self.Coeffs=Coeffs
    # self.Ctimes=Ctimes
    Ctimes_ns = Ctimes * 10 ** (9)

    return Teff, tau_eff_area, Coeffs, Ctimes_ns


def get_relaxation_N(magnetic_field, Coeffs, Ctimes):

    gammaH = 267.513 * 10**6
    gammaN = -27.166 * 10**6

    # wh = gammaH * magnetic_field
    wh = magnetic_field * 10**6 * 2 * np.pi
    wn = wh * gammaN / gammaH

    # initiate spectral densities
    J0 = 0
    JhMn = 0
    JhPn = 0
    Jh = 0
    Jn = 0

    m = len(Ctimes)
    CtimesSeconds = np.zeros(m)
    for i in range(0, m):
        CtimesSeconds[i] = Ctimes[i] * 10 ** (-9)
        # print(Ctimes[i],Coeffs[i])
        w = 0

        J0 = J0 + 2 * Coeffs[i] * CtimesSeconds[i] / (1.0 + w * w * CtimesSeconds[i] * CtimesSeconds[i])

        w = wh - wn
        JhMn = JhMn + 2 * Coeffs[i] * CtimesSeconds[i] / (1.0 + w * w * CtimesSeconds[i] * CtimesSeconds[i])

        w = wn
        Jn = Jn + 2 * Coeffs[i] * CtimesSeconds[i] / (1.0 + w * w * CtimesSeconds[i] * CtimesSeconds[i])

        w = wh
        Jh = Jh + 2 * Coeffs[i] * CtimesSeconds[i] / (1.0 + w * w * CtimesSeconds[i] * CtimesSeconds[i])

        w = wn + wh
        JhPn = JhPn + 2 * Coeffs[i] * CtimesSeconds[i] / (1.0 + w * w * CtimesSeconds[i] * CtimesSeconds[i])

    mu = 4 * np.pi * 10 ** (-7)  # magnetic constant of vacuum permeability
    h_planck = 1.055 * 10 ** (-34)
    # reduced Planck constant
    rN = 0.101 * 10 ** (-9)
    # average cubic length of N-H bond
    d = 1 * (mu * gammaN * gammaH * h_planck) / (4 * np.pi * rN**3)
    # dipolar coupling constant

    # units were corrected by S.Ollila and E.Mantzari, removed 2*pi from R1 and R2
    R1 = (d**2 / 20) * (1 * JhMn + 3 * Jn + 6 * JhPn) + Jn * (
        wn * 160 * 10 ** (-6)
    ) ** 2 / 15
    R2 = 0.5 * (d**2 / 20) * (4 * J0 + 3 * Jn + 1 * JhMn + 6 * Jh + 6 * JhPn) + (
        wn * 160 * 10 ** (-6)
    ) ** 2 / 90 * (4 * J0 + 3 * Jn)
    NOE = 1 + (d**2 / 20) * (6 * JhPn - 1 * JhMn) * gammaH / (gammaN * R1)

    # print("T1: {}, T2: {}, NOE: {}".format(1/R1, 1/R2, NOE))

    return 1 / R1, 1 / R2, NOE


def convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj


def extract_heteronucl_NOE_data(data):
    for entry in data:
        for entry_id, entry_content in entry.items():
            for noe in entry_content.get("heteronucl_NOEs", []):
                for loop in noe.get("loops", []):
                    if loop.get("category") == "_Heteronucl_NOE":
                        return loop.get("data", [])
    return []



def normalize_magnetic_field(value):
    
    """
        Convert BMRB Spectrometer_frequency_1H to MHz.
    
    Normal cases in BMRB 27721:
    
        499260345      -> 499.260345 MHz
        599882216      -> 599.882216 MHz
        899894229      -> 899.894229 MHz
    
    BMRB 27721 also contains:

    599882216882216

    which is clearly malformed. This corresponds to
    599882216 Hz duplicated/concatenated with 882216.

    The generic handling below also protects against
    very large malformed values.
    """

    if value is None:
        return None

    value = float(value)

    # Normal BMRB value in Hz
    if 1e8 < value < 1e10:
        return value / 1e6

    # Some entries may contain a duplicated/concatenated
    # frequency, e.g. 599882216882216
    if value >= 1e11:

        # Convert to MHz assuming the value is approximately
        # a Hz value with an accidental duplicated suffix.
        #
        # First try removing the duplicated last 6 digits.
        string_value = str(int(value))

        if len(string_value) > 12:

            possible_frequency = float(
                string_value[:-6]
            )

            if 1e8 < possible_frequency < 1e10:
                return possible_frequency / 1e6

        # Fallback
        return value / 1e12

    # Already MHz
    if value < 10000:
        return value

    return value / 1e6




def convert_relaxation_value(value, units):
    """Convert a BMRB relaxation value to T1/T2 in seconds."""

    if value is None:
        return None

    value = float(value)

    # Normalize unit string
    units = str(units).strip().lower()
    units = units.replace(" ", "")
    units = units.replace("−", "-")
    units = units.replace("⁻¹", "-1")

    return value
    
    if units in ("s", "sec", "second", "seconds"):
        # Already T1/T2 in seconds
        return value

    elif units in ("s-1", "s^-1", "1/s"):
        # R1/R2 -> T1/T2
        return 1.0 / value

    elif units in ("ms", "msec", "millisecond", "milliseconds"):
        # T1/T2 in milliseconds -> seconds
        return value / 1000.0

    elif units in ("ms-1", "ms^-1", "1/ms"):
        # R1/R2 in ms^-1 -> T1/T2 in seconds
        return 1.0 / (value * 1000.0)

    else:
        print(f"WARNING: Unknown relaxation units '{units}'. "
              f"Using value directly.")
        return value






def extract_relaxation_data_from_BMRB(BMRBid, datatype):

    import shlex
    import requests

    datatype_info = {
        "heteronucl_T1_relaxation": {
            "frequency_tag": "_Heteronucl_T1_list.Spectrometer_frequency_1H",
            "units_tag": "_Heteronucl_T1_list.T1_val_units",
            "seq_tag": "_T1.Seq_ID",
            "comp_tag": "_T1.Comp_ID",
            "value_tag": "_T1.Val",
            "error_tag": "_T1.Val_err",
            "atom_id_tag": "_T1.Atom_ID",
            "atom_type_tag": "_T1.Atom_type",
            "isotope_tag": "_T1.Atom_isotope_number",
        },

        "heteronucl_T2_relaxation": {
            "frequency_tag": "_Heteronucl_T2_list.Spectrometer_frequency_1H",
            "units_tag": "_Heteronucl_T2_list.T2_val_units",
            "seq_tag": "_T2.Seq_ID",
            "comp_tag": "_T2.Comp_ID",
            "value_tag": "_T2.T2_val",
            "error_tag": "_T2.T2_val_err",
            "atom_id_tag": "_T2.Atom_ID",
            "atom_type_tag": "_T2.Atom_type",
            "isotope_tag": "_T2.Atom_isotope_number",
        },

        "heteronucl_NOEs": {
            "frequency_tag": "_Heteronucl_NOE_list.Spectrometer_frequency_1H",
            "units_tag": None,
            "seq_tag": "_Heteronucl_NOE.Seq_ID_1",
            "comp_tag": "_Heteronucl_NOE.Comp_ID_1",
            "value_tag": "_Heteronucl_NOE.Val",
            "error_tag": "_Heteronucl_NOE.Val_err",
            "atom_id_tag": "_Heteronucl_NOE.Atom_ID_1",
            "atom_type_tag": "_Heteronucl_NOE.Atom_type_1",
            "isotope_tag": "_Heteronucl_NOE.Atom_isotope_number_1",
        },
    }

    if datatype not in datatype_info:
        raise ValueError(f"Unknown datatype: {datatype}")

    info = datatype_info[datatype]

    # Download BMRB NMR-STAR file
    url = (
        f"https://bmrb.io/ftp/pub/bmrb/entry_directories/"
        f"bmr{BMRBid}/bmr{BMRBid}_3.str"
    )

    response = requests.get(url)
    response.raise_for_status()

    star_data = response.text
    lines = star_data.splitlines()
    metadata_type = {
        "heteronucl_T1_relaxation": "T1",
        "heteronucl_T2_relaxation": "T2",
        "heteronucl_NOEs": "hetNOE",
    }[datatype]
    allow_missing_annotations = metadata_type in (
        spin_relaxation_types_explicitly_marked_15n(star_data)
    )

    results = {}
    result_sources = {}

    # ---------------------------------------------------------
    # Split into saveframes
    # ---------------------------------------------------------

    saveframes = []
    current_saveframe = []

    for line in lines:

        stripped = line.strip()

        if stripped.startswith("save_") and stripped != "save_":

            if current_saveframe:
                saveframes.append(current_saveframe)

            current_saveframe = [line]

        elif stripped == "save_":

            if current_saveframe:
                current_saveframe.append(line)
                saveframes.append(current_saveframe)
                current_saveframe = []

        elif current_saveframe:

            current_saveframe.append(line)

    # ---------------------------------------------------------
    # Process saveframes
    # ---------------------------------------------------------

    for saveframe in saveframes:

        saveframe_name = saveframe[0].strip().removeprefix("save_")

        # Check that this is the correct type of saveframe
        frequency_line = None

        for line in saveframe:

            if line.strip().startswith(info["frequency_tag"]):

                frequency_line = line.strip()
                break

        if frequency_line is None:
            continue

        # -----------------------------------------------------
        # Get magnetic field
        # -----------------------------------------------------

        parts = shlex.split(frequency_line)

        if len(parts) < 2:
            continue

        magnetic_field = normalize_magnetic_field(parts[-1])

        if magnetic_field is None:
            continue

        # -----------------------------------------------------
        # Get units
        # -----------------------------------------------------

        units = None

        if info["units_tag"] is not None:

            for line in saveframe:

                if line.strip().startswith(info["units_tag"]):

                    parts = shlex.split(line.strip())

                    if len(parts) >= 2:
                        units = parts[-1]

                    break

        # -----------------------------------------------------
        # Find the loop containing the required value tag
        # -----------------------------------------------------

        loop_start = None
        tags = []
        data_start = None

        for i, line in enumerate(saveframe):

            if line.strip() != "loop_":
                continue

            # Read tags after loop_
            candidate_tags = []

            j = i + 1

            while j < len(saveframe):

                stripped = saveframe[j].strip()

                if not stripped:
                    j += 1
                    continue

                if stripped.startswith("_"):
                    candidate_tags.append(stripped.split()[0])
                    j += 1
                    continue

                break

            # Is this the loop we want?
            required_tags = [
                info["seq_tag"],
                info["comp_tag"],
                info["value_tag"],
                info["error_tag"],
            ]

            if all(tag in candidate_tags for tag in required_tags):

                loop_start = i
                tags = candidate_tags
                data_start = j
                break

        if loop_start is None:
            continue

        # -----------------------------------------------------
        # Column indices
        # -----------------------------------------------------

        seq_index = tags.index(info["seq_tag"])
        comp_index = tags.index(info["comp_tag"])
        value_index = tags.index(info["value_tag"])
        error_index = tags.index(info["error_tag"])

        atom_id_index = (
            tags.index(info["atom_id_tag"])
            if info["atom_id_tag"] in tags
            else None
        )
        atom_type_index = tags.index(info["atom_type_tag"])
        isotope_index = tags.index(info["isotope_tag"])
        
        # -----------------------------------------------------
        # Read loop
        # -----------------------------------------------------

        i = data_start
        skipped_zero_rates = []

        while i < len(saveframe):

            line = saveframe[i].strip()

            if not line:
                i += 1
                continue

            if line.startswith("stop_"):
                break

            if line.startswith("save_"):
                break

            if line.startswith("#"):
                break

            try:
                values = shlex.split(line)
            except ValueError:
                i += 1
                continue

            # Ignore lines that don't contain a complete row
            if len(values) < len(tags):
                i += 1
                continue

            seq_id = values[seq_index]
            comp_id = values[comp_index]

            value_string = values[value_index]
            error_string = values[error_index]

            atom_id = "." if atom_id_index is None else values[atom_id_index]
            atom_type = values[atom_type_index]
            isotope = values[isotope_index]

            if not is_backbone_15n_measurement(
                atom_type,
                isotope,
                atom_id=atom_id,
                allow_missing=allow_missing_annotations,
            ):
                i += 1
                continue
            
            
            if value_string in (".", "?"):
                i += 1
                continue

            try:
                value = float(value_string)
            except ValueError:
                i += 1
                continue

            # Error
            if error_string in (".", "?"):
                error = None
            else:
                try:
                    error = float(error_string)
                except ValueError:
                    error = None

            # -------------------------------------------------
            # Convert T1/T2 according to units
            # -------------------------------------------------

            if datatype in (
                "heteronucl_T1_relaxation",
                "heteronucl_T2_relaxation",
            ):

                if units is None:
                    print(
                        f"WARNING: No units found for {datatype}, "
                        f"BMRB {BMRBid}, field {magnetic_field}"
                    )

                elif units in ("s", "sec", "second", "seconds"):

                    # Already T1/T2
                    pass

                elif units in ("s^-1", "s-1", "1/s"):

                    # R1/R2 -> T1/T2
                    old_value = value

                    if old_value == 0:
                        skipped_zero_rates.append(f"{seq_id}{comp_id}")
                        i += 1
                        continue

                    value = 1.0 / old_value

                    if error is not None:
                        error = error / (old_value ** 2)

                elif units in ("ms", "msec", "milliseconds"):

                    value = value / 1000.0

                    if error is not None:
                        error = error / 1000.0

                elif units in ("ms^-1", "ms-1", "1/ms"):

                    old_value = value

                    if old_value == 0:
                        skipped_zero_rates.append(f"{seq_id}{comp_id}")
                        i += 1
                        continue

                    value = 1.0 / (old_value * 1000.0)

                    if error is not None:
                        error = error / (old_value ** 2 * 1000.0)

                else:

                    raise ValueError(
                        f"BMRB {BMRBid} uses unsupported units '{units}' "
                        f"for {datatype} in saveframe {saveframe_name}"
                    )

            # -------------------------------------------------
            # Store
            # -------------------------------------------------

            residue = f"{seq_id}{comp_id}"

            measurement = {
                "value": value,
                "error": error,
            }
            result_key = (magnetic_field, residue)

            if magnetic_field not in results:
                results[magnetic_field] = {}

            existing = results[magnetic_field].get(residue)
            if existing is not None and existing != measurement:
                previous_saveframe = result_sources[result_key]
                raise ValueError(
                    f"BMRB {BMRBid} contains multiple {datatype} datasets "
                    f"for residue {residue} at field {magnetic_field}; "
                    f"saveframes {previous_saveframe} and {saveframe_name} "
                    "cannot both be represented by spin_relaxation_times.yaml"
                )

            results[magnetic_field][residue] = measurement
            result_sources[result_key] = saveframe_name

            i += 1

        if skipped_zero_rates:
            print(
                f"WARNING: Skipped {len(skipped_zero_rates)} zero relaxation "
                f"rates for BMRB {BMRBid}, {datatype}, field {magnetic_field}, "
                f"saveframe {saveframe_name}"
            )

    return results





def extract_data_from_BMRB_old(ID, datatype):

    output = {}
    data = []

    x = requests.get(
      "http://api.bmrb.io/v2/entry/" + ID + "?saveframe_category=" + datatype
    )
    data.append (x.json())
    for entry in data:
        for entry_id, entry_content in entry.items():
            for noe in entry_content.get(datatype, []): # this line gives error in 2 BMRB entries. ex. AttributeError: 'str' object has no attribute 'get'"
                for loop in noe.get('loops', []):


                    if (
                        datatype == "heteronucl_NOEs"
                        and loop.get("category") == "_Heteronucl_NOE"
                    ):
                        rel_data = loop.get("data", [])
                        for i in rel_data:
                            residue = i[5] + i[6]
                            # Parse the “value” field (should always be numeric), but handle errors just in case
                            try: # Add error handling

                                value = float(i[19])
                            except (ValueError, TypeError):
                                value = None
                            # Now safely parse the “error” field
                            try:
                                error_value = float(i[20])
                            except (ValueError, TypeError):
                                # '.' or other non-numeric → treat as missing
                                error_value = None # or 0.0 or 'NA' depending on how you want to handle it.... not sure what is best 

                            output[residue] = {

                                'value': value,
                                'error': error_value
                            }


                        return output

                    if (
                        datatype == "heteronucl_T1_relaxation"
                        and loop.get("category") == "_T1"
                    ):
                        rel_data = loop.get("data", [])
                        for i in rel_data:
                            residue = i[5] + i[6]
                            # The value may have entires of '.'
                            try:
                                value = float(i[10])
                            except (ValueError, TypeError):
                                value = None
                            # Now safely parse the “error” field
                            try:
                                error_value = float(i[11])
                            except (ValueError, TypeError):
                                error_value = None

                            output[residue] = {

                                'value': value,
                                'error': error_value
                                }

                        return output

                    if (
                        datatype == "heteronucl_T2_relaxation"
                        and loop.get("category") == "_T2"
                    ):
                        rel_data = loop.get("data", [])
                        for i in rel_data:
                            residue = i[5] + i[6]
                            # The value may have entires of '.'
                            try:
                                value = float(i[10])
                            except (ValueError, TypeError):
                                value = None
                            # Now safely parse the “error” field
                            try:
                                error_value = float(i[11])
                            except (ValueError, TypeError):
                                error_value = None
                            output[residue] = {

                                'value': value,
                                'error': error_value
                                }

                        return output

    return []


def get_spin_relaxation_conditions_from_BMRB(
    BMRBid,
    experiment_ids,
    measured_types=None,
):
    """Store metadata for the relaxation experiments referenced by NMR-STAR."""

    response = requests.get(
        f"https://api.bmrb.io/v2/entry/{BMRBid}/experiments",
        timeout=30,
    )
    response.raise_for_status()
    bmrb_experiments = response.json()

    exp_data_path = os.path.join(
        NMLDB_EXP_PATH,
        "spin_relaxation",
        "BMRBid" + str(BMRBid),
    )
    os.makedirs(exp_data_path, exist_ok=True)

    metadata_files = {
        "T1": "T1_metadata.yaml",
        "T2": "T2_metadata.yaml",
        "hetNOE": "hetNOE_metadata.yaml",
    }
    if measured_types is None:
        measured_types = set(metadata_files)
    else:
        measured_types = set(measured_types)

    matched_experiments = match_spin_relaxation_experiments(
        bmrb_experiments,
        experiment_ids,
    )

    for data_type, metadata_filename in metadata_files.items():
        referenced_ids = experiment_ids.get(data_type, [])
        matches = matched_experiments.get(data_type, [])

        if not matches:
            if data_type not in measured_types:
                print(
                    f"INFO: No {data_type} measurements found for BMRB "
                    f"{BMRBid}; metadata is not required"
                )
                continue

            print(
                f"WARNING: No {data_type} metadata found for BMRB {BMRBid} "
                f"and experiment IDs {referenced_ids}"
            )
            continue

        if len(matches) > 1:
            first_id = matches[0]["Experiment_ID"]
            additional_ids = [match["Experiment_ID"] for match in matches[1:]]
            print(
                f"WARNING: Multiple {data_type} experiments matched BMRB {BMRBid}. "
                f"Experiment {first_id} will use {metadata_filename}; additional "
                f"experiments {additional_ids} will be stored in separate files."
            )

        for match_number, metadata in enumerate(matches):
            if match_number == 0:
                output_filename = metadata_filename
            else:
                filename_stem, filename_suffix = os.path.splitext(metadata_filename)
                experiment_id = metadata["Experiment_ID"]
                output_filename = (
                    f"{filename_stem}_experiment_{experiment_id}{filename_suffix}"
                )

            metadata_file = os.path.join(exp_data_path, output_filename)
            with open(metadata_file, "w") as output_file:
                yaml.dump(
                    metadata,
                    output_file,
                    sort_keys=True,
                    default_flow_style=False,
                    indent=4,
                )
            print(f"{data_type} metadata stored in {metadata_file}")


#    print(data[0]['Het. Nuc. T1 relaxation'])


def get_chemical_shift_conditions_from_BMRB(BMRBid,chemical_shift_experiment):
    data = []
    x = requests.get(
        f"https://api.bmrb.io/v2/entry/{BMRBid}/experiments",
        timeout=30,
    )
    x.raise_for_status()
    data.append(x.json())

    exp_data_path = os.path.join(
        NMLDB_EXP_PATH,
        "chemical_shift",
        "BMRBid" + str(BMRBid),
    )
    os.makedirs(exp_data_path, exist_ok=True)

    for i in data[0]:
        print(i["Name"], chemical_shift_experiment)
        if i["Name"] == chemical_shift_experiment:
            metadata_file = exp_data_path + "/chemical_shift_metadata.yaml"
            with open(metadata_file, "w") as file:
                yaml.dump(i, file, sort_keys=True, default_flow_style=False, indent=4)
            print("Chemical shift metadata stored in ", metadata_file)


def extract_bmrb_fasta(entry_id):
    """
    Extracts the FASTA sequence for a given BMRB entry ID.

    Args:
        entry_id (str or int): BMRB entry ID (e.g., '50115')

    Returns:
        str: FASTA formatted sequence
    """
    entry_id = str(entry_id)
    url = f"https://bmrb.io/ftp/pub/bmrb/entry_directories/bmr{entry_id}/bmr{entry_id}_3.str"

    response = requests.get(url)
    if not response.ok:
        raise Exception(f"Failed to download NMR-STAR file for BMRB entry {entry_id}")

    star_text = response.text

    # Extract Entity_poly_seq loop
    match = re.search(
        r"loop_.*?_Entity_poly_seq.*?(?=loop_|stop_)", star_text, re.DOTALL
    )
    if not match:
        raise Exception("Entity_poly_seq section not found in the NMR-STAR file")

    loop_block = match.group(0)
    lines = loop_block.strip().splitlines()

    # Only include lines that look like sequence rows (starting with an integer)
    data_lines = [line for line in lines if line and re.match(r"^\d+", line)]

    residues = []
    for line in data_lines:
        parts = line.split()
        if len(parts) >= 3:
            residues.append(parts[2].upper())

    # 3-letter to 1-letter amino acid code conversion
    aa_dict = {
        "ALA": "A",
        "ARG": "R",
        "ASN": "N",
        "ASP": "D",
        "CYS": "C",
        "GLN": "Q",
        "GLU": "E",
        "GLY": "G",
        "HIS": "H",
        "ILE": "I",
        "LEU": "L",
        "LYS": "K",
        "MET": "M",
        "PHE": "F",
        "PRO": "P",
        "SER": "S",
        "THR": "T",
        "TRP": "W",
        "TYR": "Y",
        "VAL": "V",
        "SEC": "U",
        "PYL": "O",
        "ASX": "B",
        "GLX": "Z",
        "UNK": "X",
    }

    sequence = ""
    for res in residues:
        aa = aa_dict.get(res)
        if aa:
            sequence += aa
        else:
            print(f"Warning: Unrecognized residue '{res}' — replaced with 'X'")
            sequence += "X"

    fasta = f">BMRB_{entry_id}\n{sequence}"
    return fasta


def extract_fasta_from_bmrb(bmrb_id: str, experiment_type) -> List[str]:
    """
    Extract FASTA sequences from a BMRB entry.

    Args:
        bmrb_id (str): BMRB entry ID (e.g., '15000', 'bmr15000')

    Returns:
        List[str]: List of FASTA formatted sequences

    Raises:
        requests.RequestException: If unable to fetch BMRB data
        ValueError: If no sequence data found or invalid BMRB ID
    """

    # Clean up BMRB ID - remove 'bmr' prefix if present
    clean_id = bmrb_id.lower().replace("bmr", "")

    # BMRB REST API URL for NMR-STAR format
    url = f"https://bmrb.io/ftp/pub/bmrb/entry_directories/bmr{clean_id}/bmr{clean_id}_3.str"

    try:
        # Fetch the NMR-STAR file
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        star_data = response.text

        # Extract sequences from the NMR-STAR format
        sequences = _parse_sequences_from_star(star_data, clean_id)

        if not sequences:
            raise ValueError(f"No sequence data found for BMRB ID: {bmrb_id}")

        exp_data_path = os.path.join(
            NMLDB_EXP_PATH,
            experiment_type,
            "BMRBid" + str(bmrb_id),
        )
        os.makedirs(exp_data_path, exist_ok=True)

        fasta_file = exp_data_path + "/fasta.yaml"
        sequence_dict = {"sequence": sequences}
        with open(fasta_file, "w") as file:
            yaml.dump(
                sequence_dict, file, sort_keys=True, default_flow_style=False, indent=4
            )

        print("Sequence stored in ", fasta_file)

        return sequences

    except requests.RequestException as e:
        raise requests.RequestException(
            f"Failed to fetch BMRB entry {bmrb_id}: {str(e)}"
        )


def _parse_sequences_from_star(star_data: str, bmrb_id: str) -> List[str]:
    """
    Parse sequence information from NMR-STAR format data.

    Args:
        star_data (str): Raw NMR-STAR format data
        bmrb_id (str): BMRB ID for FASTA header

    Returns:
        List[str]: List of FASTA formatted sequences
    """

    sequences = extract_entity_sequences_from_star(star_data)

    # Alternative pattern for older BMRB formats
    if not sequences:
        alt_pattern = r"_Entity_poly_seq\.Residue_label\s+(\d+)\s+(\d+)\s+([A-Z]{1,3})"
        residue_matches = re.findall(alt_pattern, star_data)

        if residue_matches:
            # Group by entity ID
            entities = {}
            for comp_id, entity_id, residue in residue_matches:
                if entity_id not in entities:
                    entities[entity_id] = []
                # Convert 3-letter to 1-letter amino acid codes
                aa_code = _three_to_one_letter(residue)
                if aa_code:
                    entities[entity_id].append(aa_code)

            for entity_id, residues in entities.items():
                sequence = "".join(residues)
                if len(sequence) > 5:
                    header = f">BMRB:{bmrb_id}_Entity:{entity_id}"
                    #formatted_seq = "\n".join(
                    #    [sequence[i : i + 80] for i in range(0, len(sequence), 80)]
                    #)
                    #fasta_entry = f"{header}\n{formatted_seq}"
                    fasta_entry = f"{sequence}"
                    sequences.append(fasta_entry)

    return sequences


def _three_to_one_letter(three_letter: str) -> Optional[str]:
    """Convert 3-letter amino acid code to 1-letter code."""

    aa_dict = {
        "ALA": "A",
        "CYS": "C",
        "ASP": "D",
        "GLU": "E",
        "PHE": "F",
        "GLY": "G",
        "HIS": "H",
        "ILE": "I",
        "LYS": "K",
        "LEU": "L",
        "MET": "M",
        "ASN": "N",
        "PRO": "P",
        "GLN": "Q",
        "ARG": "R",
        "SER": "S",
        "THR": "T",
        "VAL": "V",
        "TRP": "W",
        "TYR": "Y",
    }

    return aa_dict.get(three_letter.upper())


def save_fasta_sequences(sequences: List[str], filename: str) -> None:
    """
    Save FASTA sequences to a file.

    Args:
        sequences (List[str]): List of FASTA formatted sequences
        filename (str): Output filename
    """

    with open(filename, "w") as f:
        for i, seq in enumerate(sequences):
            if i > 0:
                f.write("\n")
            f.write(seq)
            f.write("\n")




def get_spin_relaxations_from_BMRB(BMRBid):

    print("Getting experimental data from BMRBid: ", BMRBid)

    # -------------------------------------------------------------
    # Extract ALL magnetic fields for each relaxation type
    # -------------------------------------------------------------

    experimental_data_tmp = {
        "T1": extract_relaxation_data_from_BMRB(
            BMRBid,
            "heteronucl_T1_relaxation"
        ),

        "T2": extract_relaxation_data_from_BMRB(
            BMRBid,
            "heteronucl_T2_relaxation"
        ),

        "hetNOE": extract_relaxation_data_from_BMRB(
            BMRBid,
            "heteronucl_NOEs"
        ),
    }

    # -------------------------------------------------------------
    # Units
    # -------------------------------------------------------------

    #units = {
    #    "T1": extract_units(
    #        BMRBid,
    #        "heteronucl_T1_relaxation"
    #    ),

    #    "T2": extract_units(
    #        BMRBid,
    #        "heteronucl_T2_relaxation"
    #    ),
    #}

    # -------------------------------------------------------------
    # Construct final output
    # -------------------------------------------------------------

    experimental_data = {}

    # =============================================================
    # T1
    # =============================================================

    for magnetic_field, residues in experimental_data_tmp["T1"].items():

        for residue, data in residues.items():

            if residue not in experimental_data:
                experimental_data[residue] = {}

            if magnetic_field not in experimental_data[residue]:
                experimental_data[residue][magnetic_field] = {}

            value = data["value"]
            error = data["error"]

            # Convert ms -> s
            #if units["T1"] == "ms":

            #    if value is not None:
            #        value *= 0.001

            #    if error is not None:
            #        error *= 0.001

            experimental_data[residue][magnetic_field]["T1"] = {
                "value": value,
                "error": error,
            }

    # =============================================================
    # T2
    # =============================================================

    for magnetic_field, residues in experimental_data_tmp["T2"].items():

        for residue, data in residues.items():

            if residue not in experimental_data:
                experimental_data[residue] = {}

            if magnetic_field not in experimental_data[residue]:
                experimental_data[residue][magnetic_field] = {}

            value = data["value"]
            error = data["error"]

            # Convert ms -> s
            #if units["T2"] == "ms":

            #   if value is not None:
            #       value *= 0.001

            #   if error is not None:
            #       error *= 0.001

            experimental_data[residue][magnetic_field]["T2"] = {
                "value": value,
                "error": error,
            }

    # =============================================================
    # hetNOE
    # =============================================================

    for magnetic_field, residues in experimental_data_tmp["hetNOE"].items():

        for residue, data in residues.items():

            if residue not in experimental_data:
                experimental_data[residue] = {}

            if magnetic_field not in experimental_data[residue]:
                experimental_data[residue][magnetic_field] = {}

            experimental_data[residue][magnetic_field]["hetNOE"] = {
                "value": data["value"],
                "error": data["error"],
            }

    # -------------------------------------------------------------
    # Save
    # -------------------------------------------------------------

    exp_data_path = os.path.join(
        NMLDB_EXP_PATH,
        "spin_relaxation",
        "BMRBid" + str(BMRBid),
    )

    if not os.path.isdir(exp_data_path):
        os.makedirs(exp_data_path, exist_ok=True)

    experimental_spin_relaxation_times_file = (
        exp_data_path + "/spin_relaxation_times.yaml"
    )

    with open(experimental_spin_relaxation_times_file, "w") as file:

        yaml.dump(
            experimental_data,
            file,
            sort_keys=True,
            default_flow_style=False,
            indent=4
        )

    print(
        "Experimental data stored in ",
        experimental_spin_relaxation_times_file
    )

    return {
        data_type
        for data_type, fields in experimental_data_tmp.items()
        if any(residues for residues in fields.values())
    }







            
def get_spin_relaxations_from_BMRB_old(BMRBid):

    print("Getting experimental data from BMRBid: ", BMRBid)
    experimental_data_tmp = {
        "T1": extract_data_from_BMRB(BMRBid, "heteronucl_T1_relaxation"),
        "T2": extract_data_from_BMRB(BMRBid, "heteronucl_T2_relaxation"),
        "hetNOE": extract_data_from_BMRB(BMRBid, "heteronucl_NOEs"),
    }

    magnetic_field = {
        "T1": extract_magnetic_field(BMRBid, "heteronucl_T1_relaxation"),
        "T2": extract_magnetic_field(BMRBid, "heteronucl_T2_relaxation"),
        "hetNOE": extract_magnetic_field(BMRBid, "heteronucl_NOEs"),
    }

    if not magnetic_field["T1"] == magnetic_field["T1"] == magnetic_field["T1"]:
        print("WARNING: magnetic fields of T1, T2, and hetNOE are not equal")

    # print(magnetic_field['T1'], magnetic_field['T1'], magnetic_field['T1'])

    units = {
        "T1": extract_units(BMRBid, "heteronucl_T1_relaxation"),
        "T2": extract_units(BMRBid, "heteronucl_T2_relaxation"),
    }

    experimental_data = {}
    for residue in experimental_data_tmp["T1"]:
        if not residue in experimental_data:

            experimental_data[residue] = {magnetic_field['T1']: {}}
            #print(experimental_data)
            if units['T1'] == 'ms':
                #Handle errors for value and error if missing in data
                if experimental_data_tmp['T1'][residue]['value'] is not None:
                    experimental_data_tmp['T1'][residue]['value'] *= 0.001
                else:
                    print(f"[WARNING] 'value' is None for residue {residue} in T1 data ({BMRBid})")
                    experimental_data_tmp['T1'][residue]['value'] = None  # or 0.0, or skip?
                
                if experimental_data_tmp['T1'][residue]['error'] is not None:
                    experimental_data_tmp['T1'][residue]['error'] *= 0.001
                else:
                    print(f"[WARNING] 'error' is None for residue {residue} in T1 data ({BMRBid})")
                    experimental_data_tmp['T1'][residue]['error'] = None  # or 0.0, or skip?

            experimental_data[residue][magnetic_field['T1']]['T1'] = {
                'value' : experimental_data_tmp['T1'][residue]['value'],
                'error' : experimental_data_tmp['T1'][residue]['error'],
            }


    for residue in experimental_data_tmp['T2']:
        if residue not in experimental_data:
            experimental_data[residue] = {}

        if magnetic_field['T2'] not in experimental_data[residue]:
            experimental_data[residue][magnetic_field['T2']] = {}

        if units['T2'] == 'ms':
            #Handle errors for value and error if missing in data
            if experimental_data_tmp['T2'][residue]['value'] is not None:
                experimental_data_tmp['T2'][residue]['value'] *= 0.001
            else:
                print(f"[WARNING] 'value' is None for residue {residue} in T2 data ({BMRBid})")
                experimental_data_tmp['T2'][residue]['value'] = None  # or 0.0, or skip?
            if experimental_data_tmp['T2'][residue]['error'] is not None:
                experimental_data_tmp['T2'][residue]['error'] *= 0.001
            else:
                print(f"[WARNING] 'error' is None for residue {residue} in T2 data ({BMRBid})")
                experimental_data_tmp['T2'][residue]['error'] = None  # or 0.0, or skip?

        experimental_data[residue][magnetic_field['T2']]['T2'] = {
            'value': experimental_data_tmp['T2'][residue]['value'],
            'error': experimental_data_tmp['T2'][residue]['error'],
        }


    for residue in experimental_data_tmp['hetNOE']:
        if residue not in experimental_data:
            experimental_data[residue] = {}

        if magnetic_field['hetNOE'] not in experimental_data[residue]:
            experimental_data[residue][magnetic_field['hetNOE']] = {}

        experimental_data[residue][magnetic_field['hetNOE']]['hetNOE'] = {
            'value': experimental_data_tmp['hetNOE'][residue]['value'],
            'error': experimental_data_tmp['hetNOE'][residue]['error'],
        }


    exp_data_path = '../../Data/Experiments/spin_relaxation/BMRBid' + BMRBid
    if (not os.path.isdir(exp_data_path)):
        execStr = (f"mkdir {exp_data_path}")

        os.system(execStr)

    experimental_spin_relaxation_times_file = (
        exp_data_path + "/spin_relaxation_times.yaml"
    )
    with open(experimental_spin_relaxation_times_file, "w") as file:
        yaml.dump(
            experimental_data, file, sort_keys=True, default_flow_style=False, indent=4
        )

    print("Experimental data stored in ", experimental_spin_relaxation_times_file)


def extract_magnetic_field(ID, datatype):
    data = []

    #Include error handling so that if the data does not exist the code does not fail with relaxation_list = first_entry[key][datatype][0]\nIndexError: list index out of range
    try:
        x = requests.get("http://api.bmrb.io/v2/entry/" + ID + "?saveframe_category=" + datatype)
        if x.status_code != 200: #if HTTP status code is not "OK"
            print(f"[WARNING] Request failed for BMRB {ID} with status code {x.status_code}")
            return None
        data.append(x.json())

        first_entry = data[0]
        key = next(iter(first_entry), None)  # e.g., '19993'
        if not key:
            print(f"[WARNING] No top-level key in JSON for BMRB {ID}")
            return None

        if datatype not in first_entry[key] or not first_entry[key][datatype]:
            print(f"[WARNING] No data found for datatype '{datatype}' in BMRB {ID}")
            return None
        relaxation_list = first_entry[key][datatype][0]
        tags = relaxation_list['tags']
        # Extract values from tags
        spectrometer_freq = None
        t1_units = None

        for tag in tags:
            if tag[0] == 'Spectrometer_frequency_1H':
                try:
                    spectrometer_freq = float(tag[1])
                except (ValueError, TypeError):
                    print(f"[WARNING] Invalid spectrometer frequency in BMRB {ID}")
                    return None

        if spectrometer_freq is None:
            print(f"[WARNING] Spectrometer_frequency_1H not found in BMRB {ID}")
            return None

        return float(spectrometer_freq)

    except Exception as e:
        print(f"[ERROR] Failed to extract magnetic field for BMRB {ID}: {e}")
        return None
    


def extract_units(ID, datatype):
    # Navigate to the 'tags' list
    data = []
    x = requests.get(
        "http://api.bmrb.io/v2/entry/" + ID + "?saveframe_category=" + datatype
    )
    data.append(x.json())
    # print(data)
    # frequency, units = extract_spectrometer_info(data)
    # output['frequency'] = frequency
    # output['units'] = units
    # print(output['frequency'],frequency,output['units'],units)

    first_entry = data[0]
    key = next(iter(first_entry))  # e.g., '19993'
    relaxation_list = first_entry[key][datatype][0]
    tags = relaxation_list["tags"]
    # Extract values from tags
    spectrometer_freq = None
    t1_units = None

    for tag in tags:
        # print(tag[0])
        if datatype == "heteronucl_T1_relaxation" and tag[0] == "T1_val_units":
            return tag[1]
        if datatype == "heteronucl_T2_relaxation" and tag[0] == "T2_val_units":
            return tag[1]

    return ""

    #    return units


# Mapping from 3-letter to 1-letter amino acid codes
AA_THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "ASX": "B",
    "GLX": "Z",
    "UNK": "X",
}


def extract_sequence_from_pdb(pdb_file):
    sequence = []
    seen_residues = set()

    with open(pdb_file, "r") as file:
        for line in file:
            if line.startswith("ATOM"):
                res_name = line[17:20].strip()
                chain_id = line[21].strip()
                res_seq = line[22:26].strip()
                uid = (chain_id, res_seq)
                if uid not in seen_residues:
                    seen_residues.add(uid)
                    aa = AA_THREE_TO_ONE.get(res_name.upper(), "X")
                    sequence.append(aa)
    return "".join(sequence)



def extract_sequence_from_gro(gro_file):
    sequence = []
    seen_residues = set()

    with open(gro_file, "r") as file:
        lines = file.readlines()[
            2:-1
        ]  # Skip title and atom count, last line is box vectors

        for line in lines:
            if len(line) < 8:
                continue  # skip malformed lines
            res_num = line[0:5].strip()
            res_name = line[5:8].strip().upper()
            if res_num not in seen_residues:
                seen_residues.add(res_num)
                aa = AA_THREE_TO_ONE.get(res_name, "X")
                sequence.append(aa)
    return "".join(sequence)



def make_fasta(input_file, output_file=None):
    input_path = Path(input_file)
    file_ext = input_path.suffix.lower()

    if file_ext == ".pdb":
        sequence = extract_sequence_from_pdb(input_file)
    elif file_ext == ".gro":
        sequence = extract_sequence_from_gro(input_file)
    else:
        raise ValueError("Unsupported file format. Use .pdb or .gro")

    if not output_file:
        output_file = input_path.with_suffix(".fasta")

    with open(output_file, "w") as fasta:
        fasta.write(f">{input_path.stem}\n")
        for i in range(0, len(sequence), 80):
            fasta.write(sequence[i : i + 80] + "\n")

    return output_file
    
    
# 17.06.2025
# added during NMRLipids meeting in Bergen
# by Tobi R
# FUNCTION TO CALCULATE THE SAXS SCATTERING PROFILE OF THE TRJ
#	needs an external version of crysol 
#		https://www.embl-hamburg.de/biosaxs/crysol.html
#		tested with version: crysol, ATSAS 3.1.3 (r14636)
#	INPUT: 
#		- gro_file; xtc_file: gro file and xtc file (nojump) for MDAnalysis
#		- dt_analysis_ps: sets a value in ps. This will be (roughlz) the 
#						  time steps for analzsis
#	OUTPUT:
#		-averaged SAXS profile (q-space) with standard deviation
#		-pandas dataframe
#		-3 columns (q in 1/A; mean in a.u.; sd in a.u.)

def calculate_SAXS_profile_crysol(gro_file, xtc_file,dt_analysis_ps=100):
    # Load structure and trajectory (PBC: nojump)

    u = mda.Universe(gro_file, xtc_file)
    
    # only select protein atoms
    protein_atoms = u.select_atoms("protein")
    
    # timesteps between analyzed frames (dt_analysis_ps) should be roughly 100 ps
    # 	find out the timestep in the trj 
    dt_trj_ps = u.trajectory.dt
    # get interval for frame analysis
    analysis_frame_interval = round(dt_analysis_ps/dt_trj_ps,0)
    
    # create pandas dataframe which stores the calculated SAXS profiles
    profiles = pd.DataFrame()
    
    # iterate over individual frames
    for ts in u.trajectory:
        # CHECK, IF CONSIDERED - only when frame_idx%analysis_frame_interval = 0
        # get current frame index
        frame_idx = ts.frame
        
        if frame_idx%analysis_frame_interval == 0:
            # PDB OUT
            # write out single PDB files
            filName_PDB = "frame_"+str(frame_idx)+".pdb"
            protein_atoms.write(filName_PDB)
            # for some reason, crysol expects a different naming of some atoms in pdb
            #	known issues for
            #		ILE and termini
            #	so for this use sed from command line, since this is much faster than 
            #		any python tool
            #	use subprocess for that
            # ILE fix
            subprocess.run("sed -i 's/CD  ILE/CD1 ILE/' "+ filName_PDB, shell=True)
            subprocess.run("sed -i 's/HD1 ILE/HD11 ILE/'" + filName_PDB, shell=True)
            subprocess.run("sed -i 's/HD2 ILE/HD12 ILE/'"+ filName_PDB, shell=True)
            subprocess.run("sed -i 's/HD3 ILE/HD13 ILE/'"+ filName_PDB, shell=True)
            # ILE fix
            subprocess.run("sed -i 's/O1  LYS/O   LYS/' "+ filName_PDB, shell=True) 
            subprocess.run("sed -i 's/O2  LYS/OXT LYS/' "+ filName_PDB, shell=True) 
            # TERMINI fix
            subprocess.run("sed -i 's/OC1/OXT/' "+ filName_PDB, shell=True)
            subprocess.run("sed -i 's/OT1/OXT/' "+ filName_PDB, shell=True)
            subprocess.run("sed -i '/.*OC2*/d' "+ filName_PDB, shell=True)
            subprocess.run("sed -i '/.*OT2*/d' "+ filName_PDB, shell=True)
            # HIS fix
            subprocess.run("sed -i 's/HIE/HIS/g' "+ filName_PDB, shell=True)
            subprocess.run("sed -i 's/HSP/HIS/g' "+ filName_PDB, shell=True)
            # glutamic acid and aspartate fix for low pH simulations
            subprocess.run("sed -i 's/GLH/GLU/g' "+ filName_PDB, shell=True)
            subprocess.run("sed -i 's/ASH/ASP/g' "+ filName_PDB, shell=True)
            subprocess.run("sed -i 's/HSD/HIS/g' "+ filName_PDB, shell=True)
            
            # RUN CRYSOL
            OUT = subprocess.run("crysol "+ filName_PDB +" -lm 50 -fb 18 -ns 101 -p profile_"+str(frame_idx), shell=True)
            
            # READ SAXS PROFILE FILE
            data = np.loadtxt("profile_"+str(frame_idx)+".abs",skiprows=1)
            tab = pd.DataFrame(data)
            tab.columns = ["q","Inten"]
            
            # SAVE FILES IN DATAFRAME
            prof_I = tab["Inten"]
            profiles = pd.concat([profiles,prof_I],axis=1)
            
            # CLEAN UP 
            os.remove("frame_"+str(frame_idx)+".pdb")
            os.remove("profile_"+str(frame_idx)+".alm")
            os.remove("profile_"+str(frame_idx)+".log")
            os.remove("profile_"+str(frame_idx)+".int")
            os.remove("profile_"+str(frame_idx)+".abs")
    
    # GET AVERAGE AND SD FOR SAXS PROFILE 
    # calculate the mean profile and the corresponding sd
    profile_mean = profiles.mean(axis=1)
    profile_sd = profiles.std(axis=1)
    
    # merge data and set column names
    res = pd.DataFrame([tab["q"],profile_mean,profile_sd]).transpose()
    res.columns = ["q[1/A]","mean_I(q)[a.u.]","sd_I(q)[a.u.]"]
    
    return(res)


# 18.06.2025
# added during NMRLipids meeting in Bergen
# by Tobi R
# FUNCTION TO CALCULATE THE SAXS SCATTERING PROFILE OF THE TRJ
#	needs the python package MAICoS
#		https://gitlab.com/maicos-devel/maicos
#		https://maicos.readthedocs.io/en/main/analysis-modules/saxs.html
#	INPUT: 
#		- gro_file; xtc_file: gro file and xtc file (nojump!!!) for MDAnalysis
#		- water_shell: if submitted as interger or float, all atoms within this
#					   value (distance to protein) will be considered for the
#					   hydration shell; otherwise only protein is considered 
#		- output_file: if true, file of calculated data will be saved in MAICoS format
#	OUTPUT:
#		-SAXS profile (q-space) of the trajectory
#		-pandas dataframe
#		-2 columns (q in 1/A; mean in a.u.)

def calculate_SAXS_profile_maicos(gro_file, xtc_file,water_shell=None,output_file=False):
    # Load structure and trajectory (PBC: nojump)
    u = mda.Universe(gro_file, xtc_file)
    if not hasattr(u.atoms, "elements"):
        u.guess_TopologyAttrs(to_guess=["elements"])
    
    # consider hydration shell or not
    #	considered: if hydration_shell is an integer or float
    #				this value will be used for cutoff (in A)
    #	not considered: any other datatype
    if type(water_shell) == int or type(water_shell)==float:
        protein = u.select_atoms("protein")
        int_water = u.select_atoms("(around "+str(water_shell)+" protein) and (not type DUMMY)", updating=True)
        sel_atoms = protein + int_water
        print("  NOTE: Water shell is considered.")
    else:
        sel_atoms = u.select_atoms("protein")
        print("  NOTE: Water shell is NOT considered.")
    
    # run the program:
    #	-since we use nojump simulations, we can set unwrap to false:
    #	-since most scattering profiles of IDPs are not larger than q=0.5, adjust:
    #		qmax = 0.5 / qmin = 0 / dq = 0.0025
    #	-see MAICoS documentation: https://maicos.readthedocs.io/en/main/analysis-modules/saxs.html
    # create the maicos object
    #print(sel_atoms)
    SAXS = maicos.Saxs(atomgroup=sel_atoms,unwrap=False,qmin=0,qmax=0.5005,dq=0.0025,jitter=10**(-3))
    
    # run the analysis
    profile = SAXS.run()
    
    # extract the calculated SAXS profile:
    scattering_vectors = profile.results.scattering_vectors
    intensity = profile.results.scattering_intensities
    
    # check, if data should be saved in maicos format
    if output_file:
        SAXS.save()
    
    # merge data for return and set column names
    res = pd.DataFrame([scattering_vectors,intensity]).transpose()
    res.columns = ["q[1/A]","I(q)[a.u.]"]
    
    return(res)
    
    
# 20.06.2025
# added during NMRLipids meeting in Bergen
# by Tobi R
# FUNCTION TO CALCULATE THE AVERAGED CHEMICAL SHIFTS OF THE TRJ
#	needs the external program sparta+
#		- https://spin.niddk.nih.gov/bax-apps/software/SPARTA+/
#		- path to sparta+ needs to be added to $PATH 
#		- after running install.com, the output needs to be added to ".cshrc"
#			in your "~/" path // 
#			if it does not exist, create it and add lines
#	INPUT: 
#		- gro_file; xtc_file: gro file and xtc file (nojump!!!) for MDAnalysis
#		- dt_analysis_ps: sets a value in ps. This will be (roughly) the 
#						  time steps for analysis
#		- be_quiet: can be True or False: If True, sparta+ output 
#					(including error messages) will be suppressed
#	OUTPUT:
#		- table of averaged chemical shifts with standard deviation over trj
#		- pandas dataframe
#		- 6 columns (residue ID; residue name; atom name; 
#			mean chemical shift in ppm, standard deviation(sd) of chemical shift in ppm
#	COMMENT:
#		- replaces the function: calculate_ChemShifts_sparta_OUTDATED
#		- here it writes out only a single PDB file for analysis
#		- solves disk space problem
#		- might be slover than the OUTDATED function

def calculate_ChemShifts_sparta_not_used(gro_file, xtc_file, dt_analysis_ps=100000,be_quiet=True):
    # Load structure and trajectory (PBC: nojump)
    u = mda.Universe(gro_file, xtc_file)

    print('CALCULATING!!!!!!!!!!!!!!!!')
    
    for res in u.select_atoms("protein").residues:
        if 190 <= res.resid <= 200:
            print(res.resid, res.resname)
    exit()
            
    # only select protein atoms
    protein_atoms = u.select_atoms("protein")
    
    # timesteps between analyzed frames (dt_analysis_ps) should be roughly 100 ps
    # 	find out the timestep in the trajectory 
    dt_trj_ps = u.trajectory.dt
    # get an interval for frame analysis
    analysis_frame_interval = round(dt_analysis_ps/dt_trj_ps,0)
    
    # create pandas dataframe which stores the calculated SAXS profiles
    all_shifts = pd.DataFrame()
    
    # iterate over individul frames
    for ts in u.trajectory:
        # CHECK, IF CONSIDERED - only when frame_idx%analysis_frame_interval = 0
        # get current frame index
        frame_idx = ts.frame
        
        if frame_idx%analysis_frame_interval == 0:
            # PDB OUT
            # write out single PDB files
            filName_PDB = "frame_"+str(frame_idx)+".pdb"
            protein_atoms.write(filName_PDB)
            # RUN SPARTA+
            if be_quiet:
                shell_command = "sparta+ -in " +filName_PDB+ " -out pred_"+ str(frame_idx) +".tab > /dev/null 2>&1"
            else:
                shell_command = "sparta+ -in " +filName_PDB+ " -out pred_"+ str(frame_idx) +".tab"
            OUT = subprocess.run(shell_command, shell=True)
            
            # READ SAXS PROFILE FILE
            tab = pd.read_csv("pred_"+ str(frame_idx) +".tab",delim_whitespace=True, skiprows=28, header=None)
            tab.columns=['RESID', 'RESNAME', 'ATOMNAME', 'SS_SHIFT', 'SHIFT', 'RC_SHIFT', 'HM_SHIFT', 'EF_SHIFT', 'SIGMA']
            
            # SAVE FILES IN DATAFRAME
            shifts = tab["SHIFT"]
            all_shifts = pd.concat([all_shifts,shifts],axis=1)
            
            # CLEAN UP 
            os.remove("frame_"+str(frame_idx)+".pdb")
            os.remove("pred_"+str(frame_idx)+".tab")
            os.remove("struct.tab")
            
    # GET AVERAGE AND SD SAXS PROFILE 
    # calculate the mean profile and the corresponding sd
    shifts_mean = all_shifts.mean(axis=1)
    shifts_sd = all_shifts.std(axis=1)
    
    # merge data and set column names
    res = pd.DataFrame([tab["RESID"],tab["RESNAME"],tab["ATOMNAME"],shifts_mean,shifts_sd]).transpose()
    res.columns = ["ResID","ResName","AtomName","ShiftMean[ppm]","ShiftSD[ppm]"]
    
    return(res)
    
    
# 19.06.2025
# added during NMRLipids meeting in Bergen
# by Tobi R
# FUNCTION TO CALCULATE THE AVERAGED CHEMICAL SHIFTS OF THE TRJ
#	needs the python package mdtraj
#		https://www.mdtraj.org/1.9.8.dev0/installation.html
#	needs the external program sparta+
#		- https://spin.niddk.nih.gov/bax-apps/software/SPARTA+/
#		- path to sparta+ needs to be added to $PATH 
#		- after running install.com, the output needs to be added to ".cshrc"
#			in your "~/" path // 
#			if it does not exist, create it and add lines
#	INPUT: 
#		- gro_file; xtc_file: gro file and xtc file (nojump!!!) for MDAnalysis
#		- dt_analysis_ps: sets a value in ps. This will be (roughly) the 
#						  time steps for analzsis
#	OUTPUT:
#		-table of averaged chemical shifts with standard deviation over trj
#		-pandas dataframe
#		-3 columns (atom/nuclei name; mean chemical shift, standard deviation(sd) of chemical shift
#	KNOWN ISSUES:
#		- seems that the implementation in mdtraj writes out the whole trj
#			in PDB files and then handles this files with sparta+
#		- this results in the issue, that we can out of disk space; 
#			analysis of a single trj requieres easily >100 GB
#		- files are saved in an unknown location, so if this code crashes, 
#			they will not be deleted
#		- SOLUTION: Use a different implementation: calculate_ChemShifts_sparta

def calculate_ChemShifts_sparta(gro_file, xtc_file, dt_analysis_ps=1000):

    # in this function we use mdtraj and NOT MDAnalysis
    
    # LOAD DATA
    # load trj with  mdtraj
    traj = mdtraj.load(xtc_file, top=gro_file)

    # GET PROTEINE ONLY TRJ
    idx_prot_atoms = traj.topology.select('protein')
    # slice trajectory to keep only protein atoms
    traj_just_prot = traj.atom_slice(idx_prot_atoms)

    for residue in traj_just_prot.topology.residues:
        if 190 <= residue.resSeq <= 200:
            print(residue.resSeq, residue.name)

    
    # ADJUST TIME STEPS FOR ANALYSIS
    # timesteps between analyzed frames (dt_analysis_ps) should be roughly 100 ps
    # 	find out the timestep in the trajectory 
    dt_trj_ps = traj_just_prot.time[1]-traj_just_prot.time[0]
    # get an interval for frame analysis
    analysis_frame_interval = int(round(dt_analysis_ps/dt_trj_ps,0))
    # apply to trajectory
    traj_just_prot = traj_just_prot[::analysis_frame_interval]

    
    print('loaded')
    
    
    
    # RUN SPARTA
    ChemShifts_all_frames = mdtraj.chemical_shifts_spartaplus(traj_just_prot, rename_HN=True)
    
    # AVERAGE RESULTS
    # shift_all_frames is a pandas dataframe:
    #	rows are the individual atoms/nuclei in the protein
    #	columns are the individual frames of the traj
    # so calculate the mean/sd over each row
    mean_ChemShifts = ChemShifts_all_frames.mean(axis=1)
    # get SD
    sd_ChemShifts = ChemShifts_all_frames.std(axis=1)
    
    # PREPARE DATA FOR RETURN
    res = pd.DataFrame([mean_ChemShifts,sd_ChemShifts]).transpose()
    res.columns = ["meanChemShifts[ppm]","SDChemShifts[ppm]"]
    
    return(res)




import re
import yaml
import numpy as np

relaxation_accuracies = {
    "R1": 0.18,
    "R2": 3.8,
    "hetNOE": 0.1,
}


def calculate_spin_relaxation_time_chi2(spin_relaxation_time_file, experimental_data_file):

    with open(spin_relaxation_time_file, "r") as file:
        spin_relaxation_times = yaml.safe_load(file)

    with open(experimental_data_file, "r") as file:
        experimental_data = yaml.safe_load(file)

    rounded_data = {}
    for residue, freq_dict in experimental_data.items():
        new_freq_dict = {}
        for freq, values in freq_dict.items():
            rounded_freq = round(float(freq) / 10) * 10
            new_freq_dict[rounded_freq] = values
        rounded_data[residue] = new_freq_dict
    experimental_data = rounded_data

    differences = {}
    for residue in spin_relaxation_times:

        # --- Resolve experimental residue key ---
        if residue in experimental_data:
            exp_res = experimental_data[residue]
        else:
            res_num = int(re.sub(r"\D", "", residue))
            if res_num in experimental_data:
                exp_res = experimental_data[res_num]
            else:
                print(f"Skipping {residue}: no experimental data")
                continue

        calc_res = spin_relaxation_times[residue]

        # --- Find common magnetic fields ---
        common_fields = set(calc_res.keys()) & set(exp_res.keys())

        if not common_fields:
            print(f"Skipping {residue}: no common magnetic fields")
            continue

        differences[residue] = {}

        for field in common_fields:
            calc_data = calc_res[field]
            exp_data = exp_res[field]

            if 'T1' in calc_data and 'T1' in exp_data:
                differences[residue]['R1'] = (
                    1 / calc_data['T1']['value'] - 1 / exp_data['T1']['value']
                )

            if 'T2' in calc_data and 'T2' in exp_data:
                differences[residue]['R2'] = (
                    1 / calc_data['T2']['value'] - 1 / exp_data['T2']['value']
                )

            if 'hetNOE' in calc_data and 'hetNOE' in exp_data:
                differences[residue]['hetNOE'] = (
                    calc_data['hetNOE']['value'] - exp_data['hetNOE']['value']
                )

    if not differences:
        differences = compute_differences(spin_relaxation_times, experimental_data)

    # --- chi² = sum((calc - exp)² / sigma²) ---
    chi2 = {}
    chi2_reduced = {}

    for key, sigma in relaxation_accuracies.items():
        terms = [
            (res[key] / sigma) ** 2
            for res in differences.values()
            if key in res
        ]
        if terms:
            chi2[key] = float(np.sum(terms))
            chi2_reduced[key] = chi2[key] / len(terms)   # chi² per data point

    chi2['reduced'] = chi2_reduced
    chi2['differences'] = differences

    return chi2






def calculate_spin_relaxation_time_RMSD(spin_relaxation_time_file,experimental_data_file):

    with open(spin_relaxation_time_file, "r") as file:
        spin_relaxation_times = yaml.safe_load(file)

    with open(experimental_data_file, "r") as file:
        experimental_data = yaml.safe_load(file)

    rounded_data = {}
    for residue, freq_dict in experimental_data.items():
        new_freq_dict = {}
        for freq, values in freq_dict.items():
            rounded_freq = round(float(freq)/10)*10
            new_freq_dict[rounded_freq] = values
        rounded_data[residue] = new_freq_dict

    experimental_data = rounded_data
    #print(experimental_data)
        
    differences = {}
    for residue in spin_relaxation_times:
#        for magnetic_field in spin_relaxation_times[residue]:

#            # Try resname and number
#            try:
#                differences[residue] = {
#                    'R1': 1/spin_relaxation_times[residue][magnetic_field]['T1']['value'] - 1/experimental_data[residue][magnetic_field]['T1']['value'],
#                    'R2': 1/spin_relaxation_times[residue][magnetic_field]['T2']['value'] - 1/experimental_data[residue][magnetic_field]['T2']['value'],
#                    'hetNOE': spin_relaxation_times[residue][magnetic_field]['hetNOE']['value'] - experimental_data[residue][magnetic_field]['hetNOE']['value']
#                }
#                continue
#            except Exception as e:
#                print("Error:", e)
#                pass

#             # Try only number
#            try:
#                differences[residue] = {
#                    'R1': 1/spin_relaxation_times[residue][magnetic_field]['T1']['value'] - 1/experimental_data[int(re.sub(r"\D", "", residue))][magnetic_field]['T1']['value'],
#                    'R2': 1/spin_relaxation_times[residue][magnetic_field]['T2']['value'] - 1/experimental_data[int(re.sub(r"\D", "", residue))][magnetic_field]['T2']['value'],
#                    'hetNOE': spin_relaxation_times[residue][magnetic_field]['hetNOE']['value'] - experimental_data[int(re.sub(r"\D", "", residue))][magnetic_field]['hetNOE']['value#']
#                }
#                continue
#            except:
#                pass

           
#            print('Calculation of difference failed for ' + residue + " " + re.sub(r"\D", "", residue))
#            continue

        # --- Resolve experimental residue key ---
        #print(residue,experimental_data)
        if residue in experimental_data:
            exp_res = experimental_data[residue]
        else:
            res_num = int(re.sub(r"\D", "", residue))
            if res_num in experimental_data:
                exp_res = experimental_data[res_num]
            else:
                print(f"Skipping {residue}: no experimental data")
                continue

        calc_res = spin_relaxation_times[residue]

        # --- Find common magnetic fields ---
        #print(calc_res.keys(), exp_res.keys())
        common_fields = set(calc_res.keys()) & set(exp_res.keys())

        if not common_fields:
            print(f"Skipping {residue}: no common magnetic fields")
            continue

        differences[residue] = {}

        # --- Loop over shared fields ---
        for field in common_fields:

            calc_data = calc_res[field]
            exp_data = exp_res[field]

            #print(calc_data)
            #print(exp_data)

            #differences[residue][field] = {}
            #differences[residue] = {}

            # --- R1 ---
            if 'T1' in calc_data and 'T1' in exp_data:
                differences[residue]['R1'] = (
                    1 / calc_data['T1']['value'] -
                    1 / exp_data['T1']['value']
                )

                # --- R2 ---
            if 'T2' in calc_data and 'T2' in exp_data:
                differences[residue]['R2'] = (
                    1 / calc_data['T2']['value'] -
                    1 / exp_data['T2']['value']
                )

            # --- hetNOE ---
            if 'hetNOE' in calc_data and 'hetNOE' in exp_data:
                differences[residue]['hetNOE'] = (
                    calc_data['hetNOE']['value'] -
                    exp_data['hetNOE']['value']
                )

        print(f"{residue}: processed fields {sorted(common_fields)}")

        
    if not differences:
        differences = compute_differences(spin_relaxation_times, experimental_data)                
        
    RMSDs = {}

    for i in differences:
        print(i)
        print(differences[i])
        
    values = []
    for residue in differences:
        #print(residue)
        #print(differences[residue])
        if 'R1' in differences[residue]:
            values.append(differences[residue]['R1']**2)
    RMSDs['R1'] = np.sqrt(sum(values) / len(values))

    values = []
    for residue in differences:
        if 'R2' in differences[residue]:
            values.append(differences[residue]['R2']**2)
    RMSDs['R2'] =  np.sqrt(sum(values) / len(values))

    values = []
    for residue in differences:
        if 'hetNOE' in differences[residue]:
            values.append(differences[residue]['hetNOE']**2)
    RMSDs['hetNOE'] =  np.sqrt(sum(values) / len(values))

    RMSDs['differences'] = differences
    
    return(RMSDs)
    

import re
from Bio import pairwise2


# -----------------------------
# Helper
# -----------------------------
def get_resname(residue):
    return re.sub(r"\d+", "", str(residue))



# -----------------------------
# MAIN FUNCTION
# -----------------------------

def compute_differences(spin_relaxation_times, experimental_data):

    from Bio.pairwise2 import align
    from Bio.SeqUtils import seq1
    import re

    # -----------------------------
    # Sort residues
    # -----------------------------
    ref_residues_sorted = sorted(
        spin_relaxation_times.keys(),
        key=lambda x: int(re.sub(r"\D", "", str(x)))
    )

    exp_residues_sorted = sorted(
        experimental_data.keys(),
        key=lambda x: int(re.sub(r"\D", "", str(x)))
    )

    # -----------------------------
    # Convert to 1-letter sequences
    # -----------------------------
    def safe_seq1(res):
        """
        Converts residue name (e.g. 'SER', 'ALA') → 'S', 'A'
        Handles already-converted or unexpected formats safely.
        """
        try:
            aa = seq1(res)
            return aa if aa else "X"
        except Exception:
            return "X"

    ref_sequence = "".join(safe_seq1(get_resname(r)) for r in ref_residues_sorted)
    exp_sequence = "".join(safe_seq1(get_resname(r)) for r in exp_residues_sorted)

    # -----------------------------
    # Align sequences
    # -----------------------------
    alignments = align.globalxx(exp_sequence, ref_sequence)
    aligned_exp, aligned_ref = alignments[0].seqA, alignments[0].seqB

    # -----------------------------
    # Build mapping
    # -----------------------------
    exp_to_ref = {}

    ref_index = 0
    exp_index = 0

    for exp_res, ref_res in zip(aligned_exp, aligned_ref):

        if ref_res != "-":
            ref_residue = ref_residues_sorted[ref_index]
        else:
            ref_residue = None

        if exp_res != "-":
            exp_residue = exp_residues_sorted[exp_index]

            if ref_residue is not None:
                exp_to_ref[exp_residue] = ref_residue

        if ref_res != "-":
            ref_index += 1
        if exp_res != "-":
            exp_index += 1

    # -----------------------------
    # Compute differences (IMPORTANT FIX HERE)
    # -----------------------------
    differences = {}

    # use mapped residues (NOT raw ref loop)
    for exp_residue, ref_residue in exp_to_ref.items():

        if ref_residue not in spin_relaxation_times:
            continue
        if exp_residue not in experimental_data:
            continue
        for magnetic_field in spin_relaxation_times[ref_residue]:

            if magnetic_field not in experimental_data[exp_residue]:
                continue
            
            try:
                differences[ref_residue] = {
                    'R1': (
                        1 / spin_relaxation_times[ref_residue][magnetic_field]['T1']['value']
                        - 1 / experimental_data[exp_residue][magnetic_field]['T1']['value']
                    ),

                    'R2': (
                        1 / spin_relaxation_times[ref_residue][magnetic_field]['T2']['value']
                        - 1 / experimental_data[exp_residue][magnetic_field]['T2']['value']
                    ),

                    'hetNOE': (
                        spin_relaxation_times[ref_residue][magnetic_field]['hetNOE']['value']
                        - experimental_data[exp_residue][magnetic_field]['hetNOE']['value']
                    )
                }

            except KeyError as e:
                print(f"Missing data for ref={ref_residue}, exp={exp_residue}: {e}")

    return differences



def convert_original_to_nested_dict(data: dict) -> dict:
    """
    Convert the original nested dict:
    {'meanChemShifts[ppm]': {(1, 'C'): 174.59, (1, 'CA'): 58.19, ...}}

    directly into:
    {
      1: {"C": 174.59, "CA": 58.19, "CB": 63.19},
      2: {"C": 174.76, "N": 120.67}
    }
    """
    inner_dict = next(iter(data.values()))
    nested_dict = defaultdict(dict)
    for (residue, atom), value in inner_dict.items():
        nested_dict[residue][atom] = value
    return dict(nested_dict)



def parse_star_file(filename):
    """
    Parses chemical shift data from a NMR-star file
    """
    atom_map = {
        "C": "C",
        "CA": "CA",
        "CB": "CB",
        "HA": "HA",
        "H": "H",
        "HA2": "HA",
        "HA3": "HA",
        "Hα": "HA",
        "N":"N",
    }
    shifts = {}
    with open(filename, "r") as f:
        lines = f.readlines()
    current_loop = []
    in_loop = False
    tags = []
    for line in lines:
        line = line.strip()
        if line.startswith("loop_"):
            in_loop = True
            current_loop = []
            tags = []
        elif in_loop and line.startswith("_Atom_chem_shift"):
            tags.append(line)
        elif in_loop and line == "stop_":
            # Parse collected loop
            for row in current_loop:
                if len(row) != len(tags):
                    continue
                try:
                    row_dict = dict(zip(tags, row))
                    resname = row_dict["_Atom_chem_shift.Comp_ID"]
                    res = str(int(row_dict["_Atom_chem_shift.Seq_ID"])) + resname
                    atom = row_dict["_Atom_chem_shift.Atom_ID"]
                    val = float(row_dict["_Atom_chem_shift.Val"])
                    mapped_atom = atom_map.get(atom.upper(), None)
                    if mapped_atom:
                        shifts.setdefault(res, {})[mapped_atom] = val
                except Exception:
                    continue
            in_loop = False
        elif in_loop:
            # Split line into fields
            row = line.split()
            if row:
                current_loop.append(row)
    return shifts



def load_experimental_chemical_shifts(system, databankPath):
    """
    Returns:
        exp_data (dict)
        ExperimentalFile (bool)
    """

    chemical_shift_paths = system['EXPERIMENT']['chemical_shift']['path']

    # --------------------------------------------------
    # Priority 1: Preprocessed chemical_shifts.yaml
    # --------------------------------------------------
    if len(chemical_shift_paths) > 0:
        experiment_path = (
            databankPath
            + 'Data/Experiments/chemical_shift/'
            + chemical_shift_paths[0]
        )

        chemical_shift_experimental_file = (
            experiment_path + '/chemical_shifts.yaml'
        )

        if os.path.exists(chemical_shift_experimental_file):
            print(
                f"Loading experimental chemical shifts from "
                f"{chemical_shift_experimental_file}"
            )

            with open(chemical_shift_experimental_file) as f:
                exp_data = yaml.safe_load(f)

            return exp_data, True

    # --------------------------------------------------
    # Priority 2: Download and parse BMRB
    # --------------------------------------------------
    if len(chemical_shift_paths) > 0:
        for BMRBid in chemical_shift_paths:
            print(chemical_shift_experimental_file," not found, fetching from ", BMRBid)

            id_number = re.search(r'\d+', BMRBid).group()
            bmrb_local_file = download_NMR_star_file(id_number)

            if BMRBid == 'BMRBid16300':
                break

            exp_data = parse_star_file(bmrb_local_file)

            if exp_data:
                return exp_data, True

    # --------------------------------------------------
    # Priority 3: Spin-relaxation source
    # --------------------------------------------------
    print("Trying to get chemical shifts from the spin relaxation data source")

    try:
        if "BMRBid" in system['EXPERIMENT']['spin_relaxation']['path'][0]:

            BMRBid = (
                system['EXPERIMENT']['spin_relaxation']['path'][0]
                .replace            )

            bmrb_local_file = download_NMR_star_file(BMRBid)
            exp_data = parse_star_file(bmrb_local_file)

            return exp_data, True

    except Exception:
        pass

    print("Experimental chemical shift data file not found")
    return {}, False

def calculate_chemical_shift_rmsd(
    sim_file,
    exp_data,
    nuclei=("C", "CA", "CB", "HA", "H", "N")
):
    """
    Calculate chemical-shift RMSDs.
    """

    with open(sim_file) as f:
        sim_data = yaml.safe_load(f)

    sim_residues_all = set(sim_data.keys())

    # Only compare residues present in simulation
    exp_data_filtered = {
        res: atoms
        for res, atoms in exp_data.items()
        if res in sim_residues_all
    }

    exp_residues = sorted(exp_data_filtered.keys())

    return compute_rmsd_chemical_shift(
        sim_data,
        exp_data_filtered,
        nuclei,
        exp_residues,
    )


def compute_rmsd_chemical_shift(sim_data, exp_data, nuclei, residues):
    """
    Compute RMSD values of chemical shifts per nucleus, along with per-residue differences.

    Parameters
    ----------
    sim_data : dict
        Dictionary with simulated chemical shifts.
        Format: {residue_number: {nucleus: value}}
    exp_data : dict
        Dictionary with experimental chemical shifts.
        Format: {residue_number: {nucleus: value}}
    nuclei : list of str
        List of nucleus types to evaluate (e.g. ["C", "CA", "CB"]).
    residues : list of int
        Residues to consider for the RMSD calculation.

    Returns
    -------
    dict
        Dictionary with the following structure:
        {
            "C": <RMSD value for nucleus C>,
            "CA": <RMSD value for nucleus CA>,
            ...
            "differences": {
                <residue_number>: {
                    "C": <sim - exp>,
                    "CA": <sim - exp>,
                    ...
                },
                ...
            }
        }

        Notes:
        - RMSDs are computed as sqrt(mean((sim - exp)^2)) across the selected residues.
        - If a simulated or experimental value is missing, the difference is stored as None
          and excluded from the RMSD calculation.
    """
    result = {"differences": {}}

    # Initialize empty difference dict for each residue
    for res in residues:
        result["differences"][res] = {}

    # Compute per-nucleus RMSD and per-residue differences
    for nucleus in nuclei:
        diff_sq = []
        for res in residues:
            sim_val = sim_data.get(res, {}).get(nucleus, None)
            exp_val = exp_data.get(res, {}).get(nucleus, None)

            print(res)
            
            if sim_val is not None and exp_val is not None:
                diff = sim_val - exp_val
                if diff < 5:
                    diff_sq.append(diff**2)
                    result["differences"][res][nucleus] = diff
                else:
                    result["differences"][res][nucleus] = None    
            else:
                result["differences"][res][nucleus] = None

        # Store RMSD for this nucleus at the top level
        if diff_sq:
            result[nucleus] = math.sqrt(np.mean(diff_sq))
        else:
            result[nucleus] = None

    return result



import yaml
import numpy as np

# Uncertainties in ppm. PLACEHOLDERS: replace with the values for your predictor.
chemical_shift_accuracies = {
    'C': 1.5,
    'CA': 1.0,
    'CB': 1.3,
    'H': 0.55,
    'HA': 0.3,
    'N': 2.5
}


def calculate_chemical_shift_chi2(
    sim_file,
    exp_data,
    nuclei=("C", "CA", "CB", "HA", "H", "N"),
    accuracies=chemical_shift_accuracies,
    outlier_cutoff=5.0,
):
    """
    Calculate chemical-shift chi² per nucleus.

    Parameters
    ----------
    sim_file : str
        YAML file with simulated shifts: {residue: {nucleus: value}}.
    exp_data : dict
        Experimental shifts: {residue: {nucleus: value}}.
    nuclei : iterable of str
        Nuclei to evaluate.
    accuracies : dict
        Uncertainty (sigma, in ppm) per nucleus.
    outlier_cutoff : float
        Differences with |sim - exp| >= cutoff (ppm) are stored as None
        and excluded from chi².

    Returns
    -------
    dict
        {
            "<nucleus>": chi² (None if no data),
            "reduced": {"<nucleus>": chi²/N, ...},
            "n_points": {"<nucleus>": N, ...},
            "differences": {residue: {nucleus: sim - exp or None}, ...}
        }
    """
    with open(sim_file) as f:
        sim_data = yaml.safe_load(f)

    # Only compare residues present in both simulation and experiment
    residues = sorted(set(sim_data) & set(exp_data))

    result = {
        "reduced": {},
        "n_points": {},
        "differences": {res: {} for res in residues},
    }

    for nucleus in nuclei:
        sigma = accuracies[nucleus]
        terms = []

        for res in residues:
            sim_val = sim_data[res].get(nucleus)
            exp_val = exp_data[res].get(nucleus)

            if sim_val is None or exp_val is None:
                result["differences"][res][nucleus] = None
                continue

            diff = sim_val - exp_val
            if abs(diff) < outlier_cutoff:
                terms.append((diff / sigma) ** 2)
                result["differences"][res][nucleus] = diff
            else:
                result["differences"][res][nucleus] = None

        n = len(terms)
        result[nucleus] = float(np.sum(terms)) if n else None
        result["reduced"][nucleus] = result[nucleus] / n if n else None
        result["n_points"][nucleus] = n

    return result




import os
import shutil
import requests

def download_NMR_star_file(BMRBid):
    bmrb_url = (
        "https://bmrb.io/ftp/pub/bmrb/entry_directories/bmr"
        + BMRBid
        + "/bmr"
        + BMRBid
        + "_3.str"
    )

    # Chemical shift directory
    cs_path = os.path.join(
        NMLDB_EXP_PATH,
        "chemical_shift",
        "BMRBid" + str(BMRBid),
    )
    os.makedirs(cs_path, exist_ok=True)

    # Spin relaxation directory
    relaxation_path = os.path.join(
        NMLDB_EXP_PATH,
        "spin_relaxation",
        "BMRBid" + str(BMRBid),
    )
    os.makedirs(relaxation_path, exist_ok=True)

    # Local filenames
    bmrb_local_file = cs_path + "/bmr" + BMRBid + ".str"
    relaxation_local_file = relaxation_path + "/bmr" + BMRBid + ".str"

    # Download if chemical-shift copy does not exist
    if not os.path.exists(bmrb_local_file):
        print("Downloading BMRB NMR-STAR file to", bmrb_local_file)

        r = requests.get(bmrb_url)
        r.raise_for_status()

        with open(bmrb_local_file, "wb") as f:
            f.write(r.content)

        print("NMR-star file downloaded to", bmrb_local_file)

    # Copy to spin-relaxation directory
    if not os.path.exists(relaxation_local_file):
        shutil.copy2(bmrb_local_file, relaxation_local_file)
        print("Copied NMR-star file to", relaxation_local_file)

    return bmrb_local_file

def download_NMR_star_file_old(BMRBid):
    bmrb_url = "https://bmrb.io/ftp/pub/bmrb/entry_directories/bmr" + BMRBid +"/bmr" + BMRBid + "_3.str"
    exp_data_path = '../../Data/Experiments/chemical_shift/BMRBid' + BMRBid
    os.makedirs(exp_data_path, exist_ok=True)
    bmrb_local_file = exp_data_path + "/bmr" + BMRBid + ".str"
    
    if not os.path.exists(bmrb_local_file):
        print("Downloading BMRB NMR-STAR file to ",  bmrb_local_file)
        r = requests.get(bmrb_url)
        r.raise_for_status()
        with open(bmrb_local_file, "wb") as f:
            f.write(r.content)
                
        print("NMR-star file downloaded to ", bmrb_local_file)

    return bmrb_local_file


def extract_chemical_shift_experiment_name_from_star(star_file_path):
    """
    Extracts all experiment names from the _Chem_shift_experiment loop of an NMR-STAR file.
    Handles both quoted and unquoted experiment names.

    Parameters
    ----------
    star_file_path : str
        Path to the NMR-STAR file.

    Returns
    -------
    list[str]
        List of extracted experiment names (empty list if none found).
    """
    with open(star_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    in_chem_shift_loop = False
    experiment_names = []

    for line in lines:
        line = line.strip()

        # Activate only after finding the Chem_shift_experiment section
        if line.startswith("_Chem_shift_experiment.Experiment_ID"):
            in_chem_shift_loop = True
            continue

        # Stop reading once we reach the end of the loop
        if in_chem_shift_loop and line.startswith("stop_"):
            break

        # Skip headers
        if in_chem_shift_loop and line.startswith("_Chem_shift_experiment."):
            continue

        # Match data lines: first column = ID (integer)
        if in_chem_shift_loop and re.match(r"^\d+\s+", line):
            # Split safely by whitespace but preserve quoted strings if any
            parts = re.findall(r"(?:'[^']*'|\"[^\"]*\"|\S+)", line)
            if len(parts) >= 2:
                name = parts[1].strip("'\"")  # remove quotes if present
                experiment_names.append(name)

    return experiment_names


from Bio import SeqIO

# One-letter to three-letter amino acid code mapping
AA_MAP = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


from io import StringIO


def gro_to_residue_dict(gro_file):
    """
    Read a GROMACS .gro file and return a dictionary:

        {residue_number: residue_name}

    Example:
        {194: 'SER', 195: 'ASN', ...}
    """

    residue_dict = {}

    with open(gro_file) as f:
        lines = f.readlines()

    # Skip title and atom count, skip final box line
    for line in lines[2:-1]:

        try:
            resid = int(line[:5])
            resname = line[5:10].strip()

            # Store each residue only once
            residue_dict.setdefault(resid, resname)

        except ValueError:
            continue

    return residue_dict


def fasta_string_to_residue_dict(fasta_str):
    """
    Converts a raw FASTA sequence (with or without header) into
    {residue_number: three_letter_code}.
    """
    fasta_str = fasta_str.strip().upper()

    # Remove FASTA header if present
    if fasta_str.startswith(">"):
        lines = fasta_str.splitlines()[1:]
        seq = "".join(lines)
    else:
        seq = fasta_str.replace("\n", "")

    if not seq:
        raise ValueError("No sequence data found in FASTA string.")

    # Map residues
    return {i + 1: AA_MAP.get(res, "UNK") for i, res in enumerate(seq)}



def fasta_to_residue_dict(fasta_path):
    """
    Reads a FASTA file and returns a dictionary:
    {residue_number: three_letter_code}
    """
    # Parse the FASTA file (takes first sequence if multiple)
    record = next(SeqIO.parse(fasta_path, "fasta"))
    seq = str(record.seq).upper()

    # Build residue number → 3-letter code dictionary
    res_dict = {i + 1: AA_MAP.get(res, "UNK") for i, res in enumerate(seq)}

    return res_dict



def percentage_over_accuracy(accuracy,value):
    ratio = abs(value)/accuracy
    if ratio > 1:
        return ratio-1
    else:
        return 0

def plot_quality_heatmap(data_dict, save_path, vmax=None):
    """
    Create a traffic-light style heatmap showing quality metrics for each residue and nucleus.

    Parameters
    ----------
    data_dict : dict
        Dictionary where keys are residues (e.g., "99GLN") or "Averages",
        and values are dicts mapping nuclei (e.g., "CA", "N", "Sum") to scores.

    save_path : str
        Path where the generated heatmap image will be saved.

    vmax : float, optional
        Maximum value for the color scale. If None, scale automatically to data range.
        Useful for comparing multiple heatmaps with consistent color limits.
    """

    # --- Prepare data ---
    df = pd.DataFrame(data_dict).T

    # Remove "Averages" row temporarily for sorting residues numerically
    if "Averages" in df.index:
        averages = df.loc["Averages"]
        df = df.drop("Averages")
    else:
        averages = None

    # Sort residues numerically if possible
    def residue_sort_key(name):
        if isinstance(name, str):
            match = re.match(r"(\d+)", name)
            if match:
                return int(match.group(1))
        return float("inf")

    df = df.loc[sorted(df.index, key=residue_sort_key)]

    # Add Averages back to the end
    if averages is not None:
        df.loc["Averages"] = averages

    # --- Transpose for plotting (residues on x-axis, nuclei on y-axis) ---
    df_t = df.T

    df_t = df_t +1
    
    df_t.to_csv(save_path.replace(".png", ".csv"))
    
    # --- Plot ---
    plt.figure(figsize=(10, 5))
    ax = sns.heatmap(
        df_t,
        cmap="RdYlGn_r",        # traffic-light color scheme (green = good, red = bad)
        cbar=True,
        linewidths=0.5,
        vmax=vmax               # 👈 fixed color scale if provided
    )
    ax.set_xlabel("Residue", fontsize=20)
    #ax.set_ylabel("Nucleus", fontsize=20)
    if 'chemical' in save_path:
        ax.set_title("Chemical shift quality", fontsize=20)
    else:
        ax.set_title("Spin relaxation quality", fontsize=20)
    plt.xticks(rotation=90, fontsize=10)
    plt.yticks(rotation=0, fontsize=18)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def evaluate_chemical_shift_quality(system, atom_accuracies):
    """
    Evaluate chemical shift quality for a given system.

    Parameters
    ----------
    system : dict
        Dictionary containing simulation info with keys:
        - 'TRJ': trajectory identifier
        - 'ID': system ID
        - 'path': relative path to data folder
        - 'EXPERIMENT': includes 'chemical_shift' -> 'alignment_score'

    atom_accuracies : dict
        Mapping from nucleus (e.g. 'C', 'CA', 'N', ...) to accuracy thresholds.

    percentage_over_accuracy : callable
        Function taking (accuracy, rmsd_value) -> quality percentage.

    plot_quality_heatmap : callable
        Function taking (data_dict, save_path) to create and save a heatmap.

    Returns
    -------
    str
        Path to the generated quality heatmap file.
    """

    print(system["TRJ"], system["ID"], system["EXPERIMENT"]["chemical_shift"]["alignment_score"])

    # --- Set up file paths ---
    data_folder = os.path.join("../../Data/Simulations", system["path"])
    chemical_shifts_file_rmsd = os.path.join(data_folder, "chemical_shift_rmsd.yaml")

    if not os.path.exists(chemical_shifts_file_rmsd):
        print(f"⚠️ Missing file: {chemical_shifts_file_rmsd}")
        return None

    quality_evaluation_file = os.path.join(data_folder, "chemical_shift_quality.yaml")
    quality_heatmap_file = os.path.join(data_folder, "chemical_shift_quality_heatmap.png")

    # --- Initialize quality dict ---
    quality = {"Averages": {}}

    # --- Load RMSD data ---
    with open(chemical_shifts_file_rmsd) as f:
        rmsds = yaml.safe_load(f)

    # --- Compute quality measures ---
    for key in rmsds.keys():
        if key == "differences":
            for residue, values in rmsds[key].items():
                if residue not in quality:
                    quality[residue] = {}
                res_sum = 0
                for nuclei, value in values.items():
                    if value is None:
                        continue
                    accuracy = atom_accuracies.get(nuclei)
                    if accuracy is None:
                        continue
                    score = percentage_over_accuracy(accuracy, value)
                    quality[residue][nuclei] = score
                    res_sum += score
                #quality[residue]["Sum"] = res_sum
        else:
            value = rmsds[key]
            if value is None:
                continue
            accuracy = atom_accuracies.get(key)
            if accuracy is None:
                continue
            quality["Averages"][key] = percentage_over_accuracy(accuracy, value)

    # --- Write YAML output ---
    with open(quality_evaluation_file, "w") as f:
        yaml.dump(quality, f, sort_keys=True)

    # --- Generate heatmap ---
    print(f"🧩 Generating heatmap: {quality_heatmap_file}")
    plot_quality_heatmap(quality, quality_heatmap_file,4)
    print("✅ Heatmap saved successfully.")

    return quality_heatmap_file

def evaluate_spin_relaxation_quality(system, relaxation_accuracies):
    """
    Evaluate spin relaxation quality (R1, R2, hetNOE) for a given system.

    Parameters
    ----------
    system : dict
        Dictionary containing simulation info with keys:
        - 'TRJ': trajectory identifier
        - 'ID': system ID
        - 'path': relative path to data folder
        - 'EXPERIMENT': includes 'relaxation' -> 'alignment_score'

    relaxation_accuracies : dict
        Mapping from relaxation type ('R1', 'R2', 'hetNOE') to accuracy thresholds.

    percentage_over_accuracy : callable
        Function taking (accuracy, rmsd_value) -> quality percentage.

    plot_quality_heatmap : callable
        Function taking (data_dict, save_path) to create and save a heatmap.

    Returns
    -------
    str
        Path to the generated relaxation quality heatmap file.
    """

    #print(system["TRJ"], system["ID"], system["EXPERIMENT"]["spirelaxation"]["alignment_score"])

    # --- Define paths ---
    data_folder = os.path.join("../../Data/Simulations", system["path"])
    relaxation_file_rmsd = os.path.join(data_folder, "spin_relaxation_rmsd.yaml")

    if not os.path.exists(relaxation_file_rmsd):
        print(f"⚠️ Missing file: {relaxation_file_rmsd}")
        return None

    quality_file = os.path.join(data_folder, "spin_relaxation_quality.yaml")
    heatmap_file = os.path.join(data_folder, "spin_relaxation_quality_heatmap.png")

    # --- Initialize output dict ---
    quality = {"Averages": {}}

    # --- Load RMSD data ---
    with open(relaxation_file_rmsd) as f:
        rmsds = yaml.safe_load(f)

    # --- Compute quality measures ---
    for key in rmsds.keys():
        if key == "differences":
            for residue, values in rmsds[key].items():
                if residue not in quality:
                    quality[residue] = {}
                res_sum = 0
                for relaxation_type, value in values.items():
                    if value is None:
                        continue
                    accuracy = relaxation_accuracies.get(relaxation_type)
                    if accuracy is None:
                        continue
                    score = percentage_over_accuracy(accuracy, value)
                    quality[residue][relaxation_type] = score
                    res_sum += score
                #quality[residue]["Sum"] = res_sum
        else:
            # Average metrics (like R1, R2, hetNOE) outside of "differences"
            value = rmsds[key]
            if value is None:
                continue
            accuracy = relaxation_accuracies.get(key)
            if accuracy is None:
                continue
            quality["Averages"][key] = percentage_over_accuracy(accuracy, value)

    # --- Write YAML output ---
    with open(quality_file, "w") as f:
        yaml.dump(quality, f, sort_keys=True)

    # --- Generate heatmap ---
    print(f"🧩 Generating relaxation heatmap: {heatmap_file}")
    plot_quality_heatmap(quality, heatmap_file,4)
    print("✅ Relaxation heatmap saved successfully.")

    return heatmap_file


import yaml
from numbers import Number

def compute_residue_nonzero_percentages(input_yaml: str, output_yaml: str) -> None:
    """
    Adds `non_zero_percentage` into each residue block of the original YAML.
    """

    with open(input_yaml, "r") as f:
        data = yaml.safe_load(f)

    all_percentages = []

    for residue, atoms in data.items():

        # Case 1: residue is a single number
        if isinstance(atoms, Number):
            percentage = 100.0 if atoms != 0 else 0.0
            data[residue] = {
                "value": atoms,
                "non_zero_percentage": percentage
            }

        # Case 2: residue is a dict
        elif isinstance(atoms, dict):
            numeric_values = []

            for key, value in atoms.items():
                if key == "non_zero_percentage":
                    continue  # avoid double counting if rerun

                if isinstance(value, Number):
                    numeric_values.append(value)
                elif isinstance(value, dict):
                    for v in value.values():
                        if isinstance(v, Number):
                            numeric_values.append(v)

            if numeric_values:
                nonzero_count = sum(1 for v in numeric_values if v != 0)
                percentage = 100.0 * nonzero_count / len(numeric_values)
            else:
                percentage = 0.0

            atoms["non_zero_percentage"] = percentage

        # Case 3: unexpected type
        else:
            percentage = 0.0

        all_percentages.append(percentage)

    overall_percentage = (
        sum(all_percentages) / len(all_percentages)
        if all_percentages else 0.0
    )

    # Optional: store global value at top level
    data["overall_non_zero_percentage"] = overall_percentage

    with open(output_yaml, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)




    plt.tight_layout()
    
    plt.savefig("combined_ensemble_secondary.png", dpi=300)
    #plt.show()


def calculate_secondary_structures_old(gro_file, xtc_file):

    import mdtraj
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from pymol import cmd

    print(xtc_file, gro_file)

    # -------------------------
    # LOAD TRAJECTORY
    # -------------------------
    traj = mdtraj.load(xtc_file, top=gro_file)

    three_to_one = {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'ASH': 'D', 'CYS': 'C',
        'GLU': 'E','GLUH': 'E','GLH': 'E', 'GLN': 'Q', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
        'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
        'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
    }

    residue_names = [three_to_one[res.name] for res in traj.topology.residues]

    # -------------------------
    # DSSP
    # -------------------------
    print('Running DSSP')
    if traj.n_frames > 200000:
        traj_small = traj[::2]
        dssp = mdtraj.compute_dssp(traj_small, simplified=True)
    else:
        dssp = mdtraj.compute_dssp(traj, simplified=True)
    
    initial_ss = dssp[0]
    final_ss = dssp[-1]

    color_map = {'C': 'grey', 'H': 'red', 'E': 'blue'}

    initial_colors = [color_map[s] for s in initial_ss]
    final_colors = [color_map[s] for s in final_ss]

    # -------------------------
    # PYMOL ENSEMBLE IMAGE
    # -------------------------

    print('Starting the ensemble figure preparation')
    cmd.set("ray_opaque_background", 1)

    obj_name = "traj"
    cmd.load(gro_file, obj_name)
    cmd.load_traj(xtc_file, obj_name, state=1, interval=2000)

    cmd.color("blue", obj_name)
    cmd.set("all_states", "on")
    cmd.orient()
    cmd.ray(600, 600)

    pymol_img = "ensemble.png"
    cmd.png(pymol_img)
    cmd.delete("all")

    # Convert PyMOL image → matplotlib fig
    img = mpimg.imread(pymol_img)
    fig_ensemble, ax_e = plt.subplots(figsize=(6, 6))
    ax_e.imshow(img)
    ax_e.axis("off")
    ax_e.set_title("Conformational Ensemble")

    # -------------------------
    # COMBINED FIGURE
    # -------------------------
    fig_combined = plt.figure(figsize=(18, 7))
    gs = fig_combined.add_gridspec(3, 1, height_ratios=[2, 1, 1])

    ax_img = fig_combined.add_subplot(gs[0])
    ax_init = fig_combined.add_subplot(gs[1])
    ax_final = fig_combined.add_subplot(gs[2])

    ax_img.imshow(img)
    ax_img.axis("off")
    ax_img.set_title("Conformational Ensemble")

    for i, c in enumerate(initial_colors):
        ax_init.bar(i, 1, color=c)

    for i, c in enumerate(final_colors):
        ax_final.bar(i, 1, color=c)

    for ax in [ax_init, ax_final]:
        ax.set_xlim(0, len(dssp[0]))
        ax.set_ylim(0, 1)
        ax.set_yticks([])

    xticks = list(range(0, len(dssp[0]), 10))

    ax_final.set_xticks(xticks)
    ax_final.set_xticklabels([f"{i+1}" for i in xticks], rotation=90)
    ax_init.set_xticks([])

    ax_final.set_xlabel("Residue Index")

    ax_init.set_title("Initial Secondary Structure")
    ax_final.set_title("Final Secondary Structure")

    legend_labels = ['Coil (C)', 'Helix (H)', 'Extended (E)']
    handles = [plt.Line2D([0], [0], color=color_map[k], lw=4) for k in color_map]
    ax_final.legend(handles, legend_labels, loc='upper right')

    plt.tight_layout()
    fig_combined.savefig("combined_ensemble_secondary.png", dpi=300)

    # -------------------------
    # COIL PROBABILITIES
    # -------------------------
    coil_counts = np.sum(dssp == 'C', axis=0)
    total_frames = dssp.shape[0]
    coil_probabilities = coil_counts / total_frames

    ### dictionary output
    ##coil_dict = {
    ##    f"{i+1}_{residue_names[i]}": float(prob)
    ##    for i, prob in enumerate(coil_probabilities)
    ##}


    structures = ['H', 'B', 'E', 'G', 'I', 'T', 'S', 'C']

    total_frames = dssp.shape[0]

    ss_dict = {}

    for i in range(dssp.shape[1]):  # safer than enumerate(residue_names)
        res_key = f"{i+1}_{residue_names[i]}"
    
        ss_dict[res_key] = {
            ss: float(np.sum(dssp[:, i] == ss) / total_frames)
            for ss in structures
        }

    coil_dict = ss_dict


    
    # -------------------------
    # ORDER PROBABILITY FIG
    # -------------------------
    fig_order = plt.figure(figsize=(18, 4))
    plt.bar(range(len(coil_probabilities)), coil_probabilities, color='grey')
    plt.xlabel('Residue Index')
    plt.ylabel('Coil Probability')
    plt.title('Coil Probability for Each Residue')

    plt.xticks(
        ticks=range(len(coil_probabilities)),
        labels=[f"{i+1} {residue_names[i]}" for i in range(len(coil_probabilities))],
        rotation=90
    )

    #plt.tight_layout()
    #fig_order.savefig("order_probability.png", dpi=300)

    # -------------------------
    # RETURN EVERYTHING
    # -------------------------
    return fig_combined, fig_order, fig_ensemble, coil_dict


def calculate_secondary_structures(gro_file, xtc_file):

    import mdtraj
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    from pymol import cmd

    print(xtc_file, gro_file)

    # -------------------------
    # LOAD TRAJECTORY
    # -------------------------
    traj = mdtraj.load(xtc_file, top=gro_file)

    three_to_one = {
        'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'ASH': 'D',
        'CYS': 'C', 'GLU': 'E', 'GLUH': 'E', 'GLH': 'E', 'GLN': 'Q',
        'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
        'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T',
        'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'
    }

    residue_names = [
        three_to_one[res.name]
        for res in traj.topology.residues
    ]

    # -------------------------
    # DSSP
    # -------------------------
    print('Running DSSP')

    if traj.n_frames > 200000:
        traj_small = traj[::2]
        dssp = mdtraj.compute_dssp(traj_small, simplified=True)
    else:
        dssp = mdtraj.compute_dssp(traj, simplified=True)

    initial_ss = dssp[0]
    final_ss = dssp[-1]

    color_map = {
        'C': 'grey',
        'H': 'red',
        'E': 'blue'
    }

    initial_colors = [color_map[s] for s in initial_ss]
    final_colors = [color_map[s] for s in final_ss]

    # -------------------------
    # PYMOL ENSEMBLE IMAGE
    # -------------------------
    print('Starting the ensemble figure preparation')

    # Save current PyMOL state as much as possible
    cmd.set("ray_opaque_background", 1)

    obj_name = "traj"

    # Make sure an old object with this name doesn't interfere
    cmd.delete(obj_name)

    cmd.load(gro_file, obj_name)
    cmd.load_traj(
        xtc_file,
        obj_name,
        state=1,
        interval=2000
    )

    cmd.color("blue", obj_name)
    cmd.set("all_states", "on")
    cmd.orient()
    cmd.ray(600, 600)

    pymol_img = "ensemble.png"
    cmd.png(pymol_img)

    # Remove PyMOL object
    cmd.delete(obj_name)

    # Convert PyMOL image → matplotlib figure
    img = mpimg.imread(pymol_img)

    fig_ensemble, ax_e = plt.subplots(figsize=(6, 6))

    ax_e.imshow(img)
    ax_e.axis("off")
    ax_e.set_title("Conformational Ensemble")

    fig_ensemble.tight_layout()

    # -------------------------
    # COMBINED FIGURE
    # -------------------------
    fig_combined = plt.figure(figsize=(18, 7))

    gs = fig_combined.add_gridspec(
        3,
        1,
        height_ratios=[2, 1, 1]
    )

    ax_img = fig_combined.add_subplot(gs[0])
    ax_init = fig_combined.add_subplot(gs[1])
    ax_final = fig_combined.add_subplot(gs[2])

    ax_img.imshow(img)
    ax_img.axis("off")
    ax_img.set_title("Conformational Ensemble")

    for i, c in enumerate(initial_colors):
        ax_init.bar(i, 1, color=c)

    for i, c in enumerate(final_colors):
        ax_final.bar(i, 1, color=c)

    for ax in [ax_init, ax_final]:
        ax.set_xlim(0, len(dssp[0]))
        ax.set_ylim(0, 1)
        ax.set_yticks([])

    xticks = list(range(0, len(dssp[0]), 10))

    ax_final.set_xticks(xticks)
    ax_final.set_xticklabels(
        [f"{i+1}" for i in xticks],
        rotation=90
    )

    ax_init.set_xticks([])

    ax_final.set_xlabel("Residue Index")

    ax_init.set_title("Initial Secondary Structure")
    ax_final.set_title("Final Secondary Structure")

    legend_labels = [
        'Coil (C)',
        'Helix (H)',
        'Extended (E)'
    ]

    handles = [
        plt.Line2D(
            [0], [0],
            color=color_map[k],
            lw=4
        )
        for k in ['C', 'H', 'E']
    ]

    ax_final.legend(
        handles,
        legend_labels,
        loc='upper right'
    )

    fig_combined.tight_layout()

    # -------------------------
    # COIL PROBABILITIES
    # -------------------------
    coil_counts = np.sum(dssp == 'C', axis=0)
    total_frames = dssp.shape[0]

    coil_probabilities = (
        coil_counts / total_frames
    )

    # -------------------------
    # SECONDARY STRUCTURE DICTIONARY
    # -------------------------
    structures = [
        'H', 'B', 'E', 'G',
        'I', 'T', 'S', 'C'
    ]

    ss_dict = {}

    for i in range(dssp.shape[1]):

        res_key = f"{i+1}_{residue_names[i]}"

        ss_dict[res_key] = {
            ss: float(
                np.sum(dssp[:, i] == ss) / total_frames
            )
            for ss in structures
        }

    coil_dict = ss_dict

    # -------------------------
    # ORDER PROBABILITY FIG
    # -------------------------
    fig_order, ax_order = plt.subplots(
        figsize=(18, 4)
    )

    ax_order.bar(
        range(len(coil_probabilities)),
        coil_probabilities,
        color='grey'
    )

    ax_order.set_xlabel('Residue Index')
    ax_order.set_ylabel('Coil Probability')
    ax_order.set_title(
        'Coil Probability for Each Residue'
    )

    ax_order.set_xticks(
        range(len(coil_probabilities))
    )

    ax_order.set_xticklabels(
        [
            f"{i+1} {residue_names[i]}"
            for i in range(len(coil_probabilities))
        ],
        rotation=90
    )

    fig_order.tight_layout()

    # -------------------------
    # RETURN
    # -------------------------
    return (
        fig_combined,
        fig_order,
        fig_ensemble,
        coil_dict
    )


def protein_folding_class(system, databankPath):
    dataFolder = (
        databankPath
        + 'Data/Simulations/'
        + system['path']
        + '/'
    )

    # =====================================================
    # Determine protein class
    # =====================================================

    protein_class = None

    infile = dataFolder + 'stable_contacts.json'

    try:
        with open(infile, 'r') as f:
            results = json.load(f)

        system_id = str(
            system.get('ID', system['path'])
        )

        stable_contacts = (
            results[system_id]['frac_residues_stable']
        )

        if stable_contacts >= 0.8:
            protein_class = 'folded'

        elif stable_contacts <= 0.3:
            protein_class = 'unfolded'

        else:
            protein_class = 'partially_folded'

        return protein_class

    except (FileNotFoundError, KeyError):
        # Classification unavailable
        protein_class = None



def stable_contact_analysis(gro_file, xtc_file, sel="name CA", cutoff=8.0, min_seq_sep=4, stability_threshold=0.8):
    """
    Computes time-averaged residue-residue contact probabilities and derives
    a stability-based folding measure, distinguishing persistent (folded-like)
    contacts from transient (disordered-but-compact) contacts.

    Returns:
      contact_prob: (N,N) matrix, P(i,j) = fraction of frames residues i,j are in contact
      frac_stable_contacts: fraction of *possible* long-range pairs that are stable
      frac_residues_stable: fraction of residues with >=1 stable contact
      mean_instantaneous_contacts: mean per-frame contact count per residue (for comparison)
    """

    u = mda.Universe(gro_file, xtc_file)
    print(u)
    ag = u.select_atoms(sel)
    n_res = len(ag)
    resids = np.arange(n_res)
    seq_sep = np.abs(resids[:, None] - resids[None, :])
    long_range_mask = seq_sep >= min_seq_sep

    contact_sum = np.zeros((n_res, n_res))
    n_frames = 0
    instantaneous_counts = []

    for ts in u.trajectory:
        d = distances.distance_array(ag.positions, ag.positions, box=u.dimensions)
        contact_mask = (d < cutoff) & long_range_mask
        contact_sum += contact_mask
        instantaneous_counts.append(contact_mask.sum(axis=1).mean())
        n_frames += 1

    contact_prob = contact_sum / n_frames

    # Stable contacts: pairs with contact probability above threshold
    stable_mask = (contact_prob >= stability_threshold) & long_range_mask
    n_possible_pairs = long_range_mask.sum() / 2  # upper triangle only
    n_stable_pairs = stable_mask.sum() / 2

    frac_stable_contacts = n_stable_pairs / n_possible_pairs if n_possible_pairs > 0 else 0.0
    residues_with_stable_contact = (stable_mask.sum(axis=1) > 0)
    frac_residues_stable = residues_with_stable_contact.mean()

    return {
        'frac_stable_contacts': float(frac_stable_contacts),
        'frac_residues_stable': float(frac_residues_stable),
        'mean_instantaneous_contacts': float(np.mean(instantaneous_counts)),
        'n_stable_pairs': int(n_stable_pairs),
    }



import numpy as np
import matplotlib.pyplot as plt


def compute_chi2(q_sim, I_sim, q_exp, I_exp, sigma_exp, sigma_sim=None,
                 n_eff=None, use_sim_error=True, plot=False, n_params=2,
                 title=None, logx=False, n_iter=10):
    """Reduced chi2 of I_sim ≈ scale * I_exp + offset on the experimental q-grid.

    Total variance per point: (|scale| * sigma_exp)^2 + sim_err^2, where
    sim_err = sigma_sim / sqrt(n_eff) if n_eff is given, else sigma_sim.
    The affine fit is weighted by this variance and iterated, because the
    experimental term depends on the fitted scale.
    If sigma_sim is None or use_sim_error=False, only sigma_exp is used.

    Returns chi2, or (chi2, fig) if plot=True.
    """
    q_sim, I_sim = np.asarray(q_sim), np.asarray(I_sim)
    q_exp, I_exp, sigma_exp = map(np.asarray, (q_exp, I_exp, sigma_exp))

    q_min = max(q_sim.min(), q_exp.min())
    q_max = min(q_sim.max(), q_exp.max())
    mask = (q_exp >= q_min) & (q_exp <= q_max)
    n = mask.sum()
    if n < 3:
        return (np.nan, None) if plot else np.nan

    q_m, Ie, se = q_exp[mask], I_exp[mask], sigma_exp[mask]
    Is = cubic_interp(q_m, q_sim, I_sim)

    if sigma_sim is not None:
        sim_sd = np.interp(q_m, q_sim, np.asarray(sigma_sim))
        sim_err = sim_sd / np.sqrt(n_eff) if n_eff else sim_sd
    else:
        sim_sd = sim_err = np.zeros(n)
    if not use_sim_error:
        sim_err_used = np.zeros(n)
    else:
        sim_err_used = sim_err

    A = np.vstack([Ie, np.ones(n)]).T
    scale, offset = np.linalg.lstsq(A, Is, rcond=None)[0]   # unweighted start
    for _ in range(n_iter):
        sig_tot = np.sqrt((scale * se) ** 2 + sim_err_used ** 2)
        w = 1.0 / sig_tot
        scale, offset = np.linalg.lstsq(A * w[:, None], Is * w, rcond=None)[0]

    sigma_fit = se * abs(scale)
    sig_tot = np.sqrt(sigma_fit ** 2 + sim_err_used ** 2)
    I_exp_fit = Ie * scale + offset
    residual = (Is - I_exp_fit) / sig_tot

    dof = n - n_params
    chi2 = np.sum(residual ** 2) / dof if dof > 0 else np.nan
    if not plot:
        return chi2

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(7, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.2, 1.2]})

    ax1.errorbar(q_m, I_exp_fit, yerr=sigma_fit, fmt="o", ms=2.5, lw=0.6,
                 alpha=0.6, label=f"Experiment (×{scale:.3g} {offset:+.2g})",
                 zorder=1)
    ax1.plot(q_m, Is, "-", lw=2, color="C1", label="Simulated", zorder=2)
    if sigma_sim is not None:
        ax1.fill_between(q_m, Is - sim_err, Is + sim_err, color="C1",
                         alpha=0.3, label="Sim. error used" if n_eff else "Sim. sd")
    ax1.set_yscale("log")
    if logx:
        ax1.set_xscale("log")
    ax1.set_ylabel("I(q)")
    ax1.set_title((title + "  " if title else "")
                  + rf"reduced $\chi^2$ = {chi2:.2f}")
    ax1.legend()

    ax2.axhline(0, color="k", lw=0.8)
    for y in (2, -2):
        ax2.axhline(y, color="gray", lw=0.6, ls="--")
    ax2.plot(q_m, residual, "o", ms=2.5)
    ax2.set_ylabel("(sim - exp) / σ_tot")

    ax3.plot(q_m, 100 * sigma_fit / np.abs(I_exp_fit), color="C2", lw=1,
             label="σ_exp / I")
    if sigma_sim is not None:
        ax3.plot(q_m, 100 * sim_err / np.abs(Is), color="C1", lw=1,
                 label="σ_sim / I")
    ax3.plot(q_m, 100 * sig_tot / np.abs(Is), "k--", lw=1, label="σ_tot / I")
    ax3.legend()
    ax3.set_ylabel("σ / I (%)")
    ax3.set_xlabel("q")

    fig.tight_layout()
    return chi2, fig


# usage
# chi2 = compute_chi2(q_sim, I_sim, q_exp, I_exp, sigma_exp, sigma_sim=sd_sim, n_eff=20)









def compute_chi2_old(q_sim, I_sim, q_exp, I_exp, sigma_exp, sigma_sim=None,
                 plot=False, n_params=1, title=None, logx=False,
                 include_sim_in_chi2=False):
    """Reduced chi-squared after an affine (scale + offset) lstsq fit of the
    experimental curve onto the simulated one, on the experimental q-grid.

    The fit is I_sim ≈ scale * I_exp + offset, so sigma_exp is rescaled by |scale|.
    sigma_sim (optional, on the q_sim grid) is shown as error bars on the
    simulated curve. It only enters chi2 if include_sim_in_chi2=True, in which
    case the denominator is sqrt((|scale|*sigma_exp)^2 + sigma_sim^2).
    dof = n - n_params (default 1 keeps the original n-1 convention;
    use n_params=2 for n-2).

    Returns chi2, or (chi2, fig) if plot=True.
    """
    q_sim, I_sim = np.asarray(q_sim), np.asarray(I_sim)
    q_exp, I_exp, sigma_exp = map(np.asarray, (q_exp, I_exp, sigma_exp))
    if sigma_sim is not None:
        sigma_sim = np.asarray(sigma_sim)

    q_min = max(q_sim.min(), q_exp.min())
    q_max = min(q_sim.max(), q_exp.max())
    mask_exp = (q_exp >= q_min) & (q_exp <= q_max)
    n = mask_exp.sum()
    if n < 3:
        return (np.nan, None) if plot else np.nan

    q_m = q_exp[mask_exp]
    I_sim_interp = cubic_interp(q_m, q_sim, I_sim)
    # linear interpolation for sigma so it cannot overshoot below zero
    sigma_sim_m = (np.interp(q_m, q_sim, sigma_sim)
                   if sigma_sim is not None else None)

    A = np.vstack([I_exp[mask_exp], np.ones(n)]).T
    scale, offset = np.linalg.lstsq(A, I_sim_interp, rcond=None)[0]

    I_exp_fit = I_exp[mask_exp] * scale + offset
    sigma_fit = sigma_exp[mask_exp] * abs(scale)

    sigma_tot = sigma_fit
    if include_sim_in_chi2 and sigma_sim_m is not None:
        sigma_tot = np.sqrt(sigma_fit**2 + sigma_sim_m**2)

    residual = (I_sim_interp - I_exp_fit) / sigma_tot

    dof = n - n_params
    chi2 = np.sum(residual**2) / dof if dof > 0 else np.nan

    if not plot:
        return chi2

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(7, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.2, 1.2]})

    ax1.errorbar(q_m, I_exp_fit, yerr=sigma_fit, fmt="o", ms=2.5, lw=0.6,
                 alpha=0.6, label=f"Experiment (×{scale:.3g} {offset:+.2g})",
                 zorder=1)

    if sigma_sim_m is not None:
        # clip lower bar so it stays positive on the log axis
        lower = np.minimum(sigma_sim_m, 0.999 * np.abs(I_sim_interp))
        ax1.errorbar(q_m, I_sim_interp, yerr=[lower, sigma_sim_m], fmt="-",
                     lw=2, color="C1", ecolor="C1", elinewidth=0.8,
                     capsize=1.5, alpha=0.9, label="Simulated (± sd)",
                     zorder=2)
    else:
        ax1.plot(q_m, I_sim_interp, "-", lw=2, color="C1",
                 label="Simulated", zorder=2)

    ax1.set_yscale("log")
    if logx:
        ax1.set_xscale("log")
    ax1.set_ylabel("I(q)")
    ax1.set_title((title + "  " if title else "")
                  + rf"reduced $\chi^2$ = {chi2:.2f}")
    ax1.legend()

    ax2.axhline(0, color="k", lw=0.8)
    ax2.axhline(2, color="gray", lw=0.6, ls="--")
    ax2.axhline(-2, color="gray", lw=0.6, ls="--")
    ax2.plot(q_m, residual, "o", ms=2.5)
    ax2.set_ylabel("(sim - exp) / σ")

    ax3.plot(q_m, 100 * sigma_fit / np.abs(I_exp_fit), "-", color="C2",
             lw=1, label="σ_exp / I")
    if sigma_sim_m is not None:
        ax3.plot(q_m, 100 * sigma_sim_m / np.abs(I_sim_interp), "-",
                 color="C1", lw=1, label="σ_sim / I")
        ax3.legend()
    ax3.set_ylabel("σ / I (%)")
    ax3.set_xlabel("q")

    fig.tight_layout()
    return chi2, fig


# usage
# chi2, fig = compute_chi2(q_sim, I_sim, q_exp, I_exp, sigma_exp,
#                          sigma_sim=sd_sim, plot=True)




def compute_chi2_old(q_sim, I_sim, q_exp, I_exp, sigma_exp,
                 plot=False, n_params=1, title=None, logx=False):
    """Reduced chi-squared after an affine (scale + offset) lstsq fit of the
    experimental curve onto the simulated one, on the experimental q-grid.

    The fit is I_sim ≈ scale * I_exp + offset, so sigma is rescaled by |scale|.
    dof = n - n_params (default 1 keeps the original n-1 convention;
    use n_params=2 for the statistically correct n-2).

    Returns chi2, or (chi2, fig) if plot=True.
    """
    q_sim, I_sim = np.asarray(q_sim), np.asarray(I_sim)
    q_exp, I_exp, sigma_exp = map(np.asarray, (q_exp, I_exp, sigma_exp))

    q_min = max(q_sim.min(), q_exp.min())
    q_max = min(q_sim.max(), q_exp.max())
    mask_exp = (q_exp >= q_min) & (q_exp <= q_max)
    n = mask_exp.sum()
    if n < 3:
        return (np.nan, None) if plot else np.nan

    q_m = q_exp[mask_exp]
    I_sim_interp = cubic_interp(q_m, q_sim, I_sim)

    A = np.vstack([I_exp[mask_exp], np.ones(n)]).T
    scale, offset = np.linalg.lstsq(A, I_sim_interp, rcond=None)[0]

    I_exp_fit = I_exp[mask_exp] * scale + offset
    sigma_fit = sigma_exp[mask_exp] * abs(scale)
    residual = (I_sim_interp - I_exp_fit) / sigma_fit

    dof = n - n_params
    chi2 = np.sum(residual**2) / dof if dof > 0 else np.nan

    if not plot:
        return chi2

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(7, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.2, 1.2]})

    ax1.errorbar(q_m, I_exp_fit, yerr=sigma_fit, fmt="o", ms=2.5, lw=0.6,
                 alpha=0.6, label=f"Experiment (×{scale:.3g} {offset:+.2g})",
                 zorder=1)
    ax1.plot(q_m, I_sim_interp, "-", lw=2, color="C1", label="Simulated",
             zorder=2)
    #ax1.set_yscale("log")
    if logx:
        ax1.set_xscale("log")
    ax1.set_ylabel("I(q)")
    ax1.set_title((title + "  " if title else "")
                  + rf"reduced $\chi^2$ = {chi2:.2f}")
    ax1.legend()

    ax2.axhline(0, color="k", lw=0.8)
    ax2.axhline(2, color="gray", lw=0.6, ls="--")
    ax2.axhline(-2, color="gray", lw=0.6, ls="--")
    ax2.plot(q_m, residual, "o", ms=2.5)
    ax2.set_ylabel("(sim - exp) / σ")

    ax3.plot(q_m, 100 * sigma_fit / np.abs(I_exp_fit), "-", color="C2", lw=1)
    ax3.set_ylabel("σ / I_exp (%)")
    ax3.set_xlabel("q")

    fig.tight_layout()
    return chi2, fig


# usage
# chi2, fig = compute_chi2(q_sim, I_sim, q_exp, I_exp, sigma_exp, plot=True)
# fig.savefig("chi2_fit.png", dpi=150)




def compute_chi2_old(q_sim, I_sim, q_exp, I_exp, sigma_exp):
    """Reduced chi-squared simulated curve onto the experimental curve's real scale with a full affine
    (scale AND offset) least-squares fit -- same 2-parameter form as that script's
    linear_model/curve_fit, here via lstsq -- evaluated on the full experimental
    q-grid (same convention as compute_rmse, via cubic_interp).

    chi2 = sum(((I_exp - fit) / sigma_exp)^2), reduced by (n_points - 1) degrees
    of freedom. Note: 5.regrid_and_scaling2curves.py divides by (n-1) even though
    it fits 2 parameters (a, b); this uses the statistically correct (n-2)."""
    q_min, q_max = max(q_sim.min(), q_exp.min()), min(q_sim.max(), q_exp.max())
    mask_exp = (q_exp >= q_min) & (q_exp <= q_max)
    n = mask_exp.sum()
    if n < 3:
        return np.nan
    I_sim_interp = cubic_interp(q_exp[mask_exp], q_sim, I_sim)

    #A = np.vstack([I_sim_interp, np.ones_like(I_sim_interp)]).T
    #scale, offset = np.linalg.lstsq(A, I_exp[mask_exp], rcond=None)[0]

    A = np.vstack([I_exp[mask_exp], np.ones(n)]).T
    scale, offset = np.linalg.lstsq(A, I_sim_interp, rcond=None)[0]

    #residual = (I_exp[mask_exp] - (I_sim_interp * scale + offset)) / sigma_exp[mask_exp]

    print(I_sim_interp)
    print(I_exp[mask_exp] * scale + offset)
    print(sigma_exp[mask_exp] * abs(scale))

    residual = (
        I_sim_interp
        - (I_exp[mask_exp] * scale + offset)
    ) / (sigma_exp[mask_exp] * abs(scale))

    print(residual)

    dof = n - 1
    print(np.sum(residual**2) / dof)
    return np.sum(residual**2) / dof if dof > 0 else np.nan


def read_saxs_yaml(filename):
    """Read q[1/A], I(q), sd_I(q) from a SAXS.yaml / SAXS_MAICoS.yaml file."""
    with open(filename) as f:
        data = yaml.safe_load(f)
    I_KEYS = ("mean_I(q)[a.u.]", "mean_Inten[a.u.]", "I(q)[a.u.]")
    q, I, I_std = [], [], []
    for d in data:
        q_val = d.get("q[1/A]", d.get("q"))
        if q_val is None:
            continue
        I_val = next((d[k] for k in I_KEYS if k in d), None)
        if I_val is None:
            continue
        q.append(q_val)
        I.append(I_val)
        I_std.append(d.get("sd_I(q)[a.u.]", d.get("sd_Inten[a.u.]", 0.0)))
    return np.array(q), np.array(I), np.array(I_std)



def evaluate_SAXS_quality(system, databankPath, plot=False):
    """Calculate only chi² values against BIFT-corrected experimental SAXS data."""

    sim_dir = os.path.join(databankPath, "Data", "Simulations", system["path"])
    saxs_file = os.path.join(sim_dir, "SAXS.yaml")
    maicos_file = os.path.join(sim_dir, "SAXS_MAICoS.yaml")

    #if not (os.path.exists(saxs_file) and os.path.exists(maicos_file)):
    #    return []

    q_saxs, I_saxs, I_saxs_std = read_saxs_yaml(saxs_file)
    #q_maicos, I_maicos, I_maicos_std = read_saxs_yaml(maicos_file)

    rows = []

    for exp_id in system["EXPERIMENT"]["saxs"]["path"]:
        exp_file = os.path.join(
            databankPath, "Data", "Experiments", "saxs", exp_id, "saxs.dat"
        )

        if not os.path.exists(exp_file):
            continue

        try:
            q_bift, I_bift, sigma_bift, correction_factor = run_bift(
                exp_file, label=exp_id
            )
        except Exception as e:
            print(f"  BIFT failed for {exp_id}: {e}")
            continue

        chi2, fig = compute_chi2(
                q_saxs, I_saxs, q_bift, I_bift, sigma_bift, I_saxs_std, plot=True, n_params=1, title=None, logx=False)

        saxs_evaluation_figure = sim_dir + "saxs_evaluation_" + exp_id.replace("/", "_") + ".pdf"

        fig.savefig(saxs_evaluation_figure)

        row = {
            "SAXS_chi2_bift": chi2,
            #"MAICoS_chi2_bift": compute_chi2(
            #    q_maicos, I_maicos, q_bift, I_bift, sigma_bift
            #),
        }
                                               
        rows.append(row)

    return rows


def run_bift(dat_path, label):
    """Run BIFT on one experimental .dat file, caching results under PROCESSING_DIR/<label>
    (label = experiment ID, e.g. 'SASDQK7'). Many simulated systems in the databank share
    the same experimental dataset, so this cache avoids re-running BIFT for the same experimental data.

    Returns the BIFT-rebinned (q, I, sigma) from rescale.dat, where sigma has already been
    rescaled by BIFT's error-correction factor -- the same 'scale_factor.dat' correction
    peptonebench applies in create_dataset_SAXS.ipynb, read here directly from rescale.dat
    since we don't need to reconcile it against a separately-curated .out/.json point grid
    the way that notebook does for raw SASBDB downloads -- we only have .dat files.
    """


    BIFT_INSTALL_FOLDER = os.path.join(NMLDB_ROOT_PATH, "Scratch")

    # BIFT setup 
    # check the repo for more information https://github.com/ehb54/GenApp-BayesApp 
    BIFT_EXEC = os.path.join(BIFT_INSTALL_FOLDER, "bift")
    if not os.path.exists(BIFT_EXEC):
        print("BIFT executable not found. Trying to get it and install it...")
        response = requests.get("https://raw.githubusercontent.com/ehb54/GenApp-BayesApp/main/bin/source/bift.f")
        response.raise_for_status()
        with open("bift.f", "wb") as f:
            f.write(response.content)
        subprocess.run(["gfortran", "bift.f", "-march=native", "-O2", "-o", "bift"], check=True)
        subprocess.run(["mv", "bift", BIFT_EXEC], check=True)
        subprocess.run(["rm", "bift.f"], check=True)



    PROCESSING_DIR = os.path.join(NMLDB_ROOT_PATH, "Scratch", "bift_processing")
    os.makedirs(PROCESSING_DIR, exist_ok=True)
    tmp_dir = os.path.join(PROCESSING_DIR, label)
    os.makedirs(tmp_dir, exist_ok=True)

    rescale_path = os.path.join(tmp_dir, "rescale.dat")
    scale_factor_path = os.path.join(tmp_dir, "scale_factor.dat")

    #if not (os.path.exists(rescale_path) and os.path.exists(scale_factor_path)):
    #    q, I, sigma = read_experimental_dat(dat_path)
    #    np.savetxt(os.path.join(tmp_dir, "experimental.dat"), np.column_stack([q, I, sigma]))
    #    with open(os.path.join(tmp_dir, "inputfile.dat"), "w") as f:
    #        f.write("experimental.dat" + 17 * "\n")  # accept all BIFT defaults
    #   with open(os.path.join(tmp_dir, "inputfile.dat")) as stdin_f, \
    #         open(os.path.join(tmp_dir, "bift.log"), "w") as log_f:
    #        subprocess.run([BIFT_EXEC], cwd=tmp_dir, stdin=stdin_f, stdout=log_f,
    #                        stderr=subprocess.STDOUT, check=True)




    if not (os.path.exists(rescale_path) and os.path.exists(scale_factor_path)):
        q, I, sigma = read_experimental_dat(dat_path)
        np.savetxt(os.path.join(tmp_dir, "experimental.dat"), np.column_stack([q, I, sigma]))

        # Count the points BIFT will actually keep (mirrors its reader:
        # q >= 0.0001, sigma > 0, no NaN)
        q_arr, I_arr, s_arr = np.asarray(q), np.asarray(I), np.asarray(sigma)
        valid = (q_arr >= 0.0001) & (s_arr > 0) & np.isfinite(I_arr) & np.isfinite(s_arr)
        n_valid = int(valid.sum())

        # BIFT clamps the p(r) point count to 20-500 (default 70) and needs
        # ntot <= number of data points, otherwise the smoothness term is NaN.
        if n_valid < 20:
            raise ValueError(f"Only {n_valid} usable points; BIFT needs at least 20")
        ntot = min(70, n_valid)

        lines = [""] * 17              # 17 lines; blank = accept default
        lines[0] = "experimental.dat"  # line 1: data file
        lines[11] = str(ntot)          # line 12: number of points in p(r)

        with open(os.path.join(tmp_dir, "inputfile.dat"), "w") as f:
            f.write("\n".join(lines) + "\n")

        log_path = os.path.join(tmp_dir, "bift.log")
        with open(os.path.join(tmp_dir, "inputfile.dat")) as stdin_f, \
             open(log_path, "w") as log_f:
            subprocess.run([BIFT_EXEC], cwd=tmp_dir, stdin=stdin_f, stdout=log_f,
                       stderr=subprocess.STDOUT, check=True)

        # BIFT exits with status 0 even when it gives up ("no usable alpha"),
        # so check=True won't catch that. Look in the log instead.
        with open(log_path) as f:
            if "Problem" in f.read():
                raise RuntimeError(f"BIFT failed, see {log_path}")    







    q_r, I_r, sigma_r = np.loadtxt(rescale_path, unpack=True)
    correction_factor = np.loadtxt(scale_factor_path)[0, 1]
    return q_r, I_r, sigma_r, correction_factor

def read_experimental_dat(filename):
    """Read q, I(q), sigma from a raw experimental SAXS .dat file (SASBDB format).
    Converts q to 1/A if it looks like it's in 1/nm (qmax > 2)."""
    from fairmd.idp.saxs_uncertainty import complete_saxs_uncertainties

    q, I, sigma = [], [], []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if not line or not (line[0].isdigit() or line[0] in "+-."):
                continue
            parts = line.split()
            try:
                q_val, I_val = float(parts[0]), float(parts[1])
                sigma_val = float(parts[2]) if len(parts) >= 3 else np.nan
            except ValueError:
                continue
            q.append(q_val)
            I.append(I_val)
            sigma.append(sigma_val)
    q, I, sigma = np.array(q), np.array(I), np.array(sigma)
    sigma, _ = complete_saxs_uncertainties(q, I, sigma)
    if q.max() > 2.0:
        q = q / 10.0
    #print(q,I,sigma)
    return q, I, sigma


from scipy.interpolate import griddata

def cubic_interp(x_new, x_known, y_known):
    """ this function helps to regrid the simulated curve onto the experimental curve's q-grid, using cubic interpolation."""
    return griddata(x_known, y_known, x_new, method="cubic")



import subprocess, tempfile, os
import numpy as np

def needs_nojump(trj, tpr, group="Protein", gmx="gmx"):
    with tempfile.TemporaryDirectory() as tmp:
        ox = os.path.join(tmp, "coords.xvg")
        ob = os.path.join(tmp, "box.xvg")
        subprocess.run(
            [gmx, "traj", "-f", trj, "-s", tpr, "-ox", ox, "-ob", ob],
            input=f"{group}\n", text=True, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # xvg comment/legend lines start with '#' or '@'
        xyz = np.loadtxt(ox, comments=("#", "@"))[:, 1:]   # drop time column
        box = np.loadtxt(ob, comments=("#", "@"))[:, 1:4]  # XX, YY, ZZ (nm)

    if xyz.shape[0] < 2:
        return False

    # per-frame, per-coordinate displacement between consecutive frames
    maxjump = np.abs(np.diff(xyz, axis=0)).max()
    return maxjump > 0.5 * box[0].min()
