## python3 create_contact.py 
## python3 create_distance.py
## #python3 $secondary
## python3 correlationCALC.py
## python3 ${path}/Old_Relaxations_for_Samuli.py

from fairmd.idp.protein_functions import *
import yaml
from fairmd.idp import NMLDB_SIMU_PATH, NMLDB_EXP_PATH, NMLDB_ROOT_PATH

# These two lines include core Databank routines and Databank API
from fairmd.idp.core import *
from fairmd.idp.databankLibrary import *
# This is for plotting
from fairmd.idp.databankio import *
from fairmd.idp.plottings import plotSimulation
#from IPython.display import display, Markdown

import shlex, shutil, subprocess

# This initializes the databank and stores the information of all simulations into a list.
# Each list item contains the information from README.yaml file of the given simulation.
systems = initialize_databank()


trjconvCOMMAND = 'gmx trjconv'

for system in systems:

    if system['TYPEOFSYSTEM'] != 'protein':
        continue

    print('')
    print('ANALYZING SYSTEM AT: ' + system['path'])

    dataFolder = os.path.join(NMLDB_SIMU_PATH, system['path'])

    #print(system['TRJ'][0])
    trj_fname_original = dataFolder + system['TRJ'][0][0]
    trj_fname = dataFolder + 'only_protein.xtc'
    top_fname = dataFolder + system['TPR'][0][0]
    gro_fname = dataFolder + 'protein_centered.gro'

    trj_fname_noPBC = dataFolder + 'traj_noPBC.xtc'
    trj_fname_skipped = dataFolder + 'skipped_traj.xtc'
    nojump_traj = dataFolder + 'skipped_nojump_traj.xtc'

    trj_fname_nojump = dataFolder + 'only_protein_nojump.xtc'
    trj_fname_fit = dataFolder + 'only_protein_fit.xtc'
    trj_fname_center = dataFolder + 'only_protein_center.xtc'
    
    SAXS_file = dataFolder + 'SAXS.yaml'
    SAXS_file_MAICoS = dataFolder + 'SAXS_MAICoS.yaml'
    chemical_shift_file = dataFolder + 'chemical_shifts_sparta.yaml'
    Contact_map_file = dataFolder + "Contact_map.png"
    Contact_map_file_csv = dataFolder + "Contact_map.csv"
    distance_map_file = dataFolder + "Distance_map.png"
    distance_map_file_csv = dataFolder + "Distance_map.csv"
    flory_scaling_file = dataFolder + "flory_scaling.yaml"
    backbone_correlation_file = dataFolder + "Backbone_correlations.png" 
    rog_file = dataFolder + "gyrate.xvg"
    dynamic_landscape_file = dataFolder + 'dynamic_landscape_Coeffs.yaml'
    spin_relaxation_time_file = dataFolder + 'spin_relaxation_times.yaml'
    secondary_structure_file = dataFolder + 'secondary_structure.yaml'
    pbc_check_file = dataFolder + 'pbc_check.xvg'
    folding_state_file =  dataFolder + 'stable_contacts.json'

    
    files = {
        "SAXS_file": SAXS_file,
        # "SAXS_file_MAICoS": SAXS_file_MAICoS,
        "chemical_shift_file": chemical_shift_file,
        "Contact_map_file": Contact_map_file,
        "Contact_map_file_csv": Contact_map_file_csv,
        "distance_map_file": distance_map_file,
        # The numeric map is what the Flory scaling exponent is fitted from.
        # NOTE: entries analysed before it existed have the PNG but not the
        # CSV, so they count as incomplete here and their trajectory is
        # re-downloaded.  Use Scripts/AnalyzeDatabank/calcDistanceMaps.py to
        # backfill them with a bounded disk footprint.
        "distance_map_file_csv": distance_map_file_csv,
        "backbone_correlation_file": backbone_correlation_file,
        "rog_file": rog_file,
        "dynamic_landscape_file": dynamic_landscape_file,
        "spin_relaxation_time_file": spin_relaxation_time_file,
        "secondary_structure": secondary_structure_file,
        "pbc_check": pbc_check_file,
        "folding_state": folding_state_file
    }

    # Check for missing files
    missing_files = [name for name, path in files.items() if not os.path.exists(path)]

    print('Files that not yet found and will be produces: ',missing_files)
    
    if missing_files:
        try:
            MDAuni = system2MDanalysisUniverse(system)
        except:
            print("MDanalysis universe creation failed")
            pass
        
        if (not os.path.isfile(trj_fname_nojump)):
            #if needs_nojump(trj_fname_original, top_fname):
            #    subprocess.run(
            #        shlex.split(trjconvCOMMAND)
            #        + ["-f", trj_fname_original, "-s", top_fname,
            #           "-o", trj_fname_nojump, "-pbc", "nojump"],
            #        input="Protein\n", text=True, check=True)
            #else:
            #    shutil.copy(trj_fname_original, trj_fname_nojump)  # keep downstream paths working
            
            execStr = (
                f"echo Protein | {trjconvCOMMAND} -f {trj_fname_original} "
                f"-s {top_fname} -o {trj_fname_nojump} -pbc nojump"
            )
            os.system(execStr)     

        if (not os.path.isfile(trj_fname)):
            execStr = (
                f"echo Protein Protein | {trjconvCOMMAND} -f {trj_fname_nojump} "
                f"-s {top_fname} -o {trj_fname} -center"
            )
            os.system(execStr)


        if (not os.path.isfile(trj_fname_noPBC)):
            execStr = (
                f"echo Protein Protein | {trjconvCOMMAND} -f {trj_fname} "
                f"-s {top_fname} -o {trj_fname_noPBC} -center -pbc mol"
            )
            os.system(execStr)

        if (not os.path.isfile(trj_fname_fit)):
            execStr = (
                f"echo Protein Protein | {trjconvCOMMAND} -f {trj_fname_noPBC} "
                f"-s {top_fname} -o {trj_fname_fit} -fit rot+trans"
            )
            os.system(execStr)

        
        if (not os.path.isfile(gro_fname)):
            execStr = (
                f"echo Protein Protein | {trjconvCOMMAND} -f {trj_fname} "
                f"-s {top_fname} -o {gro_fname} -dump 0 -center -pbc mol"
            )
            os.system(execStr)


    ## Calculate secondary structure probabilities and ensemble figures
    if (not os.path.isfile(secondary_structure_file)):
        print('Calculating', gro_fname, trj_fname_fit)

        #fig_combined, fig_order, fig_ensemble, coil_dict = calculate_secondary_structures(gro_fname, trj_fname_fit)
        
        ## save figures
        #fig_combined.savefig(dataFolder + "secondary_structure.png", dpi=300)
        #fig_order.savefig(dataFolder + "disorder_probability.png", dpi=300)
        #fig_ensemble.savefig(dataFolder + "ensemble.png", dpi=300)

        plt.close()


        fig_combined, fig_order, fig_ensemble, coil_dict = calculate_secondary_structures(
            gro_fname,
            trj_fname_fit
        )

        # Save figures
        fig_combined.savefig(
            dataFolder + "secondary_structure.png",
            dpi=300,
            bbox_inches="tight"
        )

        fig_order.savefig(
            dataFolder + "disorder_probability.png",
            dpi=300,
            bbox_inches="tight"
        )

        fig_ensemble.savefig(
            dataFolder + "ensemble.png",
            dpi=300,
            bbox_inches="tight"
        )

        # IMPORTANT: close the figures
        import matplotlib.pyplot as plt

        plt.close(fig_combined)
        plt.close(fig_order)
        plt.close(fig_ensemble)

        
        # save YAML
        import yaml
        with open(secondary_structure_file, "w") as f:
            yaml.dump(coil_dict, f)
            

    ## Calculate SAXS

    if (not os.path.isfile(SAXS_file)):
        print('CALCULATING SAXS WITH CRYSOL')
        SAXS = calculate_SAXS_profile_crysol(gro_fname, trj_fname_noPBC,1000)
        #print(SAXS)

        SAXS_data = SAXS.to_dict(orient='records')

        # Save as YAML
        with open(SAXS_file, 'w') as file:
            yaml.dump(SAXS_data, file, sort_keys=False)

        print('CRYSOL CALCULATION FINISHED')

    skip_maicos = True
    if (not os.path.isfile(SAXS_file_MAICoS) and not skip_maicos):
        try:
            SAXS_MAICoS = calculate_SAXS_profile_maicos(gro_fname, trj_fname_noPBC)
            #print(SAXS)
    
            data_MAICoS = SAXS_MAICoS.to_dict(orient='records')
    
            # Save as YAML
            with open(SAXS_file_MAICoS, 'w') as file:
                yaml.dump(data_MAICoS, file, sort_keys=False)
        except Exception as e:
            print("MAICOS CALCULATION FAILED: ", {e})

    print('Calculate chemical shifts')
    fasta = system['COMPOSITION']['PROTEIN']['SEQUENCE']
    #print(fasta)
    fasta_dict = fasta_string_to_residue_dict(fasta)
    #print(fasta_dict)
    
    if (not os.path.isfile(chemical_shift_file)):
        if not os.path.exists(trj_fname_skipped):
            skip_value = 10
            # Build the command: source GMXRC first, then run gmx
            cmd = f"""
            source /usr/local/gromacs/bin/GMXRC && \
            echo System | gmx trjconv -f {trj_fname_noPBC} -s {gro_fname} -skip {skip_value} -o {nojump_traj} -pbc nojump  && \
            echo -e "System\nSystem" | gmx trjconv -f {nojump_traj} -s {gro_fname} -o {trj_fname_skipped} -center
            """
            print(cmd)
            # Run inside a bash shell
            subprocess.run(cmd, shell=True, executable="/bin/bash", check=True)

        print('CS_calculation started')
        chemical_shifts = calculate_ChemShifts_sparta(gro_fname, trj_fname_skipped)
        #print(chemical_shifts)

        chemical_shift_data = chemical_shifts.to_dict()

        #print('CHEMICAL SHIFT DATA FROM SPARTA: ', chemical_shift_data)
        # Save as YAML

        chemical_shift_data_dict = convert_original_to_nested_dict(chemical_shift_data)
        fasta = system['COMPOSITION']['PROTEIN']['SEQUENCE']
        #fasta_dict = fasta_string_to_residue_dict(fasta)
        fasta_dict =  gro_to_residue_dict(gro_fname)
        
        #print('FASTA DICT: ',fasta_dict)
        #print('FASTA DICT: ',chemical_shift_data_dict)

        chemical_shift_data_dict = {f"{num}{fasta_dict.get(num, 'UNK')}": value for num, value in chemical_shift_data_dict.items()}
        
        with open(chemical_shift_file, 'w') as file:
            yaml.dump( chemical_shift_data_dict, file, sort_keys=False)

            
    #### CALCULATE PBC CHECK
            
    print('Calculate PBC check')
    
    if (not os.path.isfile(pbc_check_file)):
        if not os.path.exists(trj_fname_skipped):
            skip_value = 10
            # Build the command: source GMXRC first, then run gmx
            cmd = f"""
            source /usr/local/gromacs/bin/GMXRC && \
            echo System | gmx trjconv -f {trj_fname_noPBC} -s {gro_fname} -skip {skip_value} -o {nojump_traj} -pbc nojump  && \
            echo -e "System\nSystem" | gmx trjconv -f {nojump_traj} -s {gro_fname} -o {trj_fname_skipped} -center
            """
            print(cmd)
            # Run inside a bash shell
            subprocess.run(cmd, shell=True, executable="/bin/bash", check=True)
    
        cmd = f"""
            source /usr/local/gromacs/bin/GMXRC && \
            echo Protein | gmx mindist -f {trj_fname_skipped} -s {top_fname} -pi -od {pbc_check_file}
            """
        print(cmd)
        # Run inside a bash shell
        subprocess.run(cmd, shell=True, executable="/bin/bash", check=True)


            
    ## Calculate contact probailities

    print('Calculate contact maps')
    # Define cutoff distance (in Angstroms)
    cutoff = 15.0  # Adjust as needed
    if (not os.path.isfile(Contact_map_file)) or (not os.path.isfile(Contact_map_file_csv)):
        probabilities_df = calculate_contact_probabilities(gro_fname, trj_fname_noPBC, cutoff)
        probabilities_df.to_csv(Contact_map_file_csv)
        print(f"Saved {Contact_map_file_csv} in current directory.")
        create_contact_map_plot(probabilities_df, Contact_map_file)

    
    print('Calculate distance maps')
    # Calculate distance maps
    if (not os.path.isfile(distance_map_file)) or (not os.path.isfile(distance_map_file_csv)):
        probabilities_df = calculate_distances(
            gro_fname, trj_fname_noPBC, csv_file=distance_map_file_csv
        )
        create_distance_map_plot(probabilities_df, distance_map_file)

    print('Calculate Flory scaling exponent')
    ## Fitted from the stored distance map, so no trajectory is needed once
    ## Distance_map.csv exists.
    if (not os.path.isfile(flory_scaling_file)) and os.path.isfile(distance_map_file_csv):
        try:
            calculate_flory_scaling(
                distance_map_file_csv,
                output_file=flory_scaling_file,
                extra={'trajectory': os.path.basename(trj_fname_noPBC)},
            )
        except Exception as e:
            print('Flory scaling calculation failed: ', e)

    print('Calculate backbone correlations')
    ## Calculate backbone correlations
    if (not os.path.isfile(backbone_correlation_file)):
        probabilities_df = calculate_backbone_correlations(gro_fname, trj_fname_noPBC,backbone_correlation_file)

    print('Calculate radius of gyration')
    ## Calculate radius of gyration
    if (not os.path.isfile(rog_file)):
      
        execStr = (
            f"echo Protein | gmx gyrate -s {top_fname} -f {trj_fname_noPBC} -o {rog_file}"
        )
        os.system(execStr)

            
    #correlation_function = dataFolder + 'correlation_functions/NHrotaCF_11HIP.xvg'
    #correlation_function_data = read_correlation_function(correlation_function)
    #print(correlation_function_data[1])

    gammaH=267.513*10**6;

    smallest_corr_time=0 # enter in log scale -3 fs; 0 ps; 3 ns; 6 us;
    biggest_corr_time=5 # same as above
    N_exp_to_fit=100 # number of exponential functions to be fitted between the samlles and biggest corr time
    analyze=1/50 # the proportin of correlation data to be used for fitting, ex. 1/2 uses first half of the data
    #magnetic_field=2.35 # 5.99 # 8.49 T (values used in SDS paper, J.Chem. Soc.,, Faraday Trans. 1, 1988, 84(12), 4475-4486)
    ## magn_field=magnetic_field
    ## magnetic_field=magn_field*2*np.pi/gammaH*10**6
    #print(magn_field*2*np.pi/gammaH*10**6)


    #tst = calc_relax_time(correlation_function,magnetic_field,biggest_corr_time,smallest_corr_time,N_exp_to_fit)
    #print(tst[0])

    print('Calculate dynamic landscape')
    if not os.path.exists(dynamic_landscape_file):

        dynamic_landscape = {}


        list_of_correlation_functions = calculate_backbone_NH_correlation_functions(gro_fname,trj_fname_noPBC,top_fname,dataFolder)        

        
        for correlation_function in list_of_correlation_functions:
            print(correlation_function)
            residue = correlation_function[-10:-4]
            #correlation_function[-9:-4]
            #print(residue[0])
            if residue[0] == "F":
                residue = residue[2:]
            if residue[0] == "_":
                residue = residue[1:]
            print(residue)
            relaxation_results = calc_dynamic_landscape(
                correlation_function,
                biggest_corr_time,
                smallest_corr_time,
                N_exp_to_fit
            )

            # Populate dynamic landscape
            dynamic_landscape[residue] = {
                'tau_eff': relaxation_results[0],
                'weights': relaxation_results[2],
                'timescales': relaxation_results[3]
            }

            #print(dynamic_landscape)


        # Convert NumPy objects to Python-native types
        clean_dynamic_landscape = convert_numpy(dynamic_landscape)
        

        # Dump as readable YAML
        with open(dynamic_landscape_file, 'w') as file:
            yaml.dump(clean_dynamic_landscape, file, sort_keys=True, default_flow_style=False, indent=4)


    if not os.path.exists(spin_relaxation_time_file):
            
        with open(dynamic_landscape_file, "r") as file:
            dynamic_landscape = yaml.safe_load(file)

        
        magnetic_fields = [850, 800, 700, 600, 500, 400]
        #magnetic_field=magnetic_field*2*np.pi/gammaH*10**6
        print('Calculating for ', magnetic_fields, ' MHz magnetic fields')
        spin_relaxation_times = {}    

        #print(dynamic_landscape)

        for magnetic_field in magnetic_fields:
            ### Populate spin relaxation times
            print(magnetic_field)
            print(dynamic_landscape)
            for residue in dynamic_landscape:
                T1, T2, NOE = get_relaxation_N(magnetic_field,dynamic_landscape[residue]['weights'],dynamic_landscape[residue]['timescales'])
                print(T1, T2, NOE)
                if residue not in spin_relaxation_times:
                    spin_relaxation_times[residue] = {}
                spin_relaxation_times[residue][magnetic_field] = {
                    'T1': {
                        'value': T1
                    },
                    'T2': {
                        'value': T2
                    },
                    'hetNOE': {
                        'value': NOE
                    }
                }

        clean_spin_relaxation_times = convert_numpy(spin_relaxation_times)
        print(clean_spin_relaxation_times)


        with open(spin_relaxation_time_file, 'w') as file:
            yaml.dump(clean_spin_relaxation_times, file, sort_keys=True, default_flow_style=False, indent=4)


            
    print('Calculate spin relaxation data RMSD between simulations and experiments')
    spin_relaxation_rmsd_file =  dataFolder + 'spin_relaxation_rmsd.yaml'
    try:
        #print(system['EXPERIMENT']['spin_relaxation']['path'])
        exp_spin_relax_file = os.path.join(
            NMLDB_EXP_PATH, 'spin_relaxation',
            system['EXPERIMENT']['spin_relaxation']['path'][0], 'spin_relaxation_times.yaml'
        )
        ExperimentalFileSpin = True
    except:
        print('Experimental spin relaxation data file not found')
        ExperimentalFileSpin = False

    #print(ExperimentalFile)
        
    if not os.path.exists(spin_relaxation_rmsd_file) and ExperimentalFileSpin:
        #print(spin_relaxation_time_file,exp_spin_relax_file)
        rmsd = calculate_spin_relaxation_time_RMSD(spin_relaxation_time_file,exp_spin_relax_file)
        clean_rmsd = convert_numpy(rmsd)
        with open(spin_relaxation_rmsd_file, 'w') as file:
            yaml.dump(clean_rmsd, file, sort_keys=False, default_flow_style=False, indent=4)


    print('Calculate spin relaxation data chi^2 between simulations and experiments')
    spin_relaxation_chi2_file =  dataFolder + 'spin_relaxation_chi2.yaml'
    
    if not os.path.exists(spin_relaxation_chi2_file) and ExperimentalFileSpin:
        #print(spin_relaxation_time_file,exp_spin_relax_file)
        chi2 = calculate_spin_relaxation_time_chi2(spin_relaxation_time_file,exp_spin_relax_file)
        clean_chi2 = convert_numpy(chi2)
        with open(spin_relaxation_chi2_file, 'w') as file:
            yaml.dump(clean_chi2, file, sort_keys=False, default_flow_style=False, indent=4)

    
    print('Calculate chemical shift RMSD between simulations and experiments')

    chemical_shift_rmsd_file = (
        dataFolder + 'chemical_shift_rmsd.yaml'
    )

    sim_file = os.path.join(
        dataFolder,
        'chemical_shifts_sparta.yaml'
    )

    if not os.path.exists(chemical_shift_rmsd_file):
        print('Chemical shift RMSD file not found, calculating')

        exp_data, ExperimentalFileShift = (
            load_experimental_chemical_shifts(
                system,
                NMLDB_ROOT_PATH + '/',
            )
        )

        #print(exp_data, ExperimentalFile)
        
        if ExperimentalFileShift:

            chemical_shift_rmsd_vals = (
                calculate_chemical_shift_rmsd(
                    sim_file,
                    exp_data,
                )
            )

            with open(chemical_shift_rmsd_file, 'w') as file:
                yaml.dump(
                    chemical_shift_rmsd_vals,
                    file,
                    sort_keys=False,
                    default_flow_style=False,
                    indent=4,
                )


    print('Calculate chemical shift chi² between simulations and experiments')

    chemical_shift_chi2_file = (
        dataFolder + 'chemical_shift_chi2.yaml'
    )
    
    if not os.path.exists(chemical_shift_chi2_file):
        print('Chemical shift chi² file not found, calculating')

        exp_data, ExperimentalFileShift = (
            load_experimental_chemical_shifts(
                system,
                NMLDB_ROOT_PATH + '/',
            )
        )

        #print(exp_data, ExperimentalFile)
        
        if ExperimentalFileShift:

            chemical_shift_chi2_vals = (
                calculate_chemical_shift_chi2(
                    sim_file,
                    exp_data,
                    accuracies = atom_accuracies
                )
            )

            with open(chemical_shift_chi2_file, 'w') as file:
                yaml.dump(
                    chemical_shift_chi2_vals,
                    file,
                    sort_keys=False,
                    default_flow_style=False,
                    indent=4,
                )


                
            

    #Values based on Ollila et al. 2018 as calculated below
    relaxation_accuracies = {
        "R1": 0.18,
        "R2": 3.8,
        "hetNOE": 0.1
    }


    spin_relaxation_quality_file =  dataFolder + 'spin_relaxation_quality.yaml'

    print('Calculate spin relaxation quality')
    if not os.path.exists(spin_relaxation_quality_file) and ExperimentalFileSpin:
        evaluate_spin_relaxation_quality(system, relaxation_accuracies)


    #From SPARTA+ article
    atom_accuracies = {
        'C': 1.5,
        'CA': 1.0,
        'CB': 1.3,
        'H': 0.55,
        'HA': 0.3,
        'N': 2.5
    }

    print('Calculate chemical shift quality')
    chemical_shift_quality_file =  dataFolder + 'chemical_shift_quality.yaml'
    if not os.path.exists(chemical_shift_quality_file) and ExperimentalFileShift:
        print('Calculating chemical shift quality')
        evaluate_chemical_shift_quality(system, atom_accuracies)



    try:
        #print(system['EXPERIMENT']['spin_relaxation']['path'])
        exp_spin_relax_file = os.path.join(
            NMLDB_EXP_PATH, 'saxs',
            system['EXPERIMENT']['saxs']['path'][0], 'saxs.dat'
        )
        ExperimentalFileSAXS = True
    except:
        print('Experimental spin relaxation data file not found')
        ExperimentalFileSAXS = False

        
    print('Calculate SAXS quality')
    SAXS_quality_file =  dataFolder + 'SAXS_quality.yaml'
    print(ExperimentalFileSAXS)
    if not os.path.exists(SAXS_quality_file) and ExperimentalFileSAXS:
        print('Calculating SAXS quality')
        SAXS_quality = evaluate_SAXS_quality(system, NMLDB_ROOT_PATH + '/')
        with open(SAXS_quality_file, 'w') as f:
            json.dump(SAXS_quality, f, indent=2)


    print('Calculate SAXS quality (GP)')
    SAXS_quality_GP_file =  dataFolder + 'SAXS_quality_GP.yaml'
    if not os.path.exists(SAXS_quality_GP_file) and ExperimentalFileSAXS:
        # Scores SAXS.yaml against the sinc-transform GP fits stored next to
        # each experiment as gp_fit.dat (produced by calcSAXSGPFits.py).
        # Needs only numpy/scipy/yaml; torch/pyro live in the fitting step.
        from fairmd.idp.saxs_gp_quality import evaluate_SAXS_quality_GP
        try:
            SAXS_GP_quality = evaluate_SAXS_quality_GP(system, NMLDB_ROOT_PATH + '/')
        except Exception as e:
            print('GP SAXS quality failed: ', e)
            SAXS_GP_quality = []
        if SAXS_GP_quality:
            with open(SAXS_quality_GP_file, 'w') as f:
                json.dump(SAXS_GP_quality, f, indent=2)




    print('Determine folding state')
    if not os.path.exists(folding_state_file):
        result = stable_contact_analysis(gro_fname, trj_fname_noPBC)

        existing = {}
        existing[str(system['ID'])] = result
        with open(folding_state_file, 'w') as f:
            json.dump(existing, f, indent=2)
        

        
