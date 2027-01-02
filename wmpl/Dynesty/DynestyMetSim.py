"""
Nested sampling with Dynesty for MetSim meteor data, generate plots and tables 
for given trajectory.pickle file or generate new observation from metsim.json solution file
for EMCCD and CAMO cameras.

Author: Maximilian Vovk
Date: 2025-02-25
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import filecmp
import json
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd

try:
    import dynesty
    DYNESTY_FOUND = True
except ImportError:
    print("Dynesty package not found. Install dynesty to use the Dynesty functions.")
    DYNESTY_FOUND = False

# All names stay importable from this module, as they were before it was split
from wmpl.Dynesty.Observations import meteorAbsMagnitudeToApparent, _prep_unique_sorted, \
    buildGlobalTimeAxis, ObservationData, NoLightCurveError, NoLagError, defaultKillVelocity, USG_H_KILL, \
    USG_V_KILL
from wmpl.Dynesty.Priors import FIT_DATA_NOISE, DEFAULT_FIT_DATA, FINAL_MASS_PARAMETERS, \
    loadPriorsAndGenerateBounds, addWakeNoise, appendExtraPriorsToBounds, boundsMinMaxFlags, \
    findStrongestFlare, parseFitData, readSimParams, removeUnusedNoise, priorDynesty
from wmpl.Dynesty.Likelihood import integrateLuminosity, constructConstants, runSimulationDynesty, \
    addFragToConst, leadingFragmentDescent, \
    simulatedLengthsDynesty, splitFragmentationName, resolveTiedValues, isPhysicalValue, \
    isPhysicalSample, checkFixedValues, \
    logLikelihoodLum, logLikelihoodLag, logLikelihoodFinalMass, logLikelihoodDynesty, FINAL_MASS_ERROR
from wmpl.Dynesty.FitPriors import V_KILL_MAX, FitPriorsError, writePriorsFromFit
from wmpl.Dynesty.FitProblem import loadFitProblem
from wmpl.Dynesty.FitRun import LOCK_FILE, N_BAND_SAMPLES, RunStatus, fittedNames, missingPackages, \
    packagesMessage
from wmpl.Dynesty.Cameras import CameraFileError, readCameraFile, findCameraFile
from wmpl.Dynesty.Nautilus import NAUTILUS_FOUND, NAUTILUS_MISSING, NAUTILUS_SUFFIX, N_EFFECTIVE, \
    RunStopped, nautilusFilePath, isNautilusFile, priorsRecordPath, describePriors, checkPriorsOfTheRun, \
    runNautilus, restoreNautilusResults
from wmpl.Dynesty.Wake import WAKE_MAX_DT, WAKE_N_PROFILES, WakeError, WakeProfile, copyWakeFiles, \
    findWakeFolder
from wmpl.Dynesty.Results import PROBLEM_SUFFIX, RestoredDynestyResults, restoreBackupDynesty
from wmpl.Dynesty.Plots import ABLATION_END_VELOCITY, FINAL_MASS_REPORTED_MIN, plotJSONDataVsObs, \
    plotSimVsObsResiduals, _init_worker, \
    _apply_log_flags_to_sample, _compute_sim_lag, _worker_simulate_and_interp, _quantiles_from_samples, \
    weightedHistogram, parameterSamples, _maybe_integrate_luminosity, _plot_distrib_weighted, \
    posteriorBandsVsHeightParallel, _plot_bands_obs_best, posteriorBandsTopkCheck, plotObsVsHeight, \
    plotUSGLightCurve, plotUSGSimulation, plotWake, plotWakeOverview, plotDynestyResults
from wmpl.MetSim.MetSimErosion import Fragment
from wmpl.Utils.AtmosphereDensity import addAtmosphereArguments, setAtmosphere
from wmpl.Utils.OSTools import lockFileProcess, mkdirP, oneThreadPerProcess, unlockFileProcess
from wmpl.Utils.Pickling import loadPickle


# Beginning of the line with the fitted data in the marker file of a run
FIT_DATA_LABEL = "Fitted data:"

# Beginning of the line with the stations from the camera file in the marker file of a run
CAMERAS_LABEL = "Cameras:"

# Height to which the simulation continues if its final mass is compared with a meteorite (m)
FINAL_MASS_H_KILL = 1000.0


# create a txt file where you save everything that has been printed
class Logger(object):
    def __init__(self, directory=".", filename="log.txt"):
        self.terminal = sys.stdout

        # Ensure the directory exists
        if not os.path.exists(directory):
            os.makedirs(directory)

        # Combine the directory and filename to create the full path
        filepath = os.path.join(directory, filename)
        self.log = open(filepath, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # This might be necessary as stdout could call flush
        self.terminal.flush()

    def close(self):
        # Close the log file when done
        self.log.close()



def jsonDefault(o):
    # numpy arrays -> lists
    if isinstance(o, np.ndarray):
        return o.tolist()

    # numpy scalars -> python scalars
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()

    # sets -> lists
    if isinstance(o, set):
        return list(o)

    # fragments -> dict of all their attributes, most of which are not in their __dict__, and wake profiles ->
    #   dict of their measurements
    if isinstance(o, (Fragment, WakeProfile)):
        return o.toDict()

    # custom objects -> dict (best effort)
    if hasattr(o, "__dict__"):
        return vars(o)

    # last resort (keeps the dump from crashing)
    return str(o)



@oneThreadPerProcess()
def setupDirAndRunDynesty(input_dir, output_dir='', prior='', resume=True, use_all_cameras=True, 
    only_plot=True, cores=None, pool_MPI=None, pick_position=0, extraprior_file='', save_backup=True, \
    fit_lag_time_offset=True, fit_data=None, sampler=None, n_live=None, camera_file="", manual_fit=None, \
    lc_file="", usg_input=False, wake_dir="", n_wakes=WAKE_N_PROFILES):
    """ Create the output folder if it doesn't exist and run the Dynesty simulation.

    Arguments:
        input_dir: [str or list] Input directory path(s) or file path(s) containing observations.

    Keyword arguments:
        output_dir: [str] Path to the output directory. Empty string by default.
        prior: [str] Path to the prior file. Empty string by default.
        resume: [bool] Flag to resume a previous run. True by default.
        use_all_cameras: [bool] Flag to use all cameras. True by default.
        only_plot: [bool] Flag to only generate plots and skip the Dynesty run. True by default.
        cores: [int] Number of CPU cores to use. None by default (uses all available).
        pool_MPI: [object] MPI pool object for parallel execution. None by default.
        pick_position: [float] Position of the picks in the frames, 0 for the leading edge of the meteor,
            0.5 for its centre and 1 for the trailing edge. 0 by default.
        extraprior_file: [str] Path to an extra prior file. Empty string by default.
        save_backup: [bool] Flag to save a backup of the results. True by default.
        fit_lag_time_offset: [bool] Fit the time at which the simulation passes the height of the first lag
            point to the lengths of every simulation, instead of fixing it to the time of that point. True by
            default.
        fit_data: [tuple of str] Data to fit, lum (light curve) and lag or one of them. None by default, which
            fits both, or the same data as before if an existing run is resumed or plotted.
        sampler: [str] Sampler, dynesty or nautilus. None by default, which takes the sampler of an existing
            run, and nautilus for a new one.
        n_live: [int] Number of live points of a new run. None by default, which uses the one of the sampler.
        camera_file: [str] Path to a camera file, which chooses the stations. Empty string by default, which
            looks for one in the folder of the observations.
        manual_fit: [dict] Values of the sampled parameters in the manual fit the priors were made from, see
            runFromManualFit(). The input can then only have one event. None by default.
        lc_file: [str] Path to a CSV file with the light curve of the event, which is used in place of the one
            in the trajectory file. The input can then only have one event. Empty string by default.
        usg_input: [bool] The input is a USG/CNEOS input file of the MetSim GUI, of which only the light curve
            is fitted. False by default.
        wake_dir: [str] Path to the folder with the wake profiles measured with mirfit, which are fitted too.
            The input can then only have one event. Empty string by default, which looks for the wake of every
            event in the folder of its pickle file and in the subfolders.
        n_wakes: [int] Number of fitted wake profiles, 0 for all. WAKE_N_PROFILES by default.

    Return:
        None

    """

    if not DYNESTY_FOUND:
        print("Dynesty package not found. Install dynesty to use the Dynesty functions.")
        return

    if (sampler == 'nautilus') and (not NAUTILUS_FOUND):
        print(NAUTILUS_MISSING)
        return

    # initlize cml_args
    class cml_args:
        pass

    cml_args.input_dir = input_dir
    cml_args.output_dir = output_dir
    cml_args.prior = prior
    cml_args.use_all_cameras = use_all_cameras
    cml_args.only_plot = only_plot
    cml_args.cores = cores
    cml_args.extraprior_file = extraprior_file

    # If no core count given, use all
    if cml_args.cores is None:
        cml_args.cores = multiprocessing.cpu_count()

    # If user specified a non-empty prior but the file doesn't exist, exit
    if cml_args.prior != "" and not os.path.isfile(cml_args.prior):
        print(f"File {cml_args.prior} not found.")
        print("Specify a valid .prior path or leave it empty.")
        sys.exit()

    # Stop at the start if there is a mistake in the camera file
    if camera_file:
        try:
            readCameraFile(findCameraFile(camera_file, []))
        except CameraFileError as e:
            sys.exit(str(e))

    if lc_file and (not os.path.isfile(lc_file)):
        sys.exit("The light curve file {:s} was not found".format(lc_file))

    if wake_dir and (not os.path.isdir(wake_dir)):
        sys.exit("The folder with the wake profiles {:s} was not found".format(wake_dir))

    # Check the options which cannot be used with a USG file
    if usg_input:
        if not os.path.isfile(input_dir):
            sys.exit("The USG input file {:s} was not found".format(input_dir))
        if lc_file or camera_file or wake_dir:
            sys.exit("A light curve, a camera file or the wake cannot be used with a USG input file.")

    # Handle comma-separated input paths
    if ',' in cml_args.input_dir:
        cml_args.input_dir = cml_args.input_dir.split(',')
        print('Number of input directories/files:', len(cml_args.input_dir))
    else:
        cml_args.input_dir = [cml_args.input_dir]

    # Process each input path
    for input_dirfile in cml_args.input_dir:
        print(f"Processing {input_dirfile} look for all files...")

        # Use the class to find .dynesty, load prior, and decide output folders
        finder = autoSetupDynestyFiles(
            input_dir_or_file=input_dirfile,
            prior_file=cml_args.prior,
            output_dir=cml_args.output_dir,
            use_all_cameras=cml_args.use_all_cameras,
            pick_position=pick_position,
            extraprior_file=cml_args.extraprior_file,
            camera_file=camera_file,
            lc_file=lc_file,
            usg_input=usg_input,
            wake_dir=wake_dir,
            n_wakes=n_wakes
        )

        # check if finder is empty
        if not finder.base_names:
            print("No files found in the input directory.")
            continue

        if ((manual_fit is not None) or lc_file or wake_dir) \
            and (len(cml_args.input_dir) > 1 or len(finder.base_names) > 1):

            sys.exit("The manual fit, the light curve file or the wake is only for one event, but the " \
                "input has more than one.")

        # Each discovered or created .dynesty is in input_folder_file
        # with its matching prior info
        for i, (base_name, dynesty_info, prior_path, out_folder, report_txt) in enumerate(zip(
            finder.base_names,
            finder.input_folder_file,
            finder.priors,
            finder.output_folders,
            finder.report_txt)):

            dynesty_file, pickle_file, bounds, flags_dict, fixed_values = dynesty_info
            obs_data = finder.obsInstance(base_name)

            # Take the checkpoint of the sampler and the fitted data of an existing run
            dynesty_file, existing_file, run_suffix = selectRunFile(dynesty_file, out_folder, sampler, \
                resume or only_plot)
            if os.path.isfile(existing_file):
                print("Existing run:", existing_file)

            # Add the number of the run to the names of all output files
            base_name += run_suffix

            # Stop if nautilus is needed, but still show the observations if there is no run to plot
            if isNautilusFile(dynesty_file) and (not NAUTILUS_FOUND) \
                and ((not only_plot) or os.path.isfile(existing_file)):

                print("Skipping {:s}: {:s}".format(base_name, NAUTILUS_MISSING))
                continue

            run_fit_data = readFittedData(existing_file)

            if (run_fit_data is not None) and (fit_data is not None) and (run_fit_data != fit_data):
                print("Skipping {:s}, the existing run fits {:s} and not {:s}. Use the -new option to " \
                    "start a new run.".format(base_name, ",".join(run_fit_data), ",".join(fit_data)))
                continue

            # Fit the data which has a station in the camera file
            available_data = getattr(obs_data, 'available_data', DEFAULT_FIT_DATA)
            obs_data.fit_data = run_fit_data or fit_data or available_data
            if any([name not in available_data for name in obs_data.fit_data]):
                print("Skipping {:s}, there are only observations of {:s} and not of {:s}.".format( \
                    base_name, ",".join(available_data), ",".join(obs_data.fit_data)))
                continue

            # An existing run can only be continued with the same stations
            run_cameras = readRunCameras(existing_file)
            if (run_cameras is not None) and (run_cameras != describeRunSettings(obs_data)):
                print("Skipping {:s}, the existing run uses other stations, camera settings, light curve or " \
                    "wake ({:s}). Use the -new option to start a new run. Only the last run is used, to " \
                    "plot an earlier one copy its files to another folder.".format(base_name, \
                    run_cameras or "no camera file"))
                continue

            bounds, flags_dict, fixed_values = removeUnusedNoise(bounds, flags_dict, fixed_values, \
                obs_data.fit_data)
            bounds, flags_dict = addWakeNoise(bounds, flags_dict, fixed_values, obs_data.fit_data)
            print("Fitted data:", ", ".join(obs_data.fit_data))

            fixed_values = lowerKillHeight(obs_data, fixed_values)

            # The wake needs short time steps
            if ('wake' in obs_data.fit_data) and (fixed_values.get('dt', 0) > WAKE_MAX_DT):
                print("NOTE: The time step is reduced from {:g} s to {:g} s to fit the wake.".format( \
                    fixed_values['dt'], WAKE_MAX_DT))
                fixed_values = dict(fixed_values, dt=WAKE_MAX_DT)

            # The priors of an existing run cannot be changed, which older dynesty runs have no record of
            if os.path.isfile(existing_file) and (isNautilusFile(existing_file) \
                or os.path.isfile(priorsRecordPath(existing_file))):

                try:
                    checkPriorsOfTheRun(existing_file, bounds, flags_dict, fixed_values)
                except ValueError as e:
                    print("Skipping {:s}: {}. Use the -new option to start a new run.".format(base_name, e))
                    continue

            obs_data.file_name = pickle_file # update the file name in the observation data object

            # update the log file with the error join out_folder,"log_"+base_name+".txt"
            log_file_path = os.path.join(out_folder, f"log_{base_name}.txt")

            dynesty_file = setupDynestyOutputDir(out_folder, obs_data, bounds, flags_dict, fixed_values, pickle_file, dynesty_file, prior_path, base_name, log_file_path, report_txt)
            
            ### set up obs_data const values to run same simultaions in run_simulation #################

            # if the real_event has an initial velocity lower than 30000 set "dt": 0.005 to "dt": 0.01
            if obs_data.v_init < 30000:
                obs_data.dt = 0.01
                # const_nominal.erosion_bins_per_10mass = 5
            else:
                obs_data.dt = 0.005
                # const_nominal.erosion_bins_per_10mass = 10

            if 'wake' in obs_data.fit_data:
                obs_data.dt = min(obs_data.dt, WAKE_MAX_DT)

            obs_data.disruption_on = False

            obs_data.lum_eff_type = 5

            # Fit the time offset of the simulation from the first lag point
            obs_data.fit_lag_time_offset = fit_lag_time_offset

            obs_data.h_kill = np.min([np.min(obs_data.height_lum),np.min(obs_data.height_lag)] \
                + [profile.height for profile in getattr(obs_data, 'wake_profiles', [])])-1000
            # check if the h_kill is smaller than 0
            if obs_data.h_kill < 0:
                obs_data.h_kill = 1

            # Stop the simulated fragments below the slowest observed velocity
            if not usg_input:
                obs_data.v_kill = defaultKillVelocity(obs_data.velocities, obs_data.time_lag, obs_data.v_init)

            # The end of a USG fireball is not measured
            else:
                obs_data.h_kill, obs_data.v_kill = USG_H_KILL, USG_V_KILL

            # Continue the simulation until the ablation stops if the final mass is compared
            if ('final_mass' in fixed_values) or ('final_mass_min' in fixed_values):

                obs_data.h_kill = min(obs_data.h_kill, FINAL_MASS_H_KILL)
                obs_data.v_kill = min(obs_data.v_kill, V_KILL_MAX)

                if fixed_values.get('v_kill', 0) > ABLATION_END_VELOCITY:
                    print("WARNING: The simulations end at v_kill = {:.1f} km/s, before the ablation " \
                        "stops, so their final mass is not comparable with a meteorite.".format( \
                        fixed_values['v_kill']/1000))

            # Show the manual fit in time, as it was made by the heights computed at a constant speed
            if usg_input and (manual_fit is not None):
                _, manual_results = simulateManualFit(manual_fit, obs_data, flags_dict, fixed_values)
                plotUSGSimulation(obs_data, manual_results, out_folder, base_name + '_manual_fit', \
                    label_sim='Manual fit')

            # Show the wake of the manual fit
            if ('wake' in obs_data.fit_data) and (manual_fit is not None):
                _, manual_results = simulateManualFit(manual_fit, obs_data, flags_dict, fixed_values)
                plotWake(obs_data, manual_results, out_folder, base_name + '_manual_fit')

            # Check that the manual fit can be compared with all observations
            if (manual_fit is not None) and (not only_plot):
                messages = checkManualFit(manual_fit, obs_data, flags_dict, fixed_values)
                print("\n".join(messages))

                with open(log_file_path, "a") as log_file:
                    log_file.write("\n" + "\n".join(messages) + "\n")

            ##################################################################################################
            if save_backup:
                print("NOTE: Saving backup of dynesty files restuls.")

            # Plot obs data vs json file if present
            plotJSONDataVsObs(obs_data, out_folder)

            obs_data_json_file = os.path.join(out_folder, f"obs_data_{base_name}.json")
            with open(obs_data_json_file, "w") as f:
                json.dump(vars(obs_data), f, indent=4, default=jsonDefault)


            if not cml_args.only_plot: 

                # start a timer to check how long it takes to run dynesty
                start_time = time.time()
                # Run dynesty
                try:
                    dynestyMainRun(dynesty_file, obs_data, bounds, flags_dict, fixed_values, cml_args.cores, output_folder=out_folder, base_name=base_name, log_file_path=log_file_path, pool_MPI=pool_MPI, save_backup=save_backup, n_live=n_live)
                except Exception as e:
                    # Write the error and where it happened to the log file
                    with open(log_file_path, "a") as log_file:
                        log_file.write("\nError encountered in dynesty run: {}\n{:s}\n".format(e, \
                            traceback.format_exc()))
                    print("\nError encountered in dynesty run: {}\n{:s}\n".format(e, traceback.format_exc()))

                    # now try and plot the dynesty file results
                    restored_run = restoreRunResults(dynesty_file, os.path.join(out_folder, \
                        "{:s}_posterior_backup.pkl.gz".format(base_name)), log_file_path, bounds, flags_dict, \
                        fixed_values)

                    if restored_run is not None:
                        dsampler_results, ground_frame, restored_file = restored_run

                        try:
                            replayInTheFrameOfTheRun(obs_data, ground_frame, restored_file)
                            plotDynestyResults(dsampler_results, obs_data, flags_dict, fixed_values, out_folder, base_name,log_file_path,cml_args.cores,save_backup=save_backup)
                        except Exception as e:
                            with open(log_file_path, "a") as log_file:
                                log_file.write("\nError encountered plotting the dynesty results: {}\n{:s}" \
                                    "\n".format(e, traceback.format_exc()))
                            print("\nError encountered plotting the dynesty results: {}\n{:s}\n".format(e, \
                                traceback.format_exc()))

                    # take only the name of the log file and the path
                    path_log_file, log_file_name = os.path.split(log_file_path)
                    # change the name log_file_name of the log_file_path to log_file_path_error adding error_ at the beginning
                    log_file_path_error = os.path.join(path_log_file, f"error_{log_file_name}")
                    # rename the log_file_path to log_file_path_error
                    try:
                        os.remove(log_file_path_error)
                    except FileNotFoundError:
                        pass
                    os.rename(log_file_path, log_file_path_error)
                    print(f"Log file renamed to {log_file_path_error}")
                    log_file_path = log_file_path_error

                # Save the time it took to run dynesty
                end_time = time.time()
                elapsed_time = datetime.timedelta(seconds=end_time - start_time)

                # Add this time to the log file (use the correct log file path)
                with open(log_file_path, "a") as log_file:
                    log_file.write(f"\nTime to run dynesty: {elapsed_time}")

                # Print the time to run dynesty in hours, minutes, and seconds
                print(f"Time to run dynesty: {elapsed_time}")

            elif cml_args.only_plot and os.path.isfile(dynesty_file): 
                print("Only plotting requested. Skipping dynesty run.")

                restored_run = restoreRunResults(dynesty_file, os.path.join(out_folder, \
                    "{:s}_posterior_backup.pkl.gz".format(base_name)), log_file_path, bounds, flags_dict, \
                    fixed_values)

                if restored_run is None:
                    print("The results of {:s} could not be loaded, skipping the plots".format(base_name))
                    continue

                dsampler_results, ground_frame, restored_file = restored_run
                replayInTheFrameOfTheRun(obs_data, ground_frame, restored_file)
                plotDynestyResults(dsampler_results, obs_data, flags_dict, fixed_values, out_folder, base_name,log_file_path,cml_args.cores,save_backup=save_backup)

            else:
                print("Fail to generate dynesty plots, dynasty file not found:",dynesty_file)
                print("If you want to run the dynasty file set only_plot to False")



def lowerKillHeight(obs_data, fixed_values):
    """ Lower a fixed kill height which is above the lowest fitted observation. The simulations would
        otherwise end before the observations and all be rejected.

    Arguments:
        obs_data: [object] Observations, with the fitted data in fit_data.
        fixed_values: [dict] Values of the parameters which are not sampled.

    Return:
        fixed_values: [dict] Values of the parameters with the corrected kill height.
    """

    heights = {'lum': obs_data.height_lum, 'lag': obs_data.height_lag}
    if 'wake' in obs_data.fit_data:
        heights['wake'] = [profile.height for profile in obs_data.wake_profiles]
    lowest_height = float(min([np.min(heights[name]) for name in obs_data.fit_data]))

    # Only the height of the peak is measured for the USG fireballs
    if getattr(obs_data, 'usg_input', False):
        lowest_height = obs_data.peak_height

    if fixed_values.get('h_kill', 0) > lowest_height:
        h_kill = max(1.0, lowest_height - 1000)
        print("The kill height is lowered from {:.1f} to {:.1f} km, below the lowest observation".format( \
            fixed_values['h_kill']/1000, h_kill/1000))
        fixed_values = dict(fixed_values, h_kill=h_kill)

    return fixed_values



def simulateManualFit(manual_fit, obs_data, flags_dict, fixed_values):
    """ Run the simulation of the manual fit with the settings of the observations.

    Arguments:
        manual_fit: [dict] Values of the sampled parameters in the manual fit.
        obs_data: [ObservationData object] Observations.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Return:
        sample, simulation_results: [tuple] Linear values of all sampled parameters (list), and the
            simulation.
    """

    # Take the noise from the observations, and the height of the peak if it is not in the manual fit
    values = dict(manual_fit, noise_lag=obs_data.noise_lag, noise_lum=obs_data.noise_lum)
    values.setdefault('peak_height', getattr(obs_data, 'peak_height', None))
    values.setdefault('noise_lum_rel', 0.1)
    values.setdefault('noise_wake', 0.2)
    sample = [values[name] for name in flags_dict]

    return sample, runSimulationDynesty(sample, obs_data, list(flags_dict), fixed_values, \
        compute_wake='wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA), all_wakes=True)



def checkManualFit(manual_fit, obs_data, flags_dict, fixed_values):
    """ Compare the simulation of the manual fit with the observations, and warn if they do not belong
        together or if the likelihood of the manual fit is zero.

    Arguments:
        manual_fit: [dict] Values of the sampled parameters in the manual fit.
        obs_data: [ObservationData object] Observations.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Return:
        messages: [list of str] Differences and warnings.
    """

    messages = []

    if not np.isclose(obs_data.P_0m, fixed_values['P_0m']):
        messages.append("WARNING: The light curve of the observations uses P_0m = {:g} W, and the manual fit " \
            "{:g} W. Set it with a .camera file.".format(obs_data.P_0m, fixed_values['P_0m']))

    # The likelihood changes the noise of the observations
    obs_data = copy.deepcopy(obs_data)

    sample, simulation_results = simulateManualFit(manual_fit, obs_data, flags_dict, fixed_values)

    # The light curve of the manual fit can be from a separate file, which is not in the trajectory
    if 'lum' in obs_data.fit_data:

        mag_diff = 2.5*np.log10(np.max(simulation_results.luminosity_arr)/np.max(obs_data.luminosity))
        messages.append("Peak magnitude of the manual fit minus the observed one: {:+.1f}".format( \
            -mag_diff))

        if abs(mag_diff) > 3:
            messages.append("WARNING: The manual fit was not made to this light curve. If another one was " \
                "loaded in the GUI, give the file with --lc, or only fit the lag with --fit_data lag.")

    if 'lag' in obs_data.fit_data:
        len_sim, _ = simulatedLengthsDynesty(simulation_results, obs_data)
        if not np.all(np.isnan(len_sim)):
            messages.append("RMS of the lag of the manual fit: {:.0f} m".format( \
                np.sqrt(np.nanmean((obs_data.length - len_sim)**2))))

    # Compare the mass of the main fragment with the recovered one
    if ('final_mass' in fixed_values) or ('final_mass_min' in fixed_values):
        frag_main = simulation_results.frag_main
        messages.append("Final mass of the main fragment in the manual fit: {:.3g} kg at " \
            "{:.1f} km/s".format(frag_main.m, frag_main.v/1000))

        if frag_main.m < FINAL_MASS_REPORTED_MIN:
            messages.append("WARNING: Nothing is left of the main fragment at the end of the manual fit, " \
                "so it cannot be compared with a meteorite. The mass of a fragment released on the way " \
                "cannot be used.")

        elif frag_main.v > ABLATION_END_VELOCITY:
            messages.append("WARNING: The simulation of the manual fit ends before the ablation stops, so " \
                "the final mass is not comparable with a meteorite. Lower h_kill in the manual fit.")

    log_likelihood = logLikelihoodDynesty([np.log10(value) if 'log' in flags_dict[name] else value \
        for name, value in zip(flags_dict, sample)], obs_data, flags_dict, fixed_values)

    if not np.isfinite(log_likelihood):
        messages.append("WARNING: The likelihood of the manual fit is zero, as its simulation does not " \
            "cover all observed points. If this is also so for the other values in the ranges, the run will " \
            "not end. Meteors which go up again after the lowest point cannot be fitted.")

    return messages



def runFromManualFit(metsim_json, input_dir, fit_params=None, rel_noise=False, mag_offset=None, \
    final_mass=None, final_mass_min=None, final_mass_error=None, **kwargs):
    """ Run the sampler with the priors made around the values of a manual MetSim fit of the event. The prior
        files are saved in the output folder with the other files of the run.

    Arguments:
        metsim_json: [str] Path to the JSON file saved by the MetSim GUI.
        input_dir: [str] Path to the folder or the file with the observations of the event.

    Keyword arguments:
        fit_params: [list of str] Parameters to fit, see FitPriors.priorsFromConstants. None by default, which
            fits the usual ones.
        rel_noise: [bool] Fit also a noise relative to the luminosity. False by default.
        mag_offset: [float] Standard deviation of the error of the magnitudes (mag), which is then also
            fitted. None by default.
        final_mass: [float] Mass of the recovered meteorite (kg). None by default.
        final_mass_min: [float] Lower limit of the final mass (kg). None by default.
        final_mass_error: [float] Relative error of the final mass or its limit. None by default.
        **kwargs: Other options of setupDirAndRunDynesty.
    """

    # The files are copied to the output folder at the start of the run
    with tempfile.TemporaryDirectory() as temp_dir:

        prior_file, extraprior_file, manual_fit = writePriorsFromFit(metsim_json, temp_dir, \
            fit_params=fit_params, usg_input=kwargs.get('usg_input', False), rel_noise=rel_noise, \
            mag_offset=mag_offset, final_mass=final_mass, final_mass_min=final_mass_min, \
            final_mass_error=final_mass_error)

        setupDirAndRunDynesty(input_dir, prior=prior_file, extraprior_file=extraprior_file, \
            manual_fit=manual_fit, **kwargs)



@oneThreadPerProcess()
def runFitProblem(problem_file, output_dir="", resume=True, only_plot=False, cores=None, save_backup=True, \
    n_live=None):
    """ Run a fit which was saved by the fit window of the MetSim GUI. The state of the run is saved in the
        output folder for the GUI, and the run stops if there is a stop file, see wmpl.Dynesty.FitRun.

    Arguments:
        problem_file: [str] Path to the file, see wmpl.Dynesty.FitProblem.saveFitProblem.

    Keyword arguments:
        output_dir: [str] Path to the output folder. Empty string by default, which uses the one of the file.
        resume: [bool] Resume the last run instead of starting a new one. True by default.
        only_plot: [bool] Only make the plots of the last run. False by default.
        cores: [int] Number of processes. None by default, which uses all available cores.
        save_backup: [bool] Save a backup of the results. True by default.
        n_live: [int] Number of live points of a new run. None by default, which uses the one of nautilus.

    Return:
        [bool] False if the run has failed.
    """

    out_folder = os.path.abspath(output_dir or os.path.dirname(os.path.abspath(problem_file)))
    mkdirP(out_folder)

    run_options = dict(resume=resume, cores=(cores or multiprocessing.cpu_count()), save_backup=save_backup, \
        n_live=n_live)

    # The plots can also be made while the run goes on
    if only_plot:
        runOrPlotProblem(problem_file, out_folder, **run_options)
        return True

    # Let only one process work on the run, and wait if the GUI takes the lock to see if it is free
    locked, lock_file = lockFileProcess(os.path.join(out_folder, LOCK_FILE), timeout=5.0)
    if not locked:
        print("The run in {:s} is already running".format(out_folder))
        return False

    run_status = RunStatus(out_folder, run_options['cores'], N_EFFECTIVE)
    try:
        run_status.update('running')
        runOrPlotProblem(problem_file, out_folder, run_status=run_status, **run_options)
        run_status.update('finished')

    except RunStopped as e:
        print("\n{}".format(e))
        run_status.update('stopped')

    except KeyboardInterrupt:
        run_status.update('stopped')
        raise

    except Exception as e:

        traceback.print_exc()
        error = "{:s}: {}".format(type(e).__name__, e)

        # The result is complete if only the plots have failed
        if run_status.values['state'] == 'plotting':
            run_status.update('finished', \
                message="Not all plots and tables could be made. {:s}".format(error))
        else:
            run_status.update('failed', message=error)

        return False

    finally:
        run_status.removeStopFile()
        unlockFileProcess(lock_file)

    return True



def runOrPlotProblem(problem_file, out_folder, run_status=None, resume=True, cores=1, save_backup=True, \
    n_live=None):
    """ Set up the output folder of a saved fit, and run it or make the plots of the last run. The
        observations, the priors and all settings of the simulation are used as they are in the file.

    Arguments:
        problem_file: [str] Path to the file with the fit.
        out_folder: [str] Path to the output folder.

    Keyword arguments:
        run_status: [RunStatus object] State of the run. None by default, which only makes the plots.
        resume, cores, save_backup, n_live: See runFitProblem.
    """

    missing = missingPackages()
    if missing:
        raise ImportError(packagesMessage(missing))

    problem = loadFitProblem(problem_file)
    obs_data, bounds, flags_dict, fixed_values = problem.obs, problem.bounds, problem.flags_dict, \
        problem.fixed_values

    if run_status is not None:
        run_status.update('running', fit_params=fittedNames(problem))

    # Check that the run starts from the solution which was shown in the GUI
    log_likelihood = problem.logLikelihood()
    print("Log-likelihood of the start values: {!r}".format(float(log_likelihood)))
    if (problem.start_log_likelihood is not None) and (not np.isclose(log_likelihood, \
        problem.start_log_likelihood, rtol=1e-6, atol=0)):

        raise ValueError("The log-likelihood of the start values was {!r} in the GUI, so the simulations " \
            "are different here".format(problem.start_log_likelihood))

    # Select the checkpoint, with the number of the run in the names of all files
    event_name = os.path.basename(problem_file).replace(PROBLEM_SUFFIX, "")
    dynesty_file, _, run_suffix = selectRunFile(os.path.join(out_folder, event_name + '.dynesty'), \
        out_folder, 'nautilus', resume or (run_status is None))
    base_name = event_name + run_suffix
    log_file_path = os.path.join(out_folder, "log_{:s}.txt".format(base_name))

    # Save the priors in the usual form
    prior_files = []
    for lines, extension in ((problem.prior_lines, '.prior'), (problem.extraprior_lines, '.extraprior')):
        if lines:
            prior_files.append(os.path.join(out_folder, event_name + extension))
            with open(prior_files[-1], 'w') as f:
                f.write("# Priors of {:s}, which has also the observations and the settings of the " \
                    "simulation\n".format(os.path.basename(problem_file)))
                f.write("\n".join(lines) + "\n")

    setupDynestyOutputDir(out_folder, obs_data, bounds, flags_dict, fixed_values, dynesty_file=dynesty_file, \
        prior_path=prior_files, base_name=base_name, log_file_path=log_file_path)

    # Plot the manual fit
    plotJSONDataVsObs(obs_data, out_folder)

    with open(os.path.join(out_folder, "obs_data_{:s}.json".format(base_name)), 'w') as f:
        json.dump(vars(obs_data), f, indent=4, default=jsonDefault)

    if run_status is not None:
        dynestyMainRun(dynesty_file, obs_data, bounds, flags_dict, fixed_values, cores, \
            output_folder=out_folder, base_name=base_name, log_file_path=log_file_path, \
            save_backup=save_backup, n_live=n_live, run_status=run_status, \
            n_band_samples=N_BAND_SAMPLES)
        return None

    restored_run = restoreRunResults(dynesty_file, os.path.join(out_folder, \
        "{:s}_posterior_backup.pkl.gz".format(base_name)), log_file_path, bounds, flags_dict, fixed_values)
    if restored_run is None:
        print("The results of {:s} could not be loaded, skipping the plots".format(base_name))
        return None

    plotDynestyResults(restored_run[0], obs_data, flags_dict, fixed_values, out_folder, base_name, \
        log_file_path, cores, save_backup=save_backup, n_band_samples=N_BAND_SAMPLES)



def setupDynestyOutputDir(out_folder, obs_data, bounds, flags_dict, fixed_values, pickle_files='', dynesty_file='', prior_path='', base_name='', log_file_path='', report_txt=''):
    """
    Create the output folder and set up the log file.
    """
    # check if the out_folder is empty and set it to the same folder as the dynesty_file
    if log_file_path == '':
        log_file_path = os.path.join(out_folder, f"log_{base_name}.txt")
        base_name_log = "log_{base_name}.txt"
    else:
        base_name_log = os.path.basename(log_file_path)

    print("--------------------------------------------------")
    # check if a file with the name "log"+n_PC_in_PCA+"_"+str(len(df_sel))+"ev.txt" already exist
    if os.path.exists(log_file_path):
        # clear the file
        with open(log_file_path, "w") as log_file:
            log_file.write("")
        # # remove the file
        # os.remove(log_file_path)
    sys.stdout = Logger(out_folder,base_name_log) # 
    print(f"Meteor:", base_name)
    print("  File name:    ", pickle_files)
    print("  Report file: ", report_txt)
    print("  Dynesty file: ", dynesty_file)
    print("  Prior file:   ", prior_path)
    if describeRunSettings(obs_data):
        print("  Cameras:      ", describeRunSettings(obs_data))
    print("  Output folder:", out_folder)
    print("  Bounds:")
    param_names = list(flags_dict.keys())
    for (low_val, high_val), param_name in zip(bounds, param_names):
        print(f"    {param_name}: [{low_val}, {high_val}] flags={flags_dict[param_name]}")
    print("  Fixed Values: ", fixed_values)
    # Close the Logger to ensure everything is written to the file STOP COPY in TXT file
    sys.stdout.close()
    # Reset sys.stdout to its original value if needed
    sys.stdout = sys.__stdout__
    print("--------------------------------------------------")

    # create output folder and put the image
    os.makedirs(out_folder, exist_ok=True)
    if getattr(obs_data, 'usg_input', False):
        plotUSGLightCurve(obs_data, output_folder=out_folder, file_name=base_name)
    else:
        plotSimVsObsResiduals(obs_data, output_folder=out_folder, file_name=base_name)

    # Save the wake files with the run and show the measured wake
    wake_files = getattr(obs_data, 'wake_files', None)
    if (wake_files is not None) and len(wake_files):
        copied_wake_files = copyWakeFiles(wake_files, out_folder)
        if copied_wake_files:
            obs_data.wake_files = copied_wake_files

    if getattr(obs_data, 'wake_profiles', None):
        plotWake(obs_data, None, out_folder, base_name + '_measured')

    dynesty_file_in_output_path = os.path.join(out_folder,os.path.basename(dynesty_file))
    # copy the dynesty file to the output folder if not already there
    if not os.path.exists(dynesty_file_in_output_path) and os.path.isfile(dynesty_file):
        shutil.copy(dynesty_file, out_folder)
        print("dynesty file copied to output folder:", dynesty_file_in_output_path)

        # Copy the ground-frame marker with the checkpoint
        if os.path.isfile(groundFrameMarkerPath(dynesty_file)):
            shutil.copy(groundFrameMarkerPath(dynesty_file), out_folder)

        # Copy the priors of a nautilus run with the checkpoint
        if os.path.isfile(priorsRecordPath(dynesty_file)):
            shutil.copy(priorsRecordPath(dynesty_file), out_folder)

    if os.path.isfile(report_txt):
        # copy the report file to the output folder if not already there
        report_txt_in_output_path = os.path.join(out_folder,os.path.basename(report_txt))
        if not os.path.exists(report_txt_in_output_path):
            shutil.copy(report_txt, out_folder)
            print("report file copied to output folder:", report_txt_in_output_path)

    # Copy the prior files
    for prior_file in (prior_path if isinstance(prior_path, list) else [prior_path]):
        if prior_file:
            copyPriorFile(prior_file, out_folder, base_name)

    # Copy the light curve file
    if os.path.isfile(getattr(obs_data, 'lc_file', "")):
        copyPriorFile(obs_data.lc_file, out_folder, base_name)

    # Copy the camera file, but not into the folder of the observations or a folder in it, where it would be
    #   used in the next runs
    camera_file = getattr(obs_data, 'camera_file', "")
    if os.path.isfile(camera_file) and (not isInInputFolder(out_folder, pickle_files)) \
        and (os.path.realpath(out_folder) != os.path.realpath(os.path.dirname(camera_file))):

        shutil.copy(camera_file, out_folder)
        print("camera file copied to output folder:", out_folder)

    # Dictionary to track count of each base name
    base_name_counter = {}

    for pickle_file in pickle_files:
        
        # Check that the file actually exists
        if not os.path.isfile(pickle_file):
            print("Original observation file not found, not copied:", pickle_file)
            continue
        
        # Extract the base filename
        base_name = os.path.basename(pickle_file)
        
        # Check if we've seen this filename before
        if base_name in base_name_counter:
            base_name_counter[base_name] += 1
            # Insert a suffix to differentiate
            root, ext = os.path.splitext(base_name)
            new_base_name = f"{root}_{base_name_counter[base_name]}{ext}"
        else:
            # First time seeing this base_name
            base_name_counter[base_name] = 0
            new_base_name = base_name

        # Compute the destination path
        dest_path = os.path.join(out_folder, new_base_name)

        # check if pickle_file and dest_path are the same
        if os.path.realpath(pickle_file) != os.path.realpath(dest_path):
            # Copy the file
            shutil.copy(pickle_file, dest_path)
            print(f"Copied {pickle_file} to {dest_path}")

    return dynesty_file_in_output_path



class autoSetupDynestyFiles:
    """
    Automatically prepares .dynesty output filenames and associated prior configurations 
    for meteor observation data, supporting both single files and large directory trees 
    with multiple observations and multi-camera clusters.

    Key Features:
    1. Flexible Input Handling:
       - Accepts either a single file or a directory as input.
       - Recursively traverses directories to locate `.pickle` files containing trajectory data.
       - Groups files into meteor clusters based on time proximity (within 1 second) and camera station overlap.
       - Clusters are constructed with preference for files already containing all stations. Otherwise, unique subsets are used.

    2. Dynesty File and Output Management:
       - For each cluster or file, constructs a corresponding `.dynesty` output file.
       - The run which is resumed, or the name of a new run (_n1, _n2, ...) is chosen by selectRunFile.
       - Output directories are organized by meteor base name. If an `output_dir` is provided, a subfolder is created there; otherwise, results remain in the same folder.

    3. Prior Configuration:
       - If a valid `prior_file` is given, it is applied to all observations.
       - Otherwise, the code searches the input file's directory for a `.prior` file.
       - If no prior is found, default values are used.
       - Additional support for reading prior noise estimates (lag and luminosity) from `.prior` files.

    4. Multi-Camera and Observation Instance Management:
       - Supports merging multiple `.pickle` files from different cameras into a single observation instance.
       - For each meteor, stores:
         - `.dynesty` file path
         - Input pickle file(s)
         - Prior bounds and flags
         - Output folder
         - Path to associated `report.txt` (or `report_sim.txt`) for IAU identification
         - Fully initialized `ObservationData` instance, accessible via `obsInstance(base_name)`

    This class streamlines the processing of diverse meteor datasets by automatically grouping observations, assigning priors, and managing file I/O in a reproducible way, enabling large-scale nested sampling analysis on multi-camera meteor networks.
    """

    def __init__(self, input_dir_or_file, prior_file="", output_dir="", use_all_cameras=False,
                 pick_position=0, extraprior_file="", camera_file="", lc_file="", usg_input=False,
                 wake_dir="", n_wakes=WAKE_N_PROFILES):
        """ Initialize the autoSetupDynestyFiles class.

        Arguments:
            input_dir_or_file: [str] Path to the input directory or file.

        Keyword arguments:
            prior_file: [str] Path to the prior file. Empty string by default.
            output_dir: [str] Path to the output directory. Empty string by default.
            use_all_cameras: [bool] Flag to use all cameras. False by default.
            pick_position: [float] Position of the picks in the frames, 0 for the leading edge of the meteor,
                0.5 for its centre and 1 for the trailing edge. 0 by default.
            extraprior_file: [str] Path to an extra prior file. Empty string by default.
            camera_file: [str] Path to a camera file. Empty string by default, which looks for one in the
                folder of the observations.
            lc_file: [str] Path to a CSV file with the light curve. Empty string by default.
            usg_input: [bool] The input is a USG/CNEOS input file of the MetSim GUI. False by default.
            wake_dir: [str] Path to the folder with the measured wake profiles. Empty string by default, which
                looks for them in the folder of the observations and in its subfolders.
            n_wakes: [int] Number of fitted wake profiles, 0 for all. WAKE_N_PROFILES by default.

        """
        self.input_dir_or_file = input_dir_or_file
        self.prior_file = prior_file
        self.output_dir = output_dir
        self.use_all_cameras = use_all_cameras
        self.pick_position = pick_position
        self.extraprior_file = extraprior_file  # to be filled if found
        self.camera_file = camera_file
        self.lc_file = lc_file
        self.usg_input = usg_input
        self.wake_dir = wake_dir
        self.n_wakes = n_wakes

        # Prepare placeholders
        self.base_names = []        # [base_name, ...] (no extension)
        self.input_folder_file = [] # [(dynesty_file, input_file, bounds, flags_dict, fixed_values), ...]
        self.priors = []            # [used_prior_path_or_empty_string, ...]
        self.output_folders = []    # [output_folder_for_this_dynesty, ...]
        self.report_txt = []          # [report_txt_path, ...]
        self.observation_objects = {}  # {base_name: observation_instance}

        # Kick off processing
        self.processInput()

    def processInput(self):
        """Decide if input is file or directory, build .dynesty, figure out prior, and store results."""
        if os.path.isfile(self.input_dir_or_file):
            # Single file case
            input_file = self.input_dir_or_file
            root = os.path.dirname(input_file) or '.'
            # take all the files in the folder
            files = os.listdir(root)
            self.mainDirConstructor(input_file,root,files)

        else:

            all_pickle_files = []

            # Walk through all subdirectories and find pickle files
            for root, dirs, files in os.walk(self.input_dir_or_file):
                pickle_files = [f for f in files if f.endswith('.pickle')]
                if not pickle_files:
                    continue

                # Flatten list using extend (instead of appending a list inside a list)
                all_pickle_files.extend(os.path.join(root, f) for f in pickle_files)

            print(all_pickle_files)

            # Call function to process found pickle files
            clusters = self.combinePickleFiles(all_pickle_files)

            print(f"Found {len(clusters)} meteors in {self.input_dir_or_file}")
            for i, cluster_info in enumerate(clusters, start=1):
                # print(f"Cluster #{i}")
                print("meteor:", cluster_info['cluster_name'])
                # print("Filenames:", cluster_info['filenames'])
                print("Union stations:", cluster_info['union_stations'])
                # print("Time range:", cluster_info['jd_range'])
                # print("-----------------")

                # now check if only a single file is found in the cluster
                if len(cluster_info['filenames']) == 1:
                    input_file = cluster_info['filenames'][0]
                    root = os.path.dirname(input_file)
                    files = os.listdir(root)
                    self.mainDirConstructor(input_file,root,files)

                elif len(cluster_info['filenames']) > 1:
                    # Combine multiple files into a single observation instance
                    print("Multiple files found in the cluster. Combine them into a single observation instance.")
                    # check if all cluster_info['filenames'] are in the same folder already
                    if all(os.path.dirname(cluster_info['filenames'][0]) == os.path.dirname(f) for f in cluster_info['filenames']):
                        root = os.path.dirname(cluster_info['filenames'][0])
                        files = os.listdir(root)
                        self.mainDirConstructor(cluster_info['filenames'],root,files,cluster_info['cluster_name'])
                    else:
                        # join self.input_dir_or_file and cluster_info['cluster_name'] to create a new folder
                        new_combined_input_folder = os.path.join(self.input_dir_or_file, cluster_info['cluster_name'])
                        # check if the folder exists
                        if os.path.exists(new_combined_input_folder):
                            root = new_combined_input_folder
                            files = os.listdir(root)
                            self.mainDirConstructor(cluster_info['filenames'],root,files,cluster_info['cluster_name'])
                        else:
                            self.mainDirConstructor(cluster_info['filenames'],new_combined_input_folder,[],cluster_info['cluster_name'])



    def combinePickleFiles(self, all_pickle_files, time_threshold=1/86400):
        """
        Group the given pickle files by time (within `time_threshold` in JD).
        
        For each group (cluster):
        1) Compute the union of all stations (cameras) in that cluster.
        2) If at least one file in the cluster already has ALL stations, 
            pick ONLY that/those file(s). 
            Otherwise, pick all unique station sets (removing exact duplicates).
        3) Return a list of dicts, each with:
            'filenames':       the .pickle files selected for that cluster
            'union_stations':  sorted list of all stations
            'jd_range':        (min_jd, max_jd)
            'cluster_name':    string like "YYYYMMDD_HHMMSS.sss" from avg(min_jd, max_jd)
        """
        data = []
        for fullpath in all_pickle_files:
            folder, fname = os.path.split(fullpath)

            ## more optional filtering of files
            # if '_sim.pickle' in fname:
            #     print(f"Skipping simulation file: {fullpath}")
            #     continue
            # if 'Monte Carlo' in fullpath:
            #     print(f"Skipping MonteCarlo file: {fullpath}")
            #     continue
            # if '_skyfit2' in fullpath:
            #     print(f"Skipping skyfit2 file: {fullpath}")
            #     continue

            try:
                traj = loadPickle(folder, fname)  # your existing load function
            except Exception as e:
                print(f"Cannot load pickle {fullpath}: {e}")
                continue
            
            if not hasattr(traj, 'orbit'):
                print(f"Trajectory data not found in {fullpath}")
                continue
            
            jdt_ref = getattr(traj, 'jdt_ref', None)
            if jdt_ref is None:
                print(f"No jdt_ref found in {fullpath}")
                continue
            
            station_ids = []
            for obs in getattr(traj, 'observations', []):
                station_ids.append(obs.station_id)
            
            data.append({
                'filename': fullpath,
                'jdt_ref': jdt_ref,
                'stations': frozenset(station_ids)
            })
        
        if not data:
            print("No valid trajectory data found.")
            return []

        # Sort by time, keeping the order of equal timestamps
        df = pd.DataFrame(data).sort_values('jdt_ref', kind='mergesort').reset_index(drop=True)

        # ---------------------------------------------
        # Cluster by checking consecutive files' times
        # ---------------------------------------------
        clusters_raw = []
        current_cluster = [df.iloc[0]]

        for i in range(1, len(df)):
            curr_row = df.iloc[i]
            prev_row = current_cluster[-1]
            if abs(curr_row['jdt_ref'] - prev_row['jdt_ref']) <= time_threshold:
                current_cluster.append(curr_row)
            else:
                clusters_raw.append(current_cluster)
                current_cluster = [curr_row]

        if current_cluster:
            clusters_raw.append(current_cluster)

        # -------------------------------------------------
        # Build final clusters, check for "all cameras" file
        # -------------------------------------------------
        clusters_result = []
        for cluster_rows in clusters_raw:
            # 1) Compute the union of all stations in this cluster
            union_stations = set()
            jd_values = []
            for row in cluster_rows:
                union_stations |= row['stations']
                jd_values.append(row['jdt_ref'])

            min_jd = min(jd_values)
            max_jd = max(jd_values)
            cluster_time = []
            for jd_value in jd_values:
                # transform the jd_value to a datetime object
                timestamp = (jd_value - 2440587.5)*86400.0
                dt = datetime.datetime.utcfromtimestamp(timestamp)
                base_str = dt.strftime("%Y%m%d_%H%M%S")
                msec = dt.microsecond // 1000
                cluster_time.append(f"{base_str}.{msec:03d}")
            # put jd_values in 
            avg_jd = np.mean(jd_values)
            timestamp = (avg_jd - 2440587.5)*86400.0
            avg_dt = datetime.datetime.utcfromtimestamp(timestamp)

            base_str = avg_dt.strftime("%Y%m%d_%H%M%S")
            msec = avg_dt.microsecond // 1000
            # cluster_name = f"{base_str}-{msec:03d}_combined"
            cluster_name = f"{base_str}_combined"

            # 2) See if any file in cluster_rows has ALL stations
            #    i.e., row['stations'] == union_stations
            files_with_all = [r for r in cluster_rows if r['stations'] == union_stations]

            if files_with_all:

                # Prefer the shallowest path so an original input pickle is chosen before a copy in an output
                #   subfolder
                chosen = min(files_with_all, \
                    key=lambda row: len(os.path.normpath(row['filename']).split(os.sep)))
                cluster_filenames = [chosen['filename']]
            else:
                # Otherwise, keep all unique station sets
                used_station_sets = set()
                cluster_filenames = []
                for row in cluster_rows:
                    if row['stations'] not in used_station_sets:
                        used_station_sets.add(row['stations'])
                        cluster_filenames.append(row['filename'])

            clusters_result.append({
                'cluster_name': cluster_name,
                'filenames': cluster_filenames,
                'union_stations': sorted(union_stations),
                'jd_range': (cluster_time)
            })

        return clusters_result


    def mainDirConstructor(self, input_file, root, files, base_name=""):
        """ Main function to return the observation instance """

        lag_noise_prior = np.nan
        lum_noise_prior = np.nan
        fps_prior = np.nan
        P_0m_prior = np.nan
        # If user gave a valid .prior path, read it once.
        if os.path.isfile(self.prior_file):
            prior_path_noise = self.prior_file
            lag_noise_prior, lum_noise_prior, fps_prior, P_0m_prior = readSimParams(self.prior_file)
        else:
            # Look for local .prior
            existing_prior_list = [f for f in files if f.endswith(".prior")]
            if existing_prior_list:
                prior_path_noise = os.path.join(root, existing_prior_list[0])
                lag_noise_prior, lum_noise_prior, fps_prior, P_0m_prior = readSimParams(prior_path_noise)

        if not (np.isnan(lag_noise_prior) or np.isnan(lum_noise_prior)):
            print("Found noise in prior file: lag",lag_noise_prior,"m, lum",lum_noise_prior,"J/s")

        # If user gave a valid .prior path, read it once.
        if os.path.isfile(self.prior_file):
            prior_path = self.prior_file
        else:
            # Look for local .prior
            existing_prior_list = [f for f in files if f.endswith(".prior")]
            if existing_prior_list:
                prior_path = os.path.join(root, existing_prior_list[0])
                # print the prior path has been found
                print(f"Take the first Prior file found in the same folder as the observation file: {prior_path}")
            else:
                # default
                prior_path = ""

        # The default priors are for faint meteors
        if self.usg_input and (not prior_path):
            print("Skipping {:s}: a USG fireball needs a prior file or a manual fit (--metsim_json)".format( \
                input_file))
            return

        # Take the camera file given by the user or the one with the observations
        try:
            input_paths = input_file if isinstance(input_file, list) else [input_file]
            camera_file = findCameraFile(self.camera_file, \
                [os.path.dirname(path) or '.' for path in input_paths])
            if camera_file:
                print("Camera file:", camera_file)

            observation_instance = ObservationData(input_file, self.use_all_cameras, lag_noise_prior, 
                lum_noise_prior, fps_prior, P_0m_prior, self.pick_position, prior_path, camera_file, \
                self.lc_file, usg_input=self.usg_input, wake_dir=self.wake_dir, n_wakes=self.n_wakes)

            # Find the wake with the observations if the user did not give its folder
            wake_dir = ""
            if (not self.wake_dir) and (not self.usg_input) and input_paths[0].endswith('.pickle'):
                wake_dir = findWakeFolder(input_paths)

            # Fit the other data if the files which were found cannot be used
            if wake_dir:
                try:
                    observation_instance.loadWake(wake_dir, n_wakes=self.n_wakes)
                    print("Wake found in:", wake_dir)
                except WakeError as e:
                    print("The wake found in {:s} is not used: {}".format(wake_dir, e))

        except (CameraFileError, NoLightCurveError, NoLagError, WakeError) as e:
            print("Skipping {}: {}".format(input_file, e))
            return

       # check if any camera was found if not return
        if not hasattr(observation_instance,'stations_lag'):
            print("No camera found in the observation file:", input_file)
            return

        # check if new_json_file_save is present in observation_instance
        if hasattr(observation_instance, 'new_json_file_save'):
            # change the input_file to the new_json_file_save
            input_file = observation_instance.new_json_file_save


        # check if input_file is a list
        if isinstance(input_file, list):
            # take the first file in the list
            file_name_no_ext = base_name
            input_files_save = input_file
            # check if among the file_name there is one that contains _mir if so take it
            if any("_mir" in f for f in input_file):
                # take the first element of the array that contains _mir
                file_name_IAU = [f for f in input_file if "_mir" in f][0]
            else:
                # take the first element of the array
                file_name_IAU = input_file[0]
        else:
            file_name_no_ext = os.path.splitext(input_file)[0]
            input_files_save = [input_file]
            file_name_IAU = input_file
        
        # Get the directory where self.file_name is stored
        file_dir_IAU = os.path.dirname(file_name_IAU) or '.'

        # Define the filenames to look for
        report_file = None
        for file_name in os.listdir(file_dir_IAU):
            if file_name.endswith("report.txt"):
                print("Found report.txt file to extract IAU code")
                report_file = file_name
                break
        if report_file is None:
            for file_name in os.listdir(file_dir_IAU):
                if file_name.endswith("report_sim.txt"):
                    print("Found report_sim.txt file to extract IAU code")
                    report_file = file_name
                    break
        # If no report file is found, return None
        if report_file is None:
            print("No report .txt file found in the directory")
            report_file = ''
        
        dynesty_file = os.path.join(root, file_name_no_ext + ".dynesty")

        # If user gave a valid .prior path, read it once.
        if os.path.isfile(self.prior_file):
            prior_path = self.prior_file
            bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(observation_instance,self.prior_file)
        else:
            bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(observation_instance,prior_path)

        # if given open the extra prior file and append the bounds, flags_dict, fixed_values
        if os.path.isfile(self.extraprior_file):
            bounds, flags_dict, fixed_values = appendExtraPriorsToBounds(observation_instance,bounds, flags_dict, fixed_values, file_path=self.extraprior_file)
            # if extraprior_file is find then add the path to the prior_path as an array of strings but since is a single file, it will need to be extended
            prior_path = [prior_path, self.extraprior_file]
        else:
            # Look for local .extraprior
            existing_extraprior_list = [f for f in files if f.endswith(".extraprior")]
            if existing_extraprior_list:
                extraprior_path = os.path.join(root, existing_extraprior_list[0])
                # print the prior path has been found
                print(f"Take the first extraprior file found in the same folder as the observation file: {extraprior_path}")
                bounds, flags_dict, fixed_values = appendExtraPriorsToBounds(observation_instance,bounds, flags_dict, fixed_values, file_path=extraprior_path)
                prior_path = [prior_path, extraprior_path]

        if self.usg_input:

            # Use a constant luminous efficiency if its type is not in the prior file
            if ('lum_eff_type' not in flags_dict) and ('lum_eff_type' not in fixed_values):
                fixed_values['lum_eff_type'] = 0

            # Take the constant luminous efficiency of Brown et al. (2002) if there is no value
            if (fixed_values.get('lum_eff_type') == 0) and ('lum_eff' not in flags_dict) \
                and ('lum_eff' not in fixed_values):

                fixed_values['lum_eff'] = observation_instance.lum_eff_brown

        # The camera file has priority over the prior file
        if hasattr(observation_instance, 'camera_settings') and ('P_0m' in fixed_values):
            fixed_values['P_0m'] = observation_instance.P_0m

        if base_name == "":
            base_name = self.extractBaseName(input_file)
            
        if self.output_dir=="":
            # # if root do not exist create it
            # if not os.path.exists(root):
            #     os.makedirs(root)
            # Output folder is not specified
            output_folder = root
        else:
            # Output folder is specified
            output_folder = os.path.join(self.output_dir, base_name)
            # if not os.path.exists(output_folder):
            #     os.makedirs(output_folder)

        # Store results
        self.base_names.append(base_name)
        self.input_folder_file.append((dynesty_file, input_files_save, bounds, flags_dict, fixed_values))
        self.priors.append(prior_path)
        self.output_folders.append(output_folder)
        self.report_txt.append(os.path.join(file_dir_IAU, report_file))
        self.observation_objects[base_name] = observation_instance


    def obsInstance(self, base_name):
        """Return the observation instance corresponding to a specific base name."""
        return self.observation_objects.get(base_name, None)

    def extractBaseName(self, file_path):
        """ Extract the base name (timestamp) from a file path.

        Arguments:
            file_path: [str] Full path or filename of the file.

        Return:
            base_name: [str] Extracted base name (e.g. "YYYYMMDD_HHMMSS") or filename without extension.

        """
        filename = os.path.basename(file_path)  # Extract just the file name
        name_without_ext, _ = os.path.splitext(filename)  # Remove extension

        # Define regex pattern for YYYYMMDD_HHMMSS
        pattern = r"^(\d{8}_\d{6})"

        # Try to match the pattern
        match = re.match(pattern, name_without_ext)
        if match:
            return match.group(1)  # Return only the matched timestamp
        else:
            return name_without_ext  # Return the full name if no match

    def findPriorFile(self, folder):
        """Return the first .prior file found, or None if none."""
        for f in os.listdir(folder):
            if f.endswith(".prior"):
                return os.path.join(folder, f)
        return None



def isInInputFolder(folder, input_files):
    """ Check if a folder is the common folder of the input files, or is inside it.

    Arguments:
        folder: [str] Path to the folder.
        input_files: [list of str] Paths to the input files.

    Return:
        [bool] True if the folder is searched when the input folder is given again.
    """

    if not input_files:
        return False

    folder = os.path.realpath(folder)
    input_folder = os.path.commonpath([os.path.realpath(os.path.dirname(path)) for path in input_files])

    return os.path.commonpath([folder, input_folder]) == input_folder



def copyPriorFile(prior_file, out_folder, run_name):
    """ Copy a prior or a light curve file to the output folder. If the folder has another file with the same
        name, which was used by an earlier run, the file is saved as a text file with the name of the run. It
        is then not taken by mistake in the next runs.

    Arguments:
        prior_file: [str] Path to the prior, extraprior or light curve file.
        out_folder: [str] Path to the output folder.
        run_name: [str] Name of the event with the number of the run.
    """

    out_file = os.path.join(out_folder, os.path.basename(prior_file))
    if os.path.exists(out_file):
        if filecmp.cmp(prior_file, out_file, shallow=False):
            return

        kind = os.path.splitext(prior_file)[1].lstrip('.') or 'prior'
        out_file = os.path.join(out_folder, "{:s}_{:s}.txt".format(kind, run_name))

    shutil.copy(prior_file, out_file)
    print("Input file copied to output folder:", out_file)



def groundFrameMarkerPath(dynesty_file):
    """ Compute the path of the file that marks a dynesty run as simulated relative to the ground.

    Arguments:
        dynesty_file: [str] Path to the dynesty checkpoint file.

    Return:
        [str] Path of the marker file.
    """

    return dynesty_file + '.ground_frame'



def readFittedData(dynesty_file):
    """ Read which data was fitted in an existing run.

    Arguments:
        dynesty_file: [str] Path to the dynesty checkpoint file.

    Return:
        [tuple of str] Names of the fitted data, None if there is no run.
    """

    if not os.path.isfile(dynesty_file):
        return None

    marker_file = groundFrameMarkerPath(dynesty_file)
    if os.path.isfile(marker_file):
        with open(marker_file) as f:
            for line in f:
                if line.startswith(FIT_DATA_LABEL):
                    return parseFitData(line[len(FIT_DATA_LABEL):])

    # The fitted data of a nautilus run without the marker is checked with its priors
    if isNautilusFile(dynesty_file):
        return None

    # The older runs fitted all data
    return DEFAULT_FIT_DATA



def readRunCameras(dynesty_file):
    """ Read which stations and camera settings were used in an existing run.

    Arguments:
        dynesty_file: [str] Path to the dynesty checkpoint file.

    Return:
        [str] Stations and their settings, an empty string if the run was made without a camera file, None if
            there is no run.
    """

    if not os.path.isfile(dynesty_file):
        return None

    marker_file = groundFrameMarkerPath(dynesty_file)
    if os.path.isfile(marker_file):
        with open(marker_file) as f:
            for line in f:
                if line.startswith(CAMERAS_LABEL):
                    return line[len(CAMERAS_LABEL):].strip()

    return ""



def describeRunSettings(obs_data):
    """ Describe the stations, the camera settings and the files on which the fit depends.

    Arguments:
        obs_data: [object] Observations with the fitted data.

    Return:
        [str] Settings, which have to be the same to resume or plot a run.
    """

    # A run which does not fit the wake can be compared with any wake
    fits_wake = 'wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA)

    return "; ".join([text for text in (getattr(obs_data, 'camera_settings', ""), \
        getattr(obs_data, 'wake_settings', "") if fits_wake else "") if text])



def selectRunFile(dynesty_file, out_folder, sampler=None, resume=True):
    """ Select the checkpoint file of the run. The runs of an event are numbered, as event.dynesty,
        event_n1_nautilus.h5, event_n2.dynesty, etc., so that all runs have different output files.

    Arguments:
        dynesty_file: [str] Path to the dynesty checkpoint file of the first run of the event.
        out_folder: [str] Path to the output folder, where the checkpoint is if the run was started before.

    Keyword arguments:
        sampler: [str] Sampler, dynesty or nautilus. None by default, which takes the sampler of the last
            run, and nautilus for a new one.
        resume: [bool] Resume the last run instead of starting a new one. True by default.

    Return:
        run_file, existing_file, run_suffix: [tuple of str] Path to the checkpoint, the path where it already
            exists, which can be in the output folder, and the number of the run which is added to the names
            of the output files, e.g. _n1. It is empty for the first run.
    """

    base_path = os.path.splitext(dynesty_file)[0]
    in_folder, event_name = os.path.split(base_path)

    # Find the numbers of all runs of the event, nautilus is taken if both have the same number. A run which
    #   was just started has no checkpoint yet, only the marker file
    runs = []
    numbers = []
    pattern = re.escape(event_name) + r"(?:_n(\d+))?({:s}|\.dynesty)({:s})?$".format( \
        re.escape(NAUTILUS_SUFFIX), re.escape(groundFrameMarkerPath("")))
    for folder in (in_folder or '.', out_folder):
        for name in (os.listdir(folder) if os.path.isdir(folder) else []):
            match = re.match(pattern, name)
            if match:
                numbers.append(int(match.group(1) or 0))
                if match.group(3) is None:
                    runs.append((numbers[-1], 'nautilus' if match.group(2) == NAUTILUS_SUFFIX else 'dynesty'))

    # Take the last run of the sampler, or the next number for a new run
    sampler_runs = [run for run in runs if sampler in (None, run[1])]
    if resume and sampler_runs:
        number, sampler = max(sampler_runs)
    else:
        number = max(numbers) + 1 if numbers else 0
        sampler = sampler or 'nautilus'

    run_suffix = "_n{:d}".format(number) if number else ""
    run_file = base_path + run_suffix + '.dynesty'
    if sampler == 'nautilus':
        run_file = nautilusFilePath(run_file)

    out_file = os.path.join(out_folder, os.path.basename(run_file))

    return run_file, (out_file if os.path.isfile(out_file) else run_file), run_suffix



def restoreRunResults(dynesty_file, backup_file, log_file_path, bounds=None, flags_dict=None, \
    fixed_values=None):
    """ Load the results of a run from its checkpoint, or from the backup if the checkpoint cannot be read.

    Arguments:
        dynesty_file: [str] Path to the dynesty checkpoint file.
        backup_file: [str] Path to the backup file, which does not have to exist.
        log_file_path: [str] Path to the log file, to which the errors are added.

    Keyword arguments:
        bounds: [list] Bounds of the sampled parameters, only needed for nautilus. None by default.
        flags_dict: [dict] Flags of the sampled parameters, only needed for nautilus. None by default.
        fixed_values: [dict] Values of the fixed parameters, only needed for nautilus. None by default.

    Return:
        [tuple] Results of the run, True if it was simulated relative to the ground, and the path of the file
            which was loaded. None if no file could be loaded.
    """

    def _logError(message):
        print("\n" + message)
        with open(log_file_path, 'a') as log_file:
            log_file.write("\n" + message + "\n")


    try:
        if isNautilusFile(dynesty_file):
            results = restoreNautilusResults(dynesty_file, bounds, flags_dict, fixed_values)
        else:
            results = dynesty.DynamicNestedSampler.restore(dynesty_file).results

        # All nautilus runs were simulated relative to the ground
        ground_frame = isNautilusFile(dynesty_file) or os.path.isfile(groundFrameMarkerPath(dynesty_file))

        return results, ground_frame, dynesty_file

    except Exception as e:
        _logError("Error loading the results of the run: {}".format(e))
        if not isNautilusFile(dynesty_file):
            _logError("Note: a .dynesty file can only be loaded with the version of dynesty it was made " \
                "with, the installed one is {:s}.".format(dynesty.__version__))

    if not os.path.isfile(backup_file):
        _logError("No backup dynesty file found at: {:s}".format(backup_file))
        return None

    try:
        results, _, backup_small = restoreBackupDynesty(backup_file)
        print("Loaded backup dynesty file: {:s}".format(backup_file))
        return results, backup_small['dynesty'].get('ground_frame', False), backup_file

    except Exception as e:
        _logError("Error loading the backup dynesty file: {}".format(e))
        return None



def replayInTheFrameOfTheRun(obs_data, ground_frame, source):
    """ Select the model with which the samples of a restored dynesty run are replayed. Runs made before
        MetSim was simulated relative to the ground are replayed with the inertial speed, and the constants
        of their replay keep the inertial values without v_rotation, as they were saved before.

    Arguments:
        obs_data: [ObservationData object] Observations, changed in place.
        ground_frame: [bool] The run was simulated relative to the ground.
        source: [str] Path of the restored checkpoint or backup, for the note.

    Return:
        None
    """

    obs_data.legacy_inertial_frame = not ground_frame

    if not ground_frame:
        print("NOTE: {:s} was made before MetSim was simulated relative to the ground, so its samples are " \
            "replayed with the inertial speed. Start a new run for results relative to the ground." \
            "".format(source))



@oneThreadPerProcess()
def dynestyMainRun(dynesty_file, obs_data, bounds, flags_dict, fixed_values, n_core=1, output_folder="", 
                    base_name="",log_file_path="", pool_MPI=None, save_backup=True, n_live=None, \
                    run_status=None, n_band_samples=None):
    """ Main function to run the nested sampling with dynesty, or with nautilus for a nautilus checkpoint.

    Arguments:
        dynesty_file: [str] Path to the Dynesty checkpoint file.
        obs_data: [object] Observation object containing observed data.
        bounds: [list] List of tuples defining bounds or parameters for each variable.
        flags_dict: [dict] Dictionary of flags specifying the distribution type for each variable.
        fixed_values: [dict] Dictionary of fixed variables.

    Keyword arguments:
        n_core: [int] Number of CPU cores to use. 1 by default.
        output_folder: [str] Path to the output directory. Empty string by default.
        file_name: [str] Base name of the file (used for logging/naming). Empty string by default.
        log_file_path: [str] Full path to the log file. Empty string by default.
        pool_MPI: [object] MPI pool object for parallel execution. None by default.
        save_backup: [bool] Save a backup of the results. True by default.
        n_live: [int] Number of live points of a new run. None by default, which uses the one of the sampler.
        run_status: [RunStatus object] Receives the progress of nautilus and the results, and can stop the
            run, see wmpl.Dynesty.FitRun. None by default.
        n_band_samples: [int] Largest number of samples for the uncertainty bands, see plotDynestyResults.
            None by default, which uses all of them.

    Return:
        None

    """

    print("Starting {:s} run...".format('nautilus' if isNautilusFile(dynesty_file) else 'dynesty'))

    # Stop if no sample could be simulated with the fixed values
    checkFixedValues(fixed_values)

    # Refuse to resume a run made before MetSim was simulated relative to the ground
    marker_file = groundFrameMarkerPath(dynesty_file)
    if os.path.exists(dynesty_file) and (not isNautilusFile(dynesty_file)) \
        and (not os.path.isfile(marker_file)) and getattr(obs_data, 'v_rotation', 0.0):

        raise ValueError("{:s} was made before MetSim was simulated relative to the ground and cannot be " \
            "resumed. Start a new run.".format(dynesty_file))

    # Refuse to resume a run which fits other data
    fit_data = getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA)
    run_fit_data = readFittedData(dynesty_file)
    if (run_fit_data is not None) and (run_fit_data != fit_data):
        raise ValueError("{:s} fits {:s} and not {:s}, and cannot be resumed. Start a new run.".format( \
            dynesty_file, ",".join(run_fit_data), ",".join(fit_data)))

    # Refuse to resume a run with other stations or camera settings
    camera_settings = describeRunSettings(obs_data)
    run_cameras = readRunCameras(dynesty_file)
    if (run_cameras is not None) and (run_cameras != camera_settings):
        raise ValueError("{:s} uses other stations, camera settings, light curve or wake ({:s}) and cannot " \
            "be resumed. Start a new run.".format(dynesty_file, run_cameras or "no camera file"))

    # Mark the run as simulated relative to the ground, and save which data it fits
    with open(marker_file, 'w') as f:
        f.write("MetSim simulated relative to the ground\n")
        f.write("{:s} {:s}\n".format(FIT_DATA_LABEL, ",".join(fit_data)))
        if camera_settings:
            f.write("{:s} {:s}\n".format(CAMERAS_LABEL, camera_settings))

    # Save the priors of a new dynesty run, and do not resume a run with other priors
    if not isNautilusFile(dynesty_file):
        if not os.path.exists(dynesty_file):
            with open(priorsRecordPath(dynesty_file), 'w') as f:
                json.dump(describePriors(bounds, flags_dict, fixed_values), f, indent=4)

        elif os.path.isfile(priorsRecordPath(dynesty_file)):
            checkPriorsOfTheRun(dynesty_file, bounds, flags_dict, fixed_values)

    # get variable names
    var_names = list(flags_dict.keys())
    # get the number of parameters
    ndim = len(var_names)
    print("Number of parameters:", ndim)

    # first check if fix_var is not {}
    if fixed_values:
        var_names_fix = list(fixed_values.keys())
        # check if among the noise_lum and noise_lag there is a "noise_lum" and if there is a "noise_lag"
        if 'noise_lum' in var_names_fix:
            # if so, set the noise_lum to the fixed value
            obs_data.noise_lum = fixed_values['noise_lum']
            print("Fixed noise in luminosity to:", fixed_values['noise_lum'])
        if 'noise_lag' in var_names_fix:
            # if so, set the noise_lag to the fixed value
            obs_data.noise_lag = fixed_values['noise_lag']
            print("Fixed noise in lag to:", fixed_values['noise_lag'])
        if 'noise_wake' in var_names_fix:
            # if so, set the noise_wake to the fixed value
            obs_data.noise_wake = fixed_values['noise_wake']
            print("Fixed relative error of the wake to:", fixed_values['noise_wake'])
    
    # Stop if the noise is not sampled and could not be estimated, as all samples would be equally likely
    for noise_name in [FIT_DATA_NOISE[name] for name in fit_data]:
        if (noise_name not in var_names) and (not isPhysicalValue(noise_name, getattr(obs_data, noise_name))):
            raise ValueError("{:s} is {}, set it in the prior file".format(noise_name, \
                getattr(obs_data, noise_name)))

    # Master-only: do any setup that requires file I/O
    if (pool_MPI is None) or (pool_MPI.is_master()):
        wake_files = getattr(obs_data, 'wake_files', None)
        if output_folder and (wake_files is not None) and len(wake_files):
            copied_wake_files = copyWakeFiles(wake_files, output_folder)
            if copied_wake_files:
                obs_data.wake_files = copied_wake_files

    # Start or resume a run with nautilus
    if isNautilusFile(dynesty_file):
        resumed = os.path.exists(dynesty_file)
        print("Resuming previous run:" if resumed else "Starting new run:")
        if run_status is not None:
            run_status.followParameters(bounds, flags_dict, resumed)
        results = runNautilus(dynesty_file, obs_data, bounds, flags_dict, fixed_values, n_core=n_core, \
            pool_MPI=pool_MPI, n_live=n_live, \
            reportProgress=(None if run_status is None else run_status.reportProgress))

    # If using MPI, set up the dynamic sampler with the pool
    elif pool_MPI is not None:
        print("Using MPI for parallelization of multiple nodes")
        # =============== MPI branch ==================

        # check if file exists
        if not os.path.exists(dynesty_file):
            print("Starting new run:")
            ### NEW RUN

            # Provide logl_args and ptform_args with a single argument
            dsampler = dynesty.DynamicNestedSampler(logLikelihoodDynesty, priorDynesty, ndim,
                                                    logl_args=(obs_data, flags_dict, fixed_values),
                                                    ptform_args=(bounds, flags_dict),
                                                    sample='rslice', # nlive=1000,
                                                    pool = pool_MPI)
            dsampler.run_nested(print_progress=True, checkpoint_file=dynesty_file, nlive_init=n_live)
            # dlogz_init=0.001,
        else:
            print("Resuming previous run:")
            print('Warning: make sure the number of parameters and the bounds are the same as the previous run!')

            ### RESUME:
            dsampler = dynesty.DynamicNestedSampler.restore(dynesty_file,
                                                            pool = pool_MPI)
            dsampler.run_nested(resume=True, print_progress=True, checkpoint_file=dynesty_file)
                # dlogz_init=0.001,
               

    else:
        # =========== Normal multiprocessing ========== 

        # check if file exists
        if not os.path.exists(dynesty_file):
            print("Starting new run:")
            # Start new run
            with dynesty.pool.Pool(n_core, logLikelihoodDynesty, priorDynesty,
                                logl_args=(obs_data, flags_dict, fixed_values),
                                ptform_args=(bounds, flags_dict)) as pool:
                ### NEW RUN
                dsampler = dynesty.DynamicNestedSampler(pool.loglike, 
                                                        pool.prior_transform, ndim,
                                                        sample='rslice', # nlive=1000,
                                                        pool = pool)
                dsampler.run_nested(print_progress=True, checkpoint_file=dynesty_file, nlive_init=n_live) #  dlogz_init=0.001,

        else:
            print("Resuming previous run:")
            print('Warning: make sure the number of parameters and the bounds are the same as the previous run!')
            # Resume previous run
            with dynesty.pool.Pool(n_core, logLikelihoodDynesty, priorDynesty,
                                logl_args=(obs_data, flags_dict, fixed_values),
                                ptform_args=(bounds, flags_dict)) as pool:
                ### RESUME:
                dsampler = dynesty.DynamicNestedSampler.restore(dynesty_file,
                                                                pool = pool)
                dsampler.run_nested(resume=True, print_progress=True, checkpoint_file=dynesty_file) # dlogz_init=0.001,

    if not isNautilusFile(dynesty_file):
        results = dsampler.results

    print("SUCCESS: results ready!\n")

    if run_status is not None:
        run_status.saveResult(results, bounds, flags_dict)

    # check if output_folder is different from the dynesty_file folder
    if output_folder != os.path.dirname(dynesty_file):
        print("Copying dynesty file to output folder...")
        shutil.copy(dynesty_file, output_folder)
        shutil.copy(marker_file, output_folder)
        if os.path.isfile(priorsRecordPath(dynesty_file)):
            shutil.copy(priorsRecordPath(dynesty_file), output_folder)
        print("dynesty file copied to:", output_folder)
    
    plotDynestyResults(results, obs_data, flags_dict, fixed_values, output_folder, base_name, log_file_path, n_core, save_backup=save_backup, finish_run=True, \
        n_band_samples=n_band_samples)



if __name__ == "__main__":

    import argparse

    ### COMMAND LINE ARGUMENTS
    arg_parser = argparse.ArgumentParser(description="Run dynesty with optional .prior file.")
    
    arg_parser.add_argument('input_dir', metavar='INPUT_PATH', type=str,
        help="Path to walk and find .pickle file or specific single file .pickle or .json file."
        "If you want multiple specific folder or files just divided them by ',' in between.")
    
    arg_parser.add_argument('--output_dir', metavar='OUTPUT_DIR', type=str,
        default=r"",
        help="Where to store results. If empty, store in the input directory.")
    
    arg_parser.add_argument('--prior', metavar='PRIOR', type=str,
        default=r"",
        help="Path to a .prior file. If blank, we look in the .dynesty folder for other .prior files. " \
        "If no data given and none found not present resort to default built-in bounds.")

    arg_parser.add_argument('--extraprior', metavar='EXTRAPRIOR', type=str, 
        default=r"",
        help="Path to an .extraprior file these are used to add more FragmentationEntry or different types of fragmentations. " \
        "If blank, no extraprior file will be used so will only use the prior file.")

    arg_parser.add_argument('-all','--all_cameras',
        help="If active use all data, if not only CAMO data for lag if present in pickle file. " \
        "If False, use CAMO data only for deceleration (by default is False). " \
        "When generating json simulations filr if False create a combination EMCCD CAMO data and if True EMCCD only",
        action="store_true")

    arg_parser.add_argument('-new','--new_dynesty',
        help="Start a new run instead of resuming the last one. The runs are numbered, so the files of " \
        "the earlier runs are kept.",
        action="store_false")
    
    arg_parser.add_argument('-NoBackup','--save_backup',
        help="Run all the simulation again at th end saves the weighted mass bulk density and save a back with all the data" \
        "and creates the distribution plot takes, in general 10 more minute or more base on the number of cores available.",
        action="store_false")
    
    arg_parser.add_argument('-plot','--only_plot',
        help="If active only plot the results of the dynesty run, if not run dynesty and then plot all when finish.", 
        action="store_true")

    arg_parser.add_argument('--pick_pos', metavar='PICK_POSITION_REAL', type=float, default=0,
        help="Position of the picks in the frames from 0 to 1: 0 for the leading edge of the meteor, 0.5 " \
        "for its centre and 1 for the trailing edge. 0 by default.")

    arg_parser.add_argument('--cores', metavar='CORES', type=int, default=None,
        help="Number of cores to use. Default = all available.")

    arg_parser.add_argument('--notimeoffset', dest='fit_lag_time_offset', action="store_false",
        help="Fix the simulation to the time of the first lag point, instead of fitting the time at " \
        "which it passes the height of that point to the lengths of every simulation.")

    arg_parser.add_argument('--fit_data', metavar='FIT_DATA', type=str, default=None,
        help="Data to fit, separated by commas: lum (light curve), lag and wake. All available data by " \
        "default, and the same as before if an existing run is resumed or plotted.")

    arg_parser.add_argument('--sampler', metavar='SAMPLER', type=str, choices=('nautilus', 'dynesty'), \
        default=None, help="Sampler, nautilus or dynesty. The sampler of an existing run by default, and " \
        "nautilus for a new one.")

    arg_parser.add_argument('--nlive', metavar='N_LIVE', type=int, default=None,
        help="Number of live points of a new run. By default 500 for dynesty and 2000 for nautilus. A " \
        "resumed run keeps its number.")

    arg_parser.add_argument('--camera', metavar='CAMERA_FILE', type=str, default="",
        help="Path to a .camera file with the zero-magnitude power, the frame rate and the use of every " \
        "station. If not given, the .camera file in the folder of the pickle file is used if there is one.")

    arg_parser.add_argument('--lc', metavar='LIGHT_CURVE', type=str, default="",
        help="Path to a CSV file with the light curve, in the format of the MetSim GUI. It is used in place " \
        "of the light curve in the pickle file.")

    arg_parser.add_argument('--wake', metavar='WAKE_DIR', type=str, default="",
        help="Path to the folder with the wake profiles measured with mirfit (wid_<site>_<frame>.txt), " \
        "which are fitted together with the light curve and the lag. If not given, they are taken from the " \
        "folder of the pickle file or its subfolders. Use --fit_data lum,lag to leave the wake out of the fit.")

    arg_parser.add_argument('--n_wakes', metavar='N_WAKES', type=int, default=WAKE_N_PROFILES, \
        help="Number of wake profiles which are fitted, {:d} by default. They are spread over the whole " \
        "track, and the others are only plotted. 0 fits all.".format(WAKE_N_PROFILES))

    arg_parser.add_argument('--usg', action="store_true", \
        help="The input is a USG/CNEOS input file, in the format of the MetSim GUI. Only its light curve is " \
        "fitted, and a prior file or --metsim_json is needed.")

    arg_parser.add_argument('--fit_problem', action="store_true", \
        help="The input is a run saved by the fit window of the MetSim GUI, a file whose name ends with " \
        "{:s}. The observations, the priors and all settings are taken from it.".format(PROBLEM_SUFFIX))

    arg_parser.add_argument('--metsim_json', metavar='METSIM_JSON', type=str, default="",
        help="Path to a JSON file saved by the MetSim GUI. The priors are made around the values of this " \
        "manual fit, instead of taking them from the prior files.")

    arg_parser.add_argument('--fit_params', metavar='FIT_PARAMS', type=str, default=None,
        help="Parameters to fit with --metsim_json, separated by commas, e.g. m_init,rho,height_EF0. The " \
        "name of a fragmentation entry, e.g. EF0, takes all its parameters. The other parameters are fixed " \
        "to the manual fit.")

    arg_parser.add_argument('--rel_noise', action="store_true", \
        help="Fit also a noise relative to the luminosity with --metsim_json, so that the faint part of a " \
        "fireball which brightens by many magnitudes is fitted as well as the bright one. With a prior " \
        "file, add the parameter noise_lum_rel to it instead.")

    arg_parser.add_argument('--mag_offset', metavar='SIGMA', type=float, default=None,
        help="Fit also the error in the calibration of the light curve with --metsim_json, with a normal " \
        "prior of this standard deviation (mag). With a prior file, add the parameter mag_offset to it.")

    final_mass_group = arg_parser.add_mutually_exclusive_group()

    final_mass_group.add_argument('--final_mass', metavar='MASS', type=float, default=None,
        help="Mass of the recovered main meteorite (kg), with --metsim_json. The simulations have to end " \
        "with this mass of the main fragment. With a prior file, add final_mass to it as a fixed value.")

    final_mass_group.add_argument('--final_mass_min', metavar='MASS', type=float, default=None,
        help="As --final_mass, but the final mass can also be larger, e.g. if a part of the meteorite was " \
        "not found.")

    arg_parser.add_argument('--final_mass_error', metavar='ERROR', type=float, default=None,
        help="Relative error of --final_mass or --final_mass_min. {:g} by default.".format(FINAL_MASS_ERROR))

    # Optional: suppress warnings
    # warnings.filterwarnings('ignore')

    # Add the atmosphere model options
    addAtmosphereArguments(arg_parser)

    # Parse
    cml_args = arg_parser.parse_args()

    # Apply the atmosphere model options
    setAtmosphere(cml_args)

    # check if the pick position is between 0 and 1
    if cml_args.pick_pos < 0 or cml_args.pick_pos > 1:
        raise ValueError("pick_position must be between 0 and 1, 0 leading edge, 0.5 centroid full meteor, 1 trailing edge.")

    run_options = dict(output_dir=cml_args.output_dir, resume=cml_args.new_dynesty, \
        use_all_cameras=cml_args.all_cameras, only_plot=cml_args.only_plot, cores=cml_args.cores, \
        pick_position=cml_args.pick_pos, save_backup=cml_args.save_backup, \
        fit_lag_time_offset=cml_args.fit_lag_time_offset, \
        fit_data=(None if cml_args.fit_data is None else parseFitData(cml_args.fit_data)), \
        sampler=cml_args.sampler, n_live=cml_args.nlive, camera_file=cml_args.camera, \
        lc_file=cml_args.lc, usg_input=cml_args.usg, wake_dir=cml_args.wake, \
        n_wakes=cml_args.n_wakes)

    # Run a fit saved by the GUI, which has everything that the other options would change
    if cml_args.fit_problem:

        used_options = ('input_dir', 'fit_problem', 'output_dir', 'new_dynesty', 'only_plot', 'cores', \
            'save_backup', 'nlive')
        wrong_options = [name for name, value in vars(cml_args).items() if (name not in used_options) \
            and (value != arg_parser.get_default(name))]
        if wrong_options:
            arg_parser.error("These options cannot be used with --fit_problem: {:s}".format( \
                ", ".join(wrong_options)))

        finished = runFitProblem(cml_args.input_dir, output_dir=cml_args.output_dir, \
            resume=cml_args.new_dynesty, only_plot=cml_args.only_plot, cores=cml_args.cores, \
            save_backup=cml_args.save_backup, n_live=cml_args.nlive)
        sys.exit(0 if finished else 1)

    # Check the options which add lines to the priors made from the manual fit
    manual_fit_options = {name: getattr(cml_args, name) for name in ('mag_offset', ) + FINAL_MASS_PARAMETERS}
    for name, value in manual_fit_options.items():

        if (value is not None) and (value <= 0):
            arg_parser.error("--{:s} has to be larger than zero.".format(name))

        if (value is not None) and (not cml_args.metsim_json):
            arg_parser.error("--{:s} can only be used with --metsim_json. Add {:s} to the prior file " \
                "instead.".format(name, name))

    # Take the priors from the manual fit
    if cml_args.metsim_json:

        if cml_args.prior or cml_args.extraprior:
            arg_parser.error("Give either --metsim_json or the prior files, not both.")

        fit_params = None
        if cml_args.fit_params is not None:
            fit_params = [name.strip() for name in cml_args.fit_params.split(',')]

        try:
            runFromManualFit(cml_args.metsim_json, cml_args.input_dir, fit_params=fit_params, \
                rel_noise=cml_args.rel_noise, **manual_fit_options, **run_options)
        except FitPriorsError as e:
            sys.exit(str(e))

    else:

        if cml_args.fit_params is not None:
            arg_parser.error("--fit_params can only be used with --metsim_json.")

        if cml_args.rel_noise:
            arg_parser.error("--rel_noise can only be used with --metsim_json. Add noise_lum_rel to the " \
                "prior file instead.")

        setupDirAndRunDynesty(cml_args.input_dir, prior=cml_args.prior, extraprior_file=cml_args.extraprior, \
            **run_options)

    print("\nDONE: Completed processing of all files in the input directory.\n")
