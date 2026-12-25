""" Run MetSim with the sampled parameters and compute the likelihood of the observations. """

from __future__ import print_function, division, absolute_import

import os
import re
import signal

import numpy as np
from scipy.special import log_ndtr

from wmpl.Dynesty.Priors import DEFAULT_FIT_DATA, FINAL_MASS_PARAMETERS
from wmpl.Dynesty.Wake import WAKE_TIMEOUT_FACTOR, wakeExtension, wakeHeightsToSimulate, logLikelihoodWake
from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults, saveConstants, fitLagTimeOffset, \
    lagTimeOffsetMax, sortedFragmentationEntries
from wmpl.MetSim.MetSimErosion import Constants, runSimulation, constantsRelativeToGround
from wmpl.Utils.Math import scaleByNoise


# Parameters which have to be larger than zero, without the suffix of the fragmentation entry
POSITIVE_PARAMETERS = ('v_init', 'm_init', 'rho', 'rho_grain', 'gamma', 'shape_factor', 'lum_eff', \
    'erosion_mass_min', 'erosion_mass_max', 'erosion_rho_change', 'peak_height', 'disruption_mass_min_ratio', \
    'disruption_mass_max_ratio', 'mass_percent', 'grain_mass_min', 'grain_mass_max', 'noise_lag', \
    'noise_lum', 'noise_lum_rel', 'noise_wake') + FINAL_MASS_PARAMETERS

# Parameters which can also be zero, which turns the process off
NON_NEGATIVE_PARAMETERS = ('sigma', 'erosion_coeff', 'erosion_coeff_change', 'erosion_sigma_change', \
    'compressive_strength', 'disruption_erosion_coeff', 'disruption_mass_grain_ratio', 'shape_change_coeff', \
    'zenith_angle')

# Parameters whose values are texts and not the names of other parameters
TEXT_PARAMETERS = ('name', 'parent', 'erosion_grain_distribution')

# Limits of the grain masses which cannot be swapped
ORDERED_PARAMETERS = (('erosion_mass_min', 'erosion_mass_max'), \
    ('disruption_mass_min_ratio', 'disruption_mass_max_ratio'), ('grain_mass_min', 'grain_mass_max'))

# Parameters of the fragmentation entries which are taken from the main fragment if they are not given
INHERITED_PARAMETERS = ('sigma', 'gamma', 'erosion_coeff', 'grain_mass_min', 'grain_mass_max', 'mass_index')

# Relative error of the measured final mass if it is not given
FINAL_MASS_ERROR = 0.05


class TimeoutException(Exception):
    """Custom exception for timeouts."""
    pass



def timeout_handler(signum, frame):
    raise TimeoutException("Function execution timed out")



def integrateLuminosity(all_simulated_time, time_fps, luminosity_arr, dt, fps, P_0m):
    """ Average the simulated luminosity over the frames. The luminosity of a time step is its average over
        the step, which ends at the given time, so a step at the edge of a frame counts with the part of it
        which is in the frame.

    Arguments:
        all_simulated_time: [ndarray] Array of all simulated time steps.
        time_fps: [ndarray] Array of time steps corresponding to the frames (observed time).
        luminosity_arr: [ndarray] Array of simulated luminosity values corresponding to `all_simulated_time`.
        dt: [float] Time step of the simulation (s), taken as the length of the first step.
        fps: [float or ndarray] Frames per second, defining the integration window (1/fps). Either one value
            or one for every frame.
        P_0m: [float] Power of a zero-magnitude meteor (approx 840 W).

    Return:
        new_luminosity_arr: [ndarray] Average luminosity of the frames which end at `time_fps`, NaN for the
            frames outside the simulation.
        new_abs_magnitude: [ndarray] Calculated absolute magnitude from the new luminosity.

    """
    
    # make a copy of the luminosity_arr to make the new_luminosity_arr
    new_luminosity_arr = np.full(len(time_fps), np.nan) 
    new_abs_magnitude = np.full(len(time_fps), np.nan)

    # Take the beginnings of the time steps
    step_beginnings = np.append(all_simulated_time[0] - dt, all_simulated_time[:-1])

    exposures = np.broadcast_to(1/np.asarray(fps, dtype=float), (len(time_fps), ))
    for i in range(len(time_fps)):

        # Take the time of every step which is in the frame
        step_times = np.minimum(all_simulated_time, time_fps[i]) \
            - np.maximum(step_beginnings, time_fps[i] - exposures[i])
        mask = step_times > 0

        # Take the mean luminosity over the frame from the beginning of the simulation, with no light after
        #   its end
        if np.any(mask):
            frame_time = time_fps[i] - max(step_beginnings[0], time_fps[i] - exposures[i])
            new_luminosity_arr[i] = np.sum(luminosity_arr[mask]*step_times[mask])/frame_time

        new_abs_magnitude[i] = -2.5*np.log10(new_luminosity_arr[i]/P_0m)
    return new_luminosity_arr, new_abs_magnitude



def fitConstantsRelativeToGround(const, v_rotation, manual_motion=None):
    """ Convert the initial speed and the zenith angle of a fit from the inertial frame to the ground. The
        values of the manual fit are not converted there and back, which would round them, so that the
        simulation of the manual fit does not change at all.

    Arguments:
        const: [Constants object] Constants with the inertial v_init and zenith_angle, changed in place.
        v_rotation: [float] Speed of the Earth's rotation along the path (m/s).

    Keyword arguments:
        manual_motion: [dict] Speed (m/s) and zenith angle (radians) of the manual fit in the 'inertial' frame
            and relative to the 'ground'. None by default, in which case all values are converted.

    Return:
        const: [Constants object] Constants relative to the ground.
    """

    motion = (const.v_init, const.zenith_angle)
    constantsRelativeToGround(const, v_rotation)

    if (manual_motion is not None) and np.array_equal(motion, manual_motion['inertial']):
        const.v_init, const.zenith_angle = manual_motion['ground']

    return const



def constructConstants(parameter_guess, real_event, var_names, fix_var, dir_path="", file_name=""):
    """ Construct the constants object for the simulation from the input parameters.

    Arguments:
        parameter_guess: [list/ndarray] List of parameter values (sampled).
        real_event: [object] Object containing the real event data (e.g. initial velocity, density coeffs).
        var_names: [list] List of variable names corresponding to `parameter_guess`.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        dir_path: [str] Directory path to save the constants. Empty string by default.
        file_name: [str] Filename to save the constants. Empty string by default.

    Return:
        const_nominal: [object] Constants object populated with the simulation parameters.

    """

    # Load the nominal simulation parameters
    const_nominal = Constants()
    const_nominal.dens_co = np.array(const_nominal.dens_co)

    dens_co=real_event.dens_co

    ### Calculate atmosphere density coeffs (down to the bottom observed height, limit to 15 km) ###

    # Assign the density coefficients
    const_nominal.dens_co = dens_co

    # Assign the density model and table, where observations saved without them use the legacy polynomial
    const_nominal.atm_density_model = getattr(real_event, 'atm_density_model', 'polynomial')
    const_nominal.atm_table_ht = getattr(real_event, 'atm_table_ht', None)
    const_nominal.atm_table_log10_rho = getattr(real_event, 'atm_table_log10_rho', None)
    const_nominal.atm_density_info = getattr(real_event, 'atm_density_info', None)

    # # Turn on plotting of LCs of individual fragments 
    # const_nominal.fragmentation_show_individual_lcs = True

    # if the real_event has an initial velocity lower than 30000 set "dt": 0.005 to "dt": 0.01
    const_nominal.dt = real_event.dt
    # const_nominal.erosion_bins_per_10mass = 5

    const_nominal.P_0m = real_event.P_0m

    const_nominal.disruption_on = real_event.disruption_on

    const_nominal.lum_eff_type = real_event.lum_eff_type

    # Release the grains as fractions if the wake is fitted, as it would jump with every large grain released
    #   as a whole
    const_nominal.erosion_grain_fractions = 'wake' in getattr(real_event, 'fit_data', DEFAULT_FIT_DATA)

    # Minimum height [m]
    const_nominal.h_kill = real_event.h_kill 

    # minim velocity [m/s]
    const_nominal.v_kill = real_event.v_kill
    
    # # Initial meteoroid height [m]
    # const_nominal.h_init = 180000

    # Take the values of the parameters which are tied to another one
    values = resolveTiedValues(dict(zip(var_names, parameter_guess), **fix_var))
    fix_var = {var_name: values[var_name] for var_name in fix_var}

    # create a dictionary for var_names_frag and take the associated parameter_guess[i]
    var_dic_guess = {var_names: parameter_guess[i] for i, var_names in enumerate(var_names)}
    # print("var_dic_guess:", var_dic_guess)
    # regex for fragmentation variables
    fragmentation_regex = r'_([A-Z]{1,2})\d+'
    # from var_dic_guess take the variables that match the fragmentation_regex and create a new dictionary
    var_frag_dic = {var: var_dic_guess[var] for var in var_dic_guess if re.search(fragmentation_regex, var)}
    # print("var_frag_dic:", var_frag_dic)
    var_dic = {var: var_dic_guess[var] for var in var_dic_guess if var not in var_frag_dic}
    # print("var_dic:", var_dic)

    # Separate fragmentation fixed values from fix_var dictionary
    fix_var_frag_dic = {var: fix_var[var] for var in fix_var if re.search(fragmentation_regex, var)}
    # print("fix_var_frag_dic:", fix_var_frag_dic)
    fix_var = {var: fix_var[var] for var in fix_var if var not in fix_var_frag_dic}
    # print("fix_var:", fix_var)

    # # for loop for the var_cost that also give a number from 0 to the length of the var_cost
    # for i, var in enumerate(var_names):
    #     const_nominal.__dict__[var] = parameter_guess[i]

    var_guess_dic = list(var_dic.keys())
    # for loop for the fix_var that also give a number from 0 to the length of the fix_var
    for i, var in enumerate(var_guess_dic):
        const_nominal.__dict__[var] = var_dic[var]

    # first check if fix_var is not {}
    if fix_var:
        var_names_fix = list(fix_var.keys())
        # for loop for the fix_var that also give a number from 0 to the length of the fix_var
        for i, var in enumerate(var_names_fix):
            const_nominal.__dict__[var] = fix_var[var]

    # fuse var_frag_dic and fix_var_frag_dic
    if var_frag_dic or fix_var_frag_dic:
        combined_frag_dic = {}
        combined_frag_dic.update(var_frag_dic)       # keep sampled variables (e.g., height_EF0)
        combined_frag_dic.update(fix_var_frag_dic)   # fixed values override if duplicated
        # use the function thaht add them in the const_nominal
        const_nominal = addFragToConst(const_nominal, combined_frag_dic)

        # Simulate the entries in the order in which the MetSim GUI does
        if getattr(real_event, 'sort_fragmentation', False):
            const_nominal.fragmentation_entries = sortedFragmentationEntries( \
                const_nominal.fragmentation_entries)

    # Convert the sampled inertial v_init and zenith angle to the ground, unless replaying an older run
    if not getattr(real_event, 'legacy_inertial_frame', False):
        fitConstantsRelativeToGround(const_nominal, getattr(real_event, 'v_rotation', 0.0), \
            getattr(real_event, 'manual_motion', None))

    if dir_path!="" and file_name!="":
        # Run the simulation, which completes some fields of the constants that are saved
        frag_main, results_list, wake_results = runSimulation(const_nominal, compute_wake=False)

        # Save the time offset of the simulation from the first lag point with the constants
        const_nominal.fit_lag_time_offset = getattr(real_event, 'fit_lag_time_offset', True)
        if getattr(real_event, 'length', None) is not None:
            _, const_nominal.lag_time_offset = simulatedLengthsDynesty(SimulationResults(const_nominal, \
                frag_main, results_list, wake_results), real_event)

        saveConstants(const_nominal, dir_path, file_name)

    return const_nominal



def applyMagnitudeOffset(simulation_results, mag_offset):
    """ Change the brightness of a simulation to the one that would be measured with an error in the
        calibration of the magnitudes.

    Arguments:
        simulation_results: [SimulationResults object] The simulation, whose light curves are changed.
        mag_offset: [float] Observed minus true magnitude. It is positive if the observed light curve is too
            faint.
    """

    # Change the light of all fragments, the main fragment and the grains
    for part in ('', '_main', '_eroded'):

        lum_name, mag_name = 'luminosity{:s}_arr'.format(part), 'abs_magnitude{:s}'.format(part)

        setattr(simulation_results, lum_name, getattr(simulation_results, lum_name)*10**(-0.4*mag_offset))
        setattr(simulation_results, mag_name, getattr(simulation_results, mag_name) + mag_offset)



def runSimulationDynesty(parameter_guess, real_event, var_names, fix_var, compute_wake=False, \
    all_wakes=False):
    """ Run the MetSim simulation with the given parameters.

    Arguments:
        parameter_guess: [list/ndarray] List of parameter values (sampled).
        real_event: [object] Object containing the real event data (e.g. observation data).
        var_names: [list] List of variable names corresponding to `parameter_guess`.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        compute_wake: [bool] Save the wake at the heights at which it was measured. False by default.
        all_wakes: [bool] Also save the wake at the heights of the profiles which are not fitted. False by
            default.

    Return:
        simulation_MetSim_object: [object] SimulationResults object containing the simulation results.

    """

    # build the const to run the
    const_nominal = constructConstants(parameter_guess, real_event, var_names, fix_var)

    # Choose the heights and the length of the saved wake
    if compute_wake:
        profiles = [profile for profile in real_event.wake_profiles if all_wakes or profile.fitted]
        const_nominal.wake_heights = wakeHeightsToSimulate(profiles, const_nominal)
        const_nominal.wake_extension = wakeExtension(profiles)

    # Run the simulation, leaving a ZeroDivisionError of an unphysical draw to the caller to reject
    frag_main, results_list, wake_results = runSimulation(const_nominal, compute_wake=compute_wake)
    simulation_MetSim_object = SimulationResults(const_nominal, frag_main, results_list, \
        [None]*len(results_list))
    simulation_MetSim_object.wake_results = wake_results

    # Add the error of the observed magnitudes, if there is one in the prior file
    mag_offset = getattr(const_nominal, 'mag_offset', 0.0)
    if mag_offset != 0:
        applyMagnitudeOffset(simulation_MetSim_object, mag_offset)

    return simulation_MetSim_object



def addFragToConst(const_nominal, var_frag_dic):
    """ Add fragmentation variables from the dictionary into the constants object.

    Organizes variables by fragmentation type and index, creates FragmentationEntry objects,
    and appends them to the constants object.

    Arguments:
        const_nominal: [object] Constants object to be updated.
        var_frag_dic: [dict] Dictionary of fragmentation variables (e.g. {'height_M0': 90000, ...}).

    Return:
        const_nominal: [object] Updated Constants object.

    """

    frag_entries = {}

    # Group variables by fragment key (e.g., 'M0', 'EF1')
    for var_name, value in var_frag_dic.items():
        match = re.search(r'_([A-Z]{1,2})(\d+)$', var_name)
        if match:
            frag_type = match.group(1)  # 'M', 'A', 'EF', 'D', 'F'
            frag_index = int(match.group(2))
            frag_key = f"{frag_type}{frag_index}"

            if frag_key not in frag_entries:
                frag_entries[frag_key] = {"frag_type": frag_type}

            # Remove the suffix to get parameter name (e.g., height_M0 → height)
            match = re.match(r'^(.*)_([A-Z]{1,2}\d+)$', var_name)
            base_name = match.group(1)  # 'grain_mass_min'
            # frag_suffix = match.group(2)  # 'M0'
            # base_name = var_name[:var_name.rfind('_')] # wrong if there is _ in the base name
            frag_entries[frag_key][base_name] = value

    frag_entry_list = []

    for frag_key, frag_params in frag_entries.items():
        frag_type = frag_params["frag_type"]

        # Common parameters (initialize with None)
        height = frag_params.get("height", None)
        number = frag_params.get("number", None)
        mass_percent = frag_params.get("mass_percent", None)

        # Take the values which are not given from the main fragment. The ones given as None are kept, for which
        #   MetSim does not change the fragment.
        inherited = {}
        for param_name, main_name in (('sigma', 'sigma'), ('gamma', 'gamma'), \
            ('erosion_coeff', 'erosion_coeff'), ('grain_mass_min', 'erosion_mass_min'), \
            ('grain_mass_max', 'erosion_mass_max'), ('mass_index', 'erosion_mass_index')):

            value = frag_params.get(param_name, np.nan)
            if isinstance(value, float) and np.isnan(value):
                value = getattr(const_nominal, main_name)
            inherited[param_name] = value

        sigma, gamma = inherited['sigma'], inherited['gamma']
        erosion_coeff, mass_index = inherited['erosion_coeff'], inherited['mass_index']
        grain_mass_min, grain_mass_max = inherited['grain_mass_min'], inherited['grain_mass_max']

        # check if number is not None
        if number is not None:
            # round it to the nearest integer
            number = int(round(number))

        # Drag coefficient of the fragments made or changed by an M, F, EF or D entry, only if given
        entry_gamma = frag_params.get("gamma", None)
        if (entry_gamma is not None) and isinstance(entry_gamma, float) and np.isnan(entry_gamma):
            entry_gamma = None

        # Name of the fragments made by an F or EF entry, and the name of the fragments an entry is applied to
        name = frag_params.get("name", None)
        parent = frag_params.get("parent", None)

        # Now depending on frag_type, we validate required variables
        if frag_type == "M":
            # REQUIRED: height
            if height is None:
                raise ValueError(f"Missing height for Main Fragment {frag_key}")
            frag_entry = FragmentationEntry(frag_type="M",
                                            height=height,
                                            number=None,
                                            mass_percent=None,
                                            sigma=sigma,
                                            gamma=entry_gamma,
                                            erosion_coeff=erosion_coeff,
                                            grain_mass_min=grain_mass_min,
                                            grain_mass_max=grain_mass_max,
                                            mass_index=mass_index,
                                            parent=parent)
            frag_entry.order = frag_params.get("order", None)
            frag_entry.upward_only = bool(frag_params.get("upward_only", False))
            frag_entry_list.append(frag_entry)

        elif frag_type == "A":

            # An A entry changes all fragments, so it cannot be applied only to the fragments of a parent
            if parent is not None:
                raise ValueError("An A entry changes all fragments and cannot have a parent")

            if height is None:
                raise ValueError(f"Missing height for All Fragments change {frag_key}")
            frag_entry = FragmentationEntry(frag_type="A",
                                            height=height,
                                            number=None,
                                            mass_percent=None,
                                            sigma=sigma,
                                            gamma=gamma,
                                            erosion_coeff=None,
                                            grain_mass_min=None,
                                            grain_mass_max=None,
                                            mass_index=None)
            frag_entry.order = frag_params.get("order", None)
            frag_entry.upward_only = bool(frag_params.get("upward_only", False))
            frag_entry_list.append(frag_entry)

        elif frag_type == "F":
            if height is None or number is None or mass_percent is None:
                raise ValueError(f"Missing required parameters for Single Fragment {frag_key}")
            frag_entry = FragmentationEntry(frag_type="F",
                                            height=height,
                                            number=number,
                                            mass_percent=mass_percent,
                                            sigma=sigma,
                                            gamma=entry_gamma,
                                            erosion_coeff=None,
                                            grain_mass_min=None,
                                            grain_mass_max=None,
                                            mass_index=None,
                                            name=name,
                                            parent=parent)
            frag_entry.order = frag_params.get("order", None)
            frag_entry.upward_only = bool(frag_params.get("upward_only", False))
            frag_entry_list.append(frag_entry)

        elif frag_type == "EF":
            if height is None or number is None or mass_percent is None or erosion_coeff is None or grain_mass_min is None or grain_mass_max is None or mass_index is None:
                raise ValueError(f"Missing required parameters for Eroding Fragment {frag_key}")
            frag_entry = FragmentationEntry(frag_type="EF",
                                            height=height,
                                            number=number,
                                            mass_percent=mass_percent,
                                            sigma=sigma,
                                            gamma=entry_gamma,
                                            erosion_coeff=erosion_coeff,
                                            grain_mass_min=grain_mass_min,
                                            grain_mass_max=grain_mass_max,
                                            mass_index=mass_index,
                                            name=name,
                                            parent=parent)
            frag_entry.order = frag_params.get("order", None)
            frag_entry.upward_only = bool(frag_params.get("upward_only", False))
            frag_entry_list.append(frag_entry)

        elif frag_type == "D":
            if height is None or mass_percent is None or grain_mass_min is None or grain_mass_max is None:
                raise ValueError(f"Missing required parameters for Dust Release {frag_key}")
            frag_entry = FragmentationEntry(frag_type="D",
                                            height=height,
                                            number=None,
                                            mass_percent=mass_percent,
                                            sigma=None,
                                            gamma=entry_gamma,
                                            erosion_coeff=None,
                                            grain_mass_min=grain_mass_min,
                                            grain_mass_max=grain_mass_max,
                                            mass_index=mass_index,
                                            parent=parent)
            frag_entry.order = frag_params.get("order", None)
            frag_entry.upward_only = bool(frag_params.get("upward_only", False))
            frag_entry_list.append(frag_entry)

        else:
            raise ValueError(f"Unknown fragmentation type: {frag_type}")

    # Apply the entries in the order of the file, when it is known
    if all([frag_entry.order is not None for frag_entry in frag_entry_list]):
        frag_entry_list = sorted(frag_entry_list, key=lambda frag_entry: frag_entry.order)

    for frag_entry in frag_entry_list:
        del frag_entry.order

    # An entry with a parent is applied to the fragments of the F or EF entry of that name
    names = [frag_entry.name for frag_entry in frag_entry_list if frag_entry.frag_type in ("F", "EF")]
    for frag_entry in frag_entry_list:
        if (frag_entry.parent is not None) and (frag_entry.parent not in names):
            raise ValueError("No F or EF entry has the name {:s}, the parent of a {:s} entry".format( \
                frag_entry.parent, frag_entry.frag_type))

    # Finalize into const_nominal
    const_nominal.fragmentation_on = True
    const_nominal.fragmentation_entries = frag_entry_list

    return const_nominal



def leadingFragmentDescent(simulation_results):
    """ Count the time steps of the simulation before the first rise of the leading fragment. When the
        leading fragment ends while fragments behind it still fly, the next one takes the lead higher up. The
        observed heights are mapped onto the heights of the leading fragment by interpolation, which needs
        them to fall, so the simulation is compared with the observations only up to the first rise. The
        height of the leading fragment is NaN if no fragment is active, so the simulation is also taken only
        up to the first NaN height.

    Arguments:
        simulation_results: [SimulationResults object] Simulation results.

    Return:
        n_descent: [int] Number of time steps before the first rise or the end of the leading fragment.
    """

    ht_arr = np.asarray(simulation_results.leading_frag_height_arr, dtype=np.float64)

    # Find the first time step on which the leading fragment is higher than on the step before, or on which
    #   there is no leading fragment
    rises = np.flatnonzero((np.diff(ht_arr) > 0) | np.isnan(ht_arr[1:]))
    if len(rises):
        return rises[0] + 1


    return len(ht_arr)



def simulatedLengthsDynesty(simulation_results, obs_metsim_obj):
    """ Compute the simulated lengths of the leading fragment at the times of the observed lag points. The
        simulation passes the height at which the observed length is zero at the time offset t0 fitted to all
        lengths with the squared residuals of the likelihood (see wmpl.MetSim.GUI.fitLagTimeOffset), or at
        t = 0 if the offset is not fitted. This is the height_ref of the observations if they have it, and the
        height of the first lag point otherwise.

    Arguments:
        simulation_results: [SimulationResults object] Simulation results.
        obs_metsim_obj: [ObservationData object] Observations, with the lengths (m), times (s), heights (m)
            and stations of the lag points.

    Return:
        (len_sim, time_offset):
            - len_sim: [ndarray] Simulated length from the first lag point at the time of every lag point
                (m), NaN outside of the simulation.
            - time_offset: [float] Time at which the simulation passes the height of the first lag point (s).
    """

    # Take the simulation up to the first rise of the leading fragment
    n_descent = leadingFragmentDescent(simulation_results)

    ht_arr = np.asarray(simulation_results.leading_frag_height_arr, dtype=np.float64)[:n_descent]
    len_arr = np.asarray(simulation_results.leading_frag_length_arr, dtype=np.float64)[:n_descent]
    time_arr = np.asarray(simulation_results.time_arr, dtype=np.float64)[:n_descent]
    vel_arr = np.asarray(simulation_results.leading_frag_vel_arr, dtype=np.float64)[:n_descent]

    time_data = np.asarray(obs_metsim_obj.time_lag, dtype=np.float64)
    len_data = np.asarray(obs_metsim_obj.length, dtype=np.float64)

    if not len(len_data):
        return len_data, 0.0

    # Find the simulated length and time at the height where the observed length is zero
    height_ref = getattr(obs_metsim_obj, 'height_ref', obs_metsim_obj.height_lag[0])
    len_beg = np.interp(height_ref, np.flip(ht_arr), np.flip(len_arr), left=np.nan, right=np.nan)
    time_beg = np.interp(height_ref, np.flip(ht_arr), np.flip(time_arr), left=np.nan, right=np.nan)

    # The simulation does not reach the first point
    if np.isnan(len_beg) or (len(time_arr) < 2):
        return np.zeros_like(len_data) + np.nan, 0.0

    # Take the simulated length and time from the first point
    norm_sim_time = time_arr - time_beg
    norm_sim_len = len_arr - len_beg

    # Fit the time at which the simulation passes the height of the first point, bounded by the intervals
    #   between the points of every station
    time_offset = 0.0
    if getattr(obs_metsim_obj, 'fit_lag_time_offset', True):
        stations_lag = np.asarray(obs_metsim_obj.stations_lag)
        time_offset_max = lagTimeOffsetMax([time_data[stations_lag == station] \
            for station in np.unique(stations_lag)])
        time_offset = fitLagTimeOffset(norm_sim_time, norm_sim_len, vel_arr, time_data, len_data, \
            time_offset_max=time_offset_max)

    # Sample the simulated length at the observed times, shifted by the offset
    len_sim = np.interp(time_data - time_offset, norm_sim_time, norm_sim_len, left=np.nan, right=np.nan)

    return len_sim, time_offset



def splitFragmentationName(var_name):
    """ Split the name of a parameter into the name and the fragmentation entry it belongs to.

    Arguments:
        var_name: [str] Name of the parameter, e.g. erosion_coeff_EF0.

    Return:
        name, entry: [tuple of str] Name of the parameter and the entry, e.g. erosion_coeff and _EF0. The
            entry is empty if the parameter does not belong to one.
    """

    match = re.match(r'^(.*)(_[A-Z]{1,2}\d+)$', var_name)

    if match is None:
        return var_name, ""

    return match.group(1), match.group(2)



def resolveTiedValues(values):
    """ Replace the fixed values given as the name of another parameter by the value of that parameter. The
        settings which are texts are kept, as the grain distribution can also be called gamma.

    Arguments:
        values: [dict] Values of all parameters, e.g. {'rho': 400, 'erosion_rho_change': 'rho'}.

    Return:
        [dict] Values of all parameters.
    """

    return {var_name: values[value] if isinstance(value, str) and (value in values) \
        and (splitFragmentationName(var_name)[0] not in TEXT_PARAMETERS) else value \
        for var_name, value in values.items()}



def isPhysicalValue(var_name, value):
    """ Check that MetSim can be run with the given value of a parameter.

    Arguments:
        var_name: [str] Name of the parameter, which can have the suffix of a fragmentation entry.
        value: [float] Linear value of the parameter.

    Return:
        [bool] True if the value is finite and inside the physical limits.
    """

    name, _ = splitFragmentationName(var_name)

    if not np.isfinite(value):
        return False

    if name in POSITIVE_PARAMETERS and value <= 0:
        return False

    if name in NON_NEGATIVE_PARAMETERS and value < 0:
        return False

    # The meteoroid has to move down
    if name == 'zenith_angle' and value >= np.pi/2:
        return False

    # A fragmentation entry takes at most the whole mass
    if name == 'mass_percent' and value > 100:
        return False

    # The number of fragments is rounded
    if name == 'number' and round(value) < 1:
        return False

    return True



def isPhysicalSample(sampled_values, fixed_values):
    """ Check that MetSim can be run with the given sample.

    Arguments:
        sampled_values: [dict] Linear values of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Return:
        [bool] True if all sampled values are physical, and the smallest grains are not larger than the
            largest.
    """

    if not all([isPhysicalValue(var_name, value) for var_name, value in sampled_values.items()]):
        return False

    # Check the grain masses of the main fragment and of every fragmentation entry
    values = resolveTiedValues(dict(fixed_values, **sampled_values))
    for var_name in sampled_values:

        name, entry = splitFragmentationName(var_name)

        for name_min, name_max in ORDERED_PARAMETERS:
            if name in (name_min, name_max):

                # A value given as None is not changed by the entry
                value_min, value_max = values.get(name_min + entry), values.get(name_max + entry)
                if (value_min is not None) and (value_max is not None) and (value_min > value_max):
                    return False

    return True



def checkFixedValues(fixed_values):
    """ Check the fixed values of the prior files before the run, as no sample could be simulated with a wrong
        one.

    Arguments:
        fixed_values: [dict] Values of the fixed parameters.
    """

    for var_name, value in fixed_values.items():

        # Skip the names and the options
        if isinstance(value, (str, bool)) or not np.isscalar(value):
            continue

        # Skip the values which are taken from the main fragment
        name, entry = splitFragmentationName(var_name)
        if entry and (name in INHERITED_PARAMETERS) and np.isnan(value):
            continue

        if not isPhysicalValue(var_name, value):
            raise ValueError("The fixed value of {:s} is not physical: {}".format(var_name, value))



def simulatedLuminosityUSG(simulation_results, obs_data):
    """ Compute the simulated luminosity at the times of a USG light curve. The simulation is placed in time
        so that its leading fragment passes the peak height at time zero, which is the time of the observed
        peak. The heights of the other points are not measured, so they are not used.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [object] Observations loaded from a USG input file.

    Return:
        luminosity, height: [tuple of ndarray] Simulated luminosity (W), averaged over the time between the
            points or over a time step if it is longer, which is zero before and after the simulation, and
            the height of the leading fragment (m), NaN if there is none. None and None if no fragment
            reaches the peak height.
    """

    time_arr = np.asarray(simulation_results.time_arr, dtype=np.float64)
    ht_arr = np.asarray(simulation_results.leading_frag_height_arr, dtype=np.float64)
    luminosity_arr = np.nan_to_num(np.asarray(simulation_results.luminosity_arr, dtype=np.float64))

    # The peak height is a parameter if it is in the prior file
    peak_height = getattr(simulation_results.const, 'peak_height', obs_data.peak_height)

    # Find the first step at which the leading fragment is below the peak height
    below = np.flatnonzero(ht_arr <= peak_height)
    if (len(below) == 0) or (below[0] == 0) or np.isnan(ht_arr[below[0] - 1]):
        return None, None

    i = below[0]
    time_peak = np.interp(peak_height, [ht_arr[i], ht_arr[i - 1]], [time_arr[i], time_arr[i - 1]])

    time_obs = np.asarray(obs_data.time_lum) + time_peak

    # Integrate the light until the end of every step, as the luminosity is the average over the step
    time_step = simulation_results.const.dt
    time_edges = np.append(time_arr[0] - time_step, time_arr)
    energy = np.append(0, np.cumsum(luminosity_arr*np.diff(time_edges)))

    # Average the light over the time between the points, but at least over one step
    exposure = max(np.median(np.diff(time_obs)), time_step)
    energy_beg, energy_end = [np.interp(time_obs + shift, time_edges, energy) \
        for shift in (-exposure/2, exposure/2)]

    return (energy_end - energy_beg)/exposure, \
        np.interp(time_obs, time_arr, ht_arr, left=np.nan, right=np.nan)



def simulatedLuminosity(simulation_results, obs_data):
    """ Compute the simulated luminosity at the points of the light curve, averaged over the exposure of the
        cameras if it is longer than the time step of the simulation.

    The frames are placed by the observed times from the first point, unless the observations have a
    pick_position. In this case the clocks of the stations are not used, and every frame is placed by the time
    at which the simulation passes the height of its point.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [object] Observations.

    Return:
        [ndarray] Simulated luminosity (W), None if the simulation does not cover all observed points.
    """

    # Compare the USG light curves in time, as their heights are not measured
    if getattr(obs_data, 'usg_input', False):
        luminosity_sim, _ = simulatedLuminosityUSG(simulation_results, obs_data)

        return luminosity_sim

    # Map the observed heights onto the simulation up to the first rise of the leading fragment
    n_descent = leadingFragmentDescent(simulation_results)
    ht_descent = np.flip(simulation_results.leading_frag_height_arr[:n_descent])
    simulated_time = np.interp(obs_data.height_lum, ht_descent, \
        np.flip(simulation_results.time_arr[:n_descent]), left=np.nan, right=np.nan)

    pick_position = getattr(obs_data, 'pick_position', None)

    # Reject the simulation if it does not cover all observed heights
    expected = obs_data.time_lum if pick_position is None else obs_data.height_lum
    if np.sum(~np.isnan(simulated_time)) != np.sum(~np.isnan(expected)):
        return None

    # Take the frame rate of every point if the cameras are different
    fps_lum = np.broadcast_to(getattr(obs_data, 'fps_lum_points', obs_data.fps_lum), \
        np.shape(obs_data.time_lum))

    luminosity_sim = np.interp(obs_data.height_lum, ht_descent, \
        np.flip(simulation_results.luminosity_arr[:n_descent]), left=np.nan, right=np.nan)

    # Integrate the luminosity over the frames if they are longer than the time step of the simulation
    long_frames = 1/fps_lum > simulation_results.const.dt
    if np.any(long_frames):

        # Take the time at the end of every frame
        if pick_position is None:
            time_arr = simulation_results.time_arr - simulated_time[0]
            time_frames = obs_data.time_lum[long_frames]
        else:
            time_arr = simulation_results.time_arr
            time_frames = simulated_time[long_frames] + pick_position/fps_lum[long_frames]

        luminosity_sim[long_frames], _ = integrateLuminosity(time_arr, time_frames, \
            simulation_results.luminosity_arr, simulation_results.const.dt, fps_lum[long_frames], \
            obs_data.P_0m)

    # Reject the simulation if it does not cover all observed frames
    if np.sum(~np.isnan(luminosity_sim)) != np.sum(~np.isnan(obs_data.luminosity)):
        return None

    return luminosity_sim



def lumPointResiduals(luminosity, luminosity_sim, noise_lum, noise_lum_rel=0.0):
    """ Compute the residual of every point of a light curve.

    Arguments:
        luminosity: [ndarray] Observed luminosity (W).
        luminosity_sim: [ndarray] Simulated luminosity (W).
        noise_lum: [float] Constant noise (W).

    Keyword arguments:
        noise_lum_rel: [float] Noise relative to the luminosity. 0 by default.

    Return:
        residuals, variance: [tuple] Residuals (ndarray) and their variance (float). With the constant noise
            they are in W, and with the relative noise on the scale on which the noise is 1.
    """

    if noise_lum_rel == 0:
        return luminosity - luminosity_sim, noise_lum**2

    return scaleByNoise(luminosity, noise_lum, noise_lum_rel) \
        - scaleByNoise(luminosity_sim, noise_lum, noise_lum_rel), 1.0



def logLikelihoodLumPoints(luminosity, luminosity_sim, noise_lum, noise_lum_rel=0.0):
    """ Compute the log-likelihood of every point of a light curve.

    Arguments:
        luminosity: [ndarray] Observed luminosity (W).
        luminosity_sim: [ndarray] Simulated luminosity (W).
        noise_lum: [float] Constant noise (W).

    Keyword arguments:
        noise_lum_rel: [float] Noise relative to the luminosity. 0 by default, which gives the normal
            distribution.

    Return:
        [ndarray] Log-likelihood of every point.
    """

    residuals, variance = lumPointResiduals(luminosity, luminosity_sim, noise_lum, noise_lum_rel)

    return -0.5*np.log(2*np.pi*(noise_lum**2 + (noise_lum_rel*luminosity)**2)) - 0.5/variance*residuals**2



def lumLimitDistance(luminosity_sim, obs_data):
    """ Compute how far the simulated light is below the upper limit before and after a USG fireball.

    Arguments:
        luminosity_sim: [ndarray] Simulated luminosity at all points (W).
        obs_data: [object] Observations loaded from a USG input file.

    Return:
        [ndarray] Distance in units of the noise at every point which is not of the fireball, negative if the
            simulation is brighter than the limit.
    """

    noise_lum_rel = getattr(obs_data, 'noise_lum_rel', 0.0)

    return scaleByNoise(obs_data.lum_upper_limit, obs_data.noise_floor, noise_lum_rel) \
        - scaleByNoise(luminosity_sim[~np.asarray(obs_data.lum_fitted)], obs_data.noise_floor, noise_lum_rel)



def logLikelihoodLum(simulation_results, obs_data):
    """ Compute the log-likelihood of the observed light curve.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [object] Observations.

    Return:
        [float] Log-likelihood, -np.inf if the simulation does not cover all observed points.
    """

    luminosity_sim = simulatedLuminosity(simulation_results, obs_data)
    if luminosity_sim is None:
        return -np.inf

    log_likelihood = logLikelihoodLumPoints(obs_data.luminosity, luminosity_sim, obs_data.noise_lum, \
        getattr(obs_data, 'noise_lum_rel', 0.0))

    # Only use the noise floor as an upper limit of the light before and after a USG fireball
    if getattr(obs_data, 'usg_input', False):
        log_likelihood[~np.asarray(obs_data.lum_fitted)] = log_ndtr(lumLimitDistance(luminosity_sim, \
            obs_data))

        return np.sum(log_likelihood)

    return np.nansum(log_likelihood)



def lagResiduals(simulation_results, obs_data):
    """ Compute the difference between the observed and the simulated length of every lag point.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [object] Observations.

    Return:
        [ndarray] Residuals (m), None if the simulation does not cover all observed points.
    """

    # Compare the lengths at the observed times, with the simulation passing the first point at the fitted
    #   time offset, which is equal to comparing the lags computed with the same velocity
    len_sim, _ = simulatedLengthsDynesty(simulation_results, obs_data)

    # Reject the simulation if it does not cover all observed lag points
    if np.sum(~np.isnan(len_sim)) != np.sum(~np.isnan(obs_data.length)):
        return None

    return obs_data.length - len_sim



def logLikelihoodLag(simulation_results, obs_data):
    """ Compute the log-likelihood of the observed lag.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [object] Observations.

    Return:
        [float] Log-likelihood, -np.inf if the simulation does not cover all observed points.
    """

    residuals = lagResiduals(simulation_results, obs_data)
    if residuals is None:
        return -np.inf

    return np.nansum(-0.5*np.log(2*np.pi*obs_data.noise_lag**2) - 0.5/(obs_data.noise_lag**2)*residuals**2)



def finalMassDistances(simulation_results):
    """ Compute how far the mass of the main fragment at the end of the simulation is from the mass of the
        recovered meteorite and from its lower limit. The values are taken from the constants of the
        simulation, see FINAL_MASS_PARAMETERS.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.

    Return:
        mass_distance, limit_distance, error: [tuple of float] Distance from the final mass and from the lower
            limit, in units of the relative error, and this error. The distances are None if the mass is not
            given.
    """

    const = simulation_results.const
    final_mass, final_mass_min, error = [getattr(const, name, None) for name in FINAL_MASS_PARAMETERS]

    if (final_mass is None) and (final_mass_min is None):
        return None, None, error

    if error is None:
        error = FINAL_MASS_ERROR

    # Use a tiny mass if nothing is left of the main fragment, so that its logarithm can be taken
    mass = max(simulation_results.frag_main.m, const.m_kill)

    mass_distance = None if final_mass is None else np.log(mass/final_mass)/error
    limit_distance = None if final_mass_min is None else np.log(mass/final_mass_min)/error

    return mass_distance, limit_distance, error



def logLikelihoodFinalMass(simulation_results):
    """ Compute the log-likelihood of the mass of the recovered meteorite, which is compared with the mass of
        the main fragment at the end of the simulation.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.

    Return:
        [float] Log-likelihood, 0 if no final mass is given.
    """

    mass_distance, limit_distance, error = finalMassDistances(simulation_results)

    log_likelihood = 0.0
    if mass_distance is not None:
        log_likelihood += -0.5*np.log(2*np.pi*error**2) - 0.5*mass_distance**2

    # Only penalize the simulations which end below the lower limit
    if limit_distance is not None:
        log_likelihood += log_ndtr(limit_distance)

    return log_likelihood



def simulateSampleDynesty(guess_var, obs_metsim_obj, flags_dict, fix_var, timeout=20):
    """ Simulate a sample of the parameters if MetSim can be run with it, and set the sampled noise of the
        observations.

    Arguments:
        guess_var: [list/ndarray] List of parameter values (guess).
        obs_metsim_obj: [object] Observation object containing observed data.
        flags_dict: [dict] Dictionary of flags defining variable types and transformations.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        timeout: [int] Timeout in seconds for the simulation, WAKE_TIMEOUT_FACTOR times longer if the wake is
            fitted. 20 by default.

    Return:
        simulation_results: [SimulationResults object] The simulation, None if the sample is rejected.

    """

    var_names = list(flags_dict.keys())

    # Work on a copy, so that the sample of the caller is not changed
    guess_var = np.array(guess_var, dtype=float)

    # Convert the parameters sampled in the logarithm to linear values
    for i, var_name in enumerate(var_names):
        if 'log' in flags_dict[var_name]:
            guess_var[i] = 10**guess_var[i]

    # Reject the values MetSim cannot be run with
    if not isPhysicalSample(dict(zip(var_names, guess_var)), fix_var):
        return None

    # Take the sampled noise
    for i, var_name in enumerate(var_names):
        if var_name == 'noise_lag':
            obs_metsim_obj.noise_lag = guess_var[i]
        if var_name == 'noise_lum':
            obs_metsim_obj.noise_lum = guess_var[i]
        if var_name == 'noise_wake':
            obs_metsim_obj.noise_wake = guess_var[i]

    # Take the relative noise, which is not used if it is not in the prior file
    obs_metsim_obj.noise_lum_rel = dict(fix_var, **dict(zip(var_names, guess_var))).get('noise_lum_rel', 0.0)

    if 'erosion_mass_max' in var_names and 'm_init' in var_names:
        # check if the guess_var of the erosion_mass_max is smaller than the guess_var of the m_init
        if guess_var[var_names.index('erosion_mass_max')] > guess_var[var_names.index('m_init')]:
            return None

    if 'erosion_height_start' in var_names and 'erosion_height_change' in var_names:
        # check if the guess_var of the erosion_height_start is smaller than the guess_var of the erosion_height_change
        if guess_var[var_names.index('erosion_height_change')] > guess_var[var_names.index('erosion_height_start')]:
            return None
        
    if 'erosion_rho_change' in var_names and 'rho' in var_names:
        # check if the guess_var of the erosion_height_start is smaller than the guess_var of the erosion_height_change
        if guess_var[var_names.index('rho')] > guess_var[var_names.index('erosion_rho_change')]:
            return None

    fit_wake = 'wake' in getattr(obs_metsim_obj, 'fit_data', DEFAULT_FIT_DATA)

    # Give more time to the simulations with the wake
    if fit_wake:
        timeout *= WAKE_TIMEOUT_FACTOR

    ### ONLY on LINUX ###

    # check if the OS is not Linux
    if os.name != 'posix':
        # If not Linux, run the simulation without timeout
        try:
            simulation_results = runSimulationDynesty(guess_var, obs_metsim_obj, var_names, fix_var, \
                compute_wake=fit_wake)

        # Reject an unphysical draw
        except ZeroDivisionError:
            return None
    else:
        # Set timeout handler
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)  # Start the timer for timeout
        # get simulated LC intensity on the object
        try: # try to run the simulation
            simulation_results = runSimulationDynesty(guess_var, obs_metsim_obj, var_names, fix_var, \
                compute_wake=fit_wake)
        except TimeoutException:
            print('timeout')
            return None  # immediately reject if times out

        # Reject an unphysical draw
        except ZeroDivisionError:
            return None

        finally:
            signal.alarm(0)  # Cancel alarm

    return simulation_results



def logLikelihoodDynesty(guess_var, obs_metsim_obj, flags_dict, fix_var, timeout=20):
    """ Calculate the log-likelihood for Dynesty.

    Arguments:
        guess_var: [list/ndarray] List of parameter values (guess).
        obs_metsim_obj: [object] Observation object containing observed data.
        flags_dict: [dict] Dictionary of flags defining variable types and transformations.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        timeout: [int] Timeout in seconds for the simulation, WAKE_TIMEOUT_FACTOR times longer if the wake is
            fitted. 20 by default.

    Return:
        log_likelihood: [float] Calculated log-likelihood (or -np.inf if invalid/timeout).

    """

    simulation_results = simulateSampleDynesty(guess_var, obs_metsim_obj, flags_dict, fix_var, \
        timeout=timeout)
    if simulation_results is None:
        return -np.inf

    fit_data = getattr(obs_metsim_obj, 'fit_data', DEFAULT_FIT_DATA)

    # Add up the likelihoods of the fitted data
    log_likelihood_tot = 0.0
    if 'lum' in fit_data:
        log_likelihood_tot += logLikelihoodLum(simulation_results, obs_metsim_obj)
    if ('lag' in fit_data) and np.isfinite(log_likelihood_tot):
        log_likelihood_tot += logLikelihoodLag(simulation_results, obs_metsim_obj)
    if ('wake' in fit_data) and np.isfinite(log_likelihood_tot):
        log_likelihood_tot += logLikelihoodWake(simulation_results, obs_metsim_obj.wake_profiles, \
            obs_metsim_obj.noise_wake)

    # Compare the final mass with the recovered one if it is given
    log_likelihood_tot += logLikelihoodFinalMass(simulation_results)

    return log_likelihood_tot



def limitResidual(distance):
    """ Compute the residual of a one-sided limit for a least-squares fit. Half of its square is the negative
        log-likelihood of the limit.

    Arguments:
        distance: [float or ndarray] Distance from the limit in units of the noise, negative beyond the limit.

    Return:
        [float or ndarray] Residual, almost zero well inside of the limit.
    """

    return np.sqrt(-2*log_ndtr(distance))



def residualsDynesty(guess_var, obs_metsim_obj, flags_dict, fix_var, timeout=20):
    """ Calculate the residuals of a sample in units of the noise, for a least-squares fit. Half of the sum of
        their squares is the negative log-likelihood of logLikelihoodDynesty, without the terms which only
        depend on the noise.

    Arguments:
        guess_var: [list/ndarray] List of parameter values (guess).
        obs_metsim_obj: [object] Observation object containing observed data.
        flags_dict: [dict] Dictionary of flags defining variable types and transformations.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        timeout: [int] Timeout in seconds for the simulation. 20 by default.

    Return:
        [ndarray] Residuals of the light curve, the lag and the final mass, as far as they are fitted. None if
            the likelihood of the sample is zero.

    """

    fit_data = getattr(obs_metsim_obj, 'fit_data', DEFAULT_FIT_DATA)
    if 'wake' in fit_data:
        raise ValueError("The wake has no residuals, as its likelihood is integrated over the unknown " \
            "brightness and position")

    simulation_results = simulateSampleDynesty(guess_var, obs_metsim_obj, flags_dict, fix_var, \
        timeout=timeout)
    if simulation_results is None:
        return None

    residuals = []
    if 'lum' in fit_data:

        luminosity_sim = simulatedLuminosity(simulation_results, obs_metsim_obj)
        if luminosity_sim is None:
            return None

        lum_residuals, variance = lumPointResiduals(obs_metsim_obj.luminosity, luminosity_sim, \
            obs_metsim_obj.noise_lum, getattr(obs_metsim_obj, 'noise_lum_rel', 0.0))
        lum_residuals = lum_residuals/np.sqrt(variance)

        # Only use the noise floor as an upper limit of the light before and after a USG fireball
        if getattr(obs_metsim_obj, 'usg_input', False):
            lum_residuals[~np.asarray(obs_metsim_obj.lum_fitted)] = limitResidual( \
                lumLimitDistance(luminosity_sim, obs_metsim_obj))

        residuals.append(lum_residuals)

    if 'lag' in fit_data:

        lag_residuals = lagResiduals(simulation_results, obs_metsim_obj)
        if lag_residuals is None:
            return None

        residuals.append(lag_residuals/obs_metsim_obj.noise_lag)

    # Compare the final mass with the recovered one if it is given
    mass_distance, limit_distance, _ = finalMassDistances(simulation_results)
    if mass_distance is not None:
        residuals.append([mass_distance])
    if limit_distance is not None:
        residuals.append([limitResidual(limit_distance)])

    return np.concatenate(residuals)
