""" The fit of a MetSim simulation to the observed points as plain data, made from a manual fit in the MetSim
GUI. The simulation at the start values of the problem is the one shown in the GUI.
"""

from __future__ import print_function, division, absolute_import

import copy
import json

import numpy as np

from wmpl.Dynesty.FitPriors import FitPriorsError, fragmentationEntryNames, priorsFromConstants, \
    tiedParameters
from wmpl.Dynesty.Likelihood import fitConstantsRelativeToGround, logLikelihoodDynesty, residualsDynesty, \
    runSimulationDynesty, splitFragmentationName
from wmpl.Dynesty.Observations import ObservationData
from wmpl.Dynesty.Priors import DEFAULT_FIT_DATA, FINAL_MASS_PARAMETERS, appendExtraPriorsToBounds, \
    faintestLuminosity, loadPriorsAndGenerateBounds, removeUnusedNoise
from wmpl.MetSim.GUI import changedConstants, copyConstants, sortedFragmentationEntries
from wmpl.MetSim.MetSimErosion import Constants, constantsToInertial
from wmpl.Utils.OSTools import jsonValues, writeFileAtomic


# Range of the light curve from which on a noise relative to the luminosity is fitted (mag), as the brightest
#   points would otherwise decide the fit
REL_NOISE_MAG_RANGE = 4.0

# Relative noise of the light curve at the start of the fit, if it is fitted
START_NOISE_LUM_REL = 0.1

# Parameters of a fit which do not belong to the constants of the simulation
NOT_CONSTANTS = ('noise_lum', 'noise_lum_rel', 'noise_lag', 'noise_wake', 'mag_offset', 'peak_height') \
    + FINAL_MASS_PARAMETERS

# Arrays of the simulation which have to be the same
COMPARED_ARRAYS = ('time_arr', 'leading_frag_height_arr', 'leading_frag_length_arr', 'luminosity_arr', \
    'abs_magnitude')



class FitProblem(object):
    def __init__(self, obs, bounds, flags_dict, fixed_values, start_values):
        """ Observations, parameters and start values of a fit. The speed and the zenith angle are in the
            inertial frame of the trajectory, as the priors of the nested sampling.

        Arguments:
            obs: [ObservationData object] Observations with the settings of the simulation.
            bounds: [list of tuple] Bounds of the fitted parameters, as made by loadPriorsAndGenerateBounds.
            flags_dict: [dict] Flags of the fitted parameters by their name, in the order of the bounds.
            fixed_values: [dict] Values of the parameters which are not fitted.
            start_values: [dict] Values of the fitted parameters in the manual fit. They are linear, also for
                the parameters whose bounds are logarithmic.
        """

        self.obs = obs
        self.bounds = bounds
        self.flags_dict = flags_dict
        self.fixed_values = fixed_values
        self.start_values = start_values



    def linearSample(self, values=None):
        """ Take the values of all fitted parameters for the functions of the likelihood.

        Keyword arguments:
            values: [dict] Linear values of the parameters which are not at the start. None by default.

        Return:
            guess, flags_dict: [tuple] Values (list), and the flags of linear parameters (dictionary).
        """

        values = values or {}
        unknown = [name for name in values if name not in self.flags_dict]
        if unknown:
            raise ValueError("The parameters {:s} are not fitted".format(", ".join(unknown)))

        return [values.get(name, self.start_values[name]) for name in self.flags_dict], \
            {name: [] for name in self.flags_dict}



    def simulate(self, values=None):
        """ Simulate the meteor.

        Keyword arguments:
            values: [dict] Linear values of the parameters which are not at the start. None by default.

        Return:
            [SimulationResults object] The simulation.
        """

        guess, flags_dict = self.linearSample(values)

        return runSimulationDynesty(guess, self.obs, list(flags_dict), self.fixed_values)



    def logLikelihood(self, values=None):
        """ Compute the log-likelihood.

        Keyword arguments:
            values: [dict] Linear values of the parameters which are not at the start. None by default.

        Return:
            [float] Log-likelihood, -np.inf if the values are rejected or the simulation does not cover all
                points.
        """

        guess, flags_dict = self.linearSample(values)

        # Use a copy of the observations, as the noise is set in it
        return logLikelihoodDynesty(guess, copy.copy(self.obs), flags_dict, self.fixed_values)



    def residuals(self, values=None):
        """ Compute the residuals in units of the noise, see residualsDynesty.

        Keyword arguments:
            values: [dict] Linear values of the parameters which are not at the start. None by default.

        Return:
            [ndarray] Residuals, None if the log-likelihood is -np.inf.
        """

        guess, flags_dict = self.linearSample(values)

        # Use a copy of the observations, as the noise is set in it
        return residualsDynesty(guess, copy.copy(self.obs), flags_dict, self.fixed_values)



def makeFitProblem(const, lum_points, lag_points, height_ref, fit_params=None, ranges=None, fit_data=None, \
    rel_noise=None, height_window=None, pick_position=0.5, frame_rates=None, usg_input=False, file_name=""):
    """ Make the problem of a fit from a manual fit and the points it is compared with.

    Arguments:
        const: [Constants object] Constants of the manual fit relative to the ground, with their v_rotation.
        lum_points: [list of VisiblePoints objects] Fitted points of the light curve, one object per station.
        lag_points: [list of VisiblePoints objects] Fitted points of the lag, one object per station.
        height_ref: [float] Height at which the lengths are zero (m), which is the rbeg_ele of the trajectory.

    Keyword arguments:
        fit_params: [list of str] Fitted parameters or fragmentation entries, see priorsFromConstants. None by
            default, which fits the usual ones.
        ranges: [dict] Lowest and highest value of the parameters in the units of the constants, see
            priorsFromConstants. None by default, which uses the ranges around the manual fit.
        fit_data: [tuple of str] Fitted data, lum and lag. None by default, which fits all which have points.
        rel_noise: [bool] Fit also a noise relative to the luminosity. None by default, which does it if the
            light curve covers more than REL_NOISE_MAG_RANGE.
        height_window: [tuple of float] Lowest and highest height of the fitted points (m). None by default.
        pick_position: [float] Where the meteor was picked in the frames, see ObservationData.fromPoints. 0.5
            by default.
        frame_rates: [dict] Frames per second of the stations by the key() of their points, over which the
            simulated light is averaged. None by default, which computes them from the times of the points.
            They have to be given if the meteor was not measured on every frame.
        usg_input: [bool] The points are a USG light curve. False by default.
        file_name: [str] Path to the file of the trajectory. Empty string by default.

    Return:
        [FitProblem object] The problem, which does not share any data with the arguments.
    """

    if usg_input or any([points.len_data is None for points in lag_points]):
        raise FitPriorsError("USG light curves are not supported yet, as their heights are not measured")

    # Number the fragmentation entries in the order in which the GUI simulates them
    const = copyConstants(const)
    const.fragmentation_entries = sortedFragmentationEntries(const.fragmentation_entries)

    obs = ObservationData.fromPoints(lum_points, lag_points, const, height_ref, height_window=height_window, \
        pick_position=pick_position, frame_rates=frame_rates, file_name=file_name)

    # Check that there are points for all fitted data
    if fit_data is None:
        fit_data = obs.available_data or DEFAULT_FIT_DATA

    missing = [name for name in fit_data if name not in obs.available_data]
    if missing:
        raise FitPriorsError("There are no points to fit: {:s}".format(", ".join(missing)))
    obs.fit_data = tuple([name for name in DEFAULT_FIT_DATA if name in fit_data])

    if rel_noise is None:
        rel_noise = ('lum' in fit_data) and (np.ptp(obs.absolute_magnitudes) > REL_NOISE_MAG_RANGE)

    prior_lines, extraprior_lines, start_values = priorsFromConstants(const, fit_params=fit_params, \
        ranges=ranges, keep_settings=True, rel_noise=rel_noise)

    # Read the priors in the same way as from the files
    bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(obs, prior_lines)
    if extraprior_lines:
        bounds, flags_dict, fixed_values = appendExtraPriorsToBounds(obs, bounds, flags_dict, fixed_values, \
            extraprior_lines)
    bounds, flags_dict, fixed_values = removeUnusedNoise(bounds, flags_dict, fixed_values, \
        obs.fit_data)

    # Start with the noise of the observations, and use the constant noise only for the faint points if there
    #   is also a relative noise
    if rel_noise:
        obs.noise_lum = min(obs.noise_lum, faintestLuminosity(obs.luminosity))
    start_values = dict(start_values, noise_lum=obs.noise_lum, noise_lum_rel=START_NOISE_LUM_REL, \
        noise_lag=obs.noise_lag)
    start_values = {name: start_values[name] for name in flags_dict}

    return FitProblem(obs, bounds, flags_dict, fixed_values, start_values)



def checkSameSimulation(problem, sim_results):
    """ Check that the simulation at the start values of a problem is the one of the manual fit.

    Arguments:
        problem: [FitProblem object] The problem.
        sim_results: [SimulationResults object] Simulation of the manual fit.

    Return:
        [list of str] Empty if the simulations are identical. Otherwise the constants which are different, or
            if there are none the arrays of the simulation which are different.
    """

    start = problem.simulate()

    arrays = [name for name in COMPARED_ARRAYS if not np.array_equal(getattr(sim_results, name), \
        getattr(start, name), equal_nan=True)]
    if not arrays:
        return []

    # Skip the values which are only in some files, e.g. the noise of a fit
    names = list(vars(Constants())) + ['v_rotation']

    return [name for name in changedConstants(sim_results.const, start.const) if name in names] or arrays



def applyFitValues(const, values):
    """ Set the fitted values in the constants of the manual fit from which the problem was made.

    Arguments:
        const: [Constants object] Constants of the manual fit relative to the ground, which are not changed.
        values: [dict] Linear values of the fitted parameters by their name. The speed and the zenith angle
            are in the inertial frame. The noise is skipped.

    Return:
        [Constants object] Constants relative to the ground, with which the GUI gives the simulation of the
            fit.
    """

    const = copyConstants(const)
    const.fragmentation_entries = sortedFragmentationEntries(const.fragmentation_entries)

    # Take the fitted frame, and keep the motion of the manual fit to not round it if it is not fitted
    v_rotation = getattr(const, 'v_rotation', 0.0)
    manual_motion = {'ground': [const.v_init, const.zenith_angle]}
    constantsToInertial(const)
    manual_motion['inertial'] = [const.v_init, const.zenith_angle]

    entries = dict(zip(fragmentationEntryNames(const.fragmentation_entries), const.fragmentation_entries))
    tied_parameters = tiedParameters(const)

    def _setValue(name, value):

        parameter, entry_name = splitFragmentationName(name)
        target = entries.get(entry_name.lstrip('_')) if entry_name else const

        if (target is None) or (not hasattr(target, parameter)):
            raise FitPriorsError("The manual fit has no parameter {:s}".format(name))

        # Convert the numpy numbers, so that the constants can be saved
        setattr(target, parameter, value.item() if isinstance(value, np.generic) else value)


    for name, value in values.items():
        if name not in NOT_CONSTANTS:
            _setValue(name, value)

    # Keep the parameters equal which were equal in the manual fit
    for name, tied_name in tied_parameters.items():
        if (name not in values) and (tied_name in values):
            _setValue(name, values[tied_name])

    # Sort the entries again, as their heights can be fitted
    const.fragmentation_entries = sortedFragmentationEntries(const.fragmentation_entries)

    return fitConstantsRelativeToGround(const, v_rotation, manual_motion)



def saveFitProblem(problem, file_path):
    """ Save a problem to a JSON file, from which it is loaded exactly.

    Arguments:
        problem: [FitProblem object] The problem.
        file_path: [str] Path to the file.
    """

    # Mark the arrays and the tuples, which JSON does not have
    def _toJSON(obj):

        if isinstance(obj, np.ndarray):
            return {'ndarray': obj.tolist(), 'dtype': obj.dtype.str}

        if isinstance(obj, tuple):
            return {'tuple': [_toJSON(value) for value in obj]}

        if isinstance(obj, list):
            return [_toJSON(value) for value in obj]

        if isinstance(obj, dict):
            return {name: _toJSON(value) for name, value in obj.items()}

        return jsonValues(obj)


    problem_dict = dict(vars(problem), obs=vars(problem.obs))
    writeFileAtomic(file_path, json.dumps(_toJSON(problem_dict), indent=1))



def loadFitProblem(file_path):
    """ Load a problem saved with saveFitProblem.

    Arguments:
        file_path: [str] Path to the file.

    Return:
        [FitProblem object] The problem.
    """

    def _fromJSON(obj):

        if 'ndarray' in obj:
            return np.array(obj['ndarray'], dtype=obj['dtype'])

        if 'tuple' in obj:
            return tuple(obj['tuple'])

        return obj


    with open(file_path) as f:
        problem_dict = json.load(f, object_hook=_fromJSON)

    obs = ObservationData.__new__(ObservationData)
    vars(obs).update(problem_dict.pop('obs'))

    return FitProblem(obs, **problem_dict)
