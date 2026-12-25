""" Improve a manual MetSim fit in seconds to a few minutes, by fitting some of its parameters to the light
curve and the lag. It gives the best values, but no uncertainties. Neither dynesty nor nautilus is needed.
"""

from __future__ import print_function, division, absolute_import

import copy
import multiprocessing
import os
import signal
import sys
import threading
import time
import warnings
from concurrent.futures import CancelledError, FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import scipy.optimize

from wmpl.Dynesty.FitPriors import NORMAL_PRIOR_LIMIT, V_KILL_MAX, fragmentationEntryNames, \
    loadManualFitFile, parameterRanges, priorRange
from wmpl.Dynesty.FitProblem import REL_NOISE_MAG_RANGE, makeFitProblem
from wmpl.Dynesty.Likelihood import finalMassDistances, lagResiduals, leadingFragmentDescent, \
    limitResidual, logLikelihoodFinalMass, logLikelihoodLag, logLikelihoodLum, logLikelihoodLumPoints, \
    simulatedLengthsDynesty, simulatedLuminosity, simulateSampleDynesty, splitFragmentationName
from wmpl.Dynesty.Priors import parseFitData
from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.Met import loadMet
from wmpl.MetSim.GUI import ECSVObservations, LightCurveContainer, MetObservations, copyConstants, \
    saveConstants, setEventAtmosphere, sortedFragmentationEntries
from wmpl.MetSim.MetSimErosion import constantsRelativeToGround, constantsToInertial, \
    loadedConstantsRelativeToGround, runSimulation
from wmpl.MetSim.VisiblePoints import visibleLengths, visibleLightCurves
from wmpl.Utils.AtmosphereDensity import addAtmosphereArguments, setAtmosphere
from wmpl.Utils.Math import RMSD, boundedLeastSquaresStep, scaleByNoise
from wmpl.Utils.OSTools import mkdirP
from wmpl.Utils.Pickling import loadPickle


# Largest number of simulations of one fit
MAX_SIMS = 1000

# Parameters of the noise, which are fitted to the residuals of every simulation
NOISE_PARAMETERS = ('noise_lum', 'noise_lum_rel', 'noise_lag')

# Largest distance of the heights at which every fitted entry is tried (m), shorter than a typical flare
SCAN_STEP = 400.0

# Steps of the numerical derivatives relative to the ranges, much larger than the ones of less than 1e-4 at
#   which the likelihood jumps because the grains are released in groups
DERIVATIVE_STEPS = (0.02, 0.005, 0.002)

# Largest steps of the parameters which are tried in every iteration, relative to their ranges
TRIAL_STEPS = (0.5, 0.2, 0.08, 0.03, 0.01)

# Gain of the log-likelihood from which on an entry is moved to another height by the scan
SCAN_GAIN = 1.0

# Largest number of iterations of one least-squares fit
LEAST_SQUARES_ITERATIONS = 30

# Largest number of scans of the heights, each followed by a fit of all parameters
MAX_SCANS = 3

# Gain of the log-likelihood below which the fit has converged, about the size of its jumps
CONVERGED_GAIN = 0.05

# The same for the first fit, after which the heights are scanned
COARSE_GAIN = 1.0

# Distance to the limit of a parameter at which it is reported to be at the limit, relative to the range
LIMIT_DISTANCE = 0.002

# Steps with which a simulation is searched which covers all points, relative to the ranges
COVER_STEPS = (0.05, 0.2)

# Largest number of iterations of this search
COVER_ITERATIONS = 6

# Height above h_kill (m) and speed relative to v_kill at the last point below which they are lowered, and the
#   distance (m) of the lower h_kill to the last point
H_KILL_DISTANCE = 2000.0
V_KILL_RATIO = 2.0
LOWER_H_KILL = 5000.0

# Largest number of times the settings are changed for a simulation, and the fit is repeated with them
MAX_KILL_CHANGES = 20
MAX_KILL_FITS = 3

# RMS (mag) above which a light curve is far from the simulation, and the change of its magnitudes relative to
#   the simulated ones below which it does not follow them if they change by more than the last value (mag)
FAR_LIGHT_CURVE = 3.0
FLAT_RATIO = 0.25
FLAT_RANGE = 2.0

# Comparison of a simulation which cannot be compared with the observations
NO_COMPARISON = {'log_likelihood': -np.inf, 'rms_mag': None, 'rms_lag': None, 'noise': {}, \
    'luminosity_sim': None, 'lag_residuals': None, 'mass_residuals': [], 'uncovered': None, \
    'ht_last': None, 'vel_last': None}

# Time after which the stop event is checked again during the simulations (s)
STOP_CHECK_TIME = 0.1

# Largest number of processes which are started by default
MAX_CORES = 16

# Time between the messages with the progress on the command line (s)
PROGRESS_TIME = 5.0



class FitStopped(Exception):
    """ The fit ends before it has converged. """

    def __init__(self, status):
        """ Save why the fit ends.

        Arguments:
            status: [str] Status of the result, see QuickFitResult.
        """

        Exception.__init__(self, status)

        self.status = status



class QuickFitResult(object):
    def __init__(self, status, message, values, start, best, n_sims, limits, at_limit, improved, problem, \
        lowered, posterior=None, repeats_prior=()):
        """ Result of a quick fit, or of its progress so far. The result of a nested sampling run has the
            same form, see wmpl.Dynesty.FitRun.loadRunResult.

        Arguments:
            status: [str] One of:
                - 'running': the fit is not finished, only given to the callback.
                - 'finished': the fit has converged.
                - 'stopped': the fit was stopped with the stop event.
                - 'max_sims': the largest number of simulations was reached.
                - 'pool failed': a process of the pool has ended, e.g. as there was not enough memory.
                - 'no start': there is no simulation which can be compared with all observed points.
            message: [str] Description of the result, or of what the fit is doing now.
            values: [dict] Best values of all fitted parameters, as in FitProblem.start_values. They are
                exactly the start values if no better ones were found, besides the noise, which is always the
                most likely one.
            start: [dict] Comparison of the start values with the observations, see compareWithObservations.
            best: [dict] Comparison of the best values with the observations.
            n_sims: [int] Number of simulations.
            limits: [dict] Lowest and highest value of every fitted parameter, without the noise.
            at_limit: [dict] Parameters which are at a limit of their range, with 'min' or 'max'.
            improved: [bool] The best values are better than the start values.
            problem: [FitProblem object] The problem with the settings of the simulations. It is the given one
                if no settings were lowered.
            lowered: [dict] Values of h_kill (m) and v_kill (m/s) in the manual fit and in the simulations of
                the fit, only of the ones which were lowered.

        Keyword arguments:
            posterior: [dict] Median and the lower and the upper limit of the 95% range of every parameter,
                as a tuple by its name. None by default, as the quick fit does not find them.
            repeats_prior: [list of str] Parameters whose range is about as wide as the one of their prior.
                Empty by default.
        """

        self.status = status
        self.message = message
        self.values = values
        self.n_sims = n_sims
        self.limits = limits
        self.at_limit = at_limit
        self.improved = improved
        self.problem = problem
        self.lowered = lowered
        self.posterior = posterior
        self.repeats_prior = repeats_prior

        # Log-likelihood and RMS of the light curve (mag) and the lag (m), which are -np.inf and None if the
        #   simulation cannot be compared with all points
        self.log_likelihood, self.rms_mag, self.rms_lag = [best[name] for name in ('log_likelihood', \
            'rms_mag', 'rms_lag')]
        self.start_log_likelihood, self.start_rms_mag, self.start_rms_lag = [start[name] for name in \
            ('log_likelihood', 'rms_mag', 'rms_lag')]



def fitLightCurveNoise(luminosity, luminosity_sim, noise_limits, noise_rel_limits):
    """ Find the constant and the relative noise with which the difference of a simulated light curve from the
        observed one is most likely.

    Arguments:
        luminosity: [ndarray] Observed luminosity (W).
        luminosity_sim: [ndarray] Simulated luminosity (W).
        noise_limits: [tuple of float] Lowest and highest constant noise (W).
        noise_rel_limits: [tuple of float] Lowest and highest noise relative to the luminosity.

    Return:
        noise_lum, noise_lum_rel: [tuple of float] The constant and the relative noise.
    """

    # Search in the logarithm
    limits = np.log([noise_limits, noise_rel_limits])

    def _cost(noise_log):
        return -np.sum(logLikelihoodLumPoints(luminosity, luminosity_sim, *np.exp(noise_log)))


    # Start from the best point of a grid, as there can be a minimum with each kind of the noise alone
    grid = [(noise_lum, noise_lum_rel) for noise_lum in np.linspace(limits[0, 0], limits[0, 1], 9) \
        for noise_lum_rel in np.linspace(limits[1, 0], limits[1, 1], 7)]
    start = grid[np.argmin([_cost(noise_log) for noise_log in grid])]

    fit = scipy.optimize.minimize(_cost, start, method='L-BFGS-B', bounds=limits)

    # Keep the values at the limits inside of them
    noise = np.clip(np.exp(fit.x), [noise_limits[0], noise_rel_limits[0]], [noise_limits[1], \
        noise_rel_limits[1]])

    return float(noise[0]), float(noise[1])



def noiseLimits(problem):
    """ Take the ranges of the noise.

    Arguments:
        problem: [FitProblem object] The problem.

    Return:
        [dict] Lowest and highest noise by the name of the parameter.
    """

    return {name: tuple(10**np.array(bound)) if 'log' in problem.flags_dict[name] else bound \
        for name, bound in zip(problem.flags_dict, problem.bounds) if name in NOISE_PARAMETERS}



def fitNoise(problem, luminosity_sim, lag_residuals):
    """ Find the noise with which the residuals of a simulation are most likely. It is not a parameter of the
        simulation, so no simulations are needed for it. It can be above its range, as the light curve and the
        lag would have wrong weights otherwise if one of them is far from the simulation.

    Arguments:
        problem: [FitProblem object] The problem.
        luminosity_sim: [ndarray] Simulated luminosity at the points of the light curve (W), None if it is not
            fitted.
        lag_residuals: [ndarray] Residuals of the lag (m), None if it is not fitted.

    Return:
        [dict] Values of the noise parameters of the problem.
    """

    limits = noiseLimits(problem)
    noise = {}

    if 'noise_lag' in limits:
        noise['noise_lag'] = float(max(RMSD(lag_residuals), limits['noise_lag'][0]))

    if 'noise_lum' in limits:

        residuals = problem.obs.luminosity - luminosity_sim
        noise_min, noise_max = limits['noise_lum']

        if 'noise_lum_rel' in limits:
            noise['noise_lum'], noise['noise_lum_rel'] = fitLightCurveNoise(problem.obs.luminosity, \
                luminosity_sim, (noise_min, max(noise_max, np.max(np.abs(residuals)))), \
                limits['noise_lum_rel'])

        else:
            noise['noise_lum'] = float(max(RMSD(residuals), noise_min))

    return noise



def lagEndTime(simulation_results, obs_data):
    """ Compute the time of the simulation at which the last point of the lag was observed.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [ObservationData object] Observations.

    Return:
        [float] Time (s), which can be after the end of the simulation.
    """

    n_descent = leadingFragmentDescent(simulation_results)

    _, time_offset = simulatedLengthsDynesty(simulation_results, obs_data)
    time_ref = np.interp(-obs_data.height_ref, -simulation_results.leading_frag_height_arr[:n_descent], \
        simulation_results.time_arr[:n_descent])

    return float(time_ref + np.max(obs_data.time_lag) - time_offset)



def uncoveredPoints(simulation_results, obs_data):
    """ Find out by how much the simulation is too short to be compared with all observed points.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [ObservationData object] Observations.

    Return:
        [dict] Lengths and heights in meters, and:
            - above: [float] Height by which the simulation starts below the highest point.
            - below: [float] Height by which the simulation ends above the lowest point of the light curve.
            - after: [float] Length which the leading fragment would travel at its last speed from the end of
                the simulation to the last point of the lag.
            - ht_beg, ht_end: [float] Heights at which the simulation starts and ends.
            - vel_end: [float] Speed at the end of the simulation (m/s).
            - rises: [bool] The meteor rises again from the last of these heights, which ends the comparison.
    """

    # Take the simulation up to the first rise of the leading fragment, as for the likelihood
    n_descent = leadingFragmentDescent(simulation_results)
    ht_arr = simulation_results.leading_frag_height_arr[:n_descent]
    time_arr = simulation_results.time_arr[:n_descent]

    uncovered = {'above': 0.0, 'below': 0.0, 'after': 0.0, 'ht_beg': float(ht_arr[0]), \
        'ht_end': float(ht_arr[-1]), \
        'vel_end': float(simulation_results.leading_frag_vel_arr[n_descent - 1])}

    # Check if the same fragment goes on rising. If it has ended, the next one can be much higher and falls
    ht_after = simulation_results.leading_frag_height_arr[n_descent - 1:]
    ht_after = ht_after[np.isfinite(ht_after)]
    uncovered['rises'] = False
    if len(ht_after) > 2:
        largest_step = uncovered['vel_end']*simulation_results.const.dt
        uncovered['rises'] = bool((ht_after[1] - ht_after[0] < largest_step) \
            and (np.median(np.diff(ht_after)) > 0))

    ht_highest = -np.inf
    if 'lum' in obs_data.fit_data:
        ht_highest = np.max(obs_data.height_lum)
        uncovered['below'] = float(max(ht_arr[-1] - np.min(obs_data.height_lum), 0.0))

    # The lag is compared in time
    if 'lag' in obs_data.fit_data:

        ht_highest = max(ht_highest, obs_data.height_ref)

        time_missing = lagEndTime(simulation_results, obs_data) - time_arr[-1]
        uncovered['after'] = float(max(time_missing, 0.0)*uncovered['vel_end'])

    uncovered['above'] = float(max(ht_highest - ht_arr[0], 0.0))

    return uncovered



def lastPointState(simulation_results, obs_data):
    """ Take the simulated height and speed at the last observed point, which is the lowest one or the last
        one of the lag, whichever the simulation reaches later.

    Arguments:
        simulation_results: [SimulationResults object] The simulation.
        obs_data: [ObservationData object] Observations.

    Return:
        height, velocity: [tuple of float] Height (m) and speed (m/s) of the leading fragment. The last ones
            if the simulation ends before the point.
    """

    n_descent = leadingFragmentDescent(simulation_results)
    ht_arr = simulation_results.leading_frag_height_arr[:n_descent]
    time_arr = simulation_results.time_arr[:n_descent]

    # The light curve is compared in height, and the lag in time
    time_last = np.interp(-lowestHeight(obs_data), -ht_arr, time_arr)
    if 'lag' in obs_data.fit_data:
        time_last = max(time_last, lagEndTime(simulation_results, obs_data))

    return float(np.interp(time_last, time_arr, ht_arr)), \
        float(np.interp(time_last, time_arr, simulation_results.leading_frag_vel_arr[:n_descent]))



def lowestHeight(obs_data):
    """ Find the height of the lowest fitted point.

    Arguments:
        obs_data: [ObservationData object] Observations.

    Return:
        [float] Height (m).
    """

    return float(min([np.min(getattr(obs_data, 'height_' + name)) for name in ('lum', 'lag') \
        if name in obs_data.fit_data]))



def compareWithObservations(problem, values):
    """ Simulate the meteor and compare it with the observations. This is run in the processes of the pool, so
        only plain values are returned.

    Arguments:
        problem: [FitProblem object] The problem.
        values: [dict] Linear values of the parameters which are not at the start, without the noise.

    Return:
        [dict] Comparison with:
            - log_likelihood: [float] Log-likelihood with the best noise, -np.inf if the simulation does not
                cover all points or if the values are rejected.
            - rms_mag, rms_lag: [float] Root mean square of the residuals of the light curve (mag) and of the
                lag (m), None if they are not fitted or not covered.
            - noise: [dict] Best values of the noise parameters.
            - luminosity_sim: [ndarray] Simulated luminosity at the points of the light curve (W).
            - lag_residuals: [ndarray] Residuals of the lag (m).
            - mass_residuals: [list of float] Residuals of the final mass, empty if it is not given.
            - uncovered: [dict] See uncoveredPoints, only for a simulation which does not cover all points.
                None if there is no simulation.
            - ht_last, vel_last: [float] Simulated height (m) and speed (m/s) at the last point, see
                lastPointState.
    """

    # Work on a copy of the observations, as the noise is set in it
    obs_data = copy.copy(problem.obs)
    guess, flags_dict = problem.linearSample(values)

    comparison = dict(NO_COMPARISON)

    simulation_results = simulateSampleDynesty(guess, obs_data, flags_dict, problem.fixed_values)
    if simulation_results is None:
        return comparison

    comparison['ht_last'], comparison['vel_last'] = lastPointState(simulation_results, obs_data)

    # Compare the light curve and the lag
    covered = True
    if 'lum' in obs_data.fit_data:
        comparison['luminosity_sim'] = simulatedLuminosity(simulation_results, obs_data)
        covered &= comparison['luminosity_sim'] is not None

    if 'lag' in obs_data.fit_data:
        comparison['lag_residuals'] = lagResiduals(simulation_results, obs_data)
        covered &= comparison['lag_residuals'] is not None

    if not covered:
        comparison['uncovered'] = uncoveredPoints(simulation_results, obs_data)
        return comparison

    comparison['noise'] = fitNoise(problem, comparison['luminosity_sim'], comparison['lag_residuals'])

    # Compute the likelihood with the best noise
    for name, value in comparison['noise'].items():
        setattr(obs_data, name, value)

    log_likelihood = logLikelihoodFinalMass(simulation_results)
    if 'lum' in obs_data.fit_data:
        log_likelihood += logLikelihoodLum(simulation_results, obs_data)

        # The difference is infinite if there is no simulated light at a point
        with np.errstate(divide='ignore'):
            comparison['rms_mag'] = float(RMSD(2.5*np.log10(comparison['luminosity_sim'] \
                /obs_data.luminosity)))

    if 'lag' in obs_data.fit_data:
        log_likelihood += logLikelihoodLag(simulation_results, obs_data)
        comparison['rms_lag'] = float(RMSD(comparison['lag_residuals']))

    comparison['log_likelihood'] = float(log_likelihood)

    # Add the residuals of the final mass
    mass_distance, limit_distance, _ = finalMassDistances(simulation_results)
    comparison['mass_residuals'] = []
    if mass_distance is not None:
        comparison['mass_residuals'].append(float(mass_distance))
    if limit_distance is not None:
        comparison['mass_residuals'].append(float(limitResidual(limit_distance)))

    return comparison



class FitSample(object):
    def __init__(self, position, comparison):
        """ Simulated values of the fitted parameters.

        Arguments:
            position: [ndarray] Position of every parameter in its range, from 0 to 1.
            comparison: [dict] Comparison with the observations, see compareWithObservations.
        """

        self.position = position
        self.comparison = comparison
        self.log_likelihood = comparison['log_likelihood']



class QuickFitRun(object):
    def __init__(self, problem, pool=None, callback=None, stop_event=None, max_sims=MAX_SIMS):
        """ Simulations of a quick fit, and the steps of the fit. All parameters are between 0 and 1, which
            are the limits of their ranges. See quickFit for the arguments.
        """

        self.problem = self.given_problem = problem
        self.pool = pool
        self.callback = callback
        self.stop_event = stop_event
        self.max_sims = max_sims

        # Take the limits on the scale of the bounds, i.e. as logarithms for some parameters
        self.names = [name for name in problem.flags_dict if name not in NOISE_PARAMETERS]
        self.log_scale = np.array(['log' in problem.flags_dict[name] for name in self.names], dtype=bool)
        limits = []
        for name, bound in zip(problem.flags_dict, problem.bounds):
            if name in self.names:

                # The bounds of a normal prior are the standard deviation and the mean
                if 'norm' in problem.flags_dict[name]:
                    bound = (bound[1] - NORMAL_PRIOR_LIMIT*bound[0], bound[1] + NORMAL_PRIOR_LIMIT*bound[0])
                limits.append(bound)

        self.range_min, self.range_max = np.array(limits, dtype=float).reshape(-1, 2).T

        # Compute the position of the start values
        self.start_values = np.array([problem.start_values[name] for name in self.names], dtype=float)
        start_scaled = self.start_values.copy()
        start_scaled[self.log_scale] = np.log10(start_scaled[self.log_scale])
        self.start_position = np.clip((start_scaled - self.range_min)/(self.range_max - self.range_min), \
            0.0, 1.0)

        # Simulated samples by their position, and the number of all simulations
        self.samples = {}
        self.n_sims = 0
        self.start = self.best = FitSample(self.start_position, NO_COMPARISON)

        # Gain of the log-likelihood which is needed to replace the best sample
        self.min_gain = 0.0

        # Settings which were lowered, see QuickFitResult
        self.lowered = {}

        # Description of what the fit is doing now
        self.message = ""



    def linearValues(self, position):
        """ Convert positions in the ranges to the values of the parameters.

        Arguments:
            position: [ndarray] Position of every parameter in its range, from 0 to 1.

        Return:
            [dict] Linear values by the name of the parameter.
        """

        values = self.range_min + position*(self.range_max - self.range_min)
        values[self.log_scale] = 10**values[self.log_scale]

        # Keep the start values exactly
        values = np.where(position == self.start_position, self.start_values, values)

        return dict(zip(self.names, values.tolist()))



    def result(self, status, message=None):
        """ Make the result with the best values so far.

        Arguments:
            status: [str] Status, see QuickFitResult.

        Keyword arguments:
            message: [str] Description of the result. None by default, which takes what the fit is doing now.

        Return:
            [QuickFitResult object] The result.
        """

        # Keep the start values if the gain is not significant
        improved = self.best.log_likelihood > self.start.log_likelihood + CONVERGED_GAIN
        best = self.best if improved else self.start

        values = dict(self.problem.start_values, **self.linearValues(best.position))
        values.update(best.comparison['noise'])

        at_limit = {}
        for name, position in zip(self.names, best.position):
            if min(position, 1.0 - position) < LIMIT_DISTANCE:
                at_limit[name] = 'min' if position < 0.5 else 'max'

        lowest, highest = [self.linearValues(np.full(len(self.names), position)) for position in (0.0, 1.0)]
        limits = {name: (lowest[name], highest[name]) for name in self.names}

        return QuickFitResult(status, message or self.message, values, self.start.comparison, \
            best.comparison, self.n_sims, limits, at_limit, improved, self.problem, self.lowered)



    def addSample(self, position, comparison):
        """ Save the comparison of a simulation, and report the progress.

        Arguments:
            position: [tuple of float] Position of every parameter in its range.
            comparison: [dict] Comparison with the observations, see compareWithObservations.
        """

        sample = FitSample(np.array(position), comparison)
        self.samples[position] = sample
        self.n_sims += 1

        # The start values are simulated first
        if len(self.samples) == 1:
            self.start = self.best = sample

        if sample.log_likelihood > self.best.log_likelihood + self.min_gain:
            self.best = sample

        if self.callback is not None:
            self.callback(self.result('running'))



    def simulate(self, positions):
        """ Simulate the meteor at several positions at the same time. The positions which were already
            simulated are not simulated again.

        Arguments:
            positions: [list of ndarray] Position of every parameter in its range, for every simulation.

        Return:
            [list of FitSample objects] The simulated samples, in the same order.
        """

        positions = [tuple(np.clip(position, 0.0, 1.0).tolist()) for position in positions]
        missing = [position for position in dict.fromkeys(positions) if position not in self.samples]

        n_left = max(self.max_sims - self.n_sims, 0)
        futures = {}
        for position in missing[:n_left]:

            if (self.stop_event is not None) and self.stop_event.is_set():
                break

            arguments = (self.problem, self.linearValues(np.array(position)))
            if self.pool is None:
                self.addSample(position, compareWithObservations(*arguments))
            else:
                futures[self.pool.submit(compareWithObservations, *arguments)] = position

        # Check the stop event also during the simulations
        pending = set(futures)
        while pending and not ((self.stop_event is not None) and self.stop_event.is_set()):
            done, pending = wait(pending, timeout=STOP_CHECK_TIME, return_when=FIRST_COMPLETED)
            for future in done:
                self.addSample(futures[future], future.result())

        # Do not wait for the simulations which are still running
        for future in pending:
            future.cancel()

        if (self.stop_event is not None) and self.stop_event.is_set():
            raise FitStopped('stopped')

        if len(missing) > n_left:
            raise FitStopped('max_sims')

        return [self.samples[position] for position in positions]



    def scaledResiduals(self, sample, noise):
        """ Compute the residuals of a simulation in units of the noise, see residualsDynesty.

        Arguments:
            sample: [FitSample object] The simulated sample.
            noise: [dict] Values of the noise parameters.

        Return:
            [ndarray] Residuals.
        """

        comparison = sample.comparison
        residuals = [comparison['mass_residuals']]

        if comparison['luminosity_sim'] is not None:
            scaled, scaled_sim = [scaleByNoise(luminosity, noise['noise_lum'], noise.get('noise_lum_rel', \
                0.0)) for luminosity in (self.problem.obs.luminosity, comparison['luminosity_sim'])]
            residuals.append(scaled - scaled_sim)

        if comparison['lag_residuals'] is not None:
            residuals.append(comparison['lag_residuals']/noise['noise_lag'])

        return np.concatenate(residuals)



    def shiftedPositions(self, sample, steps):
        """ Change one parameter after another.

        Arguments:
            sample: [FitSample object] Sample from which the parameters are changed.
            steps: [ndarray] Step of every parameter, relative to the range.

        Return:
            [list of ndarray] Positions, one for every parameter.
        """

        positions = []
        for i, step in enumerate(steps):
            position = sample.position.copy()
            position[i] = np.clip(position[i] + step, 0.0, 1.0)
            positions.append(position)

        return positions



    def derivatives(self, sample, step):
        """ Compute the derivatives of the scaled residuals from finite differences.

        Arguments:
            sample: [FitSample object] Sample at which the derivatives are computed.
            step: [float] Step of the parameters, relative to the range.

        Return:
            jacobian, shifted: [tuple] Derivatives of the residuals (rows) by the parameters (columns), and
                the list of samples simulated for them.
        """

        # Step away from the upper limit
        steps = np.where(sample.position + step <= 1.0, step, -step)
        shifted = self.simulate(self.shiftedPositions(sample, steps))

        # Try the other direction if the simulation cannot be compared with the observations
        failed = [i for i, sample_shifted in enumerate(shifted) if not np.isfinite( \
            sample_shifted.log_likelihood)]
        if failed:
            positions = self.shiftedPositions(sample, -steps)
            for i, sample_shifted in zip(failed, self.simulate([positions[i] for i in failed])):
                shifted[i] = sample_shifted

        # Compute the derivatives with the same noise, which are zero for the parameters which cannot be moved
        noise = sample.comparison['noise']
        residuals = self.scaledResiduals(sample, noise)
        jacobian = np.zeros((len(residuals), len(shifted)))
        for i, sample_shifted in enumerate(shifted):
            distance = sample_shifted.position[i] - sample.position[i]
            if np.isfinite(sample_shifted.log_likelihood) and (distance != 0):
                jacobian[:, i] = (self.scaledResiduals(sample_shifted, noise) - residuals)/distance

        return jacobian, shifted



    def fitLeastSquares(self, sample, derivative_steps=DERIVATIVE_STEPS, min_gain=CONVERGED_GAIN):
        """ Improve all parameters together with Gauss-Newton steps. Steps of several largest sizes are tried
            at the same time, and the best one is taken.

        Arguments:
            sample: [FitSample object] Sample from which the fit starts.

        Keyword arguments:
            derivative_steps: [tuple of float] Steps of the numerical derivatives. The next one is used when
                the gain of an iteration is too small, and the fit ends after the last one. DERIVATIVE_STEPS
                by default.
            min_gain: [float] Smallest gain of the log-likelihood with which the same step is used again.
                CONVERGED_GAIN by default.

        Return:
            [FitSample object] The best sample.
        """

        derivative_steps = list(derivative_steps)
        for _ in range(LEAST_SQUARES_ITERATIONS):

            jacobian, shifted = self.derivatives(sample, derivative_steps[0])
            residuals = self.scaledResiduals(sample, sample.comparison['noise'])

            # Try steps of different sizes, which stay inside of the ranges
            positions = []
            for trial_step in TRIAL_STEPS:
                positions.append(sample.position + boundedLeastSquaresStep(jacobian, residuals, \
                    np.maximum(-trial_step, -sample.position), \
                    np.minimum(trial_step, 1.0 - sample.position)))

            best = bestSample([sample] + shifted + self.simulate(positions))
            gain = best.log_likelihood - sample.log_likelihood
            sample = best

            # Use a smaller step for the derivatives near the best values
            if gain < min_gain:
                derivative_steps.pop(0)
                if not derivative_steps:
                    break

        return sample



    def scanHeights(self, sample):
        """ Try heights over the whole range of every fitted fragmentation entry, as the least-squares fit
            only finds the closest one of several possible heights. The entries are moved one after another
            from the highest to the lowest, as an entry changes everything below it.

        Arguments:
            sample: [FitSample object] Sample from which the entries are moved.

        Return:
            [FitSample object] The best sample.
        """

        heights = [(name, i) for i, name in enumerate(self.names) if name.startswith('height_')]
        values = self.linearValues(sample.position)
        heights.sort(key=lambda height: values[height[0]], reverse=True)

        # Entries which do not change the simulation would end anywhere if every small gain was taken
        self.min_gain = SCAN_GAIN

        for name, i in heights:

            self.message = "Trying other values of {:s}".format(name)

            # Cover the whole range with both of its limits
            n_heights = int(np.ceil((self.range_max[i] - self.range_min[i])/SCAN_STEP)) + 1

            positions = []
            for value in np.linspace(0.0, 1.0, max(n_heights, 2)):
                position = sample.position.copy()
                position[i] = value
                positions.append(position)

            best = bestSample(self.simulate(positions))
            if best.log_likelihood > sample.log_likelihood + SCAN_GAIN:
                sample = best
                self.best = best

        self.min_gain = 0.0

        return sample



    def coverObservations(self, sample):
        """ Search for values with which the simulation covers all points, as the likelihood does not tell in
            which direction they are.

        Arguments:
            sample: [FitSample object] The start values.

        Return:
            [FitSample object] The first sample which covers all points. None if there is none.
        """

        def _uncovered(sample):
            uncovered = sample.comparison['uncovered']
            if uncovered is None:
                return np.inf
            return uncovered['above'] + uncovered['below'] + uncovered['after']


        self.message = "Searching for a simulation which covers all points"

        for _ in range(COVER_ITERATIONS):

            positions = []
            for step in COVER_STEPS:
                for sign in (1, -1):
                    positions += self.shiftedPositions(sample, np.full(len(self.names), sign*step))

            samples = self.simulate(positions)
            best = bestSample(samples)
            if np.isfinite(best.log_likelihood):
                return best

            # Go on from the longest simulation
            longest = min([sample] + samples, key=_uncovered)
            if longest is sample:
                return None
            sample = longest

        return None



    def changeKill(self, lowered, sample):
        """ Change h_kill and v_kill, and simulate the start values and a sample again.

        Arguments:
            lowered: [dict] Settings which are lower than in the given problem, see QuickFitResult.
            sample: [FitSample object] A simulated sample.

        Return:
            [FitSample object] The sample with the new settings.
        """

        previous = (self.problem, self.lowered, self.samples, self.start, self.best)

        # Change copies, as the given problem belongs to the user
        self.problem = self.given_problem
        self.lowered = lowered
        if lowered:
            self.problem = self.given_problem.lowerKill(lowered)

        # Keep the last best values if the fit ends during these simulations
        self.samples = {}
        try:
            self.simulate([self.start_position])

            return self.simulate([sample.position])[0]

        except Exception:
            self.problem, self.lowered, self.samples, self.start, self.best = previous
            raise



    def adjustKill(self, sample):
        """ Lower h_kill and v_kill if they end the simulation above or close to the last point, as the mass
            and the speed would otherwise be changed until it is long enough. They are set back to the given
            values if these are low enough for the sample.

        Arguments:
            sample: [FitSample object] A simulated sample.

        Return:
            [FitSample object] The sample, which is simulated again if the settings were changed.
        """

        # The simulation gets longer with every change, so the other setting can be too high then
        for _ in range(MAX_KILL_CHANGES):

            if sample.comparison['ht_last'] is None:
                break

            lowered = lowerKillSettings(self.given_problem, self.problem, sample.comparison)
            if lowered == self.lowered:
                break
            sample = self.changeKill(lowered, sample)

        return sample



    def simulateStart(self):
        """ Simulate the start values, with a lower h_kill and v_kill if the given ones are too high.

        Return:
            [FitSample object] The sample. It cannot be compared with the observations if the simulation does
                not cover all points.
        """

        sample = self.adjustKill(self.simulate([self.start_position])[0])

        # Do not let the settings end the longer simulations for which is searched
        if not np.isfinite(sample.log_likelihood):
            sample = self.changeKill(lowerKillSettings(self.given_problem, self.problem, None), sample)

        return sample



    def fit(self):
        """ Fit the parameters. The best values are kept in the best sample.

        Return:
            [bool] True if there was a simulation which could be compared with all points.
        """

        self.message = "Simulating the manual fit"
        sample = self.simulateStart()

        if not np.isfinite(sample.log_likelihood):
            sample = self.coverObservations(sample)
            if sample is None:
                return False

        # Get close to the best values, so that the heights are compared with about the right mass and speed
        self.message = "Fitting all parameters"
        sample = self.fitLeastSquares(sample, derivative_steps=DERIVATIVE_STEPS[:1], min_gain=COARSE_GAIN)

        for i in range(MAX_SCANS):

            sample_scan = self.scanHeights(sample)
            if (i > 0) and (sample_scan is sample):
                break

            self.message = "Fitting all parameters"
            sample = self.fitLeastSquares(sample_scan)

        # The height and the speed at the last point can be different than in the manual fit
        for _ in range(MAX_KILL_FITS):

            settings = self.problem.obs
            sample = self.adjustKill(self.best)

            # The given settings do not change the best values if they are low enough
            if (self.problem.obs.h_kill >= settings.h_kill) and (self.problem.obs.v_kill >= settings.v_kill):
                break
            self.fitLeastSquares(sample)

        return True



def bestSample(samples):
    """ Take the most likely sample.

    Arguments:
        samples: [list of FitSample objects] Samples.

    Return:
        [FitSample object] The first one of the most likely samples.
    """

    return max(samples, key=lambda sample: sample.log_likelihood)



def lowerKillSettings(given_problem, problem, comparison):
    """ Find out if h_kill and v_kill have to be lowered, as they end the simulation above or close to the
        last point.

    Arguments:
        given_problem: [FitProblem object] The problem with the settings of the manual fit.
        problem: [FitProblem object] The problem with the settings of the simulation.
        comparison: [dict] Comparison of the simulation with the observations, see compareWithObservations.
            None to lower both settings.

    Return:
        [dict] Given and lower values of h_kill (m) and v_kill (m/s), only of the ones which are too high.
    """

    h_kill, v_kill = given_problem.obs.h_kill, given_problem.obs.v_kill
    lowest = lowestHeight(given_problem.obs)

    # The simulation can be further down than the meteor at the time of the last point
    ht_last, vel_last = lowest, 0.0
    if comparison is not None:
        ht_last, vel_last = min(lowest, comparison['ht_last']), comparison['vel_last']

    # Go on lowering h_kill if the simulation has also ended because of the lower one
    h_kill_lower = problem.obs.h_kill
    if (h_kill_lower == h_kill) or (ht_last - h_kill_lower < H_KILL_DISTANCE):
        h_kill_lower = max(ht_last - LOWER_H_KILL, 1.0)

    lowered = {}
    if (h_kill_lower < h_kill) and ((comparison is None) or (ht_last - h_kill < H_KILL_DISTANCE)):
        lowered['h_kill'] = (h_kill, h_kill_lower)

    if (V_KILL_MAX < v_kill) and (vel_last < V_KILL_RATIO*v_kill):
        lowered['v_kill'] = (v_kill, float(V_KILL_MAX))

    return lowered



def loweredSettings(lowered):
    """ Describe which settings were lowered.

    Arguments:
        lowered: [dict] See QuickFitResult.

    Return:
        [str] Description, e.g. "the speed at which the simulation ends (v_kill) from 3.0 to 1.0 km/s".
    """

    labels = {'h_kill': ("height", "km"), 'v_kill': ("speed", "km/s")}

    return " and ".join(["the {:s} at which the simulation ends ({:s}) from {:.1f} to {:.1f} {:s}".format( \
        labels[name][0], name, value/1000, value_lower/1000, labels[name][1]) \
        for name, (value, value_lower) in lowered.items()])



def loweredNote(name, lowered):
    """ Say that settings were lowered.

    Arguments:
        name: [str] What has lowered them, i.e. fit or run.
        lowered: [dict] See QuickFitResult.

    Return:
        [str] The note.
    """

    return "The {:s} has lowered {:s}, as it would end above the last point or close to it.".format(name, \
        loweredSettings(lowered))



def startProblem(comparison):
    """ Describe why the start values cannot be compared with the observations.

    Arguments:
        comparison: [dict] Comparison of the start values, see compareWithObservations.

    Return:
        [str] Description.
    """

    uncovered = comparison['uncovered']
    if uncovered is None:
        return "It could not be simulated, as some of its values are not allowed or it took too long."

    if uncovered['rises']:
        return "Its simulation rises again from a height of {:.2f} km, and the points after that cannot be " \
            "fitted.".format(uncovered['ht_end']/1000)

    if uncovered['above'] > 0:
        return "Its simulation starts at a height of {:.2f} km, which is {:.2f} km below the highest " \
            "point.".format(uncovered['ht_beg']/1000, uncovered['above']/1000)

    description = "Its simulation ends at a height of {:.2f} km".format(uncovered['ht_end']/1000)
    if uncovered['below'] > 0:
        return description + ", which is {:.2f} km above the lowest point.".format(uncovered['below']/1000)

    return description + ", before the time of the last point of the lag."



def unusualLightCurves(problem, luminosity_sim):
    """ Find the stations whose magnitudes do not follow the simulation, e.g. as they were not measured.

    Arguments:
        problem: [FitProblem object] The problem.
        luminosity_sim: [ndarray] Simulated luminosity at the points of the light curve (W).

    Return:
        [list of str] Names of the stations.
    """

    stations = []
    for station in np.unique(problem.obs.stations_lum):

        # Skip the points without any simulated light
        chosen = (problem.obs.stations_lum == station) & (luminosity_sim > 0)
        if np.count_nonzero(chosen) < 2:
            continue

        mag, mag_sim = [-2.5*np.log10(luminosity[chosen]) for luminosity in (problem.obs.luminosity, \
            luminosity_sim)]

        flat = (np.ptp(mag_sim) > FLAT_RANGE) and (np.ptp(mag) < FLAT_RATIO*np.ptp(mag_sim))
        if flat or (RMSD(mag - mag_sim) > FAR_LIGHT_CURVE):
            stations.append(str(station))

    return stations



def dataProblem(problem, comparison):
    """ Describe if the observations are much further from the simulation than their own scatter.

    Arguments:
        problem: [FitProblem object] The problem.
        comparison: [dict] Comparison of the best values, see compareWithObservations.

    Return:
        [str] Description, empty if there is no problem.
    """

    description = ""

    if comparison['luminosity_sim'] is not None:
        stations = unusualLightCurves(problem, comparison['luminosity_sim'])
        if stations:
            description += " The light curves of these stations do not follow the simulation: {:s}. If " \
                "their magnitudes were not measured, the result is wrong. Leave them out, or fit only the " \
                "lag.".format(", ".join(stations))

    if comparison['noise'].get('noise_lag', 0.0) > noiseLimits(problem).get('noise_lag', (0.0, np.inf))[1]:
        description += " The lag is far from the simulation, compared with the scatter of its points."

    return description



def quickFit(problem, pool=None, callback=None, stop_event=None, max_sims=MAX_SIMS):
    """ Improve the start values of a problem by maximizing the likelihood. The noise of the observations is
        fitted to the residuals of every simulation. The result is never worse than the start values, but it
        has no uncertainties, and it can be a local maximum.

    Arguments:
        problem: [FitProblem object] The problem.

    Keyword arguments:
        pool: [ProcessPoolExecutor object] Processes in which the simulations are run, see makeFitPool. None
            by default, which runs them one after another in this process. This only works in the main thread,
            as the simulations are ended by a signal if they take too long.
        callback: [function] Function called after every simulation with a QuickFitResult object with the best
            values so far. None by default. It is called in the thread of the fit.
        stop_event: [Event object] The fit ends with the best values so far when this event is set. None by
            default.
        max_sims: [int] Largest number of simulations. MAX_SIMS by default.

    Return:
        [QuickFitResult object] The best values.
    """

    if (pool is None) and hasattr(signal, 'SIGALRM') \
        and (threading.current_thread() is not threading.main_thread()):

        raise RuntimeError("A pool is needed to run the fit outside of the main thread, see makeFitPool")

    run = QuickFitRun(problem, pool=pool, callback=callback, stop_event=stop_event, max_sims=max_sims)

    status = 'finished'
    try:
        if not run.fit():
            status = 'no start'

    except FitStopped as e:
        status = e.status

    except (BrokenProcessPool, CancelledError):
        status = 'pool failed'

    # Describe the result
    if run.n_sims == 0:
        message = "The fit ended before the manual fit was simulated."

    elif not np.isfinite(run.best.log_likelihood):
        message = "The manual fit cannot be compared with all points, and no values were found with which " \
            "it can. " + startProblem(run.start.comparison)

    elif not np.isfinite(run.start.log_likelihood):
        message = "Values were found with which the simulation covers all points, which the manual fit " \
            "does not. " + startProblem(run.start.comparison)

    elif run.best.log_likelihood <= run.start.log_likelihood + CONVERGED_GAIN:
        message = "No better values than the ones of the manual fit were found."

    else:
        gain = run.best.log_likelihood - run.start.log_likelihood
        message = "The log-likelihood has improved by {:.1f}.".format(gain)

        # Every parameter can improve the likelihood a bit by following the noise
        if gain < len(run.names):
            message += " This is not much for {:d} fitted parameters, so the points hardly support the " \
                "change.".format(len(run.names))

    if run.lowered:
        message += " {:s}".format(loweredNote("fit", run.lowered))
        if not run.result(status).improved:
            message += " Change this also in the manual fit."

    message += dataProblem(problem, run.best.comparison)

    message += {'max_sims': " The fit has not converged after {:d} simulations.".format(run.n_sims), \
        'stopped': " The fit was stopped before it has converged.", \
        'pool failed': " The fit ended early, as a process of the simulations has ended unexpectedly. " \
            "There may not be enough memory for all of them."}.get(status, "")

    return run.result(status, message=message)



def startFitProcess():
    """ Prepare a new process for the simulations of the quick fit. """

    # Let only the main process react to Ctrl+C
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Leave out what is printed in every simulation
    warnings.simplefilter('ignore', RuntimeWarning)
    sys.stdout = open(os.devnull, 'w')

    def _endWithMainProcess():
        multiprocessing.parent_process().join()
        os._exit(1)


    # End together with the main process, also if it crashes or is killed
    threading.Thread(target=_endWithMainProcess, daemon=True).start()



def makeFitPool(n_processes):
    """ Make the processes for the simulations of the quick fit. They can be used for several fits, and are
        ended with the shutdown function of the pool.

    Arguments:
        n_processes: [int] Number of processes.

    Return:
        [ProcessPoolExecutor object] The pool.
    """

    # Start new processes on all systems, as a copy of a process with a window can hang
    return ProcessPoolExecutor(max_workers=n_processes, mp_context=multiprocessing.get_context('spawn'), \
        initializer=startFitProcess)



def endFitPool(pool):
    """ End the processes of a pool at once, without waiting for the simulations which are still running. The
        fit which uses the pool has to be stopped first.

    Arguments:
        pool: [ProcessPoolExecutor object] The pool, see makeFitPool.
    """

    # Take the processes and the thread of the pool before the shutdown, which forgets them
    processes, call_queue = list((pool._processes or {}).values()), pool._call_queue
    manager_thread = pool._executor_manager_thread

    pool.shutdown(wait=False, cancel_futures=True)

    for process in processes:
        process.terminate()
    for process in processes:
        process.join()

    # End the thread which sends the simulations if it still waits for the ended processes, but do not close
    #   the pipe at the same time as newer versions of Python, which do it themselves
    if manager_thread is not None:
        manager_thread.join(0.5)

        if manager_thread.is_alive():
            try:
                call_queue._reader.close()
            except OSError:
                pass



def loadManualFit(traj_pickle, metsim_json, ecsv_files=None, met_file=None, lc_file=None, refit_atm=False):
    """ Load a fit saved by the MetSim GUI and the points it is compared with, in the same way as the GUI.

    Arguments:
        traj_pickle: [str] Path to the pickle file of the trajectory.
        metsim_json: [str] Path to the JSON file of the fit.

    Keyword arguments:
        ecsv_files: [list of str] Paths to ECSV files with additional observations. None by default.
        met_file: [str] Path to a METAL or mirfit .met file with additional observations. None by default.
        lc_file: [str] Path to a CSV file with the light curve. None by default.
        refit_atm: [bool] Refit the atmosphere density polynomial of a file saved without atm_density_model.
            False by default.

    Return:
        (const, traj, lum_points, lag_points):
            - const: [Constants object] Constants of the fit, relative to the ground.
            - traj: [Trajectory object] The trajectory.
            - lum_points: [list] VisiblePoints objects with the light curve of every station.
            - lag_points: [list] VisiblePoints objects with the lengths of every station.
    """

    traj = loadPickle(*os.path.split(os.path.abspath(traj_pickle)))

    const, const_json = loadManualFitFile(metsim_json)
    loadedConstantsRelativeToGround(const, const_json, traj)
    setEventAtmosphere(const, traj, keep_polynomial=(not refit_atm))

    # Remove the error of the magnitudes found by the nested sampling, as the GUI does not use it
    vars(const).pop('mag_offset', None)

    # Turn off the fragmentation without entries, as the GUI does
    if not const.fragmentation_entries:
        const.fragmentation_on = False

    # Load the points
    ecsv_obs, met_obs, lc_data = None, None, None
    if ecsv_files:
        ecsv_obs = ECSVObservations(loadECSVs(ecsv_files), traj)
    if met_file:
        met_obs = MetObservations(loadMet(*os.path.split(os.path.abspath(met_file))), traj)
    if lc_file:
        lc_data = LightCurveContainer(*os.path.split(os.path.abspath(lc_file)))

    return const, traj, visibleLightCurves(traj, ecsv_obs=ecsv_obs, met_obs=met_obs, lc_data=lc_data), \
        visibleLengths(traj, ecsv_obs=ecsv_obs, met_obs=met_obs)



def parseFrameRates(texts, points_list):
    """ Read the frame rates of the stations.

    Arguments:
        texts: [list of str] Frame rates as STATION:FPS.
        points_list: [list] VisiblePoints objects of all stations.

    Return:
        [dict] Frames per second by the key() of the points. All files of a station have the same rate.
    """

    frame_rates = {}
    for text in texts:

        station_id, _, fps = text.rpartition(':')
        keys = [points.key() for points in points_list if points.station_id == station_id]
        if not keys:
            raise ValueError("There is no station '{:s}' for the frame rate {:s}, choose from: {:s}".format( \
                station_id, text, ", ".join(sorted(set([points.station_id for points in points_list])))))

        try:
            frame_rates.update({key: float(fps) for key in keys})
        except ValueError:
            raise ValueError("The frame rate {:s} has to be given as STATION:FPS".format(text))

    return frame_rates



def frameRatesTable(problem):
    """ Describe over which times the simulated light is averaged.

    Arguments:
        problem: [FitProblem object] The problem.

    Return:
        [str] Frame rates of all stations with a light curve.
    """

    names = sorted(problem.obs.fps_stations_lum)
    rates = ["{:s} {:.4g}".format(name, problem.obs.fps_stations_lum[name]) for name in names]

    return "Frames per second of the light curves: " + (", ".join(rates) or "none")



def parameterLimits(const):
    """ Take the limits between which the parameters of a manual fit are fitted if no other ranges are
        chosen.

    Arguments:
        const: [Constants object] Constants of the manual fit relative to the ground, with their v_rotation.

    Return:
        [dict] Value of the manual fit and the lowest and the highest value of every parameter which can be
            fitted, by its name. The limits are None if a range has to be chosen, as the value is zero.
    """

    # Number the fragmentation entries in the same way as for the fit
    const = copyConstants(const)
    const.fragmentation_entries = sortedFragmentationEntries(const.fragmentation_entries)
    entries = dict(zip(fragmentationEntryNames(const.fragmentation_entries), const.fragmentation_entries))

    # The speed and the zenith angle are fitted in the inertial frame
    const_inertial = constantsToInertial(copy.copy(const))

    limits = {}
    for full_name, value_range in parameterRanges(const).items():

        name, entry_suffix = splitFragmentationName(full_name)
        value = getattr(entries[entry_suffix[1:]] if entry_suffix else const, name)

        if value_range[0] == 'norm':

            limits[full_name] = [value]
            for sign in (-1, 1):
                const_limit = copy.copy(const_inertial)
                setattr(const_limit, name, getattr(const_inertial, name) \
                    + sign*NORMAL_PRIOR_LIMIT*value_range[1])
                constantsRelativeToGround(const_limit, getattr(const, 'v_rotation', 0.0))
                limits[full_name].append(getattr(const_limit, name))

        else:
            limits[full_name] = [value] + list((priorRange(value, value_range) or (None, None))[:2])

    return {name: tuple(values) for name, values in limits.items()}



def valuesRelativeToGround(problem, values, const):
    """ Convert the speed and the zenith angle of a fit from the inertial frame.

    Arguments:
        problem: [FitProblem object] The problem.
        values: [dict] Values of the parameters, e.g. the ones of the result.
        const: [Constants object] Constants of the manual fit.

    Return:
        [dict] The values, with the speed and the zenith angle relative to the ground as in the GUI.
    """

    const_ground = problem.fittedConstants(values, const)

    return {name: getattr(const_ground, name) if name in ('v_init', 'zenith_angle') else value \
        for name, value in values.items()}



def fitTable(problem, result, const):
    """ Make a table of the parameters and the residuals before and after the fit.

    Arguments:
        problem: [FitProblem object] The problem.
        result: [QuickFitResult object] Result of the fit.
        const: [Constants object] Constants of the manual fit.

    Return:
        [str] The table. The speed and the zenith angle are relative to the ground, as in the GUI.
    """

    # Take the start values, the best values and the limits of the parameters
    columns = [{name: problem.start_values[name] for name in result.limits}, \
        {name: result.values[name] for name in result.limits}]
    columns += [{name: limits[i] for name, limits in result.limits.items()} for i in (0, 1)]

    columns = [valuesRelativeToGround(problem, column, const) for column in columns]

    row = "{:<28s} {:>12s} {:>12s} {:>12s} {:>12s}  {:s}"
    lines = [row.format("Parameter", "Before", "After", "Lowest", "Highest", "").rstrip()]
    for name in result.limits:

        note = "at the limit" if name in result.at_limit else ""
        values = ["{:.6g}".format(column[name]) for column in columns]
        lines.append(row.format(name, *(values + [note])).rstrip())

    lines.append("")
    for name, start, best in (("RMS of the light curve (mag)", result.start_rms_mag, result.rms_mag), \
        ("RMS of the lag (m)", result.start_rms_lag, result.rms_lag)):

        values = ["-" if value is None else "{:.4g}".format(value) for value in (start, best)]
        lines.append(row.format(name, *(values + ["", "", ""])).rstrip())

    lines.append(row.format("Log-likelihood", "{:.1f}".format(result.start_log_likelihood), \
        "{:.1f}".format(result.log_likelihood), "", "", "").rstrip())

    return "\n".join(lines)



def newFilePath(dir_path, metsim_json):
    """ Find a name for the file of the improved fit which is not used yet.

    Arguments:
        dir_path: [str] Path to the output folder.
        metsim_json: [str] Path to the file of the manual fit.

    Return:
        [str] Path to the new file, e.g. NAME_quick.json, and NAME_quick_2.json if this one exists.
    """

    name = os.path.join(dir_path, os.path.splitext(os.path.basename(metsim_json))[0] + "_quick")

    file_path = name + ".json"
    number = 2
    while os.path.exists(file_path):
        file_path = "{:s}_{:d}.json".format(name, number)
        number += 1

    return file_path



class ProgressPrinter(object):
    def __init__(self):
        """ Print the progress of a quick fit, but not after every simulation. """

        self.time_printed = time.time()



    def __call__(self, result):
        """ Print the progress if the last message was some time ago.

        Arguments:
            result: [QuickFitResult object] Result so far.
        """

        if time.time() - self.time_printed < PROGRESS_TIME:
            return

        self.time_printed = time.time()
        print("{:5d} simulations, log-likelihood {:.1f}. {:s}".format(result.n_sims, result.log_likelihood, \
            result.message))



if __name__ == "__main__":

    import argparse

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Improve a manual fit saved by the MetSim GUI by " \
        "fitting some of its parameters to the light curve and the lag. The best values are found in " \
        "seconds to a few minutes, but without uncertainties. The fit is stopped with Ctrl+C, which keeps " \
        "the best values so far.")

    arg_parser.add_argument('traj_pickle', metavar='TRAJ_PICKLE', type=str, \
        help="Path to the .pickle file with the trajectory solution.")

    arg_parser.add_argument('--metsim_json', metavar='METSIM_JSON', type=str, required=True, \
        help="Path to a JSON file saved by the MetSim GUI. It is not changed.")

    arg_parser.add_argument('--fit_params', metavar='FIT_PARAMS', type=str, default=None, \
        help="Parameters to fit, separated by commas, e.g. m_init,v_init,height_EF0. The name of a " \
        "fragmentation entry, e.g. EF0, takes all its parameters. The other parameters are fixed to the " \
        "manual fit. The usual parameters are fitted by default.")

    arg_parser.add_argument('--output_dir', metavar='OUTPUT_DIR', type=str, default="", \
        help="Where to store the improved fit. If empty, store it in the folder of the manual fit.")

    arg_parser.add_argument('--fit_data', metavar='FIT_DATA', type=str, default=None, \
        help="Data to fit, separated by commas: lum (light curve) and lag. Both by default.")

    arg_parser.add_argument('--rel_noise', action="store_true", \
        help="Fit also a noise relative to the luminosity, so that the faint part of a fireball is fitted " \
        "as well as the bright one. This is done by default if the light curve covers more than {:.0f} " \
        "magnitudes.".format(REL_NOISE_MAG_RANGE))

    arg_parser.add_argument('--lc', metavar='LIGHT_CURVE', type=str, default="", \
        help="Path to a CSV file with the light curve, in the format of the MetSim GUI. It is used in " \
        "place of the light curve in the pickle file.")

    arg_parser.add_argument('--ecsv', metavar='ECSV_FILES', type=str, nargs='+', \
        help="Load additional observations from a list of ECSV files.")

    arg_parser.add_argument('--met', metavar='MET_FILE', type=str, default="", \
        help="Load additional observations from a METAL or mirfit .met file.")

    arg_parser.add_argument('--fps', metavar='STATION:FPS', type=str, nargs='+', default=[], \
        help="Frames per second of the stations over which the simulated light is averaged, e.g. " \
        "XX0001:30. They have to be given if the meteor was not measured on every frame, as they are " \
        "computed from the times of the points otherwise.")

    arg_parser.add_argument('--height_window', metavar=('LOWEST', 'HIGHEST'), type=float, nargs=2, \
        help="Fit only the points between these two heights (km). All points are fitted by default.")

    arg_parser.add_argument('--pick_pos', metavar='PICK_POSITION_REAL', type=float, default=0.5, \
        help="Position in the frame at which the meteor was picked, from 0 for the leading edge to 1 for " \
        "the trailing edge. 0.5 by default.")

    arg_parser.add_argument('--notimeoffset', dest='fit_lag_time_offset', action="store_false", \
        help="Fix the simulation to the time of the first lag point, instead of fitting the time at " \
        "which it passes the height of that point to the lengths of every simulation.")

    arg_parser.add_argument('--max_sims', metavar='MAX_SIMS', type=int, default=MAX_SIMS, \
        help="Largest number of simulations, {:d} by default.".format(MAX_SIMS))

    arg_parser.add_argument('--cores', metavar='CORES', type=int, default=None, \
        help="Number of cores to use. By default all available ones, up to {:d}, as there are rarely more " \
        "simulations at the same time.".format(MAX_CORES))

    arg_parser.add_argument('--refitatm', action="store_true", \
        help="Refit the atmosphere density polynomial of a legacy constants file, saved without " \
        "atm_density_model, from the MSIS model instead of using the saved polynomial.")

    # Add the atmosphere model options
    addAtmosphereArguments(arg_parser)

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    # Apply the atmosphere model options
    setAtmosphere(cml_args)

    #########################

    if not (0 <= cml_args.pick_pos <= 1):
        arg_parser.error("--pick_pos has to be between 0 and 1.")

    height_window = None
    if cml_args.height_window is not None:
        height_window = [1000*height for height in cml_args.height_window]

    if cml_args.max_sims < 1:
        arg_parser.error("--max_sims has to be at least 1.")

    if (cml_args.cores is not None) and (cml_args.cores < 1):
        arg_parser.error("--cores has to be at least 1.")

    try:

        # Load the manual fit
        const, traj, lum_points, lag_points = loadManualFit(cml_args.traj_pickle, cml_args.metsim_json, \
            ecsv_files=cml_args.ecsv, met_file=cml_args.met, lc_file=cml_args.lc, \
            refit_atm=cml_args.refitatm)

        if not cml_args.fit_lag_time_offset:
            const.fit_lag_time_offset = False

        # Make the problem
        problem = makeFitProblem(const, lum_points, lag_points, traj.rbeg_ele, \
            fit_params=(None if cml_args.fit_params is None else \
                [name.strip() for name in cml_args.fit_params.split(',')]), \
            fit_data=(None if cml_args.fit_data is None else parseFitData(cml_args.fit_data)), \
            rel_noise=(cml_args.rel_noise or None), height_window=height_window, \
            pick_position=cml_args.pick_pos, \
            frame_rates=parseFrameRates(cml_args.fps, lum_points + lag_points), \
            file_name=cml_args.traj_pickle)

    except (OSError, ValueError) as e:
        sys.exit(str(e))

    # Stop the fit with Ctrl+C
    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda signum, frame: stop_event.set())

    # Simulate in several processes
    n_cores = cml_args.cores or min(multiprocessing.cpu_count(), MAX_CORES)
    pool = makeFitPool(n_cores) if n_cores > 1 else None

    print("\nFitting {:s} (number of processes: {:d})...".format(", ".join([name for name in \
        problem.flags_dict if name not in NOISE_PARAMETERS]), n_cores))
    if 'lum' in problem.obs.fit_data:
        print(frameRatesTable(problem))

    time_start = time.time()
    result = quickFit(problem, pool=pool, callback=ProgressPrinter(), stop_event=stop_event, \
        max_sims=cml_args.max_sims)

    if pool is not None:
        pool.shutdown()

    print("\n{:s} {:d} simulations in {:.1f} s.\n".format(result.message, result.n_sims, \
        time.time() - time_start))
    print(fitTable(problem, result, const))

    # Save the constants after the simulation, as the GUI does
    if result.improved:

        const_fit = result.problem.fittedConstants(result.values, const)
        runSimulation(const_fit)

        output_dir = cml_args.output_dir or os.path.dirname(os.path.abspath(cml_args.metsim_json))
        mkdirP(output_dir)
        json_path = newFilePath(output_dir, cml_args.metsim_json)
        saveConstants(const_fit, *os.path.split(json_path))

        print("\nThe improved fit was saved to:\n{:s}\nIt can be opened in the MetSim GUI with the option " \
            "--load.".format(json_path))

    else:
        print("\nNo file was saved.")
