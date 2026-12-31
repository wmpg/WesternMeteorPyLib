""" Progress of a nautilus run: how much is left of it, and how its parameters converge. The samples of the
    sampler are only read, so a run is the same with and without it.
"""

from __future__ import print_function, division, absolute_import

import json
import os
import time

import numpy as np
from scipy.special import gammaincinv, logsumexp

from wmpl.Utils.Math import weightedQuantiles
from wmpl.Utils.OSTools import jsonValues, writeFileAtomic


# Number of effective samples at which a run is finished
N_EFFECTIVE = 10000

# File in the folder of a run with the ranges of its parameters at different times
HISTORY_FILE = 'run_history.json'

# Quantiles of the ranges, which are the median and the limits of the 68% and the 95% range
HISTORY_QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)

# Shortest time between two updates of the progress (s), and the largest part of the time of the run which
#   they can take
UPDATE_INTERVAL = 10.0
MAX_UPDATE_COST = 0.003

# Number of records at which every second one is removed
MAX_RECORDS = 160

# Smallest number of effective samples from which ranges are computed, and the relative weight from which on a
#   sample is used for them
MIN_EFFECTIVE = 50
MIN_WEIGHT = 1e-6

# Part of the probability in the live points at which nautilus ends the search
SEARCH_END = 0.01

# Quantiles of the likelihoods of the live points from which it is computed how far they are from the best
#   solution, and the part of the probability in them up to which this part is used instead
DEPTH_QUANTILES = (0.16, 0.84)
MAX_KNOWN_FRACTION = 0.9

# Smallest logarithm of the decrease of the volume from which on the end of the search is estimated
MIN_SHRINKAGE = 2.0

# Shortest time for which the number of simulations per second is computed (s)
MIN_RATE_TIME = 20.0

# Largest finished part of a run which has not ended
MAX_PROGRESS = 0.99

# Lowest and highest number of simulations of the search for one live point, as a constant and a part for
#   every parameter, and of the final sampling for one effective sample, measured on about 280 runs
SEARCH_SIMS = ((6.0, 2.5), (10.0, 7.0))
FINAL_SIMS = (1.2, 2.5)

# Number of parameters above which the final sampling can need many more simulations, up to these for one
#   effective sample and every further parameter
MANY_PARAMETERS = 8
MANY_PARAMETERS_SIMS = 3.0

# Lowest and highest time per simulation relative to one which runs alone, and the time which the sampler
#   needs for every simulation (s)
SIM_TIME_FACTORS = (1.0, 2.0)
SAMPLER_TIMES = (0.001, 0.005)

# Lowest, usual and highest ratio of the simulations which are left to their estimate, during the search and
#   in the final sampling, measured on the same runs
SEARCH_FACTORS = (0.7, 1.2, 1.8)
FINAL_FACTORS = (0.75, 1.0, 1.35)

# The same number of simulations for one effective sample while the efficiency of the final sampling is not
#   known yet
SAMPLING_SIMS = (0.7, 1.3, 2.5)

# How many times more simulations than the highest usual number the final sampling needs for one effective
#   sample if the search has missed good solutions
MISSED_FACTOR = 5.0



def highestFinalSims(n_dim):
    """ Give the highest usual number of simulations of the final sampling for one effective sample.

    Arguments:
        n_dim: [int] Number of the sampled parameters, with the noise.

    Return:
        [float] Number of simulations.
    """

    return FINAL_SIMS[1] + MANY_PARAMETERS_SIMS*max(n_dim - MANY_PARAMETERS, 0)



def expectedRunTime(n_dim, n_live, n_processes, sim_time):
    """ Estimate how long a run will take before it is started. It is only a rough estimate, as it depends on
        how well the observations limit the parameters.

    Arguments:
        n_dim: [int] Number of the sampled parameters, with the noise.
        n_live: [int] Number of live points.
        n_processes: [int] Number of simulations at the same time.
        sim_time: [float] Time of one simulation (s).

    Return:
        (low, high): [tuple of float] Shortest and longest time (s).
    """

    final_sims = (FINAL_SIMS[0], highestFinalSims(n_dim))

    return tuple([(n_live*(constant + slope*n_dim) + N_EFFECTIVE*n_final)*(factor*sim_time/n_processes \
        + sampler_time) for (constant, slope), n_final, factor, sampler_time in zip(SEARCH_SIMS, final_sims, \
        SIM_TIME_FACTORS, SAMPLER_TIMES)])



def hasMissedSolutions(sampler):
    """ Check if the search has probably missed good solutions, which happens with too few live points. The
        final sampling then finds them by chance far from the others, and as there are only a few samples
        there, each of them counts more than many others. So the effective number of samples falls again and
        again, and the run may never end.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.

    Return:
        [bool] True if the final sampling already took more simulations than the search, and has much fewer
            effective samples than usual.
    """

    if not sampler.explored:
        return False

    n_search = np.sum(sampler.shell_end_exp)
    n_final = sampler.n_like - n_search

    return bool((n_final > n_search) \
        and (n_final > MISSED_FACTOR*highestFinalSims(sampler.n_dim)*sampler.n_eff))



def currentSamples(sampler):
    """ Take the samples which nautilus uses now, which are only the new ones after the search.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.

    Return:
        (points, log_likelihoods, log_volumes): [tuple of ndarray] Samples in the unit cube, and the
            logarithms of their likelihoods and of the volume which every sample stands for.
    """

    starts = np.zeros(len(sampler.points), dtype=int)
    if sampler.explored and sampler.discard_exploration:
        starts = sampler.shell_end_exp

    points = np.concatenate([points[start:] for points, start in zip(sampler.points, starts)])
    log_likelihoods = np.concatenate([values[start:] for values, start in zip(sampler.log_l, starts)])
    log_volumes = np.repeat(sampler.shell_log_v - np.log(np.maximum(sampler.shell_n, 1)), sampler.shell_n)

    return points, log_likelihoods, log_volumes



def searchSimsLeft(sampler, f_live):
    """ Estimate how many simulations the search still needs. The live points are taken as samples from a
        normal distribution, whose likelihoods tell how much smaller their volume has to become until the
        search ends. The number of simulations is proportional to the logarithm of the volume.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.
        f_live: [float] Part of the probability in the live points.

    Return:
        [float] Number of simulations. None if it cannot be estimated yet.
    """

    if sampler.n_like <= sampler.n_live:
        return None

    _, log_likelihoods, log_volumes = currentSamples(sampler)
    live = np.argsort(log_likelihoods)[-sampler.n_live:]
    shrinkage = -logsumexp(log_volumes[live])

    # Wait until the simulations which fail are left out
    low, high = np.quantile(log_likelihoods[live], DEPTH_QUANTILES)
    if (shrinkage < MIN_SHRINKAGE) or (not np.isfinite(low)):
        return None

    # In a normal distribution the likelihood falls from its peak with the volume to the power of 2/n
    half_dim = sampler.n_dim/2
    if f_live > MAX_KNOWN_FRACTION:
        volumes = 1 - np.array(DEPTH_QUANTILES)
        depth = (high - low)/(volumes[0]**(1/half_dim) - volumes[1]**(1/half_dim))
    else:
        depth = gammaincinv(half_dim, f_live)

    shrinkage_left = max(half_dim*np.log(depth/gammaincinv(half_dim, SEARCH_END)), 0.0)

    return shrinkage_left*(sampler.n_like - sampler.n_live)/shrinkage



def simsLeft(sampler, f_live, n_eff_needed):
    """ Estimate how many simulations a run still needs.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.
        f_live: [float] Part of the probability in the live points, None after the search.
        n_eff_needed: [int] Effective number of samples at which the run is finished.

    Return:
        [list of float] Lowest, usual and highest number of simulations. None if they cannot be estimated yet.
    """

    # The efficiency of the final sampling is known when there are new samples in all regions, as nautilus
    #   comes to the ones with most solutions at last
    if sampler.explored and np.all(sampler.shell_n > 0):
        n_sims = max(n_eff_needed - sampler.n_eff, 0.0)/sampler.eta
        return [factor*n_sims for factor in FINAL_FACTORS]

    # Count the final samples which were already taken
    search_left, n_done = 0.0, np.sum(sampler.shell_n)
    if not sampler.explored:
        search_left, n_done = searchSimsLeft(sampler, f_live), 0
        if search_left is None:
            return None

    n_extra = max(sampler.n_dim - MANY_PARAMETERS, 0)
    final_sims = SAMPLING_SIMS[:2] + (SAMPLING_SIMS[2] + MANY_PARAMETERS_SIMS*n_extra, )

    return [factor*search_left + max(n_sims*n_eff_needed - n_done, 0.0) for factor, n_sims in \
        zip(SEARCH_FACTORS, final_sims)]



def logNormalPriorsOfPoints(points, bounds, flags_dict):
    """ Compute the logarithm of the normal priors, which nautilus has in the likelihood.

    Arguments:
        points: [ndarray] Samples in the unit cube, in rows.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [ndarray] Logarithm of the priors for every sample. They are 0 if no parameter has a normal prior.
    """

    # Import it here, as it imports nautilus, which the GUI does not need
    from wmpl.Dynesty.Nautilus import logNormalPriors, priorNautilus

    normal = [i for i, flags in enumerate(flags_dict.values()) if 'norm' in flags]
    if not normal:
        return np.zeros(len(points))

    normal_bounds, normal_flags = [bounds[i] for i in normal], {i: ['norm'] for i in normal}
    params = priorNautilus(points[:, normal].T, normal_bounds, normal_flags)

    return logNormalPriors(params.T, normal_bounds, normal_flags)



def currentRanges(sampler, bounds, flags_dict):
    """ Compute the ranges of the parameters from the samples so far. During the search, all live points count
        as much as their prior, as better solutions can still be found anywhere between them. So the ranges
        begin at the ones of the priors, and become the ones of the result.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [dict] Linear values of HISTORY_QUANTILES by the names of the parameters. None if there are not enough
            samples.
    """

    # Import it here, as it imports nautilus, which the GUI does not need
    from wmpl.Dynesty.Nautilus import priorNautilus

    points, log_likelihoods, log_volumes = currentSamples(sampler)
    valid = np.isfinite(log_likelihoods) & np.isfinite(log_volumes)
    if not np.any(valid):
        return None

    points = points[valid]
    log_priors = logNormalPriorsOfPoints(points, bounds, flags_dict)

    # Limit the likelihood to the lowest one of the live points, without the normal priors
    log_likelihoods = log_likelihoods[valid] - log_priors
    if (not sampler.explored) and (len(log_likelihoods) >= sampler.n_live):
        log_likelihoods = np.minimum(log_likelihoods, np.partition(log_likelihoods, -sampler.n_live)[ \
            -sampler.n_live])
    elif not sampler.explored:
        log_likelihoods = np.zeros(len(log_likelihoods))

    log_weights = log_likelihoods + log_priors + log_volumes[valid]
    weights = np.exp(log_weights - np.max(log_weights))
    if np.sum(weights)**2/np.sum(weights**2) < MIN_EFFECTIVE:
        return None

    # Leave out the samples which do not count, and transform only the quantiles, as this keeps their order
    used = weights > MIN_WEIGHT
    points, weights = points[used], weights[used]
    cubes = np.transpose([weightedQuantiles(points[:, i], weights, HISTORY_QUANTILES) \
        for i in range(points.shape[1])])

    return dict(zip(flags_dict, np.transpose([linearParameters(priorNautilus(cube, bounds, flags_dict), \
        flags_dict) for cube in cubes]).tolist()))



def priorRanges(bounds, flags_dict):
    """ Compute the ranges of the parameters before the first simulation.

    Arguments:
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [dict] Linear values of HISTORY_QUANTILES by the names of the parameters.
    """

    # Import it here, as it needs packages for which the GUI does not wait
    from wmpl.Dynesty.Priors import priorDynesty

    return dict(zip(flags_dict, np.transpose([linearParameters(priorDynesty(np.full(len(bounds), quantile), \
        bounds, flags_dict), flags_dict) for quantile in HISTORY_QUANTILES]).tolist()))



def linearParameters(params, flags_dict):
    """ Compute the linear values of the parameters of a sample.

    Arguments:
        params: [ndarray] The values which are sampled.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [list of float] The values, in the order of the parameters.
    """

    return [float(10**value if 'log' in flags else value) for value, flags in \
        zip(params, flags_dict.values())]



def bestParameters(sampler, bounds, flags_dict):
    """ Find the best solution so far, with the highest likelihood without the normal priors as in the result
        of a run. It can be a little better than the one of the result, which has no samples of the search.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [dict] Linear values by the names of the parameters.
    """

    # Import it here, as it imports nautilus, which the GUI does not need
    from wmpl.Dynesty.Nautilus import priorNautilus

    points = np.concatenate(sampler.points)
    log_likelihoods = np.concatenate(sampler.log_l) - logNormalPriorsOfPoints(points, bounds, flags_dict)
    cube = points[np.argmax(log_likelihoods)]

    return dict(zip(flags_dict, linearParameters(priorNautilus(cube, bounds, flags_dict), flags_dict)))



def readHistory(run_dir):
    """ Read how the ranges of a run have changed.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Return:
        [list of dict] Records in the order of the time, see RunHistory. Empty if there are none.
    """

    try:
        with open(os.path.join(run_dir, HISTORY_FILE)) as f:
            return json.load(f)['records']

    except (OSError, ValueError, KeyError):
        return []



class RunProgress(object):
    def __init__(self, run_dir, bounds, flags_dict, n_eff_needed, progress=None):
        """ Follow a run: estimate the time to its end, and save the ranges of the parameters in its folder. A
            resumed run goes on with the ranges which were saved before.

        Arguments:
            run_dir: [str] Path to the folder of the run.
            bounds: [list] Bounds of the sampled parameters.
            flags_dict: [dict] Flags of the sampled parameters.
            n_eff_needed: [int] Effective number of samples at which the run is finished.

        Keyword arguments:
            progress: [float] Finished part of a resumed run, from 0 to 1. None by default.
        """

        self.run_dir = run_dir
        self.bounds = bounds
        self.flags_dict = flags_dict
        self.n_eff_needed = n_eff_needed
        self.progress = progress
        self.records = readHistory(run_dir)

        # Time from which on the next update is made
        self.time_next = -np.inf

        # Simulations per second, which are different in the search and in the final sampling, and the phase,
        #   the time and the number of simulations from which on they are counted
        self.sims_rate = None
        self.phase_start = None



    def update(self, sampler, sampling_time, last=False):
        """ Update the estimates and the history, unless the last update was too short ago.

        Arguments:
            sampler: [nautilus.Sampler] The sampler.
            sampling_time: [float] Time for which the run has worked so far (s), with all its parts if it was
                resumed.

        Keyword arguments:
            last: [bool] Update them at any time, as the run ends. False by default.

        Return:
            [dict] Values for the state of the run, which is empty if nothing was updated:
                - f_live: [float] Part of the probability in the live points, None after the search.
                - progress: [float] Finished part of the time of the run, None if it is not known yet.
                - time_left: [list of float] Lowest and highest estimate of the time to the end (s). None if
                    it is not known yet.
        """

        time_start = time.time()
        if ((time_start < self.time_next) and (not last)) or (not sampler.n_like):
            return {}

        f_live = None if sampler.explored else float(sampler.f_live)
        time_left = self.timeLeft(sampler, sampling_time, f_live)
        self.updateHistory(sampler, sampling_time)

        self.time_next = time_start + max(UPDATE_INTERVAL, (time.time() - time_start)/MAX_UPDATE_COST)

        # Do not go back if the estimate has become longer
        if time_left is not None:
            progress = sampling_time/(sampling_time + time_left[1])
            self.progress = min(max(progress, self.progress or 0.0), MAX_PROGRESS)
            time_left = [time_left[0], time_left[2]]

        return {'f_live': f_live, 'progress': self.progress, 'time_left': time_left}



    def timeLeft(self, sampler, sampling_time, f_live):
        """ Estimate the time to the end of the run from the simulations which are left, and from their number
            per second in this phase of the run.

        Arguments:
            sampler: [nautilus.Sampler] The sampler.
            sampling_time: [float] Time for which the run has worked so far (s).
            f_live: [float] Part of the probability in the live points, None after the search.

        Return:
            [list of float] Lowest, usual and highest time (s). None if it is not known yet.
        """

        if (self.phase_start is None) or (self.phase_start[0] != sampler.explored):
            self.phase_start = (sampler.explored, sampling_time, sampler.n_like)

        _, time_start, n_start = self.phase_start
        if (sampling_time - time_start > MIN_RATE_TIME) and (sampler.n_like > n_start):
            self.sims_rate = (sampler.n_like - n_start)/(sampling_time - time_start)

        sims_left = simsLeft(sampler, f_live, self.n_eff_needed)
        if (self.sims_rate is None) or (sims_left is None):
            return None

        return [n_sims/self.sims_rate for n_sims in sims_left]



    def updateHistory(self, sampler, sampling_time):
        """ Add the best solution and the ranges to the history and save it. The last ranges are kept if there
            are not enough new samples yet, which are the ones of the priors at the beginning.

        Arguments:
            sampler: [nautilus.Sampler] The sampler.
            sampling_time: [float] Time for which the run has worked so far (s).
        """

        ranges = currentRanges(sampler, self.bounds, self.flags_dict)
        if ranges is None:
            ranges = self.records[-1]['ranges'] if self.records else priorRanges(self.bounds, self.flags_dict)

        # Replace the last record if it is close to the one before it, so that a long run has few records
        if (len(self.records) > 1) and (self.records[-1]['explored'] == sampler.explored) \
            and (self.records[-1]['time'] - self.records[-2]['time'] < sampling_time/MAX_RECORDS):

            self.records.pop()

        self.records.append({'time': round(float(sampling_time), 1), 'n_sims': int(sampler.n_like), \
            'explored': bool(sampler.explored), 'best': bestParameters(sampler, self.bounds, \
            self.flags_dict), 'ranges': {name: [float("{:.7g}".format(value)) for value in values] \
            for name, values in ranges.items()}})

        if len(self.records) > MAX_RECORDS:
            self.records = self.records[:-1:2] + self.records[-1:]

        # An error does not end the run
        try:
            writeFileAtomic(os.path.join(self.run_dir, HISTORY_FILE), json.dumps(jsonValues({ \
                'quantiles': HISTORY_QUANTILES, 'records': self.records})))

        except OSError as e:
            print("The history of the run could not be saved: {}".format(e))
