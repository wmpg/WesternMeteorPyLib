""" Nested sampling of the MetSim parameters with nautilus, the default sampler, which finds the regions of
    high likelihood with neural networks and needs fewer simulations than dynesty.

Lange (2023), MNRAS 525, 3181, https://nautilus-sampler.readthedocs.io
"""

from __future__ import print_function, division, absolute_import

import json
import os

import numpy as np

try:
    import nautilus
    NAUTILUS_FOUND = True
except ImportError:
    NAUTILUS_FOUND = False

from wmpl.Dynesty.Likelihood import logLikelihoodDynesty
from wmpl.Dynesty.Priors import priorDynesty
from wmpl.Dynesty.Results import RestoredDynestyResults, priorVolumeFromWeights


# Message if nautilus is needed but not installed
NAUTILUS_MISSING = "Nautilus not found, install it with 'pip install nautilus-sampler h5py' or use dynesty " \
    "with '--sampler dynesty'"

# End of the name of the nautilus checkpoint files, which have to be HDF5 files
NAUTILUS_SUFFIX = '_nautilus.h5'

# Timeout of a simulation in seconds
SIMULATION_TIMEOUT = 20



def nautilusFilePath(dynesty_file):
    """ Compute the path of the nautilus checkpoint which belongs to the same event as a dynesty checkpoint.

    Arguments:
        dynesty_file: [str] Path to the dynesty checkpoint file.

    Return:
        [str] Path to the nautilus checkpoint file.
    """

    return os.path.splitext(dynesty_file)[0] + NAUTILUS_SUFFIX



def isNautilusFile(file_path):
    """ Check if a checkpoint was made by nautilus.

    Arguments:
        file_path: [str] Path to the checkpoint file.

    Return:
        [bool] True for a nautilus checkpoint, False for a dynesty checkpoint.
    """

    return file_path.endswith(NAUTILUS_SUFFIX)



def priorsRecordPath(nautilus_file):
    """ Compute the path of the file with the priors of a nautilus run.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.

    Return:
        [str] Path to the file with the priors.
    """

    return nautilus_file + '.priors.json'



def describePriors(bounds, flags_dict, fixed_values):
    """ Write the priors in a form which can be compared to the ones of another run.

    Arguments:
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Return:
        [dict] The sampled and the fixed parameters.
    """

    def _plainValue(value):
        return value if (value is None) or isinstance(value, (str, bool)) else float(value)


    return {
        'sampled': [[var_name, [float(value) for value in bound], list(flags_dict[var_name])] \
            for var_name, bound in zip(flags_dict, bounds)],
        'fixed': {var_name: _plainValue(value) for var_name, value in sorted(fixed_values.items())}
    }



def checkPriorsOfTheRun(nautilus_file, bounds, flags_dict, fixed_values):
    """ Check that an existing run was made with the given priors. The checkpoint has the samples in the unit
        cube, so other priors would give wrong parameters without an error.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.
    """

    record_file = priorsRecordPath(nautilus_file)
    if not os.path.isfile(record_file):
        raise ValueError("The priors of {:s} are not known, {:s} is missing".format(nautilus_file, \
            record_file))

    with open(record_file) as f:
        run_priors = json.load(f)

    priors = describePriors(bounds, flags_dict, fixed_values)

    # Find the parameters which are different, where a fixed NaN is equal to a NaN
    different = []
    run_sampled = {name: [bound, flags] for name, bound, flags in run_priors['sampled']}
    sampled = {name: [bound, flags] for name, bound, flags in priors['sampled']}
    for run_values, values in ((run_sampled, sampled), (run_priors['fixed'], priors['fixed'])):
        for var_name in sorted(set(run_values) | set(values)):
            if repr(run_values.get(var_name)) != repr(values.get(var_name)):
                different.append(var_name)

    if different:
        raise ValueError("{:s} was made with other priors for {:s}".format(nautilus_file, \
            ", ".join(different)))

    if [name for name, _, _ in run_priors['sampled']] != list(flags_dict):
        raise ValueError("{:s} was made with the parameters in another order".format( \
            nautilus_file))



def makeNautilusSampler(nautilus_file, obs_data, bounds, flags_dict, fixed_values, pool=None, n_live=None, \
    seed=None):
    """ Make the nautilus sampler, which continues the run if the checkpoint exists.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.
        obs_data: [object] Observations.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Keyword arguments:
        pool: [int or object] Number of processes, or an MPI pool. None by default, which uses one process.
        n_live: [int] Number of live points. None by default, which uses the 2000 of nautilus.
        seed: [int] Seed of the random numbers. None by default.

    Return:
        [nautilus.Sampler] The sampler.
    """

    if not NAUTILUS_FOUND:
        raise ImportError(NAUTILUS_MISSING)

    if os.path.isfile(nautilus_file):
        checkPriorsOfTheRun(nautilus_file, bounds, flags_dict, fixed_values)
    else:
        with open(priorsRecordPath(nautilus_file), 'w') as f:
            json.dump(describePriors(bounds, flags_dict, fixed_values), f, indent=4)

    options = {} if n_live is None else {'n_live': n_live}

    return nautilus.Sampler(priorDynesty, logLikelihoodDynesty, n_dim=len(flags_dict), \
        prior_kwargs={'bounds': bounds, 'flags_dict': flags_dict}, \
        likelihood_kwargs={'obs_metsim_obj': obs_data, 'flags_dict': flags_dict, 'fix_var': fixed_values, \
            'timeout': SIMULATION_TIMEOUT}, \
        pool=pool, seed=seed, filepath=nautilus_file, resume=True, **options)



def runNautilus(nautilus_file, obs_data, bounds, flags_dict, fixed_values, n_core=1, pool_MPI=None, \
    n_live=None, seed=None, verbose=True):
    """ Run nautilus, or continue the run if the checkpoint exists.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.
        obs_data: [object] Observations.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Keyword arguments:
        n_core: [int] Number of processes. 1 by default.
        pool_MPI: [object] MPI pool. None by default.
        n_live: [int] Number of live points. None by default, which uses the 2000 of nautilus.
        seed: [int] Seed of the random numbers. None by default.
        verbose: [bool] Print the progress. True by default.

    Return:
        [RestoredDynestyResults] Results in the format of dynesty.
    """

    sampler = makeNautilusSampler(nautilus_file, obs_data, bounds, flags_dict, fixed_values, \
        pool=(n_core if pool_MPI is None else pool_MPI), n_live=n_live, seed=seed)

    # Draw new samples in the final regions, as the ones which were used to find the regions are biased
    try:
        sampler.run(discard_exploration=True, verbose=verbose)

    # Close the processes started by nautilus
    finally:
        if (pool_MPI is None) and (sampler.pool_l is not None):
            sampler.pool_l.pool.close()
            sampler.pool_l.pool.join()

    return nautilusToResults(sampler)



def nautilusToResults(sampler):
    """ Convert the results of nautilus to the format of dynesty, which is used in all plots.

    Arguments:
        sampler: [nautilus.Sampler] Sampler with the samples.

    Return:
        [RestoredDynestyResults] Results in the format of dynesty, sorted by the likelihood.
    """

    samples, log_weights, log_likelihoods = sampler.posterior()

    # Take the samples with a weight, in the order of the likelihood
    valid = np.isfinite(log_likelihoods) & np.isfinite(log_weights)
    order = np.argsort(log_likelihoods[valid], kind='stable')
    samples = samples[valid][order]
    log_weights = log_weights[valid][order]
    log_likelihoods = log_likelihoods[valid][order]

    # Normalize the weights so that they add up to the evidence
    log_evidence = float(sampler.log_z)
    logwt = log_weights - np.logaddexp.reduce(log_weights) + log_evidence
    logz = np.logaddexp.accumulate(logwt)

    # Estimate the error of the evidence from the number of effective samples
    n_eff = float(sampler.n_eff)
    logz_err = 1.0/np.sqrt(n_eff) if n_eff > 0 else np.nan
    n_calls = int(sampler.n_like)

    summary = "Summary (nautilus)\n=======\nniter: {:d}\nncall: {:d}\neff(%): {:.3f}\nn_eff: {:.0f}\n" \
        "logz: {:.3f} +/- {:.3f}\n".format(len(samples), n_calls, 100*n_eff/max(n_calls, 1), n_eff, \
        log_evidence, logz_err)

    return RestoredDynestyResults(samples=np.array(samples, dtype=float), logl=log_likelihoods, logwt=logwt, \
        logz=logz, logzerr=np.full(len(logz), logz_err), niter=len(samples), ncall=n_calls, \
        eff=100*n_eff/max(n_calls, 1), _summary_text=summary, \
        _extra={'logvol': priorVolumeFromWeights(log_likelihoods, logwt), 'sampler': 'nautilus', \
            'n_eff': n_eff})



def restoreNautilusResults(nautilus_file, bounds, flags_dict, fixed_values):
    """ Load the results of a nautilus run without running simulations.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Return:
        [RestoredDynestyResults] Results in the format of dynesty.
    """

    return nautilusToResults(makeNautilusSampler(nautilus_file, None, bounds, flags_dict, fixed_values))
