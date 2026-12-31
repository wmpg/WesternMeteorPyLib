""" Nested sampling of the MetSim parameters with nautilus, the default sampler, which finds the regions of
    high likelihood with neural networks and needs fewer simulations than dynesty.

Lange (2023), MNRAS 525, 3181, https://nautilus-sampler.readthedocs.io
"""

from __future__ import print_function, division, absolute_import

import json
import os
import shutil
import signal
import tempfile
import threading
import time

import numpy as np

# The checkpoints need h5py, which is not installed with nautilus
try:
    import h5py
    import nautilus
    NAUTILUS_FOUND = True
except ImportError:
    NAUTILUS_FOUND = False

from wmpl.Dynesty.FitProgress import N_EFFECTIVE, hasMissedSolutions
from wmpl.Dynesty.Likelihood import logLikelihoodDynesty
from wmpl.Dynesty.Priors import priorDynesty
from wmpl.Dynesty.Results import RestoredDynestyResults, priorVolumeFromWeights
from wmpl.Utils.OSTools import temporaryPath


# Message if nautilus is needed but not installed
NAUTILUS_MISSING = "Nautilus not found, install it with 'pip install nautilus-sampler h5py' or use dynesty " \
    "with '--sampler dynesty'"

# End of the name of the nautilus checkpoint files, which have to be HDF5 files
NAUTILUS_SUFFIX = '_nautilus.h5'

# End of the name of the copy of a checkpoint, and the time after which it is made again (s)
CHECKPOINT_COPY_SUFFIX = '.copy'
CHECKPOINT_COPY_INTERVAL = 600.0

# Number of live points
N_LIVE = 2000

# Smallest improvement of the neural networks for which their training goes on. The default of nautilus is 0,
#   which takes several times longer and gives only slightly smaller regions
NETWORK_TOLERANCE = 1e-4

# Number of simulations which every process runs before nautilus takes the results, and the smallest number of
#   all processes together, which is the default of nautilus
SIMULATIONS_PER_PROCESS = 25
MIN_BATCH_SIZE = 100

# Time between the reports of the progress of a run (s)
PROGRESS_INTERVAL = 5.0

# Range of the parameters with a normal prior in standard deviations, the same as in priorDynesty
NORMAL_PRIOR_RANGE = 8.0

# Flag of the normal priors in the record of a run whose samples were made with priorNautilus. An older
#   version of the code, which would read these samples wrongly, takes it as another prior and refuses the run
UNIFORM_SAMPLES_FLAG = 'sampled uniformly'



class RunStopped(Exception):
    """ The run was stopped before it has finished, and can be resumed from its checkpoint. """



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



def priorsRecordPath(run_file):
    """ Compute the path of the file with the priors of a run.

    Arguments:
        run_file: [str] Path to the checkpoint file of the sampler.

    Return:
        [str] Path to the file with the priors.
    """

    return run_file + '.priors.json'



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



def sameValues(value1, value2):
    """ Check if two priors are the same. The numbers computed from the observations can have different last
        digits on another computer.

    Arguments:
        value1: [list, str, float or None] Prior, or a part of it.
        value2: [list, str, float or None] Prior, or a part of it.

    Return:
        [bool] True if the priors are the same, where NaN is equal to NaN.
    """

    if isinstance(value1, (list, tuple)) and isinstance(value2, (list, tuple)):
        return (len(value1) == len(value2)) and all([sameValues(*values) for values in zip(value1, value2)])

    if isinstance(value1, float) and isinstance(value2, float):
        return bool(np.isclose(value1, value2, rtol=1e-6, atol=0, equal_nan=True))

    return value1 == value2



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

    # Leave out how the priors were sampled, as it does not change them
    for _, _, flags in run_priors['sampled']:
        if UNIFORM_SAMPLES_FLAG in flags:
            flags.remove(UNIFORM_SAMPLES_FLAG)

    priors = describePriors(bounds, flags_dict, fixed_values)

    # Find the parameters which are different
    different = []
    run_sampled = {name: [bound, flags] for name, bound, flags in run_priors['sampled']}
    sampled = {name: [bound, flags] for name, bound, flags in priors['sampled']}
    for run_values, values in ((run_sampled, sampled), (run_priors['fixed'], priors['fixed'])):
        for var_name in sorted(set(run_values) | set(values)):
            if (var_name not in run_values) or (var_name not in values) \
                or (not sameValues(run_values[var_name], values[var_name])):

                different.append(var_name)

    if different:
        raise ValueError("{:s} was made with other priors for {:s}".format(nautilus_file, \
            ", ".join(different)))

    if [name for name, _, _ in run_priors['sampled']] != list(flags_dict):
        raise ValueError("{:s} was made with the parameters in another order".format( \
            nautilus_file))



def priorNautilus(cube, bounds, flags_dict):
    """ Transform the unit cube to the parameters. It is the same as priorDynesty, but the parameters with a
        normal prior are uniform over the whole range, and logNormalPriors has to be added to the likelihood.

    Nautilus encloses the samples in ellipsoids. If two parameters depend on each other linearly, the samples
    are on a straight line in the unit cube only if both are uniform there. With a normal prior the line is
    bent, and nautilus could cut off a part of it.

    Arguments:
        cube: [ndarray] Samples in the unit cube.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        params: [ndarray] Values of the parameters.
    """

    params = priorDynesty(cube, bounds, flags_dict)

    for i, (sigma, mean) in enumerate(bounds):
        if 'norm' in flags_dict[list(flags_dict)[i]]:
            params[i] = mean + sigma*NORMAL_PRIOR_RANGE*(2*cube[i] - 1)

    return params



def logNormalPriors(params, bounds, flags_dict):
    """ Compute the logarithm of the normal priors relative to the uniform ones of priorNautilus.

    Arguments:
        params: [ndarray] Values of the parameters, for one or more samples in rows.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [float or ndarray] Logarithm of the ratio of the priors for every sample.
    """

    params = np.asarray(params)
    log_ratio = np.zeros(params.shape[:-1])

    for i, (sigma, mean) in enumerate(bounds):
        if 'norm' in flags_dict[list(flags_dict)[i]]:
            log_ratio = log_ratio - 0.5*((params[..., i] - mean)/sigma)**2 \
                + np.log(2*NORMAL_PRIOR_RANGE/np.sqrt(2*np.pi))

    return log_ratio



def logLikelihoodNautilus(params, bounds, obs_metsim_obj, flags_dict, fix_var):
    """ Compute the log likelihood of the samples made with priorNautilus.

    Arguments:
        params: [ndarray] Values of the parameters.
        bounds: [list] Bounds of the sampled parameters.
        obs_metsim_obj: [object] Observations.
        flags_dict: [dict] Flags of the sampled parameters.
        fix_var: [dict] Values of the fixed parameters.

    Return:
        [float] Log likelihood with the normal priors.
    """

    return logLikelihoodDynesty(params, obs_metsim_obj, flags_dict, fix_var) \
        + float(logNormalPriors(params, bounds, flags_dict))



def replaceFile(file_path, writeFunc):
    """ Write a file through a temporary file in the same folder, so that the last one is kept if there is an
        error.

    Arguments:
        file_path: [str] Path to the file.
        writeFunc: [function] Function which writes the file to the path which it is called with.
    """

    temp_file = temporaryPath(file_path)
    try:
        writeFunc(temp_file)
        os.replace(temp_file, file_path)

    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)



def protectCheckpoint(sampler, nautilus_file):
    """ Let a sampler keep its last checkpoint until a new one is complete, and copy the checkpoint before it
        is changed. A write which fails, e.g. on a full disk, leaves a file which cannot be read. The samples
        are not changed.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.
        nautilus_file: [str] Path to its checkpoint file, which is closed between the writes.
    """

    write, writeShell = sampler.write, sampler.write_shell_update
    time_copied = -np.inf


    def _writeAll(file_path, overwrite=False):
        replaceFile(nautilus_file, lambda temp_file: write(temp_file, overwrite=True))


    def _writeShell(file_path, shell):

        nonlocal time_copied
        if time.time() - time_copied > CHECKPOINT_COPY_INTERVAL:
            time_copied = time.time()

            # Go on without a new copy if there is no space for it
            try:
                replaceFile(nautilus_file + CHECKPOINT_COPY_SUFFIX, \
                    lambda temp_file: shutil.copyfile(nautilus_file, temp_file))
            except OSError as e:
                print("NOTE: The checkpoint could not be copied: {}".format(e))

        writeShell(file_path, shell)


    sampler.write, sampler.write_shell_update = _writeAll, _writeShell



def noteMissedSolutions(sampler):
    """ Let a sampler print a note when it seems that the search has missed good solutions. The samples are
        not changed.

    Arguments:
        sampler: [nautilus.Sampler] The sampler.
    """

    addSamples = sampler.add_samples
    noted = False


    def _addSamples(shell, verbose=False):

        nonlocal noted
        n_update = addSamples(shell, verbose=verbose)

        if (not noted) and hasMissedSolutions(sampler):
            noted = True
            print("\nNOTE: There are only {:.0f} effective samples after {:d} simulations. The search has " \
                "probably missed good solutions, and the run may take very long. Stop it, and start a new " \
                "one with more live points, e.g. -new --nlive {:d}".format(sampler.n_eff, sampler.n_like, \
                2*sampler.n_live))

        return n_update


    sampler.add_samples = _addSamples



def simulationBatchSize(pool, n_live):
    """ Compute how many simulations are run before nautilus takes the results. All processes wait while the
        results are saved and new samples are drawn, so every process needs several simulations.

    Arguments:
        pool: [int or object] Number of processes, or an MPI pool. None for one process.
        n_live: [int] Number of live points.

    Return:
        [int] Number of simulations, a multiple of the number of processes. It is not larger than the number
            of live points if there are fewer processes than that, as the regions are updated after so many
            simulations.
    """

    n_processes = pool if isinstance(pool, int) else getattr(pool, 'size', 1)
    n_processes = max(n_processes, 1)

    # Round the smallest number up, so that no process is without work at the end of a batch
    per_process = max(SIMULATIONS_PER_PROCESS, int(np.ceil(MIN_BATCH_SIZE/n_processes)))

    return n_processes*max(min(per_process, n_live//n_processes), 1)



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
        n_live: [int] Number of live points of a new run. None by default, which uses 2000.
        seed: [int] Seed of the random numbers. None by default.

    Return:
        (sampler, uniform_normal_priors):
            - sampler: [nautilus.Sampler] The sampler.
            - uniform_normal_priors: [bool] True if the normal priors are in the likelihood, see
                priorNautilus. Only the first runs with nautilus do not have them there.
    """

    if not NAUTILUS_FOUND:
        raise ImportError(NAUTILUS_MISSING)

    if len(flags_dict) < 2:
        raise ValueError("Nautilus needs at least 2 sampled parameters, use dynesty with '--sampler dynesty'")

    if os.path.isfile(nautilus_file):
        checkPriorsOfTheRun(nautilus_file, bounds, flags_dict, fixed_values)

        # Keep the number of live points of the run and the way it treats the normal priors
        with open(priorsRecordPath(nautilus_file)) as f:
            run_record = json.load(f)

        run_n_live = run_record.get('n_live', n_live or N_LIVE)
        uniform_normal_priors = any([UNIFORM_SAMPLES_FLAG in flags for _, _, flags in run_record['sampled']])

        if (n_live is not None) and (n_live != run_n_live):
            print("NOTE: The run is continued with its {:d} live points, not {:d}".format(run_n_live, n_live))

        n_live = run_n_live

        if (not uniform_normal_priors) and any(['norm' in flags for flags in flags_dict.values()]):
            print("NOTE: The run was started with an older version, which can give too narrow ranges if " \
                "the data do not limit the parameters with a normal prior, e.g. without the lag. " \
                "Repeat such a run with -new.")

    else:
        n_live = n_live or N_LIVE
        uniform_normal_priors = True

        # Save the priors, and mark the normal ones which are sampled uniformly
        run_record = dict(describePriors(bounds, flags_dict, fixed_values), n_live=n_live)
        for _, _, flags in run_record['sampled']:
            if 'norm' in flags:
                flags.append(UNIFORM_SAMPLES_FLAG)

        with open(priorsRecordPath(nautilus_file), 'w') as f:
            json.dump(run_record, f, indent=4)

    likelihood_kwargs = {'obs_metsim_obj': obs_data, 'flags_dict': flags_dict, 'fix_var': fixed_values}

    if uniform_normal_priors:
        prior, log_likelihood = priorNautilus, logLikelihoodNautilus
        likelihood_kwargs['bounds'] = bounds
    else:
        prior, log_likelihood = priorDynesty, logLikelihoodDynesty

    sampler = nautilus.Sampler(prior, log_likelihood, n_dim=len(flags_dict), \
        prior_kwargs={'bounds': bounds, 'flags_dict': flags_dict}, likelihood_kwargs=likelihood_kwargs, \
        pool=pool, seed=seed, filepath=nautilus_file, resume=True, n_live=n_live, \
        n_batch=simulationBatchSize(pool, n_live), neural_network_kwargs={'tol': NETWORK_TOLERANCE})

    return sampler, uniform_normal_priors



def loadNautilusSampler(nautilus_file, *args, **kwargs):
    """ Make the nautilus sampler with makeNautilusSampler. If the checkpoint cannot be read, it is replaced
        with its last copy. It is kept if something else went wrong, e.g. if there is no memory for the
        processes.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.
        *args, **kwargs: Other arguments of makeNautilusSampler.

    Return:
        (sampler, uniform_normal_priors): See makeNautilusSampler.
    """

    copy_file = nautilus_file + CHECKPOINT_COPY_SUFFIX
    try:
        return makeNautilusSampler(nautilus_file, *args, **kwargs)

    # Keep the checkpoint if another process has locked it
    except BlockingIOError:
        raise

    except (OSError, KeyError, RuntimeError) as e:
        if not (os.path.isfile(nautilus_file) and os.path.isfile(copy_file)):
            raise

        # Read the checkpoint alone, without starting the processes
        try:
            makeNautilusSampler(nautilus_file, *args)
        except (OSError, KeyError, RuntimeError):
            pass
        else:
            raise

        print("NOTE: {:s} cannot be read, so the run goes on from its copy of {:s}. {:s}: {}".format( \
            nautilus_file, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(copy_file))), \
            type(e).__name__, e))

    replaceFile(nautilus_file, lambda temp_file: shutil.copyfile(copy_file, temp_file))

    return makeNautilusSampler(nautilus_file, *args, **kwargs)



def runNautilus(nautilus_file, obs_data, bounds, flags_dict, fixed_values, n_core=1, pool_MPI=None, \
    n_live=None, seed=None, verbose=True, reportProgress=None):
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
        n_live: [int] Number of live points of a new run. None by default, which uses 2000.
        seed: [int] Seed of the random numbers. None by default.
        verbose: [bool] Print the progress. True by default.
        reportProgress: [function] Function called with the sampler every PROGRESS_INTERVAL, and at the end
            of the run. The run ends with the exception RunStopped if it returns False before. None by
            default.

    Return:
        [RestoredDynestyResults] Results in the format of dynesty.
    """

    # Let the processes of the simulations ignore Ctrl-C, as the run could wait forever for the ended ones
    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread:
        signal_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        sampler, uniform_normal_priors = loadNautilusSampler(nautilus_file, obs_data, bounds, flags_dict, \
            fixed_values, pool=(n_core if pool_MPI is None else pool_MPI), n_live=n_live, seed=seed)

    finally:
        if is_main_thread:
            signal.signal(signal.SIGINT, signal_handler or signal.default_int_handler)

    protectCheckpoint(sampler, nautilus_file)
    noteMissedSolutions(sampler)

    # Draw new samples in the final regions, as the ones which were used to find the regions are biased
    run_options = {'n_eff': N_EFFECTIVE, 'discard_exploration': True}

    try:
        if reportProgress is None:
            sampler.run(verbose=verbose, **run_options)

        else:
            if verbose:
                sampler.print_status(header=True)

            # Interrupt the run for the reports, which nautilus does after it has saved the checkpoint
            while not sampler.run(timeout=PROGRESS_INTERVAL, **run_options):

                if verbose:
                    sampler.print_status('Running', end='\r')

                if not reportProgress(sampler):
                    raise RunStopped("The run was stopped, and can be resumed")

            if verbose:
                sampler.print_status('Finished')

            reportProgress(sampler)

    # Stop the processes started by nautilus, without waiting for simulations which were interrupted
    finally:
        if (pool_MPI is None) and (sampler.pool_l is not None):
            sampler.pool_l.pool.terminate()
            sampler.pool_l.pool.join()

    results = nautilusToResults(sampler, bounds, flags_dict, uniform_normal_priors)

    # The checkpoint of a finished run is not changed any more, so its copy is not needed
    if os.path.isfile(nautilus_file + CHECKPOINT_COPY_SUFFIX):
        try:
            os.remove(nautilus_file + CHECKPOINT_COPY_SUFFIX)
        except OSError as e:
            print("NOTE: The copy of the checkpoint could not be deleted: {}".format(e))

    return results



def nautilusToResults(sampler, bounds, flags_dict, uniform_normal_priors):
    """ Convert the results of nautilus to the format of dynesty, which is used in all plots.

    Arguments:
        sampler: [nautilus.Sampler] Sampler with the samples.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        uniform_normal_priors: [bool] True if the normal priors are in the likelihood of the sampler.

    Return:
        [RestoredDynestyResults] Results in the format of dynesty, sorted by the likelihood.
    """

    # Use the samples of the search until there are new ones in all regions, as the first new samples are only
    #   from the regions of low likelihood
    if sampler.explored and np.any(sampler.shell_n == 0):
        sampler.discard_exploration = False

    samples, log_weights, log_likelihoods = sampler.posterior()

    # Take the normal priors out of the likelihood
    if uniform_normal_priors:
        log_likelihoods = log_likelihoods - logNormalPriors(samples, bounds, flags_dict)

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

    if (not sampler.explored) or (n_eff < N_EFFECTIVE):
        summary += "NOTE: The run is not finished, the results are preliminary\n"

    return RestoredDynestyResults(samples=np.array(samples, dtype=float), logl=log_likelihoods, logwt=logwt, \
        logz=logz, logzerr=np.full(len(logz), logz_err), niter=len(samples), ncall=n_calls, \
        eff=100*n_eff/max(n_calls, 1), _summary_text=summary, \
        _extra={'logvol': priorVolumeFromWeights(log_likelihoods, logwt), 'sampler': 'nautilus', \
            'n_eff': n_eff})



def restoreNautilusResults(nautilus_file, bounds, flags_dict, fixed_values):
    """ Load the results of a nautilus run without running simulations. A copy of the checkpoint is read, as
        the run would stop if it cannot write to the checkpoint because another process reads it. The last
        copy made by the run is used if the checkpoint cannot be read.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.

    Return:
        [RestoredDynestyResults] Results in the format of dynesty.
    """

    if not os.path.isfile(nautilus_file):
        raise FileNotFoundError("{:s} not found".format(nautilus_file))

    # Read the checkpoint again if it was being written, and take the last copy after that
    source_files = 3*[nautilus_file]
    if os.path.isfile(nautilus_file + CHECKPOINT_COPY_SUFFIX):
        source_files.append(nautilus_file + CHECKPOINT_COPY_SUFFIX)

    for i, source_file in enumerate(source_files):

        if source_file != nautilus_file:
            print("NOTE: {:s} cannot be read, so its last copy is used".format(nautilus_file))

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = os.path.join(temp_dir, os.path.basename(nautilus_file))
            shutil.copy(source_file, temp_file)
            if os.path.isfile(priorsRecordPath(nautilus_file)):
                shutil.copy(priorsRecordPath(nautilus_file), temp_dir)

            try:
                sampler, uniform_normal_priors = makeNautilusSampler(temp_file, None, bounds, flags_dict, \
                    fixed_values)

                return nautilusToResults(sampler, bounds, flags_dict, uniform_normal_priors)

            except (OSError, KeyError, RuntimeError):
                if i == len(source_files) - 1:
                    raise

        time.sleep(1)
