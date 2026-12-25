""" Runs of the nested sampling which are started from the fit window of the MetSim GUI. Every run is a
separate process, which goes on when the GUI is closed. All its files are in one folder next to the event,
through which the GUI follows, stops and finds it.
"""

from __future__ import print_function, division, absolute_import

import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

import wmpl
from wmpl.Dynesty.FitPriors import FitPriorsError
from wmpl.Dynesty.FitProblem import checkSameSimulation, loadFitProblem, saveFitProblem
from wmpl.Dynesty.QuickFit import QuickFitResult, QuickFitRun, compareWithObservations, dataProblem, \
    loweredSettings, lowerKillSettings, startProblem, valuesRelativeToGround
from wmpl.MetSim.GUI import saveConstants
from wmpl.MetSim.MetSimErosion import Constants
from wmpl.Utils.OSTools import jsonValues, lockFileProcess, startIndependentProcess, unlockFileProcess, \
    writeFileAtomic


# Modules which are needed for a run by the names of their packages
RUN_PACKAGES = {'nautilus-sampler': 'nautilus', 'h5py': 'h5py', 'dynesty': 'dynesty'}

# Text between the name of the event and the number of the run in the name of the folder
RUN_DIR_LABEL = '_nautilus_'

# Ends of the names of the input files, which begin with the name of the event
PROBLEM_SUFFIX = '_fit_problem.json'
MANUAL_FIT_SUFFIX = '_manual_fit.json'

# Names of the other files with which a run is controlled
STATUS_FILE = 'run_status.json'
OUTPUT_FILE = 'run_output.txt'
COMMAND_FILE = 'command.txt'
LOCK_FILE = 'run.lock'
STOP_FILE = 'run.stop'

# States in which a run has a process
ACTIVE_STATES = ('starting', 'running', 'plotting')

# Longest time until a new process takes the lock of its run (s)
START_TIMEOUT = 120.0

# Time after which a run on another computer has ended if it did not report its state (s)
OTHER_COMPUTER_TIMEOUT = 1800.0

# Distance of the 95% range from a limit of a uniform prior, relative to the width of the prior, below which
#   the data do not limit the parameter there. It is 0.025 for a parameter without any effect
PRIOR_LIMIT_DISTANCE = 0.03



def missingPackages():
    """ Find the optional packages which are needed for a run but not installed, without importing them.

    Return:
        [list of str] Names of the packages.
    """

    return [package for package, module in RUN_PACKAGES.items() if importlib.util.find_spec(module) is None]



def eventName(file_path):
    """ Take the name of the event from the name of its trajectory file.

    Arguments:
        file_path: [str] Path to the file.

    Return:
        [str] Date and time as YYYYMMDD_hhmmss if the name begins with them, otherwise the name of the file
            without the extension and _trajectory.
    """

    name = os.path.splitext(os.path.basename(file_path))[0]
    match = re.match(r"\d{8}_\d{6}", name)

    return match.group(0) if match else re.sub(r"_trajectory$", "", name)



def findRuns(traj_path):
    """ Find all runs of an event.

    Arguments:
        traj_path: [str] Path to the trajectory file of the event.

    Return:
        [dict] Paths to the folders of the runs by their numbers, in increasing order.
    """

    event_dir = os.path.dirname(os.path.abspath(traj_path))
    pattern = re.escape(eventName(traj_path) + RUN_DIR_LABEL) + r"(\d+)$"

    runs = {}
    for name in os.listdir(event_dir):
        match = re.match(pattern, name)
        if match and (problemPath(os.path.join(event_dir, name)) is not None):
            runs[int(match.group(1))] = os.path.join(event_dir, name)

    return dict(sorted(runs.items()))



def problemPath(run_dir):
    """ Find the file with the problem of a run.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Return:
        [str] Path to the file, None if there is none.
    """

    names = [name for name in os.listdir(run_dir) if name.endswith(PROBLEM_SUFFIX)] \
        if os.path.isdir(run_dir) else []

    return os.path.join(run_dir, sorted(names)[0]) if names else None



def runCommand(run_dir, n_processes, n_live):
    """ Make the command which starts or resumes a run.

    Arguments:
        run_dir: [str] Path to the folder of the run.
        n_processes: [int] Number of simulations at the same time.
        n_live: [int] Number of live points. A resumed run keeps its number.

    Return:
        [list of str] The program and its arguments.
    """

    return [sys.executable, '-m', 'wmpl.Dynesty.DynestyMetSim', problemPath(run_dir), '--fit_problem', \
        '--cores', str(n_processes), '--nlive', str(n_live)]



def saveRun(problem, const, sim_results, traj_path, n_processes, n_live):
    """ Check a problem and save the input files of a run in a new folder next to the event.

    Arguments:
        problem: [FitProblem object] The problem.
        const: [Constants object] Constants of the manual fit, relative to the ground.
        sim_results: [SimulationResults object] Simulation of the manual fit in the GUI.
        traj_path: [str] Path to the trajectory file of the event.
        n_processes: [int] Number of simulations at the same time.
        n_live: [int] Number of live points.

    Return:
        run_dir, note: [tuple of str] Path to the folder, and a description of a possible problem of the
            observations, which is empty if there is none. An error with a description is raised if the run
            cannot be started.
    """

    different = checkSameSimulation(problem, sim_results)
    if different:
        raise FitPriorsError("The run was not started, as it does not simulate the same meteor as the GUI. " \
            "These are different: {:s}".format(", ".join(different)))

    # All samples of the run have to be compared with all points
    comparison = compareWithObservations(problem, {})
    if not np.isfinite(comparison['log_likelihood']):
        raise FitPriorsError("The run was not started, as the solution in the GUI cannot be compared with " \
            "all points. {:s} Improve it first with Fit.".format(startProblem(comparison)))

    lowered = lowerKillSettings(problem, problem, comparison)
    if lowered:
        raise FitPriorsError("The run was not started, as the simulation ends close to the last point, so " \
            "solutions which end a bit earlier would be left out. Change {:s} in the GUI and start the run " \
            "again.".format(loweredSettings(lowered)))

    # Make a new folder, also if another window makes one at the same time
    event_dir, event_name = os.path.dirname(os.path.abspath(traj_path)), eventName(traj_path)
    number = max(findRuns(traj_path), default=0) + 1
    while True:
        run_dir = os.path.join(event_dir, "{:s}{:s}{:d}".format(event_name, RUN_DIR_LABEL, number))
        try:
            os.mkdir(run_dir)
            break
        except FileExistsError:
            number += 1

    problem.start_log_likelihood = float(problem.logLikelihood())
    saveFitProblem(problem, os.path.join(run_dir, event_name + PROBLEM_SUFFIX))
    saveConstants(const, run_dir, event_name + MANUAL_FIT_SUFFIX)

    # Check that the run has the same start as the GUI
    if loadFitProblem(problemPath(run_dir)).logLikelihood() != problem.start_log_likelihood:
        shutil.rmtree(run_dir)
        raise FitPriorsError("The run was not started, as the likelihood of the solution in the GUI is " \
            "different after it was saved.")

    # Save the command with which the run can be started without the GUI
    command = runCommand(run_dir, n_processes, n_live)
    command_text = subprocess.list2cmdline(command) if sys.platform == 'win32' else \
        " ".join([shlex.quote(arg) for arg in command])
    with open(os.path.join(run_dir, COMMAND_FILE), 'w') as f:
        f.write("# This command starts the run, resumes it if it was stopped, and makes the plots again if " \
            "it has finished.\n# Use it in the folder {:s}\n{:s}\n".format(packageRoot(), command_text))

    writeStatus(run_dir, {'state': 'stopped', 'fit_params': fittedNames(problem), 'n_live': n_live})

    return run_dir, dataProblem(problem, comparison)



def fittedNames(problem):
    """ Take the names of the parameters which were chosen for the fit.

    Arguments:
        problem: [FitProblem object] The problem.

    Return:
        [list of str] The names, without the noise.
    """

    return QuickFitRun(problem).names



def packageRoot():
    """ Find the folder from which wmpl is imported.

    Return:
        [str] Path to the folder.
    """

    return os.path.dirname(os.path.dirname(os.path.abspath(wmpl.__file__)))



def startRun(run_dir, n_processes, n_live=None):
    """ Start or resume a run as a process which goes on when the GUI is closed.

    Arguments:
        run_dir: [str] Path to the folder of the run.
        n_processes: [int] Number of simulations at the same time.

    Keyword arguments:
        n_live: [int] Number of live points. None by default, which takes the one saved with the run.

    Return:
        [Popen object] The process.
    """

    status = readStatus(run_dir)
    n_live = n_live or status.get('n_live')

    # Forget an earlier stop
    if os.path.exists(os.path.join(run_dir, STOP_FILE)):
        os.remove(os.path.join(run_dir, STOP_FILE))

    writeStatus(run_dir, dict(status, state='starting', message="", n_processes=n_processes))

    # Do not open any window, and write the output at once in the same encoding on all systems
    env = {'MPLBACKEND': 'Agg', 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}

    # Import the same wmpl, which is always found if it is installed
    if os.path.basename(packageRoot()) not in ('site-packages', 'dist-packages'):
        env['PYTHONPATH'] = os.pathsep.join([packageRoot()] \
            + [path for path in [os.environ.get('PYTHONPATH')] if path])

    return startIndependentProcess(runCommand(run_dir, n_processes, n_live), \
        os.path.join(run_dir, OUTPUT_FILE), env=env)



def stopRun(run_dir):
    """ Ask a run to stop, which it does within seconds to a few minutes, after it has saved its checkpoint.
        A file is used and not a signal, which could interrupt the writing of the checkpoint.

    Arguments:
        run_dir: [str] Path to the folder of the run.
    """

    with open(os.path.join(run_dir, STOP_FILE), 'w') as f:
        f.write("The run is stopped by this file\n")



def readStatus(run_dir):
    """ Read the state which was saved last by a run.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Return:
        [dict] The values, see RunStatus. Empty if they cannot be read.
    """

    try:
        with open(os.path.join(run_dir, STATUS_FILE)) as f:
            return json.load(f)

    except (OSError, ValueError):
        return {}



def writeStatus(run_dir, values):
    """ Save the state of a run.

    Arguments:
        run_dir: [str] Path to the folder of the run.
        values: [dict] The values, see RunStatus.
    """

    values = dict(values, host=platform.node(), updated=time.time())

    # Try again if the file is being read, which blocks it on Windows, but never end a run because of this
    for _ in range(5):
        try:
            writeFileAtomic(os.path.join(run_dir, STATUS_FILE), json.dumps(jsonValues(values), indent=1))
            return None

        except OSError as e:
            error = e
            time.sleep(0.2)

    print("The state of the run could not be saved: {}".format(error))



def isRunLocked(run_dir):
    """ Check if a process works on a run. The lock of a process is released when it ends in any way.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Return:
        [bool] True if there is a process.
    """

    lock_path = os.path.join(run_dir, LOCK_FILE)
    if not os.path.isfile(lock_path):
        return False

    free, lock_file = lockFileProcess(lock_path)
    unlockFileProcess(lock_file)

    return not free



def currentStatus(run_dir, process=None):
    """ Find the state in which a run is now.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Keyword arguments:
        process: [Popen object] Process of the run, if it was started by this program. None by default.

    Return:
        [dict] The values saved by the run, see RunStatus. The state is corrected if the process has ended
            without saving it, and 'stopping' says if the run was asked to stop.
    """

    # Check the lock first, as a run saves its last state before it releases the lock
    for _ in range(2):

        ended = (process is not None) and (process.poll() is not None)
        locked = isRunLocked(run_dir)
        status = readStatus(run_dir)
        state = status.get('state', 'unknown')

        # Try again if the run has taken the lock in the meantime
        if locked or (state not in ACTIVE_STATES):
            break

    status['state'] = state
    status['stopping'] = os.path.exists(os.path.join(run_dir, STOP_FILE))

    # The simulations for the plots are only counted in the output
    if state == 'plotting':
        counts = [line for line in lastOutputLines(run_dir) if line.endswith("simulations done")]
        status['message'] = counts[-1] if counts else ""

    if locked or (state not in ACTIVE_STATES):
        return status

    # The lock cannot be seen if the folder is synchronized with another computer
    age = time.time() - status['updated']
    if status['host'] != platform.node():
        if age < OTHER_COMPUTER_TIMEOUT:
            return status

    # The process needs some time until it takes the lock
    elif (state == 'starting') and (not ended) and ((process is not None) or (age < START_TIMEOUT)):
        return status

    if state == 'starting':
        status['state'] = 'failed'
        status['message'] = (lastOutputLines(run_dir) or ["It has not printed anything."])[-1]
    else:
        status['state'] = 'stopped'
        status['message'] = "It ended unexpectedly, e.g. as the computer was turned off."

    return status



def lastOutputLines(run_dir, n_bytes=2000):
    """ Take the last lines printed by a run.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Keyword arguments:
        n_bytes: [int] Length of the end of the output which is read. 2000 by default.

    Return:
        [list of str] The lines which are not empty.
    """

    try:
        with open(os.path.join(run_dir, OUTPUT_FILE), 'rb') as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - n_bytes))
            text = f.read().decode('utf-8', 'replace')

    except OSError:
        return []

    return [line.strip() for line in text.splitlines() if line.strip()]



def describeStatus(status):
    """ Describe the state and the progress of a run.

    Arguments:
        status: [dict] See currentStatus.

    Return:
        [str] Description.
    """

    state = status['state']
    run_time = "{:d}:{:02d} h".format(*divmod(int(status.get('run_time', 0.0)/60), 60))
    n_sims = "{:d} simulations".format(status.get('n_sims', 0))

    progress = ""
    if 'result' in status:
        progress = "The result is complete, and Resume makes the missing plots."
    elif status.get('explored'):
        progress = "The best solutions were found, now they are sampled: {:.0f} of {:.0f} effective " \
            "samples.".format(status['n_eff'], status['n_eff_needed'])
    elif status.get('f_live') is not None:
        progress = "Searching for the best solutions: {:.0f}% of the probability is not explored yet, and " \
            "the search ends at 1%.".format(100*status['f_live'])

    if state == 'starting':
        return "Starting..."

    if state == 'running':
        text = "Stopping, which can take a few minutes" if status['stopping'] else "Running"
        n_processes = "{:d} process{:s}".format(status['n_processes'], \
            "" if status['n_processes'] == 1 else "es")
        return "{:s} ({:s}, {:s}, {:s}). {:s}".format(text, n_processes, run_time, n_sims, progress)

    if state == 'plotting':
        return "Finished ({:s}, {:s}). The plots and the tables are being made, which takes a while. " \
            "{:s}".format(run_time, n_sims, status['message'])

    if state == 'finished':
        return "Finished ({:s}, {:s}). {:s}".format(run_time, n_sims, status.get('message', ""))

    if state == 'stopped':
        if not status.get('n_sims'):
            return "Not running. {:s}".format(status.get('message', ""))
        return "Stopped ({:s}, {:s}). {:s} {:s}".format(run_time, n_sims, status.get('message', ""), progress)

    if state == 'failed':
        return "Failed: {:s} See {:s} in the folder of the run.".format(status.get('message', ""), \
            OUTPUT_FILE)

    return "The state of the run cannot be read."



class RunStatus(object):
    def __init__(self, run_dir, n_processes, n_eff_needed):
        """ State of a run, which the run saves for the GUI.

        Arguments:
            run_dir: [str] Path to the folder of the run.
            n_processes: [int] Number of simulations at the same time.
            n_eff_needed: [int] Effective number of samples at which the run is finished.
        """

        self.run_dir = run_dir

        # Go on from the state in which the run was stopped, but without its result
        self.values = readStatus(run_dir)
        self.values.pop('result', None)
        self.values.update({'n_processes': n_processes, 'n_eff_needed': n_eff_needed, 'pid': os.getpid()})

        self.run_time_before = self.values.get('run_time', 0.0)
        self.time_start = time.time()



    def update(self, state, message="", **values):
        """ Save the state.

        Arguments:
            state: [str] One of:
                - 'starting': the process was started, saved by the GUI.
                - 'running': the samples are being simulated.
                - 'plotting': the samples are complete, and the plots and the tables are being made.
                - 'finished': everything is complete.
                - 'stopped': the run was stopped and can be resumed.
                - 'failed': there was an error.

        Keyword arguments:
            message: [str] Description of an error. Empty string by default.
            **values: Other values which are kept until they are changed.
        """

        self.values.update(values, state=state, message=message, \
            run_time=self.run_time_before + time.time() - self.time_start)
        writeStatus(self.run_dir, self.values)



    def reportProgress(self, sampler):
        """ Save the progress, and check if the run has to stop.

        Arguments:
            sampler: [nautilus.Sampler] The sampler.

        Return:
            [bool] False if the run has to stop.
        """

        # There is no fraction of the live points in some parts of the run
        f_live = sampler.f_live if sampler.n_like else None

        self.update('running', n_sims=int(sampler.n_like), explored=bool(sampler.explored), \
            f_live=(None if f_live is None else float(f_live)), n_eff=float(sampler.n_eff))

        return not os.path.exists(os.path.join(self.run_dir, STOP_FILE))



    def saveResult(self, results, bounds, flags_dict):
        """ Save the best values and the ranges of the parameters.

        Arguments:
            results: [object] Results of the run in the format of dynesty.
            bounds: [list] Bounds of the sampled parameters.
            flags_dict: [dict] Flags of the sampled parameters.
        """

        self.update('plotting', n_sims=int(results.ncall), \
            result=summarizeResults(results, bounds, flags_dict))



    def removeStopFile(self):
        """ Remove the file which stops the run, as it would stop the run again after it is resumed. """

        if os.path.exists(os.path.join(self.run_dir, STOP_FILE)):
            os.remove(os.path.join(self.run_dir, STOP_FILE))



def summarizeResults(results, bounds, flags_dict):
    """ Take the best values and the ranges of the parameters from the samples, as in the table of a run.

    Arguments:
        results: [object] Results in the format of dynesty.
        bounds: [list] Bounds of the sampled parameters.
        flags_dict: [dict] Flags of the sampled parameters.

    Return:
        [dict] Linear values of every parameter by its name:
            - best: [float] Value of the sample with the highest likelihood.
            - median, lower, upper: [float] Median and limits of the 95% range.
            - at_limit: [str] 'min' or 'max' if the range reaches this limit of a uniform prior, or None.
    """

    # Import it here, as dynesty is an optional package
    from dynesty.utils import quantile

    weights = results.importance_weights()
    best_sample = results.samples[np.argmax(results.logl)]

    summary = {}
    for i, (name, flags) in enumerate(flags_dict.items()):

        lower, median, upper = quantile(results.samples[:, i], [0.025, 0.5, 0.975], weights=weights)
        values = {'best': best_sample[i], 'median': median, 'lower': lower, 'upper': upper}

        # Compare the range with the limits on the scale of the prior
        at_limit = None
        if ('norm' not in flags) and ('invgamma' not in flags):
            distance = PRIOR_LIMIT_DISTANCE*(bounds[i][1] - bounds[i][0])
            if lower < bounds[i][0] + distance:
                at_limit = 'min'
            elif upper > bounds[i][1] - distance:
                at_limit = 'max'

        summary[name] = {key: float(10**value if 'log' in flags else value) for key, value in values.items()}
        summary[name]['at_limit'] = at_limit

    return summary



def loadRunResult(run_dir):
    """ Load the result of a finished run in the form of the result of a quick fit.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Return:
        [QuickFitResult object] The best fit with the ranges of the parameters. The speed and the zenith angle
            are relative to the ground in its posterior, as in the GUI, and in the inertial frame in its
            values. The residuals are the ones of the most likely noise, as in the quick fit.
    """

    problem = loadFitProblem(problemPath(run_dir))
    status = readStatus(run_dir)
    summary = status['result']

    names = fittedNames(problem)
    values = {name: summary[name]['best'] for name in names}
    best = compareWithObservations(problem, values)

    # Convert the ranges of every parameter with the medians of the others
    posterior = {}
    medians = {name: summary[name]['median'] for name in names}
    for name in names:
        posterior[name] = tuple([valuesRelativeToGround(problem, dict(medians, \
            **{name: summary[name][key]}), Constants())[name] for key in ('median', 'lower', 'upper')])

    limits = QuickFitRun(problem).result('finished').limits
    at_limit = {name: summary[name]['at_limit'] for name in names if summary[name]['at_limit']}
    values_all = {name: summary[name]['best'] for name in summary}

    return QuickFitResult('finished', "", values_all, compareWithObservations(problem, {}), best, \
        status['n_sims'], limits, at_limit, True, problem, {}, posterior=posterior)
