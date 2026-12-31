""" Runs of the nested sampling which are started from the fit window of the MetSim GUI. Every run is a
separate process, which goes on when the GUI is closed. All its files are in one folder next to the event,
through which the GUI follows, stops and finds it.
"""

from __future__ import print_function, division, absolute_import

import copy
import errno
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

import wmpl
from wmpl.Dynesty.FitPriors import FitPriorsError
from wmpl.Dynesty.FitProblem import checkSameSimulation, fitProblemText, loadFitProblem, saveFitProblem
from wmpl.Dynesty.FitProgress import HISTORY_FILE, HISTORY_QUANTILES, RunProgress, hasMissedSolutions, \
    readHistory
from wmpl.Dynesty.QuickFit import QuickFitResult, QuickFitRun, compareWithObservations, dataProblem, \
    lowerKillSettings, loweredNote, startProblem, valuesRelativeToGround
from wmpl.Dynesty.Results import PROBLEM_SUFFIX, STATUS_FILE
from wmpl.MetSim.GUI import saveConstants
from wmpl.MetSim.MetSimErosion import Constants
from wmpl.Utils.Misc import durationRangeText, durationText
from wmpl.Utils.OSTools import jsonValues, lockFileProcess, startIndependentProcess, unlockFileProcess, \
    writeFileAtomic


# Modules which are needed for a run by the names of their packages
RUN_PACKAGES = {'nautilus-sampler': 'nautilus', 'h5py': 'h5py', 'dynesty': 'dynesty'}

# Oldest versions with which a run works, as older ones cannot be interrupted or have another pool
MIN_VERSIONS = {'nautilus-sampler': (1, 0, 4)}

# Text between the name of the event and the number of the run in the name of the folder
RUN_DIR_LABEL = '_nautilus_'

# End of the name of the manual fit from which a run was started, which begins with the name of the event
MANUAL_FIT_SUFFIX = '_manual_fit.json'

# Names of the files with which a run is controlled, besides the problem and the state
OUTPUT_FILE = 'run_output.txt'
COMMAND_FILE = 'command.txt'
LOCK_FILE = 'run.lock'
STOP_FILE = 'run.stop'

# States in which a run has a process
ACTIVE_STATES = ('starting', 'running', 'plotting')

# Descriptions of the states in the main window of the GUI
SHORT_STATES = {'starting': "Fit starting", 'running': "Fit running", 'plotting': "Fit finished, the plots " \
    "are being made", 'finished': "Fit finished", 'stopped': "Fit stopped", 'failed': "Fit failed"}

# Longest time until a new process takes the lock of its run (s)
START_TIMEOUT = 120.0

# Time after which a run on another computer has ended if it did not report its state (s)
OTHER_COMPUTER_TIMEOUT = 1800.0

# Time between two saves of the state while the plots are made (s)
PLOT_STATUS_INTERVAL = 60.0

# Largest number of samples which are simulated again for the uncertainty bands
N_BAND_SAMPLES = 2000

# Distance of the 95% range from a limit of a uniform prior, relative to the width of the prior, below which
#   the data do not limit the parameter there, which is 0.025 for a parameter without any effect
PRIOR_LIMIT_DISTANCE = 0.03

# Width of the 95% range relative to the one of the prior from which on it only repeats the prior
PRIOR_WIDTH_RATIO = 0.8

# Half of the 95% range of a normal distribution (sigma)
NORMAL_95_RANGE = 1.96



def missingPackages():
    """ Find the optional packages which are needed for a run but not installed or too old, without importing
        them.

    Return:
        [list of str] Names of the packages.
    """

    missing = []
    for package, module in RUN_PACKAGES.items():

        if importlib.util.find_spec(module) is None:
            missing.append(package)
            continue

        # Take a package without a version as new enough
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue

        if tuple([int(number) for number in re.findall(r"\d+", version)[:3]]) < MIN_VERSIONS.get(package, ()):
            missing.append(package)

    return missing



def packagesMessage(missing):
    """ Describe how the missing packages are installed.

    Arguments:
        missing: [list of str] Names of the packages, see missingPackages.

    Return:
        [str] The description.
    """

    return "A run needs packages which are not installed or too old. Install them with:\n" \
        "pip install --upgrade {:s}".format(" ".join(missing))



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



def prepareRun(problem, sim_results):
    """ Check that a problem starts from the solution in the GUI and can be sampled. The settings h_kill and
        v_kill are lowered as in the quick fit if they end the simulation too early.

    Arguments:
        problem: [FitProblem object] The problem.
        sim_results: [SimulationResults object] Simulation of the manual fit in the GUI.

    Return:
        problem, note: [tuple] The problem of the run (FitProblem), and what the user has to know about it,
            which is empty if there is nothing. An error with a description is raised if the run cannot be
            started.
    """

    different = checkSameSimulation(problem, sim_results)
    if different:
        raise FitPriorsError("The run was not started, as it does not simulate the same meteor as the GUI. " \
            "These are different: {:s}".format(", ".join(different)))

    # Lower the settings only as much as the solution needs it
    run = QuickFitRun(problem)
    sample = run.simulateStart()
    if np.isfinite(sample.log_likelihood):
        sample = run.adjustKill(sample)

    # All samples of the run have to be compared with all points
    if not np.isfinite(sample.log_likelihood):
        raise FitPriorsError("The run was not started, as the solution in the GUI cannot be compared with " \
            "all points. {:s} Improve it first.".format(startProblem(sample.comparison)))

    problem = copy.copy(run.problem)
    problem.start_log_likelihood = float(problem.logLikelihood())

    note = " {:s}".format(loweredNote("run", run.lowered)) if run.lowered else ""

    return problem, note + dataProblem(problem, sample.comparison)



def sameRuns(problem, traj_path):
    """ Find the runs which are simulating the same problem now.

    Arguments:
        problem: [FitProblem object] The problem made by prepareRun.
        traj_path: [str] Path to the trajectory file of the event.

    Return:
        [list of int] Numbers of the runs.
    """

    text = fitProblemText(problem)

    numbers = []
    for number, run_dir in findRuns(traj_path).items():
        if currentStatus(run_dir)['state'] in ('starting', 'running'):
            with open(problemPath(run_dir)) as f:
                if f.read() == text:
                    numbers.append(number)

    return numbers



def saveRun(problem, const, traj_path, n_processes, n_live, description=""):
    """ Save the input files of a run in a new folder next to the event.

    Arguments:
        problem: [FitProblem object] The problem made by prepareRun.
        const: [Constants object] Constants of the manual fit, relative to the ground.
        traj_path: [str] Path to the trajectory file of the event.
        n_processes: [int] Number of simulations at the same time.
        n_live: [int] Number of live points.

    Keyword arguments:
        description: [str] What the run fits, which is shown in the GUI. Empty string by default.

    Return:
        [str] Path to the folder.
    """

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
    with open(os.path.join(run_dir, COMMAND_FILE), 'w', encoding='utf-8') as f:
        f.write("# This command starts the run, resumes it if it was stopped, and makes the plots again if " \
            "it has finished.\n# Use it in the folder {:s}\n{:s}\n".format(packageRoot(), command_text))

    writeStatus(run_dir, {'state': 'stopped', 'fit_params': fittedNames(problem), 'n_live': n_live, \
        'created': time.time(), 'description': description})

    return run_dir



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
            values = json.load(f)

    except (OSError, ValueError):
        return {}

    return values if isinstance(values, dict) else {}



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
        [bool] True if there is a process. None if this cannot be checked, as the folder is read-only.
    """

    lock_path = os.path.join(run_dir, LOCK_FILE)
    if not os.path.isfile(lock_path):
        return False

    try:
        free, lock_file = lockFileProcess(lock_path)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            return None
        raise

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

    # The lock cannot be seen if the folder is synchronized with another computer or read-only
    age = time.time() - status['updated']
    if (status['host'] != platform.node()) or (locked is None):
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
        status['message'] = "It ended unexpectedly, e.g. as the computer was turned off or the disk was " \
            "full."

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



def describeRun(number, status):
    """ Name a run in the list of all runs of an event.

    Arguments:
        number: [int] Number of the run.
        status: [dict] See readStatus.

    Return:
        [str] Number, start and fitted parameters.
    """

    created = ""
    if 'created' in status:
        created = time.strftime(", %Y-%m-%d %H:%M", time.localtime(status['created']))

    return "Run {:d}{:s}: {:s}".format(number, created, ", ".join(status.get('fit_params', [])))



def describeEvent(traj_path):
    """ Describe the run of an event which is active, or the last one if there is none, in a few words.

    Arguments:
        traj_path: [str] Path to the trajectory file of the event.

    Return:
        [str] The description, empty if there are no runs.
    """

    statuses = [currentStatus(run_dir) for run_dir in findRuns(traj_path).values()]
    if not statuses:
        return ""

    status = ([status for status in statuses if status['state'] in ACTIVE_STATES] or statuses)[-1]
    text = SHORT_STATES.get(status['state'], "The state of the fit cannot be read")

    if status['state'] in ('running', 'stopped'):
        text = ", ".join([text] + describeProgress(status))

    return text



def describeProgress(status):
    """ Describe how much of a run is finished, and the time it still needs.

    Arguments:
        status: [dict] See currentStatus.

    Return:
        [list of str] The descriptions, e.g. ["43%", "20 to 35 min left"]. What is not known yet is left out.
    """

    descriptions = []
    if status.get('progress') is not None:
        descriptions.append("{:.0f}%".format(100*status['progress']))

    if status.get('time_left') is not None:
        descriptions.append("{:s} left".format(durationRangeText(*status['time_left'])))

    return descriptions



def describeTime(status):
    """ Describe how long a run has worked and how long it still needs.

    Arguments:
        status: [dict] See currentStatus.

    Return:
        [str] The description. Empty if the run has not started yet.
    """

    if not status.get('n_sims'):
        return ""

    elapsed = durationText(status.get('sampling_time', 0.0))
    if 'result' in status:
        return "The simulations took {:s}".format(elapsed)

    left = "the time left is not known yet"
    if status.get('time_left') is not None:
        left = describeProgress(status)[-1]

    return "{:s} so far, {:s}".format(elapsed, left)



def describeStatus(status):
    """ Describe the state and the progress of a run.

    Arguments:
        status: [dict] See currentStatus.

    Return:
        [str] Description.
    """

    state = status['state']
    sampling_time, total_time = [durationText(duration) for duration in (status.get('sampling_time', 0.0), \
        status.get('sampling_time', 0.0) + status.get('plot_time', 0.0))]
    samples = "{:d} simulations in {:s}".format(status.get('n_sims', 0), sampling_time)

    progress = ""
    if 'result' in status:
        progress = "The result is complete, and Resume makes the missing plots."
    elif status.get('explored'):
        progress = "Phase 2 of 2: sampling of the best solutions, {:.0f} of {:.0f} effective " \
            "samples.".format(status['n_eff'], status['n_eff_needed'])
        if status.get('missed_solutions'):
            progress += " The search has probably missed good solutions, and the run may take very long. " \
                "Start a new run with more live points."
    elif status.get('f_live') is not None:
        progress = "Phase 1 of 2: search for the best solutions."

    if state == 'starting':
        return "Starting..."

    if state == 'running':
        text = "Stopping, which can take a few minutes" if status['stopping'] else "Running"
        n_processes = "{:d} process{:s}".format(status['n_processes'], \
            "" if status['n_processes'] == 1 else "es")
        return "{:s} ({:s}, {:s}). {:s}".format(text, n_processes, samples, progress)

    if state == 'plotting':
        return "Finished ({:s}). The plots and the tables are being made, which takes a while. " \
            "{:s}".format(samples, status['message'])

    if state == 'finished':
        return "Finished ({:s}, {:s} with the plots). {:s}".format(samples, total_time, \
            status.get('message', "").strip()).strip()

    if state == 'stopped':
        if not status.get('n_sims'):
            return "Not running. {:s}".format(status.get('message', "")).strip()
        return " ".join([text.strip() for text in ("Stopped ({:s}).".format(samples), \
            status.get('message', ""), progress) if text.strip()])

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
        for name in ('result', 'time_left'):
            self.values.pop(name, None)
        self.values.update({'n_processes': n_processes, 'n_eff_needed': n_eff_needed, 'pid': os.getpid()})
        self.values.setdefault('state', 'starting')

        # Time until which the times of the sampling and of the plots were counted, by a clock which does not go
        #   on while a computer with Linux or macOS sleeps
        self.time_counted = time.monotonic()

        # Estimates of the time to the end, and the ranges of the parameters so far
        self.run_progress = None
        self.progress_failed = False

        # Thread which saves the state during the plots, and the event which ends it
        self.plot_thread = None
        self.plots_ended = threading.Event()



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

        # Do not let the state of the plots replace this one
        if (state != 'plotting') and (self.plot_thread is not None):
            self.plots_ended.set()
            self.plot_thread.join()
            self.plot_thread = None

        # Count the time since the last update for what the run was doing
        time_now = time.monotonic()
        time_name = 'plot_time' if self.values['state'] == 'plotting' else 'sampling_time'
        self.values[time_name] = self.values.get(time_name, 0.0) + time_now - self.time_counted
        self.time_counted = time_now

        self.values.update(values, state=state, message=message)
        writeStatus(self.run_dir, self.values)



    def followParameters(self, bounds, flags_dict, resumed):
        """ Estimate the time to the end of the run from now on, and save the ranges of its parameters.

        Arguments:
            bounds: [list] Bounds of the sampled parameters.
            flags_dict: [dict] Flags of the sampled parameters.
            resumed: [bool] The run goes on from a checkpoint.
        """

        # Forget what an earlier run in the same folder has saved
        if not resumed:
            for name in ('progress', 'sampling_time', 'plot_time', 'n_sims', 'n_eff', 'explored', 'f_live', \
                'missed_solutions'):

                self.values.pop(name, None)

            history_path = os.path.join(self.run_dir, HISTORY_FILE)
            if os.path.exists(history_path):
                os.remove(history_path)

        self.run_progress = RunProgress(self.run_dir, bounds, flags_dict, self.values['n_eff_needed'], \
            progress=self.values.get('progress'))



    def reportProgress(self, sampler):
        """ Save the progress, and check if the run has to stop.

        Arguments:
            sampler: [nautilus.Sampler] The sampler.

        Return:
            [bool] False if the run has to stop.
        """

        n_eff = float(sampler.n_eff)
        stopped = os.path.exists(os.path.join(self.run_dir, STOP_FILE))
        self.update('running', n_sims=int(sampler.n_like), explored=bool(sampler.explored), n_eff=n_eff, \
            missed_solutions=hasMissedSolutions(sampler))

        # Save the last ranges when the run ends
        if self.run_progress is not None:
            finished = sampler.explored and (n_eff >= self.values['n_eff_needed'])
            try:
                values = self.run_progress.update(sampler, self.values['sampling_time'], \
                    last=(stopped or finished))

            # An error does not end a run of many hours, and is only printed once
            except Exception:
                values = {'time_left': None}
                if not self.progress_failed:
                    self.progress_failed = True
                    traceback.print_exc()
                    print("The time left and the ranges of the parameters are not known because of this error")

            if values:
                self.update('running', **values)

        return not stopped



    def saveResult(self, results, bounds, flags_dict):
        """ Save the best values and the ranges of the parameters.

        Arguments:
            results: [object] Results of the run in the format of dynesty.
            bounds: [list] Bounds of the sampled parameters.
            flags_dict: [dict] Flags of the sampled parameters.
        """

        self.update('plotting', progress=1.0, time_left=None, n_sims=int(results.ncall), \
            result=summarizeResults(results, bounds, flags_dict))

        # Save the state regularly, as another computer only sees from it that the run goes on
        self.plots_ended.clear()
        self.plot_thread = threading.Thread(target=self.keepUpdated, daemon=True)
        self.plot_thread.start()



    def keepUpdated(self):
        """ Save the state again and again until the plots are made. """

        while not self.plots_ended.wait(PLOT_STATUS_INTERVAL):
            self.update('plotting')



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
            - repeats_prior: [bool] True if the range is about as wide as the 95% range of the prior, so the
                data say nothing new about the parameter.
    """

    # Import it here, as dynesty is an optional package
    from dynesty.utils import quantile

    weights = results.importance_weights()
    best_sample = results.samples[np.argmax(results.logl)]

    summary = {}
    for i, (name, flags) in enumerate(flags_dict.items()):

        lower, median, upper = quantile(results.samples[:, i], [0.025, 0.5, 0.975], weights=weights)
        values = {'best': best_sample[i], 'median': median, 'lower': lower, 'upper': upper}

        # Compare the range with the prior on its scale, whose bounds are sigma and the mean if it is normal
        at_limit = None
        prior_width = np.inf
        if 'norm' in flags:
            prior_width = 2*NORMAL_95_RANGE*bounds[i][0]

        elif 'invgamma' not in flags:
            prior_width = 0.95*(bounds[i][1] - bounds[i][0])
            distance = PRIOR_LIMIT_DISTANCE*(bounds[i][1] - bounds[i][0])
            if lower < bounds[i][0] + distance:
                at_limit = 'min'
            elif upper > bounds[i][1] - distance:
                at_limit = 'max'

        summary[name] = {key: float(10**value if 'log' in flags else value) for key, value in values.items()}
        summary[name]['at_limit'] = at_limit
        summary[name]['repeats_prior'] = bool(upper - lower > PRIOR_WIDTH_RATIO*prior_width)

    return summary



class RunParameters(object):
    def __init__(self, run_dir):
        """ Parameters of a run, with the speed and the zenith angle relative to the ground, as in the GUI.

        Arguments:
            run_dir: [str] Path to the folder of the run.
        """

        self.problem = loadFitProblem(problemPath(run_dir))

        # Start values, and lowest and highest values which are allowed, by the names of the parameters
        limits = QuickFitRun(self.problem).result('finished').limits
        self.start = self.relativeToGround({name: self.problem.start_values[name] for name in limits})
        self.limits = {name: tuple([self.relativeToGround({name: limit})[name] for limit in values]) \
            for name, values in limits.items()}



    def relativeToGround(self, values):
        """ Convert the values of the parameters from the inertial frame.

        Arguments:
            values: [dict] The values by the names of the parameters. The others are at their start values.

        Return:
            [dict] The values with the speed and the zenith angle relative to the ground.
        """

        return valuesRelativeToGround(self.problem, values, Constants())



    def isNormal(self, name):
        """ Check if a parameter has a normal prior.

        Arguments:
            name: [str] Name of the parameter.

        Return:
            [bool] True if it is normal.
        """

        return 'norm' in self.problem.flags_dict[name]



    def isLogarithmic(self, name):
        """ Check if a parameter has a logarithmic prior.

        Arguments:
            name: [str] Name of the parameter.

        Return:
            [bool] True if it is logarithmic.
        """

        return 'log' in self.problem.flags_dict[name]



    def posterior(self, summary):
        """ Convert the result of the run.

        Arguments:
            summary: [dict] See summarizeResults.

        Return:
            [dict] Best value, median, and lower and upper limit of the 95% range by the name of the
                parameter, without the noise.
        """

        # Convert the ranges of every parameter with the medians of the others
        best = self.relativeToGround({name: summary[name]['best'] for name in self.start})
        medians = {name: summary[name]['median'] for name in self.start}

        return {name: (best[name], ) + tuple([self.relativeToGround(dict(medians, \
            **{name: summary[name][key]}))[name] for key in ('median', 'lower', 'upper')]) \
            for name in self.start}



    def recordRelativeToGround(self, record):
        """ Convert the ranges of the parameters at one time of the run.

        Arguments:
            record: [dict] Record of the history, see wmpl.Dynesty.FitProgress.RunProgress.

        Return:
            [dict] HISTORY_QUANTILES and the best value by the name of the parameter, without the noise.
        """

        best = self.relativeToGround({name: record['best'][name] for name in self.start})
        medians = {name: record['ranges'][name][len(HISTORY_QUANTILES)//2] for name in self.start}

        # Only the speed and the zenith angle depend on the frame
        return {name: [self.relativeToGround(dict(medians, **{name: value}))[name] if name in \
            ('v_init', 'zenith_angle') else value for value in record['ranges'][name]] + [best[name]] \
            for name in self.start}



def summarizeRecord(record):
    """ Take the best values and the ranges of the parameters so far, before the run has finished.

    Arguments:
        record: [dict] Record of the history, see wmpl.Dynesty.FitProgress.RunProgress.

    Return:
        [dict] See summarizeResults.
    """

    return {name: {'best': record['best'][name], 'lower': values[0], 'upper': values[-1], \
        'median': values[len(values)//2], 'at_limit': None, 'repeats_prior': False} \
        for name, values in record['ranges'].items()}



def loadRunResult(run_dir):
    """ Load the result of a finished run in the form of the result of a quick fit, or the best solution so
        far of a run which has not finished.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Return:
        [QuickFitResult object] The best fit with the ranges of the parameters. The speed and the zenith angle
            are relative to the ground in its posterior, as in the GUI, and in the inertial frame in its
            values. The residuals are the ones of the most likely noise, as in the quick fit.
    """

    run_parameters = RunParameters(run_dir)
    problem = run_parameters.problem
    status = readStatus(run_dir)
    n_sims, summary = status['n_sims'], status.get('result')

    if summary is None:
        record = readHistory(run_dir)[-1]
        n_sims, summary = record['n_sims'], summarizeRecord(record)

    # The result is only saved when the run has all samples
    run_state = 'finished' if 'result' in status else 'running'

    names = fittedNames(problem)
    values = {name: summary[name]['best'] for name in names}
    best = compareWithObservations(problem, values)
    posterior = {name: values[1:] for name, values in run_parameters.posterior(summary).items()}

    limits = QuickFitRun(problem).result('finished').limits
    repeats_prior = [name for name in names if summary[name]['repeats_prior']]
    at_limit = {name: summary[name]['at_limit'] for name in names if summary[name]['at_limit'] \
        and (name not in repeats_prior)}
    values_all = {name: summary[name]['best'] for name in summary}

    # The best solution can end earlier than the start, for which the settings were checked
    message = ""
    too_high = lowerKillSettings(problem, problem, best)
    if too_high:
        message = "The best solution ends close to the last point because of {:s}, so solutions which end " \
            "a bit earlier were left out. Accept it and start another run, which lowers this.".format( \
            " and ".join(too_high))

    return QuickFitResult(run_state, message, values_all, compareWithObservations(problem, {}), best, \
        n_sims, limits, at_limit, True, problem, problem.lowered, posterior=posterior, \
        repeats_prior=repeats_prior)
