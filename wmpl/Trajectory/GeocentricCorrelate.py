""" The geocentric pipeline of the correlator: the queue of the objects bound to the Earth, and the job
    which solves them with the geocentric solver.

The correlator (CorrelateRMS) does not publish a trajectory whose straight-line solution is slower than the
escape velocity. It saves the solution into the queue of the geocentric pipeline instead, under the root
folder of the pipeline (geocentric/ next to the trajectories/ folder of the correlator), and keeps its
observations paired:

    geocentric/queue/<traj_id>_trajectory.pickle

The queue processor takes the queued solutions one by one, oldest first, solves them with
GeocentricTrajectory, writes the report, the pickle and the plots into the dated tree, and moves the queued
solution to queue/done/, or to queue/failed/ with the error if the solver failed:

    geocentric/trajectories/YYYY/YYYYMM/YYYYMMDD/<traj_id>/

After each pass in which something was solved, it rebuilds the summaries and the private index page in
geocentric/summary/ (GeocentricAggregate). Run it on the main server, next to the correlator:

    python -m wmpl.Trajectory.GeocentricCorrelate /srv/meteor/rms/gmn/extracted_data --auto --cores 4
"""

from __future__ import print_function, division, absolute_import

import argparse
import contextlib
import datetime
import logging
import multiprocessing
import os
import shutil
import signal
import sys
import time
import traceback

import numpy as np

from wmpl.Utils.OSTools import LogStream, initRotatingLog, lockFileProcess, logFormatter, mkdirP, \
    replaceDir, unlockFileProcess, writeFileAtomic
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajConversions import jd2Date


# Name of the root folder of the geocentric pipeline under the output folder of the correlator
GEOCENTRIC_DIR = "geocentric"

# Folders under the root
QUEUE_DIR = "queue"
TRAJECTORIES_DIR = "trajectories"

# Folders under the queue: solved, failed, and the solutions being written
DONE_DIR = "done"
FAILED_DIR = "failed"
WORK_DIR = "work"

# Ending of the names of the queued solutions
QUEUE_SUFFIX = "_trajectory.pickle"

# Ending of the file which counts the solves of a queued solution which were started, and of the error file
ATTEMPTS_SUFFIX = ".attempts"
ERROR_SUFFIX = ".error.txt"

# Number of solves of a solution which may be started before it is moved to the failed ones, so an object
#   which stops the process (e.g. out of memory) does not block the queue
MAX_ATTEMPTS = 3

# Name of the lock file which lets only one queue processor run on a queue
LOCK_FILE = ".geocentric_queue.lock"

# Time to wait for a queue processor which still holds the lock, e.g. while it exits after a restart (s)
LOCK_WAIT = 120.0

# Minutes between two passes of the queue in the auto mode
AUTO_FREQUENCY = 10.0

# Beginning of the names of the log files, and the number of days they are kept
LOG_PREFIX = "geocentric_queue"
LOG_KEEP_DAYS = 7


# Grab the logger from the main thread
log = logging.getLogger("wmpl_logger")



def geocentricRoot(output_dir, geocentric_dir=None):
    """ The root folder of the geocentric pipeline.

    Arguments:
        output_dir: [str] Output folder of the correlator, with the trajectories/ folder.

    Keyword arguments:
        geocentric_dir: [str] Root folder given explicitly. None by default, in which case it is geocentric/
            under the output folder.

    Return:
        [str] Path to the root folder.
    """

    if geocentric_dir is not None:
        return geocentric_dir

    return os.path.join(output_dir, GEOCENTRIC_DIR)



def boundToEarth(traj):
    """ Check whether the straight-line solution of an object is bound to the Earth: its speed before the
        atmosphere (v_inf) is below the escape speed at the reference point, so the orbit has no geocentric
        radiant and no heliocentric orbit (see calcOrbit()).

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [bool] True if the object is bound.
    """

    orbit = getattr(traj, 'orbit', None)
    if orbit is None:
        return False

    # A solution with a heliocentric orbit is not bound, and one without a speed is not solved
    v_inf = getattr(orbit, 'v_inf', None)
    if (getattr(orbit, 'ra_g', None) is not None) or (v_inf is None):
        return False

    return bool(np.isfinite(v_inf) and (v_inf > 0))



def queueName(traj):
    """ The file name of a queued solution, by its trajectory ID, so a solution queued again replaces the
        one in the queue.

    Arguments:
        traj: [Trajectory object] Solved trajectory with a trajectory ID.

    Return:
        [str] The file name.
    """

    return str(traj.traj_id) + QUEUE_SUFFIX



def queueTrajectory(traj, root_dir):
    """ Put a solution into the queue of the geocentric pipeline. The pickle is written to a temporary file
        and renamed, so the queue processor never reads it half written.

    Arguments:
        traj: [Trajectory object] Solved trajectory with a trajectory ID.
        root_dir: [str] Root folder of the geocentric pipeline.

    Return:
        [str] Path to the queued solution.
    """

    if getattr(traj, 'traj_id', None) in [None, "None", ""]:
        raise ValueError("The trajectory has no ID, it cannot be queued")

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    savePickle(traj, queue_dir, queueName(traj))

    return os.path.join(queue_dir, queueName(traj))



def queueItems(root_dir):
    """ The queued solutions, oldest first.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Return:
        [list] File names of the queued solutions.
    """

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    if not os.path.isdir(queue_dir):
        return []

    items = []
    for file_name in os.listdir(queue_dir):
        if (not file_name.endswith(QUEUE_SUFFIX)) or file_name.startswith('.'):
            continue

        # A solution taken away since the listing is skipped
        try:
            items.append((os.stat(os.path.join(queue_dir, file_name)).st_mtime, file_name))
        except OSError:
            continue

    return [file_name for _, file_name in sorted(items)]



def solutionDir(root_dir, traj):
    """ The folder of the geocentric solution of an object, trajectories/YYYY/YYYYMM/YYYYMMDD/<traj_id>/, by
        the UTC date of its reference time.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        traj: [Trajectory object] Solved straight-line trajectory.

    Return:
        [str] Path to the folder.
    """

    dt = jd2Date(traj.jdt_ref, dt_obj=True)

    return os.path.join(root_dir, TRAJECTORIES_DIR, dt.strftime("%Y"), dt.strftime("%Y%m"), \
        dt.strftime("%Y%m%d"), str(traj.traj_id))



def readAttempts(attempts_path):
    """ The number of solves of a queued solution which were started.

    Arguments:
        attempts_path: [str] Path to the file with the number.

    Return:
        [int] The number, 0 if there is no file or it cannot be read.
    """

    try:
        with open(attempts_path) as f:
            return int(f.read().strip())

    except (OSError, ValueError):
        return 0



def moveQueueItem(root_dir, file_name, sub_dir, error_text=None):
    """ Move a queued solution from the queue into one of its folders (done or failed), with the error which
        made it fail.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.
        sub_dir: [str] Folder under the queue, DONE_DIR or FAILED_DIR.

    Keyword arguments:
        error_text: [str] Why the solution failed, written next to it. None by default.
    """

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    target_dir = os.path.join(queue_dir, sub_dir)
    mkdirP(target_dir)

    # The error is written first, so a failed solution is never left without it
    error_path = os.path.join(target_dir, file_name + ERROR_SUFFIX)
    if error_text is not None:
        writeFileAtomic(error_path, error_text)
    elif os.path.isfile(error_path):
        os.remove(error_path)

    os.replace(os.path.join(queue_dir, file_name), os.path.join(target_dir, file_name))

    attempts_path = os.path.join(queue_dir, file_name + ATTEMPTS_SUFFIX)
    if os.path.isfile(attempts_path):
        os.remove(attempts_path)



def solveGeocentric(traj, root_dir, solver_kwargs=None, plots=True):
    """ Solve an object with the geocentric solver and write its solution into the dated tree. The solution is
        written into a folder under the queue first, which then replaces the folder of the object, so a
        rebuild of the summaries never reads it half written.

    Arguments:
        traj: [Trajectory object] Solved straight-line trajectory.
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default, in which case its
            defaults are used.
        plots: [bool] Save the plots. True by default.

    Return:
        (geo_traj, out_dir):
            - geo_traj: [GeocentricTrajectory] The solution.
            - out_dir: [str] Folder of the solution.
    """

    # The geocentric solver needs REBOUND, which the correlator does not
    from wmpl.Trajectory.GeocentricTrajectory import GeocentricTrajectory

    if solver_kwargs is None:
        solver_kwargs = {}

    geo_traj = GeocentricTrajectory(traj, **solver_kwargs).run()

    # Write the solution next to the queue, on the same file system as the tree, in a folder of this
    #   process
    out_dir = solutionDir(root_dir, traj)
    work_dir = os.path.join(root_dir, QUEUE_DIR, WORK_DIR, "{:s}.{:d}".format(os.path.basename(out_dir), \
        os.getpid()))
    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)

    file_prefix = jd2Date(geo_traj.measurements.jd_ref, dt_obj=True).strftime("%Y%m%d_%H%M%S")
    geo_traj.saveReport(work_dir, file_prefix, plots=plots)

    replaceDir(work_dir, out_dir)

    return geo_traj, out_dir



def solveQueuedFile(root_dir, file_name, solver_kwargs=None, plots=True):
    """ Load a queued solution and solve it, see solveGeocentric().

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default.
        plots: [bool] Save the plots. True by default.

    Return:
        (label, runtime, out_dir):
            - label: [str] What the object most likely is.
            - runtime: [float] Time of the solve (s).
            - out_dir: [str] Folder of the solution.
    """

    traj = loadPickle(os.path.join(root_dir, QUEUE_DIR), file_name)
    geo_traj, out_dir = solveGeocentric(traj, root_dir, solver_kwargs=solver_kwargs, plots=plots)

    return geo_traj.interpretation['label'], geo_traj.runtime, out_dir



def solveInProcess(conn, root_dir, file_name, solver_kwargs, plots, log_file):
    """ Solve a queued solution in a separate process, see solveQueuedFile(), and send back the result or the
        error. The printed progress of the solver goes to the log.

    Arguments:
        conn: [Connection] End of the pipe to send the result to.
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory, or None.
        plots: [bool] Save the plots.
        log_file: [str] Path to the log file, or None to log to the terminal only.
    """

    log.setLevel(logging.INFO)
    log.propagate = False
    handlers = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file))
    for handler in handlers:
        handler.setFormatter(logFormatter())
        log.addHandler(handler)

    try:
        with contextlib.redirect_stdout(LogStream(log)):
            result = ('done', ) + solveQueuedFile(root_dir, file_name, solver_kwargs=solver_kwargs, \
                plots=plots)

    except Exception:
        result = ('failed', traceback.format_exc())

    conn.send(result)
    conn.close()



def stopProcess(proc, timeout=30.0):
    """ Stop a process, killing it if it does not stop in time.

    Arguments:
        proc: [Process] The process.

    Keyword arguments:
        timeout: [float] Time to wait for the process to stop (s). 30 by default.
    """

    proc.terminate()
    proc.join(timeout)
    if proc.is_alive():
        proc.kill()
        proc.join()



def solveQueueItem(root_dir, file_name, solver_kwargs=None, plots=True, max_attempts=MAX_ATTEMPTS, \
    separate_process=True, log_file=None):
    """ Solve one queued solution, and move it to the done or the failed ones. A solve which is stopped (the
        process is stopped or killed) leaves the solution in the queue, so it is solved again later, but one
        which was started max_attempts times without finishing fails.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default.
        plots: [bool] Save the plots. True by default.
        max_attempts: [int] Number of solves which may be started. MAX_ATTEMPTS by default.
        separate_process: [bool] Solve in a separate process, so a crash of the solver, or its memory, does
            not stop the queue processor, and a stop is not delayed by REBOUND, which takes over CTRL-C
            during its integrations. True by default.
        log_file: [str] Path to the log file, to which the separate process logs. None by default.

    Return:
        [str] 'done', 'failed', 'queued' if it was queued again while it was solved and stays in the queue,
            or 'missing' if it is no longer in the queue.
    """

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    item_path = os.path.join(queue_dir, file_name)
    attempts_path = item_path + ATTEMPTS_SUFFIX

    # Keep the state of the queued file, to know whether the correlator queued it again during the solve
    try:
        item_stat = os.stat(item_path)
    except OSError:
        return 'missing'

    attempts = readAttempts(attempts_path)
    if attempts >= max_attempts:
        log.warning("{:s}: {:d} solves were started without finishing, moved to the failed ones".format( \
            file_name, attempts))
        moveQueueItem(root_dir, file_name, FAILED_DIR, error_text="{:d} solves were started and did not " \
            "finish, the process was stopped or killed during each of them\n".format(attempts))
        return 'failed'

    # Count the solve before it starts, so a solution which kills the process is not solved for ever
    writeFileAtomic(attempts_path, "{:d}\n".format(attempts + 1))

    try:

        if separate_process:
            ctx = multiprocessing.get_context('spawn')
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=solveInProcess, args=(send_conn, root_dir, file_name, solver_kwargs, \
                plots, log_file))
            proc.start()
            send_conn.close()

            # A process which dies without a result, e.g. out of memory, fails the solve
            try:
                try:
                    result = recv_conn.recv()
                except EOFError:
                    result = None

                proc.join()

            except KeyboardInterrupt:
                stopProcess(proc)
                raise

            if result is None:
                result = ('failed', "The process of the solver stopped with the exit code {}\n".format( \
                    proc.exitcode))

        else:
            try:
                result = ('done', ) + solveQueuedFile(root_dir, file_name, solver_kwargs=solver_kwargs, \
                    plots=plots)
            except Exception:
                result = ('failed', traceback.format_exc())

    # A stop by the operator does not count as a solve
    except KeyboardInterrupt:
        writeFileAtomic(attempts_path, "{:d}\n".format(attempts))
        raise

    if result[0] == 'failed':
        log.warning("{:s}: the geocentric solver failed, moved to the failed ones:\n{:s}".format(file_name, \
            result[1]))
        moveQueueItem(root_dir, file_name, FAILED_DIR, error_text=result[1])
        return 'failed'

    _, label, runtime, out_dir = result
    log.info("{:s}: {:s}, solved in {:.0f} s, written to {:s}".format(file_name, label, runtime, out_dir))

    # A solution queued again during the solve is solved again in the next pass
    try:
        new_stat = os.stat(item_path)
    except OSError:
        new_stat = None

    if (new_stat is not None) and ((new_stat.st_mtime_ns, new_stat.st_size) \
            != (item_stat.st_mtime_ns, item_stat.st_size)):
        log.info("{:s} was queued again during the solve, it stays in the queue".format(file_name))
        os.remove(attempts_path)
        return 'queued'

    if new_stat is None:
        log.warning("{:s} was taken out of the queue during the solve".format(file_name))
        return 'missing'

    moveQueueItem(root_dir, file_name, DONE_DIR)

    return 'done'



def processQueue(root_dir, solver_kwargs=None, plots=True, max_attempts=MAX_ATTEMPTS, separate_process=True, \
    log_file=None):
    """ Solve all queued solutions, oldest first.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default.
        plots: [bool] Save the plots. True by default.
        max_attempts: [int] Number of solves of a solution which may be started. MAX_ATTEMPTS by default.
        separate_process: [bool] Solve each in a separate process. True by default.
        log_file: [str] Path to the log file, to which the separate processes log. None by default.

    Return:
        [dict] Number of solutions by the result of solveQueueItem().
    """

    items = queueItems(root_dir)
    log.info("{:d} objects in the geocentric queue {:s}".format(len(items), os.path.join(root_dir, \
        QUEUE_DIR)))

    counts = {'done': 0, 'failed': 0, 'queued': 0, 'missing': 0}
    for i, file_name in enumerate(items):
        log.info("Solving {:s} ({:d}/{:d})...".format(file_name, i + 1, len(items)))
        result = solveQueueItem(root_dir, file_name, solver_kwargs=solver_kwargs, plots=plots, \
            max_attempts=max_attempts, separate_process=separate_process, log_file=log_file)
        counts[result] += 1

    if items:
        log.info("Queue pass done: {:d} solved, {:d} failed, {:d} queued again".format(counts['done'], \
            counts['failed'], counts['queued']))

    return counts



def aggregateSolutions(root_dir, plots=True):
    """ Rebuild the summaries, the plots and the private index page of the geocentric solutions. An error is
        logged and does not stop the queue processor.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        plots: [bool] Save the plots. True by default.

    Return:
        [bool] True if the summaries were written.
    """

    from wmpl.Trajectory.GeocentricAggregate import aggregate

    # Nothing to summarise before the first solution
    if not os.path.isdir(os.path.join(root_dir, TRAJECTORIES_DIR)):
        return False

    try:
        return aggregate(root_dir, plots=plots) is not None

    except Exception:
        log.warning("The geocentric summaries could not be written:\n{:s}".format(traceback.format_exc()))
        return False



def cleanWorkDir(root_dir):
    """ Delete the solutions left half written in the work folder by a stopped queue processor. Call it only
        while holding the lock of the queue.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
    """

    work_dir = os.path.join(root_dir, QUEUE_DIR, WORK_DIR)
    if not os.path.isdir(work_dir):
        return

    for dir_name in os.listdir(work_dir):
        shutil.rmtree(os.path.join(work_dir, dir_name), ignore_errors=True)



def lockQueue(lock_dir, wait=LOCK_WAIT):
    """ Lock the queue, so a second queue processor does not solve the same solutions. Wait a while for a
        processor which holds the lock, so a restart does not fail while the previous process still exits.

    Arguments:
        lock_dir: [str] Folder of the lock file.

    Keyword arguments:
        wait: [float] Time to wait for the lock (s). LOCK_WAIT by default.

    Return:
        [file] Open lock file to keep until the process ends, or None if another processor holds it.
    """

    mkdirP(lock_dir)
    lock_path = os.path.join(lock_dir, LOCK_FILE)

    locked, lock_file = lockFileProcess(lock_path)
    if not locked:
        print("Another geocentric queue processor holds {:s}, waiting up to {:.0f} s for it to exit..." \
            .format(lock_path, wait))
        locked, lock_file = lockFileProcess(lock_path, timeout=wait)

    if not locked:
        print("Another geocentric queue processor is running on {:s}, exiting".format(lock_path))
        return None

    # The lock may not be available on the file system, e.g. without file locking
    if lock_file is None:
        return False

    return lock_file



if __name__ == "__main__":


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Solve the objects bound to the Earth which the correlator queued, with the geocentric solver, and write their reports into the private tree of the geocentric pipeline, geocentric/trajectories/YYYY/YYYYMM/YYYYMMDD/<traj_id>/. The summaries and the private index page in geocentric/summary/ are rebuilt after each pass which solved something.")

    arg_parser.add_argument('dir_path', metavar='OUTPUT_DIR', type=str, \
        help="Output folder of the correlator, with the trajectories/ folder (the data folder unless the correlator was given --outdir). The geocentric pipeline keeps its files in geocentric/ under it.")

    arg_parser.add_argument('--geocentricdir', metavar='GEOCENTRIC_DIR', type=str, \
        help="Root folder of the geocentric pipeline, if it is not geocentric/ under OUTPUT_DIR. It must be the same as the one given to the correlator.")

    arg_parser.add_argument('-a', '--auto', action='store_true', \
        help="Process the queue periodically, every --autofreq minutes.")

    arg_parser.add_argument('--autofreq', metavar='MINUTES', type=float, default=AUTO_FREQUENCY, \
        help="Minutes between two passes of the queue in the auto mode. {:.0f} by default.".format(AUTO_FREQUENCY))

    arg_parser.add_argument('-c', '--cores', metavar='CORES', type=int, default=1, \
        help="Number of processes of the Monte Carlo runs of the geocentric solver. 1 by default.")

    arg_parser.add_argument('-r', '--mcruns', metavar='MC_RUNS', type=int, default=None, \
        help="Number of Monte Carlo runs of the geocentric solver. Its default by default.")

    arg_parser.add_argument('--densityruns', metavar='DENSITY_RUNS', type=int, default=None, \
        help="Number of the Monte Carlo runs of the density model. The default of the geocentric solver by default.")

    arg_parser.add_argument('--nodensitymc', action='store_true', \
        help="Do not make the Monte Carlo runs of the density model.")

    arg_parser.add_argument('--noplots', action='store_true', \
        help="Do not save the plots of the solutions and the summaries.")

    arg_parser.add_argument('--noaggregate', action='store_true', \
        help="Do not rebuild the summaries and the index page.")

    arg_parser.add_argument('--logdir', metavar='LOG_DIR', type=str, \
        help="Folder of the log files. logs/ under the root folder of the geocentric pipeline by default.")

    arg_parser.add_argument('--lockdir', metavar='LOCK_DIR', type=str, \
        help="Folder of the lock file which lets only one queue processor run. The queue folder by default. Give a folder on a local disk if the queue is on a file system without file locking.")

    arg_parser.add_argument('--add', metavar='PICKLE', type=str, nargs='+', \
        help="Put the given trajectory pickles of the normal solver into the queue, and exit.")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ############################


    # The plots are saved without a display
    import matplotlib
    matplotlib.use('Agg')

    # Use the functions of the imported module rather than of __main__, so the queued pickles load in other
    #   scripts
    import wmpl.Trajectory.GeocentricCorrelate as geo_correlate

    root_dir = geo_correlate.geocentricRoot(cml_args.dir_path, geocentric_dir=cml_args.geocentricdir)

    # Queue the given pickles by hand, with a trajectory ID if they have none
    if cml_args.add:
        from wmpl.Trajectory.Trajectory import addTrajectoryID

        for pickle_path in cml_args.add:
            traj = addTrajectoryID(loadPickle(*os.path.split(os.path.abspath(pickle_path))))
            print("Queued:", geo_correlate.queueTrajectory(traj, root_dir))

        sys.exit(0)

    # Only one queue processor runs on a queue
    lock_dir = cml_args.lockdir
    if lock_dir is None:
        lock_dir = os.path.join(root_dir, geo_correlate.QUEUE_DIR)

    lock_file = geo_correlate.lockQueue(lock_dir)
    if lock_file is None:
        sys.exit(1)

    # Stop on CTRL-C also when started in the background by a script, which ignores it
    signal.signal(signal.SIGINT, signal.default_int_handler)

    # Log to a file rotated at midnight, and to the terminal
    log_dir = cml_args.logdir
    if log_dir is None:
        log_dir = os.path.join(root_dir, "logs")

    log.setLevel(logging.INFO)
    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.propagate = False
    log_file = initRotatingLog(log, log_dir, geo_correlate.LOG_PREFIX, geo_correlate.LOG_KEEP_DAYS)

    # Log the uncaught exceptions, which otherwise only go to the terminal
    sys.excepthook = lambda exc_type, exc_value, exc_traceback: log.critical( \
        "Uncaught exception, the queue processor stops", exc_info=(exc_type, exc_value, exc_traceback))

    log.info("Geocentric queue processor, root folder {:s}, log {:s}".format(root_dir, log_file))

    # Nothing else writes to the work folder while the lock is held
    geo_correlate.cleanWorkDir(root_dir)

    # Options of the geocentric solver, its defaults unless given
    solver_kwargs = {'cores': cml_args.cores, 'density_shape_mc': not cml_args.nodensitymc}
    if cml_args.mcruns is not None:
        solver_kwargs['mc_runs'] = cml_args.mcruns
    if cml_args.densityruns is not None:
        solver_kwargs['mc_runs_density'] = cml_args.densityruns

    first_pass = True
    try:
        while True:

            t_start = time.time()

            # The printed progress of the solver and of the summaries goes into the log
            try:
                with contextlib.redirect_stdout(LogStream(log)):
                    counts = geo_correlate.processQueue(root_dir, solver_kwargs=solver_kwargs, \
                        plots=(not cml_args.noplots), log_file=log_file)

                    # Rebuild the summaries after a pass which changed the solutions, and at the start
                    if (not cml_args.noaggregate) and (first_pass or counts['done'] or counts['failed']):
                        geo_correlate.aggregateSolutions(root_dir, plots=(not cml_args.noplots))

            # An error of the file system stops the pass, and the next pass tries again in the auto mode
            except Exception:
                log.warning("The pass of the queue stopped on an error:\n{:s}".format(traceback.format_exc()))
                if not cml_args.auto:
                    sys.exit(1)

            first_pass = False

            if not cml_args.auto:
                break

            # Wait for the next pass
            wait = max(60.0*cml_args.autofreq - (time.time() - t_start), 0.0)
            log.info("Next pass of the queue in {:.1f} minutes".format(wait/60.0))
            time.sleep(wait)

    except KeyboardInterrupt:
        log.info("CTRL-C pressed, the queue processor stops, the object being solved stays in the queue")

    finally:
        if lock_file:
            unlockFileProcess(lock_file)
