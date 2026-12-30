""" The geocentric pipeline of the correlator: the queue of the objects bound to the Earth, and the job
    which solves them with the geocentric solver.

The correlator (CorrelateRMS) does not publish a trajectory whose straight-line solution is slower than the
escape velocity. It saves the solution into the queue of the geocentric pipeline instead, under the root
folder of the pipeline (geocentric/ next to the trajectories/ folder of the correlator), and keeps its
observations paired:

    geocentric/queue/<traj_id>_trajectory.pickle

The queue processor takes the queued solutions one by one, oldest first, solves them with
GeocentricTrajectory, writes the report, the pickle and the plots into the dated tree, and moves the queued
solution to queue/done/, or to queue/failed/ with the error if the solver failed or did not finish within the
time limit. Solutions failing the height or station separation checks go to queue/failed/ without a solve:

    geocentric/trajectories/YYYY/YYYYMM/YYYYMMDD/<traj_id>/

After each pass in which something was solved, it rebuilds the summaries and the private index page in
geocentric/summary/ (GeocentricAggregate). Run it on the main server, next to the correlator:

    python -m wmpl.Trajectory.GeocentricCorrelate /srv/meteor/rms/gmn/extracted_data --auto --cores 4
"""

from __future__ import print_function, division, absolute_import

import argparse
import contextlib
import datetime
import json
import logging
import multiprocessing
import os
import shutil
import signal
import sys
import time
import traceback

import numpy as np

from wmpl.Trajectory.CorrelateDB import getTrajVersion
from wmpl.Utils.OSTools import LogStream, initRotatingLog, lockFileProcess, logFormatter, mkdirP, \
    renameNoReplace, replaceDir, restoreReplacedDirs, stopProcess, unlockFileProcess, writeFileAtomic
from wmpl.Utils.Math import angleBetweenSphericalCoords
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

# Ending of a queued solution while it is solved, of the file which counts the solves of a queued solution
#   which were started, and of the error file
CLAIMED_SUFFIX = ".solving"
ATTEMPTS_SUFFIX = ".attempts"
ERROR_SUFFIX = ".error.txt"

# Number of solves of a solution which may be started before it is moved to the failed ones, so an object
#   which stops the process (e.g. out of memory) does not block the queue
MAX_ATTEMPTS = 3

# Time after which the solve of one object is stopped and the object is moved to the failed ones, so an
#   object which the solver cannot finish does not block the queue (s)
TIME_LIMIT = 3600.0

# Name of the lock file which lets only one queue processor run on a queue
LOCK_FILE = ".geocentric_queue.lock"

# Time to wait for a queue processor which still holds the lock, e.g. while it exits after a restart (s)
LOCK_WAIT = 120.0

# Minutes between two passes of the queue in the auto mode
AUTO_FREQUENCY = 10.0

# Beginning of the names of the log files, and the number of days they are kept
LOG_PREFIX = "geocentric_queue"
LOG_KEEP_DAYS = 7


### Pairing of long passes ###

# An observation takes part in the pairing of long passes if it is long, or slow and not too short. Of the
#   14,433 GMN observations of the rehearsal data (3 nights), 99% are shorter than 1.8 s and only 20 last 4 s
#   or more, while a re-entry at 7-8 km/s is seen for tens of seconds. The RMS detector keeps nothing slower
#   than 2 deg/s, and a re-entry within its range of about 215 km moves at 2-4 deg/s, as do 41 of the
#   observations which last 2 s or more
LONG_PASS_MIN_DURATION = 4.0
SLOW_PASS_MIN_DURATION = 2.0
SLOW_PASS_MAX_ANG_VEL = 3.0

# Largest gap between the time spans of two observations of a long pass (s). The visible passes of the real
#   re-entries last 50-150 s, and a station sees the part within the range of its detector, about 55 s of a
#   pass at 7.5 km/s, so two stations which see the two ends of a 150 s pass are up to about 100 s apart
LONG_PASS_MAX_GAP = 120.0

# Margin around a time bin within which the pairing of long passes takes the observations (s), beyond the
#   margin of the normal pairing, so the observations of a pass across the edge of a bin are all there
LONG_PASS_MARGIN = 2*LONG_PASS_MAX_GAP

# Name of the file which keeps the candidates of long passes which were solved and were not bound, so they
#   are not solved again in every pass, and the number of days they are kept
LONG_PASS_TRIED_FILE = "long_pass_tried.json"
LONG_PASS_TRIED_DAYS = 30.0

###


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



def observationSpan(met_obs):
    """ The time span of an RMS observation of the correlator.

    Arguments:
        met_obs: [MeteorObsRMS] The observation.

    Return:
        (beg, end): [datetime] Times of its first and last points.
    """

    time_rel = [entry.time_rel for entry in met_obs.data]

    return met_obs.reference_dt + datetime.timedelta(seconds=min(time_rel)), \
        met_obs.reference_dt + datetime.timedelta(seconds=max(time_rel))



def isLongPass(met_obs):
    """ Check whether an RMS observation may be a part of a long pass of an object bound to the Earth: it
        lasts LONG_PASS_MIN_DURATION or more, or SLOW_PASS_MIN_DURATION or more at an angular velocity of
        SLOW_PASS_MAX_ANG_VEL or less.

    Arguments:
        met_obs: [MeteorObsRMS] The observation, with the R.A. and Dec. of its points in degrees.

    Return:
        [bool] True if it takes part in the pairing of long passes.
    """

    beg, end = observationSpan(met_obs)
    duration = (end - beg).total_seconds()
    if duration >= LONG_PASS_MIN_DURATION:
        return True

    if duration < SLOW_PASS_MIN_DURATION:
        return False

    # The angular velocity between the first and the last points
    first, last = met_obs.data[0], met_obs.data[-1]
    ang_dist = np.degrees(angleBetweenSphericalCoords(np.radians(first.dec), np.radians(first.ra), \
        np.radians(last.dec), np.radians(last.ra)))

    return ang_dist/duration <= SLOW_PASS_MAX_ANG_VEL



def spansClose(span_1, span_2, max_gap=LONG_PASS_MAX_GAP):
    """ Check whether two time spans overlap or are at most max_gap apart.

    Arguments:
        span_1: [tuple] Beginning and end of the first span (datetime).
        span_2: [tuple] Beginning and end of the second span (datetime).

    Keyword arguments:
        max_gap: [float] Largest gap between them (s). LONG_PASS_MAX_GAP by default.

    Return:
        [bool] True if they are close.
    """

    gap = max((span_2[0] - span_1[1]).total_seconds(), (span_1[0] - span_2[1]).total_seconds())

    return gap <= max_gap



def queuedObjects(root_dir, dt_beg, dt_end):
    """ The objects in the geocentric pipeline whose solution began between the given times: those waiting
        in the queue, being solved, and solved, as the correlator queued them.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        dt_beg: [datetime] Beginning of the time range.
        dt_end: [datetime] End of the time range.

    Return:
        [list] (traj, span) for each object: the queued trajectory, and the time span of its observations
            (datetime).
    """

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    paths = {}
    for dir_path in [os.path.join(queue_dir, DONE_DIR), queue_dir]:
        if not os.path.isdir(dir_path):
            continue

        for file_name in os.listdir(dir_path):
            if not (file_name.endswith(QUEUE_SUFFIX) or file_name.endswith(QUEUE_SUFFIX + CLAIMED_SUFFIX)):
                continue

            # The trajectory ID begins with the time, YYYYMMDDhhmmss
            try:
                dt = datetime.datetime.strptime(file_name[:14], "%Y%m%d%H%M%S").replace( \
                    tzinfo=datetime.timezone.utc)
            except ValueError:
                continue

            if not (dt_beg <= dt <= dt_end):
                continue

            # The newest input of an object is the one waiting in the queue, then the one being solved, then
            #   the solved one
            if dir_path != queue_dir:
                rank = 0
            elif file_name.endswith(CLAIMED_SUFFIX):
                rank = 1
            else:
                rank = 2

            name = file_name.replace(CLAIMED_SUFFIX, "")
            if (name not in paths) or (rank > paths[name][0]):
                paths[name] = (rank, os.path.join(dir_path, file_name))

    objects = []
    for file_name in sorted(paths):
        try:
            traj = loadPickle(*os.path.split(paths[file_name][1]))
        except Exception:
            continue

        times = [t for obs in traj.observations for t in obs.time_data]
        jd_beg, jd_end = traj.jdt_ref + min(times)/86400.0, traj.jdt_ref + max(times)/86400.0
        objects.append((traj, (jd2Date(jd_beg, dt_obj=True, tzinfo=datetime.timezone.utc), \
            jd2Date(jd_end, dt_obj=True, tzinfo=datetime.timezone.utc))))

    return objects



def loadTriedCandidates(root_dir):
    """ The candidates of long passes which were solved before and were not bound, by their key.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Return:
        [dict] Unix time at which each was tried, by the key of the candidate.
    """

    try:
        with open(os.path.join(root_dir, LONG_PASS_TRIED_FILE)) as f:
            return json.load(f)

    except (OSError, ValueError):
        return {}



def saveTriedCandidates(root_dir, tried):
    """ Keep the candidates of long passes which were tried, without those older than LONG_PASS_TRIED_DAYS.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        tried: [dict] Unix time at which each was tried, by the key of the candidate.
    """

    time_min = time.time() - 86400.0*LONG_PASS_TRIED_DAYS
    tried = {key: tried_time for key, tried_time in tried.items() if tried_time >= time_min}

    mkdirP(root_dir)
    writeFileAtomic(os.path.join(root_dir, LONG_PASS_TRIED_FILE), json.dumps(tried, sort_keys=True))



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
        and renamed, so the queue processor never reads it half written. An older solution than the one in
        the queue is refused with a ValueError.

    Arguments:
        traj: [Trajectory object] Solved trajectory with a trajectory ID.
        root_dir: [str] Root folder of the geocentric pipeline.

    Return:
        [str] Path to the queued solution.
    """

    if getattr(traj, 'traj_id', None) in [None, "None", ""]:
        raise ValueError("The trajectory has no ID, it cannot be queued")

    queue_dir = os.path.join(root_dir, QUEUE_DIR)

    # The queued solution, if there is one which can be read
    try:
        queued_version = getTrajVersion(loadPickle(queue_dir, queueName(traj)))
    except Exception:
        queued_version = 0

    if queued_version > getTrajVersion(traj):
        raise ValueError("A newer solution of {:s} is in the queue".format(str(traj.traj_id)))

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



def claimedPath(root_dir, file_name):
    """ Path of a queued solution while it is solved. It is renamed out of the queue, so the correlator can
        queue the object again during the solve without the new input being taken for the one solved.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.

    Return:
        [str] The path.
    """

    return os.path.join(root_dir, QUEUE_DIR, file_name + CLAIMED_SUFFIX)



def moveQueueItem(root_dir, file_name, sub_dir, error_text=None):
    """ Move a claimed solution (see claimedPath()) into one of the folders of the queue (done or failed),
        with the error which made it fail.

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

    os.replace(claimedPath(root_dir, file_name), os.path.join(target_dir, file_name))

    attempts_path = os.path.join(queue_dir, file_name + ATTEMPTS_SUFFIX)
    if os.path.isfile(attempts_path):
        os.remove(attempts_path)



def releaseClaims(root_dir):
    """ Put the solutions which a stopped queue processor was solving back into the queue, unless the
        correlator queued the object again since, put back the solved objects whose replacement it
        interrupted, and delete the solutions it left half written in the work folder. Call it only while
        holding the lock of the queue.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
    """

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    if not os.path.isdir(queue_dir):
        return

    for claimed_name in os.listdir(queue_dir):
        if not claimed_name.endswith(CLAIMED_SUFFIX):
            continue

        # A new input of the object, which the correlator may write at any time, is kept, and starts with no
        #   solves counted
        file_name = claimed_name[:-len(CLAIMED_SUFFIX)]
        if not renameNoReplace(os.path.join(queue_dir, claimed_name), os.path.join(queue_dir, file_name)):
            os.remove(os.path.join(queue_dir, claimed_name))
            if os.path.isfile(os.path.join(queue_dir, file_name + ATTEMPTS_SUFFIX)):
                os.remove(os.path.join(queue_dir, file_name + ATTEMPTS_SUFFIX))

    # Put back the solutions whose replacement was interrupted, then delete the rest
    work_dir = os.path.join(queue_dir, WORK_DIR)
    restoreReplacedDirs(work_dir)
    if os.path.isdir(work_dir):
        for name in os.listdir(work_dir):
            path = os.path.join(work_dir, name)
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)



def solveGeocentric(traj, root_dir, solver_kwargs=None, plots=True):
    """ Solve an object with the geocentric solver and write its solution into a folder of this process
        under the queue, from which publishSolution() moves it into the dated tree.

    Arguments:
        traj: [Trajectory object] Solved straight-line trajectory.
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default, in which case its
            defaults are used.
        plots: [bool] Save the plots. True by default.

    Return:
        (geo_traj, work_dir, out_dir):
            - geo_traj: [GeocentricTrajectory] The solution.
            - work_dir: [str] Folder to which the solution was written.
            - out_dir: [str] Folder of the solution in the dated tree.
    """

    # NOTE: Keep this import here, as the correlator uses this module and has to run without REBOUND, which only
    #   the geocentric solver needs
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

    return geo_traj, work_dir, out_dir



class InvalidFinalSolution(Exception):
    """ The queued solution failed the height or station separation check. """

    pass



def stopSolver(proc):
    """ Stop the solver and its Monte Carlo workers, even during a native integration.

    Arguments:
        proc: [Process] Solver started by solveQueueItem().
    """

    # On POSIX the solver leads its own process group once it starts running solveInProcess
    if hasattr(os, 'killpg'):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            # The time limit may expire before the solver has set up the group
            pass

    stopProcess(proc)



def solveQueuedFile(root_dir, file_name, solver_kwargs=None, plots=True):
    """ Load a claimed solution (see claimedPath()) and solve it, see solveGeocentric(). A failed height or
        station separation check raises InvalidFinalSolution.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default.
        plots: [bool] Save the plots. True by default.

    Return:
        (label, runtime, work_dir, out_dir):
            - label: [str] What the object most likely is.
            - runtime: [float] Time of the solve (s).
            - work_dir: [str] Folder to which the solution was written.
            - out_dir: [str] Folder of the solution in the dated tree.
    """

    # Imported here, as the correlator imports this module
    from wmpl.Trajectory.CorrelateEngine import finalSolutionError

    traj = loadPickle(*os.path.split(claimedPath(root_dir, file_name)))

    # Check the straight-line solution before starting the geocentric fit
    solution_error = finalSolutionError(traj)
    if solution_error is not None:
        raise InvalidFinalSolution(solution_error)

    geo_traj, work_dir, out_dir = solveGeocentric(traj, root_dir, solver_kwargs=solver_kwargs, plots=plots)

    return geo_traj.interpretation['label'], geo_traj.runtime, work_dir, out_dir



def solveInProcess(conn, root_dir, file_name, solver_kwargs, plots, log_file):
    """ Solve a claimed solution in a separate process, see solveQueuedFile(), and send back the result or
        the error. The printed progress of the solver goes to the log.

    Arguments:
        conn: [Connection] End of the pipe to send the result to.
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory, or None.
        plots: [bool] Save the plots.
        log_file: [str] Path to the log file, or None to log to the terminal only.
    """

    # Keep all workers in a group which the queue processor can stop without signalling itself
    if hasattr(os, 'setsid'):
        os.setsid()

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

    except InvalidFinalSolution as e:
        result = ('failed', "{:s}\n".format(str(e)))

    except Exception:
        result = ('failed', traceback.format_exc())

    conn.send(result)
    conn.close()



def solveQueueItem(root_dir, file_name, solver_kwargs=None, plots=True, max_attempts=MAX_ATTEMPTS, \
    separate_process=True, log_file=None, time_limit=TIME_LIMIT):
    """ Solve one queued solution, and move it to the done or the failed ones. The solution is renamed out of
        the queue while it is solved (see claimedPath()), so a new input of the same object queued meanwhile
        stays in the queue. A solve which is stopped leaves the solution in the queue, so it is solved again
        later, but one which was started max_attempts times without finishing fails. Only this process, which
        holds the lock of the queue, moves the solution into the dated tree. Solutions failing the height or
        station separation check or exceeding the time limit go to the failed ones.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.
        file_name: [str] File name of the queued solution.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default.
        plots: [bool] Save the plots. True by default.
        max_attempts: [int] Number of solves which may be started. MAX_ATTEMPTS by default.
        separate_process: [bool] Solve in a separate process, so a crash of the solver, or its memory, does
            not stop the queue processor, and CTRL-C stops it, which REBOUND takes over in a process which
            integrated. True by default.
        log_file: [str] Path to the log file, to which the separate process logs. None by default.
        time_limit: [float] Time after which the solve is stopped (s), only with a separate process. None
            for no limit. TIME_LIMIT by default.

    Return:
        [str] 'done', 'failed', or 'missing' if it is no longer in the queue.
    """

    queue_dir = os.path.join(root_dir, QUEUE_DIR)
    item_path = os.path.join(queue_dir, file_name)
    claimed_path = claimedPath(root_dir, file_name)
    attempts_path = item_path + ATTEMPTS_SUFFIX

    # Take the solution out of the queue
    try:
        os.replace(item_path, claimed_path)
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

            # Allow for the time it takes the solver to exit after sending its result
            try:
                start = time.monotonic()
                result = None
                if recv_conn.poll(time_limit):
                    try:
                        result = recv_conn.recv()
                    except EOFError:
                        pass

                    remaining = None
                    if time_limit is not None:
                        remaining = max(0.0, time_limit - (time.monotonic() - start))
                    proc.join(remaining)

                if proc.is_alive():
                    stopSolver(proc)
                    result = ('failed', "Time limit: the solve was stopped after {:.1f} minutes\n".format( \
                        time_limit/60.0))

            except KeyboardInterrupt:
                stopSolver(proc)
                raise

            finally:
                recv_conn.close()

            if result is None:
                result = ('failed', "The process of the solver stopped with the exit code {}\n".format( \
                    proc.exitcode))

        else:
            try:
                result = ('done', ) + solveQueuedFile(root_dir, file_name, solver_kwargs=solver_kwargs, \
                    plots=plots)
            except InvalidFinalSolution as e:
                result = ('failed', "{:s}\n".format(str(e)))
            except Exception:
                result = ('failed', traceback.format_exc())

        # Move the solution into the dated tree
        if result[0] == 'done':
            _, label, runtime, work_dir, out_dir = result
            try:
                replaceDir(work_dir, out_dir)
            except OSError:
                result = ('failed', traceback.format_exc())

    # A stop by the operator does not count as a solve, and the solution goes back into the queue unless the
    #   object was queued again
    except KeyboardInterrupt:
        writeFileAtomic(attempts_path, "{:d}\n".format(attempts))
        releaseClaims(root_dir)
        raise

    if result[0] == 'failed':
        log.warning("{:s}: the geocentric solver failed, moved to the failed ones:\n{:s}".format(file_name, \
            result[1]))
        moveQueueItem(root_dir, file_name, FAILED_DIR, error_text=result[1])
        return 'failed'

    log.info("{:s}: {:s}, solved in {:.0f} s, written to {:s}".format(file_name, label, runtime, out_dir))
    moveQueueItem(root_dir, file_name, DONE_DIR)

    return 'done'



def processQueue(root_dir, solver_kwargs=None, plots=True, max_attempts=MAX_ATTEMPTS, separate_process=True, \
    log_file=None, time_limit=TIME_LIMIT):
    """ Solve all queued solutions, oldest first.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        solver_kwargs: [dict] Keyword arguments of GeocentricTrajectory. None by default.
        plots: [bool] Save the plots. True by default.
        max_attempts: [int] Number of solves of a solution which may be started. MAX_ATTEMPTS by default.
        separate_process: [bool] Solve each in a separate process. True by default.
        log_file: [str] Path to the log file, to which the separate processes log. None by default.
        time_limit: [float] Time after which the solve of one object is stopped (s). TIME_LIMIT by default.

    Return:
        [dict] Number of solutions by the result of solveQueueItem().
    """

    # Put back the solutions of a stopped pass, as only this process solves the queue
    releaseClaims(root_dir)

    items = queueItems(root_dir)
    log.info("{:d} objects in the geocentric queue {:s}".format(len(items), os.path.join(root_dir, \
        QUEUE_DIR)))

    counts = {'done': 0, 'failed': 0, 'missing': 0}
    for i, file_name in enumerate(items):
        log.info("Solving {:s} ({:d}/{:d})...".format(file_name, i + 1, len(items)))
        result = solveQueueItem(root_dir, file_name, solver_kwargs=solver_kwargs, plots=plots, \
            max_attempts=max_attempts, separate_process=separate_process, log_file=log_file, \
            time_limit=time_limit)
        counts[result] += 1

    if items:
        log.info("Queue pass done: {:d} solved, {:d} failed".format(counts['done'], counts['failed']))

    return counts



def aggregateSolutions(root_dir, plots=True):
    """ Rebuild the summaries, the plots and the private index page of the geocentric solutions. An error is
        logged and does not stop the queue processor.

    Arguments:
        root_dir: [str] Root folder of the geocentric pipeline.

    Keyword arguments:
        plots: [bool] Save the plots. True by default.

    Return:
        [bool] False if the rebuild failed, True if the summaries were written or there is nothing to
            summarise yet.
    """

    from wmpl.Trajectory.GeocentricAggregate import aggregate

    # Nothing to summarise before the first solution
    if not os.path.isdir(os.path.join(root_dir, TRAJECTORIES_DIR)):
        return True

    try:
        return aggregate(root_dir, plots=plots) is not None

    except Exception:
        log.warning("The geocentric summaries could not be written:\n{:s}".format(traceback.format_exc()))
        return False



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

    arg_parser.add_argument('--timelimit', metavar='MINUTES', type=float, default=TIME_LIMIT/60.0, \
        help="Minutes after which the solve of one object is stopped and the object is moved to the failed ones. {:.0f} by default.".format(TIME_LIMIT/60.0))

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
    if not np.isfinite(cml_args.timelimit) or (cml_args.timelimit <= 0):
        arg_parser.error("--timelimit must be a positive number of minutes")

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

    # Options of the geocentric solver, its defaults unless given
    solver_kwargs = {'cores': cml_args.cores, 'density_shape_mc': not cml_args.nodensitymc}
    if cml_args.mcruns is not None:
        solver_kwargs['mc_runs'] = cml_args.mcruns
    if cml_args.densityruns is not None:
        solver_kwargs['mc_runs_density'] = cml_args.densityruns

    # Rebuild the summaries at the start, and until a rebuild succeeds after the solutions changed
    aggregate_pending = not cml_args.noaggregate
    try:
        while True:

            t_start = time.time()

            # The printed progress of the solver and of the summaries goes into the log
            try:
                with contextlib.redirect_stdout(LogStream(log)):
                    counts = geo_correlate.processQueue(root_dir, solver_kwargs=solver_kwargs, \
                        plots=(not cml_args.noplots), log_file=log_file, \
                        time_limit=60.0*cml_args.timelimit)

                    if (not cml_args.noaggregate) and (counts['done'] or counts['failed']):
                        aggregate_pending = True

                    if aggregate_pending:
                        aggregate_pending = not geo_correlate.aggregateSolutions(root_dir, \
                            plots=(not cml_args.noplots))

            # An error of the file system stops the pass, and the next pass tries again in the auto mode
            except Exception:
                log.warning("The pass of the queue stopped on an error:\n{:s}".format(traceback.format_exc()))
                if not cml_args.auto:
                    sys.exit(1)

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
