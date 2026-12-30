""" Tests of the queue of the geocentric pipeline and of its processor, which solves the queued objects bound
    to the Earth and writes them into the dated tree.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricCorrelate.py -v
"""

from __future__ import print_function, division, absolute_import

import multiprocessing
import os
import pickle
import subprocess
import sys
import time
import types

import matplotlib
matplotlib.use('Agg')

import pytest

import wmpl.Trajectory.GeocentricCorrelate as GeocentricCorrelateModule
import wmpl.Trajectory.GeocentricTrajectory as GeocentricModule
from wmpl.Trajectory.GeocentricAggregate import SUMMARY_DIR
from wmpl.Trajectory.GeocentricCorrelate import ATTEMPTS_SUFFIX, DONE_DIR, ERROR_SUFFIX, FAILED_DIR, \
    CLAIMED_SUFFIX, LOCK_FILE, MAX_ATTEMPTS, QUEUE_DIR, aggregateSolutions, lockQueue, processQueue, \
    queueItems, queueName, queueTrajectory, releaseClaims, solutionDir, solveQueueItem
from wmpl.Trajectory.Orbit import Orbit
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry
from wmpl.Utils.OSTools import unlockFileProcess
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.Tests.LockTestHelpers import holdLock, wmplEnv
from wmpl.Utils.Tests.OptionalModules import requires_rebound



# Reference time of the test object, 2026-12-03 05:00 UTC
JDT_REF = 2461377.7083333335

# Name of the queued object whose solve does not end, and of the file to which its worker process writes its
#   process ID
SLOW_NAME = "20261203050000_SlOwW_trajectory.pickle"
WORKER_PID_FILE = "worker.pid"



def testCorrelatorRunsWithoutRebound():
    """ The correlator can be imported and started if REBOUND and REBOUNDx are not installed, as there is no
        REBOUNDx for some systems.
    """

    code = "import runpy, sys; sys.modules['rebound'] = sys.modules['reboundx'] = None; " \
        "sys.argv = ['CorrelateRMS', '--help']; " \
        "runpy.run_module('wmpl.Trajectory.CorrelateRMS', run_name='__main__')"
    result = subprocess.run([sys.executable, '-c', code], env=wmplEnv(), stdout=subprocess.PIPE, \
        stderr=subprocess.STDOUT, universal_newlines=True)

    assert result.returncode == 0, result.stdout
    assert '--mcmode' in result.stdout



class _FakeGeocentric(object):
    def __init__(self, traj, **kwargs):
        """ A stand-in for the geocentric solver, which writes a report and a pickle of the given text. """

        self.traj = traj
        self.kwargs = kwargs
        self.measurements = types.SimpleNamespace(jd_ref=traj.jdt_ref)
        self.interpretation = {'label': "artificial re-entry"}
        self.runtime = 1.0



    def run(self):
        """ Call the action of the test, which may fail. """

        _FakeGeocentric.action(self)

        return self



    def saveReport(self, dir_path, file_prefix, plots=True):
        """ Write the files of the solution. """

        os.makedirs(dir_path)
        for suffix in ["_geocentric_report.txt", "_geocentric_trajectory.pickle"]:
            with open(os.path.join(dir_path, file_prefix + suffix), 'w') as f:
                f.write(_FakeGeocentric.text)



def _noAction(geo_traj):
    """ The fake solver succeeds. """

    pass



def _queuedTraj(traj_id="20261203050000_AbCdE"):
    """ A simple solution to queue. """

    orbit = Orbit()
    orbit.v_avg = 7900.0

    observations = [types.SimpleNamespace(lat=0.7, lon=lon, ignore_station=False) for lon in (0.0, 0.01)]
    return types.SimpleNamespace(traj_id=traj_id, observations=observations, jdt_ref=JDT_REF, \
        obs_ids=['o1', 'o2'], \
        rbeg_ele=100000.0, rend_ele=80000.0, orbit=orbit)



@pytest.fixture
def fakeSolver(monkeypatch):
    """ Replace the geocentric solver by the fake one, which succeeds and writes 'first'. """

    _FakeGeocentric.action = staticmethod(_noAction)
    _FakeGeocentric.text = "first"
    monkeypatch.setattr(GeocentricModule, 'GeocentricTrajectory', _FakeGeocentric)

    return _FakeGeocentric



def testQueueReplacesTheQueuedSolution(tmp_path):
    """ A solution queued again replaces the queued one, and no temporary file is left in the queue. """

    root = str(tmp_path)
    traj = _queuedTraj()
    queueTrajectory(traj, root)
    traj.obs_ids = ['o1', 'o2', 'o3']
    queueTrajectory(traj, root)

    assert queueItems(root) == [queueName(traj)]
    assert os.listdir(os.path.join(root, QUEUE_DIR)) == [queueName(traj)]

    # A solution without an ID cannot be queued
    with pytest.raises(ValueError):
        queueTrajectory(_queuedTraj(traj_id=None), root)



def testPicklesAreQueuedByHand(tmp_path):
    """ The command line puts trajectory pickles into the queue, with a trajectory ID if they have none. """

    traj = _queuedTraj(traj_id=None)
    for name in ['rbeg_lat', 'rbeg_lon', 'rbeg_ele', 'rend_lat', 'rend_lon', 'rend_ele']:
        setattr(traj, name, 0.5)
    savePickle(traj, str(tmp_path), "20261203_050000_trajectory.pickle")

    result = subprocess.run([sys.executable, '-m', 'wmpl.Trajectory.GeocentricCorrelate', str(tmp_path), \
        '--add', os.path.join(str(tmp_path), "20261203_050000_trajectory.pickle")], env=wmplEnv(), \
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert result.returncode == 0, result.stdout

    root = os.path.join(str(tmp_path), "geocentric")
    items = queueItems(root)
    assert (len(items) == 1) and items[0].startswith("20261203050000_")



def testQueuedSolutionIsSolvedIntoTheDatedTree(tmp_path, fakeSolver):
    """ A queued solution is solved into trajectories/YYYY/YYYYMM/YYYYMMDD/<id>/ and moved to the done ones,
        and a second solve replaces the folder of the first.
    """

    root = str(tmp_path)
    traj = _queuedTraj()
    queueTrajectory(traj, root)

    counts = processQueue(root, solver_kwargs={'cores': 2}, separate_process=False)
    assert counts['done'] == 1

    out_dir = solutionDir(root, traj)
    assert out_dir == os.path.join(root, "trajectories", "2026", "202612", "20261203", traj.traj_id)
    assert sorted(os.listdir(out_dir)) == ["20261203_050000_geocentric_report.txt", \
        "20261203_050000_geocentric_trajectory.pickle"]
    assert queueItems(root) == []
    assert os.path.isfile(os.path.join(root, QUEUE_DIR, DONE_DIR, queueName(traj)))
    assert not os.path.exists(os.path.join(root, QUEUE_DIR, queueName(traj) + ATTEMPTS_SUFFIX))

    # Solved again, the new solution replaces the old one, and nothing is left in the work folder
    fakeSolver.text = "second"
    queueTrajectory(traj, root)
    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'done'
    with open(os.path.join(out_dir, "20261203_050000_geocentric_report.txt")) as f:
        assert f.read() == "second"
    assert os.listdir(os.path.join(root, QUEUE_DIR, "work")) == []



def testFailedSolveMovesToTheFailedOnes(tmp_path, fakeSolver):
    """ A solution on which the solver fails is moved to the failed ones, with the error. """

    def _fail(geo_traj):
        raise ValueError("the fit diverged")

    fakeSolver.action = staticmethod(_fail)

    root = str(tmp_path)
    traj = _queuedTraj()
    queueTrajectory(traj, root)

    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'failed'
    failed_dir = os.path.join(root, QUEUE_DIR, FAILED_DIR)
    assert os.path.isfile(os.path.join(failed_dir, queueName(traj)))
    with open(os.path.join(failed_dir, queueName(traj) + ERROR_SUFFIX)) as f:
        assert "the fit diverged" in f.read()
    assert queueItems(root) == []
    assert not os.path.isdir(solutionDir(root, traj))



def testStoppedSolveStaysQueued(tmp_path, fakeSolver):
    """ A solve stopped by the operator leaves the solution in the queue and does not count, while the solves
        which were started and never finished (the process was killed) make it fail after MAX_ATTEMPTS.
    """

    def _stop(geo_traj):
        raise KeyboardInterrupt()

    fakeSolver.action = staticmethod(_stop)

    root = str(tmp_path)
    traj = _queuedTraj()
    queueTrajectory(traj, root)
    attempts_path = os.path.join(root, QUEUE_DIR, queueName(traj) + ATTEMPTS_SUFFIX)

    with pytest.raises(KeyboardInterrupt):
        solveQueueItem(root, queueName(traj), separate_process=False)

    assert queueItems(root) == [queueName(traj)]
    with open(attempts_path) as f:
        assert int(f.read()) == 0

    # A process killed during the solve leaves the count, and the solve is started again
    fakeSolver.action = staticmethod(_noAction)
    with open(attempts_path, 'w') as f:
        f.write("{:d}\n".format(MAX_ATTEMPTS - 1))
    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'done'

    # After MAX_ATTEMPTS killed solves it fails without a solve
    queueTrajectory(traj, root)
    with open(attempts_path, 'w') as f:
        f.write("{:d}\n".format(MAX_ATTEMPTS))
    fakeSolver.action = staticmethod(_stop)
    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'failed'
    assert os.path.isfile(os.path.join(root, QUEUE_DIR, FAILED_DIR, queueName(traj)))
    assert not os.path.exists(attempts_path)



def testSolutionQueuedAgainDuringTheSolveStaysQueued(tmp_path, fakeSolver):
    """ A solution which the correlator queued again while the old one was solved (e.g. with more
        observations) stays in the queue, whether the old solve succeeds or fails, and the old one is moved
        to the done or failed ones.
    """

    root = str(tmp_path)
    traj = _queuedTraj()

    def _requeue(geo_traj):
        traj.obs_ids.append('o{:d}'.format(len(traj.obs_ids) + 1))
        queueTrajectory(traj, root)

    def _requeueAndFail(geo_traj):
        _requeue(geo_traj)
        raise ValueError("the fit diverged")

    for action, result in [(_requeue, 'done'), (_requeueAndFail, 'failed')]:

        traj.obs_ids = ['o1', 'o2']
        queueTrajectory(traj, root)
        fakeSolver.action = staticmethod(action)
        assert solveQueueItem(root, queueName(traj), separate_process=False) == result

        # The new input is in the queue, the solved one in the done or failed ones
        assert queueItems(root) == [queueName(traj)]
        sub_dir = DONE_DIR if result == 'done' else FAILED_DIR
        with open(os.path.join(root, QUEUE_DIR, sub_dir, queueName(traj)), 'rb') as f:
            assert pickle.load(f).obs_ids == ['o1', 'o2']

        os.remove(os.path.join(root, QUEUE_DIR, queueName(traj)))



class _ExitOnLoad(object):
    def __reduce__(self):
        """ Stop the process which loads the pickle, as a crash of the solver would. """

        return (os._exit, (3, ))



def testCrashOfTheSolverProcessFailsTheSolution(tmp_path):
    """ A solve whose process dies without a result is moved to the failed ones, with the exit code, and the
        queue processor goes on.
    """

    root = str(tmp_path)
    queue_dir = os.path.join(root, QUEUE_DIR)
    savePickle(_ExitOnLoad(), queue_dir, "20261203050000_AbCdE_trajectory.pickle")

    assert solveQueueItem(root, "20261203050000_AbCdE_trajectory.pickle") == 'failed'
    with open(os.path.join(queue_dir, FAILED_DIR, "20261203050000_AbCdE_trajectory.pickle" \
        + ERROR_SUFFIX)) as f:
        assert "exit code 3" in f.read()



def testOnlyOneProcessorRunsOnAQueue(tmp_path):
    """ A second queue processor does not get the lock of the queue while the first one holds it. """

    lock_dir = str(tmp_path)
    holder = holdLock(os.path.join(lock_dir, LOCK_FILE), 30.0)

    try:
        assert lockQueue(lock_dir, wait=1.0) is None

    finally:
        holder.kill()
        holder.wait()

    lock_file = lockQueue(lock_dir, wait=10.0)
    assert lock_file
    unlockFileProcess(lock_file)



@requires_rebound
def testQueuedObjectIsSolvedAndSummarised(tmp_path):
    """ A synthetic slow meteor below the escape speed, queued as the correlator does, is solved by the
        geocentric solver into the dated tree, and the summaries list it.
    """

    reentry = GeocentricReentry(20.0, 30.0, 90.0, 45.0, 10.6, 0.02, density_along_track=True)
    traj, _, _ = observeReentry(reentry, 4, 7)
    traj.run()

    root = str(tmp_path)
    queueTrajectory(traj, root)
    counts = processQueue(root, solver_kwargs={'mc_runs': 2, 'mc_runs_density': 2, \
        'drag_models': ['constant'], 'encounter_days': 10.0, 'verbose': False}, plots=False)

    assert counts['done'] == 1
    out_dir = solutionDir(root, traj)
    assert len([file_name for file_name in os.listdir(out_dir) \
        if file_name.endswith("_geocentric_trajectory.pickle")]) == 1

    assert aggregateSolutions(root, plots=False)
    with open(os.path.join(root, SUMMARY_DIR, "geocentric_summary_all.txt")) as f:
        assert str(traj.traj_id) in f.read()



def testNoSummariesBeforeTheFirstSolution(tmp_path):
    """ The summaries are not written, and no error is printed, before anything was solved. """

    root = str(tmp_path)
    assert aggregateSolutions(root)
    assert not os.path.isdir(os.path.join(root, SUMMARY_DIR))



def testClaimsOfAStoppedProcessorAreReleased(tmp_path):
    """ The solutions which a stopped processor was solving go back into the queue, unless the object was
        queued again, and the solutions it left half written are deleted.
    """

    root = str(tmp_path)
    queue_dir = os.path.join(root, QUEUE_DIR)
    left_dir = os.path.join(queue_dir, "work", "20261203050000_AbCdE.1234")
    os.makedirs(left_dir)
    savePickle(_queuedTraj(), left_dir, "half_written.pickle")

    # One claimed solution alone, and one queued again meanwhile
    for traj_id, queued_again in [("20261203050000_AbCdE", False), ("20261203060000_FgHiJ", True)]:
        traj = _queuedTraj(traj_id=traj_id)
        savePickle(traj, queue_dir, queueName(traj) + CLAIMED_SUFFIX)
        if queued_again:
            traj.obs_ids = ['o1', 'o2', 'o3']
            queueTrajectory(traj, root)

    releaseClaims(root)

    assert os.listdir(os.path.join(queue_dir, "work")) == []
    assert sorted(os.listdir(queue_dir)) == ["20261203050000_AbCdE_trajectory.pickle", \
        "20261203060000_FgHiJ_trajectory.pickle", "work"]
    with open(os.path.join(queue_dir, "20261203060000_FgHiJ_trajectory.pickle"), 'rb') as f:
        assert pickle.load(f).obs_ids == ['o1', 'o2', 'o3']



def testInterruptedReplacementIsPutBack(tmp_path):
    """ A solved object whose replacement by a new solution was interrupted between its two renames is put
        back into the tree when the claims are released, instead of being deleted with the work folder.
    """

    root = str(tmp_path)
    traj = _queuedTraj()
    out_dir = solutionDir(root, traj)
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "20261203_050000_geocentric_report.txt"), 'w') as f:
        f.write("old")

    # The state replaceDir() leaves between moving the old solution out and the new one in
    work_dir = os.path.join(root, QUEUE_DIR, "work", "20261203050000_AbCdE.1234")
    os.makedirs(work_dir)
    replaced = work_dir + ".old"
    with open(replaced + ".target", 'w') as f:
        f.write(out_dir)
    os.rename(out_dir, replaced)

    releaseClaims(root)

    assert os.listdir(out_dir) == ["20261203_050000_geocentric_report.txt"]
    assert os.listdir(os.path.join(root, QUEUE_DIR, "work")) == []



def testQueueRejectsColocatedStations(tmp_path, fakeSolver):
    """ A queued fit supported by two cameras at the same site is rejected before the solve. """

    root = str(tmp_path)
    traj = _queuedTraj()
    traj.observations[1].lon = traj.observations[0].lon
    queueTrajectory(traj, root)
    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'failed'
    with open(os.path.join(root, QUEUE_DIR, FAILED_DIR, queueName(traj) + ERROR_SUFFIX)) as f:
        assert "5.0 km apart" in f.read()



def testSolutionOutsideTheLimitsIsNotSolved(tmp_path, fakeSolver):
    """ A queued solution which ends below 10 km (or begins below 50 km), or is slower than 3 km/s, is moved to
        the failed ones with the reason, without a solve, while one within the limits is solved.
    """

    calls = []
    fakeSolver.action = staticmethod(lambda geo_traj: calls.append(geo_traj.traj.traj_id))

    root = str(tmp_path)
    failed_dir = os.path.join(root, QUEUE_DIR, FAILED_DIR)
    for traj_id, ht_beg, ht_end in [("20261216113113_EXlr3", 4.1, 3.3), ("20261203050000_AbCdE", 45.0, 30.0)]:

        traj = _queuedTraj(traj_id=traj_id)
        traj.rbeg_ele, traj.rend_ele = 1000*ht_beg, 1000*ht_end
        queueTrajectory(traj, root)

        assert solveQueueItem(root, queueName(traj), separate_process=False) == 'failed'
        assert os.path.isfile(os.path.join(failed_dir, queueName(traj)))
        with open(os.path.join(failed_dir, queueName(traj) + ERROR_SUFFIX)) as f:
            assert "heights outside the allowed range: begin {:.1f} km, end {:.1f} km".format(ht_beg, \
                ht_end) in f.read()
        assert not os.path.isdir(solutionDir(root, traj))

    # A solution with an impossible average speed is not solved either
    traj = _queuedTraj(traj_id="20261203070000_KlMnO")
    traj.orbit.v_avg = 2000.0
    queueTrajectory(traj, root)
    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'failed'
    with open(os.path.join(failed_dir, queueName(traj) + ERROR_SUFFIX)) as f:
        assert "Average velocity outside range" in f.read()

    assert calls == []

    # A solution within the limits is solved
    traj = _queuedTraj(traj_id="20261203060000_FgHiJ")
    traj.rbeg_ele, traj.rend_ele = 90000.0, 40000.0
    queueTrajectory(traj, root)
    assert solveQueueItem(root, queueName(traj), separate_process=False) == 'done'
    assert calls == [traj.traj_id]



# The real solve of a claimed solution, which the slow solve calls for the other objects
_real_solve = GeocentricCorrelateModule.solveQueuedFile



def _recordPidAndSleep(pid_path):
    """ Write the process ID into the given file and sleep for longer than any test. """

    with open(pid_path, 'w') as f:
        f.write("{:d}\n".format(os.getpid()))

    time.sleep(600)



def _neverEndingSolve(root_dir, file_name, solver_kwargs=None, plots=True):
    """ A solve which waits for a worker process which never finishes, as the Monte Carlo runs of the
        geocentric solver do. Any other object than SLOW_NAME is solved by the real function.
    """

    if file_name != SLOW_NAME:
        return _real_solve(root_dir, file_name, solver_kwargs=solver_kwargs, plots=plots)

    with multiprocessing.get_context('spawn').Pool(1) as pool:
        pool.apply(_recordPidAndSleep, (os.path.join(root_dir, WORKER_PID_FILE), ))



def _solveInProcessSlowly(conn, root_dir, file_name, solver_kwargs, plots, log_file):
    """ The process of the solver of the queue processor, with a solve of SLOW_NAME which never ends. """

    GeocentricCorrelateModule.solveQueuedFile = _neverEndingSolve
    GeocentricCorrelateModule.solveInProcess(conn, root_dir, file_name, solver_kwargs, plots, log_file)



def _processRuns(pid):
    """ Check whether a process runs (and is not a zombie). """

    try:
        with open("/proc/{:d}/stat".format(pid)) as f:
            return f.read().split(')')[-1].split()[0] != 'Z'

    except (IOError, OSError):
        return False



@pytest.mark.skipif(not sys.platform.startswith('linux'), reason="Checks worker status in /proc")
def testSolveOverTheTimeLimitIsStopped(tmp_path, monkeypatch):
    """ A solve which takes longer than the time limit is stopped together with its worker processes, the
        object is moved to the failed ones with the reason, and the queue processor goes on with the next one.
    """

    monkeypatch.setattr(GeocentricCorrelateModule, 'solveInProcess', _solveInProcessSlowly)

    root = str(tmp_path)
    queue_dir = os.path.join(root, QUEUE_DIR)
    savePickle(_queuedTraj(traj_id="20261203050000_SlOwW"), queue_dir, SLOW_NAME)

    # The next object in the queue, which fails quickly on its heights
    traj = _queuedTraj(traj_id="20261203060000_FgHiJ")
    traj.rbeg_ele, traj.rend_ele = 4100.0, 3300.0
    savePickle(traj, queue_dir, queueName(traj))
    os.utime(os.path.join(queue_dir, queueName(traj)), (time.time() + 10, time.time() + 10))

    t_start = time.time()
    counts = processQueue(root, time_limit=15.0)
    assert time.time() - t_start < 120.0

    assert counts['failed'] == 2
    with open(os.path.join(queue_dir, FAILED_DIR, SLOW_NAME + ERROR_SUFFIX)) as f:
        assert "Time limit" in f.read()
    with open(os.path.join(queue_dir, FAILED_DIR, queueName(traj) + ERROR_SUFFIX)) as f:
        assert "heights outside the allowed range" in f.read()
    assert not os.path.exists(os.path.join(queue_dir, SLOW_NAME + ATTEMPTS_SUFFIX))

    # The worker process of the stopped solve does not run on
    with open(os.path.join(root, WORKER_PID_FILE)) as f:
        worker_pid = int(f.read())
    for _ in range(50):
        if not _processRuns(worker_pid):
            break
        time.sleep(0.2)
    assert not _processRuns(worker_pid)
