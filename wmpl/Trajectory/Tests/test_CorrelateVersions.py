""" Tests of the correlator with several solutions of the same trajectory, which have the same ID and
    different versions.
"""

from __future__ import print_function, division, absolute_import

import os
import types

import numpy as np
import pytest

from wmpl.Trajectory.AggregateAndPlot import bestSolution
from wmpl.Trajectory.CorrelateEngine import MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2, \
    TrajectoryConstraints, TrajectoryCorrelator
from wmpl.Trajectory.CorrelateRMS import TrajectoryReduced
from wmpl.Trajectory.GeocentricCorrelate import QUEUE_DIR, queueItems, queueTrajectory
from wmpl.Trajectory.Tests.test_CorrelateDistributed import _addTrajRow, _fakeTraj, _makeNodeHome, \
    _makeParent
from wmpl.Trajectory.Tests.test_CorrelateGeocentricRouting import _boundTraj, _keepFileName, \
    _matched
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.remoteDataHandling import UPLOAD_COMPLETE_MARKER, makeDispatchedPhase1Name


# Reference Julian date, folder and file name of the trajectory
JDT_REF = 2461003.5
LONG_NAME = '20261203_020000.000_CA'
FILE_NAME = LONG_NAME[:15]
PICKLE_NAME = FILE_NAME + '_trajectory.pickle'
INPUT_NAME = LONG_NAME + '_trajectory.pickle'
TRAJ_DIR = os.path.join('trajectories', '2026', '202612', '20261203', LONG_NAME)

# Token of the assignment to a child node
TOKEN = 'token'



def setDatabaseValues(traj):
    """ Set the values of a light solution which are written to the database.

    Arguments:
        traj: [object] The trajectory, with its reference Julian date.
    """

    traj.state_vect_mini, traj.radiant_eci_mini = np.array([0.0, 0.0, 6471000.0]), np.array([0.0, 0.0, 1.0])
    traj.v_init, traj.v_avg, traj.v0z, traj.gravity_factor = 30000.0, 29000.0, -20000.0, 1.0
    traj.rbeg_lat, traj.rbeg_lon, traj.rbeg_jd = 0.7, -1.4, traj.jdt_ref
    traj.rend_lat, traj.rend_lon, traj.rend_jd = 0.7, -1.4, traj.jdt_ref



def makeTraj(version, output_dir, phase_1_only=True):
    """ Make a light solution of the trajectory.

    Arguments:
        version: [int] Version of the solution.
        output_dir: [str] Output directory of the correlator.

    Keyword arguments:
        phase_1_only: [bool] Solution without the Monte Carlo phase. True by default.

    Return:
        [object] The trajectory.
    """

    traj = _fakeTraj('meteor', LONG_NAME, jdt_ref=JDT_REF, phase_1_only=phase_1_only)
    traj.traj_version = version
    traj.assignment_token = TOKEN
    setDatabaseValues(traj)
    traj.output_dir = os.path.join(output_dir, TRAJ_DIR)
    traj.traj_file_path = os.path.join(traj.output_dir, PICKLE_NAME)

    return traj



@pytest.fixture
def makeCorrelator(tmp_path, monkeypatch):
    """ Make data handles of the correlator, whose trajectories are saved in one folder.

    Arguments:
        tmp_path: [Path] Temporary folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.

    Return:
        [function] Makes a data handle with the given mode of the correlator and child nodes.
    """

    handles = []

    def _make(mc_mode, nodes=()):

        # Let the light trajectories pass the check of the loader
        monkeypatch.setattr('wmpl.Trajectory.CorrelateRMS.Trajectory', type(_fakeTraj('a', LONG_NAME)))

        dh = _makeParent(str(tmp_path), nodes, mcmode=mc_mode)
        monkeypatch.setattr(dh, 'generateTrajOutputDirectoryPath', lambda traj, make_dirs=False: \
            os.path.join(dh.output_dir, TRAJ_DIR))
        os.makedirs(os.path.join(dh.output_dir, TRAJ_DIR), exist_ok=True)
        handles.append(dh)

        return dh


    yield _make

    for dh in handles:
        dh.trajectory_db.closeTrajDatabase()
        dh.observations_db.closeObsDatabase()
        dh.candidate_db.closeCandDatabase()



def publish(dh, version, status=1, claim_owner=None, claim_token=None, queued=True):
    """ Save a solution to the disk, the database and the queue of the Monte Carlo phase.

    Arguments:
        dh: [RMSDataHandle object] The data handle.
        version: [int] Version of the solution.

    Keyword arguments:
        status: [int] Status in the database. Active by default.
        claim_owner: [str] Owner of the claim. None by default.
        claim_token: [str] Token of the assignment to a child node. None by default.
        queued: [bool] Save the input of the Monte Carlo phase. True by default.
    """

    traj = makeTraj(version, dh.output_dir)
    savePickle(traj, traj.output_dir, PICKLE_NAME)
    if queued:
        savePickle(traj, dh.phase1_dir, INPUT_NAME)

    _addTrajRow(dh, 'meteor', JDT_REF, status=status, rel_path=os.path.join(TRAJ_DIR, PICKLE_NAME), \
        claim_owner=claim_owner, claim_token=claim_token)
    dh.trajectory_db.dbhandle.execute('update trajectories set traj_version=?', (version,))
    dh.trajectory_db.dbhandle.commit()



def getState(dh):
    """ Read which versions are on the disk, in the queue and in the database.

    Arguments:
        dh: [RMSDataHandle object] The data handle.

    Return:
        [tuple] Version in the folder and in the queue (None if there is no file), and the version, status and
            claim owner in the database.
    """

    versions = []
    for dir_path, file_name in ((os.path.join(dh.output_dir, TRAJ_DIR), PICKLE_NAME), \
        (dh.phase1_dir, INPUT_NAME)):

        has_file = os.path.isfile(os.path.join(dir_path, file_name))
        versions.append(loadPickle(dir_path, file_name).traj_version if has_file else None)

    row = dh.trajectory_db.dbhandle.execute('select ifnull(traj_version, 1), status, claim_owner from ' \
        'trajectories').fetchone()

    return tuple(versions) + tuple(row)



@pytest.mark.parametrize('mc_mode', [MCMODE_CANDS | MCMODE_PHASE1, MCMODE_PHASE2])
def testRemovalKeepsTheNewerSolution(makeCorrelator, mc_mode):
    """ Check that the removal of a solution keeps the files and the row of a newer one in its folder. """

    dh = makeCorrelator(mc_mode)
    publish(dh, 2)
    state = getState(dh)

    dh.removeTrajectory(makeTraj(1, dh.output_dir), remove_phase1=True)
    assert getState(dh) == state == (2, 2, 2, 1, None)

    # The solution itself is removed, and the row is only kept by the Monte Carlo process
    dh.removeTrajectory(makeTraj(2, dh.output_dir), remove_phase1=True)
    assert getState(dh) == ((None, 2, 2, 1, None) if mc_mode == MCMODE_PHASE2 else (None, None, 2, 0, None))



def testRemovalOfAMovedSolution(makeCorrelator):
    """ Check that the Monte Carlo process keeps the folder of a newer solution if the older one moved. """

    dh = makeCorrelator(MCMODE_PHASE2)
    publish(dh, 2)
    traj = makeTraj(1, dh.output_dir)
    traj.traj_file_path = os.path.join(traj.output_dir, 'moved_trajectory.pickle')

    dh.removeTrajectory(traj)
    assert getState(dh) == (2, 2, 2, 1, None)

    traj.traj_version = 2
    dh.removeTrajectory(traj)
    assert getState(dh) == (None, 2, 2, 1, None)



def testWithdrawnSolution(makeCorrelator):
    """ Check that only the withdrawn solution is deleted. """

    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    publish(dh, 2)

    dh.withdrawTrajectory(makeTraj(1, dh.output_dir))
    assert getState(dh) == (2, 2, 2, 1, None)

    dh.withdrawTrajectory(makeTraj(2, dh.output_dir))
    assert dh.trajectory_db.getTrajStatus('meteor') is None



@pytest.mark.parametrize('status, claim_owner', [(0, None), (1, None), (2, 'local')])
def testOldInputIsRetired(makeCorrelator, status, claim_owner):
    """ Check that the queued input of an older solution neither claims the newer one nor stays in the queue.
    """

    dh = makeCorrelator(MCMODE_PHASE2)
    publish(dh, 2, status=status, claim_owner=claim_owner, queued=False)
    savePickle(makeTraj(1, dh.output_dir), dh.phase1_dir, INPUT_NAME)

    dh.loadPhase1Trajectories()
    assert dh.phase1Trajectories == []
    assert getState(dh) == (2, None, 2, status, claim_owner)



def testOldInputKeepsTheProcessedOne(makeCorrelator):
    """ Check that the retired input of an older solution does not replace the processed one of the newer. """

    dh = makeCorrelator(MCMODE_PHASE2)
    publish(dh, 2, queued=False)
    processed_dir = os.path.join(dh.phase1_dir, 'processed')
    savePickle(makeTraj(2, dh.output_dir), processed_dir, INPUT_NAME)
    savePickle(makeTraj(1, dh.output_dir), dh.phase1_dir, INPUT_NAME)

    dh.loadPhase1Trajectories()
    assert loadPickle(processed_dir, INPUT_NAME).traj_version == 2
    assert getState(dh) == (2, None, 2, 1, None)



@pytest.mark.parametrize('status, claim_owner', [(0, None), (1, None), (2, 'local')])
def testNewInputReplacesTheOldRow(makeCorrelator, status, claim_owner):
    """ Check that the input of a newer solution, whose row was not written, replaces the row of the older one
        when no run holds it.
    """

    dh = makeCorrelator(MCMODE_PHASE2)
    publish(dh, 1, status=status, claim_owner=claim_owner, queued=False)
    savePickle(makeTraj(2, dh.output_dir), dh.phase1_dir, INPUT_NAME)

    dh.loadPhase1Trajectories()
    if status == 2:
        assert dh.phase1Trajectories == []
        assert getState(dh) == (1, 2, 1, 2, 'local')
    else:
        assert [traj.traj_version for traj in dh.phase1Trajectories] == [2]
        assert getState(dh) == (1, 2, 2, 2, 'local')



def testEndOfAnOldMonteCarloRun(makeCorrelator):
    """ Check that a run of an older solution, which ends after the newer one was published, does not change
        the files, the claim and the input of the newer one.
    """

    dh = makeCorrelator(MCMODE_PHASE2)
    publish(dh, 1)
    dh.loadPhase1Trajectories()
    traj_old, = dh.phase1Trajectories
    assert getState(dh) == (1, 1, 1, 2, 'local')

    # The newer solution has the same observations, and its run has also started
    dh.trajectory_db.dbhandle.execute('delete from trajectories')
    publish(dh, 2, status=2, claim_owner='local')
    state = getState(dh)

    assert dh.isSupersededTrajectory('meteor', obs_ids=traj_old.obs_ids, traj_version=1)
    assert not dh.isSupersededTrajectory('meteor', obs_ids=traj_old.obs_ids, traj_version=2)
    assert not dh.trajectory_db.updateTrajectoryAfterMC(TrajectoryReduced(None, json_dict=dict( \
        dh.trajectory_db.getTrajById(dh.output_dir, 'meteor')[0], traj_version=1)))
    dh.markTrajAsProcessed(traj_old)
    assert getState(dh) == state == (2, 2, 2, 2, 'local')

    # The run of the newer solution releases its own claim
    traj_new = makeTraj(2, dh.output_dir)
    dh.markTrajAsProcessed(traj_new)
    assert getState(dh) == (2, None, 2, 1, None)



def testRejectedObservationsAreTriedAgain(makeCorrelator):
    """ Check that an observation which did not extend a solution is tried again with the next one. """

    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    publish(dh, 1)
    correlator = TrajectoryCorrelator(dh, TrajectoryConstraints(), None, data_in_j2000=True)

    first, second = makeTraj(1, dh.output_dir), makeTraj(2, dh.output_dir)
    correlator._addRejectedRebuildObs(first, ['c'])
    correlator._addRejectedRebuildObs(second, ['d'])
    assert correlator._getRejectedRebuildObs(first) == set(['c'])
    assert correlator._getRejectedRebuildObs(second) == set(['d'])

    # They are also read from the database by the next process
    correlator.rejected_rebuild_obs = {}
    assert correlator._getRejectedRebuildObs(first) == set(['c'])
    assert correlator._getRejectedRebuildObs(second) == set(['d'])



@pytest.mark.parametrize('version', [1, 2])
def testUploadedMonteCarloSolution(makeCorrelator, tmp_path, version):
    """ Check that a child node which solved an older solution neither replaces the newer one nor releases its
        claim, also with the token of the current assignment.
    """

    home = _makeNodeHome(str(tmp_path), 'node2')
    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1, nodes=[('node2', home, 200, 2)])
    publish(dh, 2, status=2, claim_owner='node2', claim_token=TOKEN, queued=False)

    # The solution and the receipt of the child
    upload_dir = os.path.join(home, 'files', 'trajectories', LONG_NAME)
    savePickle(makeTraj(version, dh.output_dir, phase_1_only=False), upload_dir, PICKLE_NAME)
    open(os.path.join(upload_dir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(makeTraj(version, dh.output_dir), os.path.join(home, 'files', 'phase1', 'processed'), \
        INPUT_NAME)
    dh.moveUploadedData()

    installed = loadPickle(os.path.join(dh.output_dir, TRAJ_DIR), PICKLE_NAME)
    assert installed.traj_version == 2
    assert not os.path.isdir(upload_dir)
    if version == 1:
        assert installed.phase_1_only
        assert getState(dh) == (2, None, 2, 2, 'node2')
    else:
        assert not installed.phase_1_only
        assert getState(dh) == (2, None, 2, 1, None)



def testOldUploadDoesNotHoldTheReceipt(makeCorrelator, tmp_path):
    """ Check that a late solution with an observation which the newer one does not have is discarded, so the
        receipt of the newer one, whose run failed, releases the claim.
    """

    home = _makeNodeHome(str(tmp_path), 'node2')
    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1, nodes=[('node2', home, 200, 2)])
    publish(dh, 2, status=2, claim_owner='node2', claim_token=TOKEN, queued=False)

    traj = makeTraj(1, dh.output_dir, phase_1_only=False)
    traj.obs_ids = ['a', 'c']
    upload_dir = os.path.join(home, 'files', 'trajectories', LONG_NAME)
    savePickle(traj, upload_dir, PICKLE_NAME)
    open(os.path.join(upload_dir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(makeTraj(2, dh.output_dir), os.path.join(home, 'files', 'phase1', 'processed'), INPUT_NAME)
    dh.moveUploadedData()

    assert not os.path.isdir(upload_dir)
    assert getState(dh) == (2, None, 2, 1, None)



def testClaimOfTheOlderSolutionBlocks(makeCorrelator):
    """ Check that a solution waits only for the run of an older one, also with the same observations. """

    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    publish(dh, 2, status=2, claim_owner='local')
    for version, blocked in ((1, False), (2, False), (3, True)):
        traj = makeTraj(version, dh.output_dir)
        assert dh.trajectory_db.isBlockedByLiveClaim(traj) == blocked
        assert dh.trajectory_db.isBlockedByLiveClaim(traj, orig_traj_id='meteor') == blocked



@pytest.mark.parametrize('version', [1, 2])
def testUploadedSimpleSolution(makeCorrelator, tmp_path, version):
    """ Check that a pending row waits for the files of its own version, and an upload of an older one is
        discarded.
    """

    home = _makeNodeHome(str(tmp_path), 'node1')
    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1, nodes=[('node1', home, 200, 1)])
    publish(dh, 1, queued=False)
    dh.trajectory_db.dbhandle.execute("update trajectories set traj_version=2, status=2, " \
        "claim_owner='importing'")
    dh.trajectory_db.dbhandle.commit()

    upload_dir = os.path.join(home, 'files', 'trajectories', LONG_NAME)
    savePickle(makeTraj(version, dh.output_dir), upload_dir, PICKLE_NAME)
    open(os.path.join(upload_dir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(makeTraj(version, dh.output_dir), os.path.join(home, 'files', 'phase1'), INPUT_NAME)
    dh.moveUploadedData()

    assert not os.path.isdir(upload_dir)
    assert not os.path.isfile(os.path.join(home, 'files', 'phase1', INPUT_NAME))
    assert getState(dh) == ((1, None, 2, 2, 'importing') if version == 1 else (2, 2, 2, 1, None))



@pytest.mark.parametrize('version, queued_version, expected', [
    (1, None, (2, None, 2, 2, 'node2')),
    (2, None, (2, 2, 2, 1, None)),
    (2, 1, (2, 2, 2, 1, None)),
    (3, 2, (2, 3, 2, 2, 'node2')),
    ])
def testInputTakenBackFromAChild(makeCorrelator, tmp_path, version, queued_version, expected):
    """ Check that an older input which a child node returns is discarded, and that a returned input replaces
        only an older one in the queue and releases only its own claim.
    """

    home = _makeNodeHome(str(tmp_path), 'node2')
    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1, nodes=[('node2', home, 200, 2)])
    publish(dh, 2, status=2, claim_owner='node2', claim_token=TOKEN, queued=False)
    if queued_version is not None:
        savePickle(makeTraj(queued_version, dh.output_dir), dh.phase1_dir, INPUT_NAME)

    child_dir = os.path.join(home, 'files', 'phase1')
    child_name = makeDispatchedPhase1Name(INPUT_NAME, 'meteor', token=TOKEN)
    savePickle(makeTraj(version, dh.output_dir), child_dir, child_name)
    dh.returnPhase1Input(child_dir, child_name, node_name='node2')

    assert not os.path.isfile(os.path.join(child_dir, child_name))
    assert getState(dh) == expected



@pytest.mark.parametrize('claim_token, status', [(TOKEN, 1), ('newer', 2)])
def testLeftoverInputOfASolvedTrajectory(makeCorrelator, tmp_path, claim_token, status):
    """ Check that taking back the input of a trajectory which already has its Monte Carlo solution releases
        the claim of that assignment, and not the one of a newer assignment.
    """

    home = _makeNodeHome(str(tmp_path), 'node2')
    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1, nodes=[('node2', home, 200, 2)])
    publish(dh, 1, status=2, claim_owner='node2', claim_token=claim_token, queued=False)
    dh.trajectory_db.dbhandle.execute('update trajectories set phase_1_only=0')
    dh.trajectory_db.dbhandle.commit()

    child_dir = os.path.join(home, 'files', 'phase1')
    child_name = makeDispatchedPhase1Name(INPUT_NAME, 'meteor', token=TOKEN)
    savePickle(makeTraj(1, dh.output_dir), child_dir, child_name)
    dh.returnPhase1Input(child_dir, child_name, node_name='node2')

    assert not os.path.isfile(os.path.join(child_dir, child_name))
    assert getState(dh)[1:4] == (None, 1, status)



@pytest.mark.parametrize('version', [1, 2])
def testMissingInputIsQueuedAgain(makeCorrelator, version):
    """ Check that only the receipt of the same version shows that a solution had its Monte Carlo run. """

    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    publish(dh, 2, queued=False)
    savePickle(makeTraj(version, dh.output_dir), os.path.join(dh.phase1_dir, 'processed'), INPUT_NAME)

    dh.requeueMissingPhase1Inputs((JDT_REF - 0.1, JDT_REF + 0.1), min_age_s=0)
    assert getState(dh) == (2, 2 if version == 1 else None, 2, 1, None)

    # The files of an older solution are not queued for the newer one
    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    for file_dir in (dh.phase1_dir, os.path.join(dh.phase1_dir, 'processed')):
        if os.path.isfile(os.path.join(file_dir, INPUT_NAME)):
            os.remove(os.path.join(file_dir, INPUT_NAME))
    savePickle(makeTraj(1, dh.output_dir), os.path.join(dh.output_dir, TRAJ_DIR), PICKLE_NAME)
    dh.requeueMissingPhase1Inputs((JDT_REF - 0.1, JDT_REF + 0.1), min_age_s=0)
    assert getState(dh) == (1, None, 2, 1, None)



def testFoldersOfTwoVersions(makeCorrelator):
    """ Check that a newer solution found on the disk replaces the row of the older one, whose folder is then
        a leftover.
    """

    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    publish(dh, 1, queued=False)
    old_file = os.path.join(dh.output_dir, TRAJ_DIR, PICKLE_NAME)
    new_file = os.path.join(dh.output_dir, os.path.dirname(TRAJ_DIR), '20261203_020000.100_CA', PICKLE_NAME)
    savePickle(makeTraj(2, dh.output_dir), *os.path.split(new_file))

    # The newer one waits until the Monte Carlo run of the older one ends
    dh.trajectory_db.markBeingProcessed('meteor')
    assert dh.trajectory_db.addTrajectory(TrajectoryReduced(new_file), force_add=False) == 0
    dh.trajectory_db.unmarkBeingProcessed('meteor')
    assert dh.trajectory_db.addTrajectory(TrajectoryReduced(new_file), force_add=False) == 1
    assert getState(dh)[2:] == (2, 1, None)
    assert dh.trajectory_db.addTrajectory(TrajectoryReduced(old_file), force_add=False) == -1

    # The older folder is kept if it is the only one left
    os.remove(new_file)
    assert dh.trajectory_db.addTrajectory(TrajectoryReduced(old_file), force_add=False) == 0
    assert getState(dh)[2:] == (2, 1, None)



def testNewestSolutionIsUsed(tmp_path):
    """ Check that the report publishes the newest solution, also if it has fewer stations, and that an older
        solution does not replace the newer one in the queue of the geocentric pipeline.
    """

    trajs = [makeTraj(version, str(tmp_path)) for version in (1, 2, 2)]
    trajs[0].observations = 3*trajs[0].observations
    trajs[2].observations = 2*trajs[2].observations
    assert bestSolution(trajs) is trajs[2]
    assert bestSolution(trajs[:2]) is trajs[1]

    # A solution without a version is the first one
    trajs[1].observations = [types.SimpleNamespace(station_id='CA0001', ignore_station=True)]
    del trajs[0].traj_version
    trajs[1].traj_version = 1
    assert bestSolution(trajs[:2]) is trajs[0]

    for version in (2, 3):
        queueTrajectory(makeTraj(version, str(tmp_path)), str(tmp_path))
        with pytest.raises(ValueError):
            queueTrajectory(makeTraj(1, str(tmp_path)), str(tmp_path))
        file_name, = queueItems(str(tmp_path))
        assert loadPickle(os.path.join(str(tmp_path), QUEUE_DIR), file_name).traj_version == version



def testExtendedGeocentricObject(makeCorrelator):
    """ Check that a queued geocentric object keeps its version when a new observation is added to it. """

    dh = makeCorrelator(MCMODE_CANDS | MCMODE_PHASE1)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')
    queued, extended = _boundTraj('meteor', ['a', 'b']), _boundTraj('other', ['a', 'b', 'c'])
    queued.traj_version = 2
    for traj in (queued, extended):
        traj.orbit.fixMissingParameters = _keepFileName
    queueTrajectory(queued, dh.geocentric_dir)

    # The fit rejected a station, so it made a new object without a version
    correlator = TrajectoryCorrelator(dh, TrajectoryConstraints(), None, data_in_j2000=True)
    assert correlator.solveTrajectory(queued, 10, mcmode=MCMODE_PHASE1, matched_obs=_matched(['c']), \
        geocentric_only=True, queue_id='meteor', required_obs_ids=['c'], \
        fit_result=('ok', extended))

    file_name, = queueItems(dh.geocentric_dir)
    traj = loadPickle(os.path.join(dh.geocentric_dir, QUEUE_DIR), file_name)
    assert (traj.traj_id, traj.traj_version, traj.obs_ids) == ('meteor', 2, ['a', 'b', 'c'])
