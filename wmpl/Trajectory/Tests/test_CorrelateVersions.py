""" Tests of the correlator with several solutions of the same trajectory, which have the same ID and different
    versions.
"""

from __future__ import print_function, division, absolute_import

import os

import pytest

from wmpl.Trajectory.CorrelateEngine import MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2, \
    TrajectoryConstraints, TrajectoryCorrelator
from wmpl.Trajectory.CorrelateRMS import TrajectoryReduced
from wmpl.Trajectory.Tests.test_CorrelateDistributed import _addTrajRow, _fakeTraj, _makeParent
from wmpl.Utils.Pickling import loadPickle, savePickle


# Reference Julian date, folder and file name of the trajectory
JDT_REF = 2461003.5
LONG_NAME = '20261203_020000.000_CA'
FILE_NAME = LONG_NAME[:15]
PICKLE_NAME = FILE_NAME + '_trajectory.pickle'
INPUT_NAME = LONG_NAME + '_trajectory.pickle'
TRAJ_DIR = os.path.join('trajectories', LONG_NAME)



def makeTraj(version, output_dir, obs_ids=('a', 'b')):
    """ Make a light solution of the trajectory.

    Arguments:
        version: [int] Version of the solution.
        output_dir: [str] Output directory of the correlator.

    Keyword arguments:
        obs_ids: [iterable] Observation IDs. Two of them by default.

    Return:
        [object] The trajectory.
    """

    traj = _fakeTraj('meteor', LONG_NAME, jdt_ref=JDT_REF, obs_ids=obs_ids)
    traj.traj_version = version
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
        [function] Makes a data handle with the given mode of the correlator.
    """

    handles = []

    def _make(mc_mode):

        # Let the light trajectories pass the check of the loader
        monkeypatch.setattr('wmpl.Trajectory.CorrelateRMS.Trajectory', type(_fakeTraj('a', LONG_NAME)))

        dh = _makeParent(str(tmp_path), [], mcmode=mc_mode)
        monkeypatch.setattr(dh, 'generateTrajOutputDirectoryPath', lambda traj, make_dirs=False: \
            os.path.join(dh.output_dir, TRAJ_DIR))
        os.makedirs(os.path.join(dh.output_dir, TRAJ_DIR))
        handles.append(dh)

        return dh


    yield _make

    for dh in handles:
        dh.trajectory_db.closeTrajDatabase()
        dh.observations_db.closeObsDatabase()
        dh.candidate_db.closeCandDatabase()



def publish(dh, version, status=1, claim_owner=None, queued=True):
    """ Save a solution to the disk, the database and the queue of the Monte Carlo phase.

    Arguments:
        dh: [RMSDataHandle object] The data handle.
        version: [int] Version of the solution.

    Keyword arguments:
        status: [int] Status in the database. Active by default.
        claim_owner: [str] Owner of the claim. None by default.
        queued: [bool] Save the input of the Monte Carlo phase. True by default.
    """

    traj = makeTraj(version, dh.output_dir)
    savePickle(traj, traj.output_dir, PICKLE_NAME)
    if queued:
        savePickle(traj, dh.phase1_dir, INPUT_NAME)

    _addTrajRow(dh, 'meteor', JDT_REF, status=status, rel_path=os.path.join(TRAJ_DIR, PICKLE_NAME), \
        claim_owner=claim_owner)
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
    """ Check that the removal of a solution keeps the files and the row of a newer one in the same folder. """

    dh = makeCorrelator(mc_mode)
    publish(dh, 2)
    state = getState(dh)

    dh.removeTrajectory(makeTraj(1, dh.output_dir), remove_phase1=True)
    assert getState(dh) == state == (2, 2, 2, 1, None)

    # The solution itself is removed, and the row is only kept by the Monte Carlo process
    dh.removeTrajectory(makeTraj(2, dh.output_dir), remove_phase1=True)
    assert getState(dh) == ((None, 2, 2, 1, None) if mc_mode == MCMODE_PHASE2 else (None, None, 2, 0, None))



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
