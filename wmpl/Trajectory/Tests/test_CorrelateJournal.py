""" Tests of the correlator which stops while it publishes, removes or imports a solution. The process is
    stopped after every change of a file and every commit to a database, and started again.
"""

from __future__ import print_function, division, absolute_import

import datetime
import errno
import glob
import json
import logging
import os
import shutil
import sqlite3
import time
import types

import pytest

import wmpl.Trajectory.CorrelateRMS as correlate_rms
from wmpl.Trajectory.AggregateAndPlot import loadTrajectoryPickles
from wmpl.Trajectory.CorrelateDB import TrajectoryDatabase, TrajectoryIDDatabase
from wmpl.Trajectory.CorrelateEngine import MCMODE_ALL, MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.Tests.AggregateTestArchive import QualityParams, solvedTrajectory, writeTrajectory
from wmpl.Trajectory.Tests.InterruptedCorrelator import OBS_A, OBS_B, OBS_C, OBS_D, Killed, \
    SmallCorrelator, StepCounter, findProblems, makeSolution
from wmpl.Trajectory.Tests.test_CorrelateDistributed import _makeNodeHome
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.TrajConversions import jd2Date
from wmpl.Utils.remoteDataHandling import UPLOAD_COMPLETE_MARKER, makeDispatchedPhase1Name


# The candidate and the simple stage in one process
MCMODE_SIMPLE = MCMODE_CANDS | MCMODE_PHASE1



def solvePair(base, monkeypatch, mc_shift=0):
    """ Publish the solution of the first two observations with the simple stage.

    Arguments:
        base: [str] Folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.

    Keyword arguments:
        mc_shift: [int] Shift of the reference time by the Monte Carlo run (ms). 0 by default.

    Return:
        [SmallCorrelator] The correlator.
    """

    small = SmallCorrelator(base, monkeypatch, MCMODE_PHASE1, mc_shift=mc_shift)
    small.saveCandidate([OBS_A, OBS_B])
    small.solve()
    small.matchToDisk()

    return small



def newMeteor(base, monkeypatch, mc_mode):
    """ A meteor which was not solved before.

    Arguments:
        base: [str] Folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
        mc_mode: [int] Stages which run.

    Return:
        (small, obs_ids, action):
            - small: [SmallCorrelator] The correlator before the change which is stopped.
            - obs_ids: [list] All observations of the meteor.
            - action: [function] Makes the change, also after it was stopped.
    """

    small = SmallCorrelator(base, monkeypatch, mc_mode)
    obs_ids = [OBS_A, OBS_B]
    if mc_mode == MCMODE_PHASE1:
        small.saveCandidate(obs_ids)
        return small, obs_ids, small.solve

    return small, obs_ids, lambda: small.pairAndSolve(obs_ids)



def addedStation(base, monkeypatch, mc_mode, new_obs_id, bound=False):
    """ A new observation of a solved meteor, see newMeteor().

    Arguments:
        base: [str] Folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
        mc_mode: [int] Stages which run.
        new_obs_id: [str] The new observation. The folder gets another name if it is from another country.

    Keyword arguments:
        bound: [bool] The new solution is bound to the Earth. False by default.

    Return:
        [tuple] The correlator, all observations and the function which makes the change.
    """

    small = solvePair(base, monkeypatch)
    small.bound = bound
    obs_ids = [OBS_A, OBS_B, new_obs_id]
    small.start(mc_mode)
    if mc_mode == MCMODE_PHASE1:
        small.saveCandidate(obs_ids, rebuilt='ID_AB')
        return small, obs_ids, small.solve

    return small, obs_ids, lambda: small.pairAndSolve(obs_ids)



def monteCarlo(base, monkeypatch, mc_shift, bound=False):
    """ The Monte Carlo stage of a solved meteor, see newMeteor().

    Arguments:
        base: [str] Folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
        mc_shift: [int] Shift of the reference time (ms), which gives the folder another name.

    Keyword arguments:
        bound: [bool] The new solution is bound to the Earth. False by default.

    Return:
        [tuple] The correlator, all observations and the function which makes the change.
    """

    small = solvePair(base, monkeypatch, mc_shift=mc_shift)
    small.bound = bound
    small.start(MCMODE_PHASE2)

    return small, [OBS_A, OBS_B], small.solve



def secondSolution(base, monkeypatch, obs_ids):
    """ Two solutions of a meteor, of which the clean-up removes the first one, see newMeteor().

    Arguments:
        base: [str] Folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
        obs_ids: [list] Observations of the second solution.

    Return:
        [tuple] The correlator, all observations and the function which makes the change.
    """

    small = solvePair(base, monkeypatch)
    traj = makeSolution(obs_ids, dt_ms=3)
    traj.traj_id += '_2'
    small.dh.saveTrajectoryResults(traj, True, publish_phase1=False)
    small.dh.addTrajectory(traj)
    small.dh.publishPhase1Input(traj)
    small.dh.observations_db.addPairedObservations(obs_ids, [traj.jdt_ref]*len(obs_ids))
    small.start(MCMODE_SIMPLE)

    return small, sorted(set([OBS_A, OBS_B] + obs_ids)), small.matchToDisk



def uploadedSolution(base, monkeypatch, mc_shift):
    """ The Monte Carlo solution of a child node, see newMeteor().

    Arguments:
        base: [str] Folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
        mc_shift: [int] Shift of the reference time (ms), which gives the folder another name.

    Return:
        [tuple] The correlator, all observations and the function which makes the change.
    """

    small = solvePair(base, monkeypatch)
    files_dir = os.path.join(_makeNodeHome(str(base), 'node1'), 'files')

    # The input was given to the child
    old_name = makeSolution([OBS_A, OBS_B]).longname
    os.remove(os.path.join(small.output_dir, 'phase1', old_name + '_trajectory.pickle'))
    small.dh.trajectory_db.markBeingProcessed('ID_AB', owner='node1', token='token')

    # The solution and the receipt of the child
    traj = makeSolution([OBS_A, OBS_B], phase_1_only=False, dt_ms=mc_shift)
    traj.pre_mc_longname, traj.assignment_token = old_name, 'token'
    upload_dir = os.path.join(files_dir, 'trajectories', traj.longname)
    os.makedirs(upload_dir)
    traj.saveReport(upload_dir, traj.file_name + '_report.txt')
    savePickle(traj, upload_dir, traj.file_name + '_trajectory.pickle')
    traj.savePlots(upload_dir, traj.file_name)
    open(os.path.join(upload_dir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(traj, os.path.join(files_dir, 'phase1', 'processed'), \
        makeDispatchedPhase1Name(old_name + '_trajectory.pickle', 'ID_AB', token='token'))

    with open(os.path.join(small.db_dir, 'wmpl_remote.cfg'), 'w') as f:
        f.write('[mode]\nmode = parent\n[children]\nnode1 = {},10,2\n'.format(os.path.dirname(files_dir)))

    def importUploads():
        """ Import the uploads, also the ones which an import claimed just before it stopped. """

        with monkeypatch.context() as patch:
            patch.setattr(correlate_rms.RMSDataHandle._recoverStaleImports, '__defaults__', (-1,))
            small.dh.moveUploadedData()


    # Open the connection to the child without importing yet
    with monkeypatch.context() as patch:
        patch.setattr(correlate_rms.RMSDataHandle, 'moveUploadedData', lambda self, verbose=False: True)
        small.start(MCMODE_SIMPLE)

    return small, [OBS_A, OBS_B], importUploads



# Every kind of change which can be stopped, as the function which prepares it and its arguments
CHANGES = { \
    'new meteor': (newMeteor, (MCMODE_PHASE1,)), \
    'new meteor, one process': (newMeteor, (MCMODE_SIMPLE,)), \
    'new meteor, all stages': (newMeteor, (MCMODE_ALL,)), \
    'station': (addedStation, (MCMODE_PHASE1, OBS_C)), \
    'station, new folder': (addedStation, (MCMODE_PHASE1, OBS_D)), \
    'station, one process': (addedStation, (MCMODE_SIMPLE, OBS_C)), \
    'station, one process, new folder': (addedStation, (MCMODE_SIMPLE, OBS_D)), \
    'station, all stages': (addedStation, (MCMODE_ALL, OBS_D)), \
    'station, geocentric': (addedStation, (MCMODE_PHASE1, OBS_C, True)), \
    'station, one process, geocentric': (addedStation, (MCMODE_SIMPLE, OBS_C, True)), \
    'Monte Carlo': (monteCarlo, (0,)), \
    'Monte Carlo, new folder': (monteCarlo, (7,)), \
    'Monte Carlo, geocentric': (monteCarlo, (0, True)), \
    'duplicate': (secondSolution, ([OBS_A, OBS_B],)), \
    'overlap': (secondSolution, ([OBS_B, OBS_C, OBS_D],)), \
    'upload': (uploadedSolution, (0,)), \
    'upload, new folder': (uploadedSolution, (7,)), \
    }



def stopAtEveryStep(tmp_path, change, restart_mode=None):
    """ Make a change without a stop, and then stop it after every step and start the correlator again.

    Arguments:
        tmp_path: [Path] Temporary folder of the test.
        change: [str] Kind of the change, a key of CHANGES.

    Keyword arguments:
        restart_mode: [int] Stages which run after the next start, or None for the same ones. None by default.

    Return:
        [iterator] A (small, obs_ids, action, step, state) tuple of every stop, with the correlator after the
            next start, all observations, the function which makes the change again, the last step before the
            stop and the state which the change leaves without a stop.
    """

    prepare, args = CHANGES[change]
    state, n_steps = None, 1
    for n in range(-1, 1000):
        if n >= n_steps:
            break

        with pytest.MonkeyPatch.context() as patch:
            base = tmp_path/"{:d}".format(n + 1)
            base.mkdir()

            # Accept the code of the child nodes
            real_handler = correlate_rms.RemoteDataHandler

            def makeHandler(cfg_path):
                handler = real_handler(cfg_path)
                handler.commit_checker = types.SimpleNamespace(isOfficial=lambda commit: True)
                return handler


            patch.setattr(correlate_rms, 'RemoteDataHandler', makeHandler)
            patch.setattr(correlate_rms, 'last_requeue_times', {})

            counter = StepCounter(patch, str(base))
            small, obs_ids, action = prepare(base, patch, *args)

            # Count the steps in the first run, which is not stopped
            stopped = counter.run(action, stop_after=(n if n >= 0 else None))
            if n < 0:
                assert not stopped
                n_steps, state = len(counter.steps), small.getState()
                assert findProblems(state, obs_ids) == []
                small.stop()
                continue

            assert stopped
            small.dh = None
            small.start(restart_mode)
            yield small, obs_ids, action, (counter.steps or [None])[-1], state
            small.stop()



def stopBefore(small, monkeypatch, name, action):
    """ Make a change and stop the process when it calls a method of the data handle.

    Arguments:
        small: [SmallCorrelator] The correlator, which has to be started again.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.
        name: [str] Name of the method.
        action: [function] Makes the change.
    """

    def stop(*args, **kwargs):
        """ Stop the process. """

        raise Killed()


    with monkeypatch.context() as patch:
        patch.setattr(small.dh, name, stop)
        with pytest.raises(Killed):
            action()

    small.stop()



def validIDs(state):
    """ List the valid solutions in the database.

    Arguments:
        state: [dict] State read by SmallCorrelator.getState().

    Return:
        [list] Trajectory IDs.
    """

    return [row[0] for row in state['rows'] if row[1] != 0]



@pytest.mark.parametrize('change', sorted(CHANGES))
def testStoppedChange(tmp_path, change):
    """ Check that a change which was stopped after any step ends as without the stop after the next start and
        the next pass.
    """

    n_stops = 0
    for small, obs_ids, action, step, state in stopAtEveryStep(tmp_path, change):
        n_stops += 1

        # Nothing is left in the journal
        assert small.dh.trajectory_db.getJournalEntries() == [], step

        # At once after the start the folders fit the database, and the observations of a meteor whose
        #   solution is replaced are at most free to be paired again
        allowed = ("unpaired observation", "claim left", "published and in the geocentric queue")
        if change in ('duplicate', 'overlap'):
            allowed += ("two solutions of the meteor",)
        elif change.startswith('upload'):
            allowed += ("missing in the Monte Carlo queue",)
        problems = findProblems(small.getState(), obs_ids)
        assert [problem for problem in problems if not problem.startswith(allowed)] == [], step

        # The next pass ends as without the stop
        action()
        final_state = small.getState()
        assert findProblems(final_state, obs_ids) == [], step
        for key in ('folders', 'rows', 'paired'):
            assert final_state[key] == state[key], step
        assert final_state['queues']['phase1'] == state['queues']['phase1'], step

    assert n_stops > 5



@pytest.mark.parametrize('mc_mode', [MCMODE_PHASE1, MCMODE_PHASE2])
def testStoppedChangeAndAnotherStage(tmp_path, mc_mode):
    """ Check that the process of another stage finishes or undoes the change, also the Monte Carlo stage
        which does not use the database of the observations.
    """

    traj_ids = set()
    for small, obs_ids, _, step, _ in stopAtEveryStep(tmp_path, 'station, one process, new folder', \
        restart_mode=mc_mode):

        assert small.dh.mc_mode == mc_mode
        assert (small.dh.observations_db is None) == (mc_mode == MCMODE_PHASE2)
        assert small.dh.trajectory_db.getJournalEntries() == [], step

        # The Monte Carlo stage claims its inputs when it starts
        state = small.getState()
        assert [problem for problem in findProblems(state, obs_ids) \
            if not problem.startswith(("unpaired observation", "claim left"))] == [], step
        traj_ids.add(tuple(validIDs(state)))

    # The change was undone after some steps and finished after the other ones
    assert traj_ids == set([('ID_AB',), ('ID_ABD',)])



def testStoppedChangeKeepsTheLinkOfTheID(tmp_path, monkeypatch):
    """ Check that the database of trajectory IDs gets the link from the replaced ID after every stop. """

    # Make the database of the IDs when the correlator starts for the first time
    real_start = SmallCorrelator.start

    def startWithIDs(self, mc_mode=None):
        """ Start the correlator with the database of trajectory IDs. """

        TrajectoryIDDatabase(self.db_dir).closeIDDatabase()
        real_start(self, mc_mode)


    monkeypatch.setattr(SmallCorrelator, 'start', startWithIDs)

    for small, _, action, step, _ in stopAtEveryStep(tmp_path, 'station'):
        action()
        id_db = TrajectoryIDDatabase(small.db_dir)
        links = id_db.dbhandle.execute('select old_id, new_id, kind from links').fetchall()
        status = dict(id_db.dbhandle.execute('select traj_id, status from ids').fetchall())
        id_db.closeIDDatabase()
        assert links == [('ID_AB', 'ID_ABC', 'replaced')], step
        assert status == {'ID_AB': 0, 'ID_ABC': 1}, step



def testFailedSavingKeepsTheOldSolution(tmp_path, monkeypatch):
    """ Check that the old solution stays complete if the new one cannot be saved, and that the new one is
        published once the disk works again.
    """

    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    state = small.getState()

    with monkeypatch.context() as patch:

        def failSaving(*args, **kwargs):
            """ The disk is full. """

            raise OSError("No space left on device")


        patch.setattr(correlate_rms, 'savePickle', failSaving)
        with pytest.raises(OSError):
            action()

    assert small.getState() == state
    assert small.dh.trajectory_db.getJournalEntries() == []

    action()
    state = small.getState()
    assert findProblems(state, obs_ids) == []
    assert validIDs(state) == ['ID_ABD']
    small.stop()



def testFailureAfterTheRemovalIsFinished(tmp_path, monkeypatch):
    """ Check that a publication whose old solution is removed already is finished once the database can be
        written again, and that it does not stop the correlator until then.
    """

    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)

    with monkeypatch.context() as patch:

        def failAdding(*args, **kwargs):
            """ The database cannot be written. """

            raise sqlite3.OperationalError("database is locked")


        patch.setattr(small.dh, 'addTrajectory', failAdding)
        with pytest.raises(sqlite3.OperationalError):
            action()

        # It stays in the journal, and the lock can still be taken
        assert len(small.dh.trajectory_db.getJournalEntries()) == 1
        locked, lock_file = small.dh.lockPublication(wait=False)
        small.dh.unlockPublication(lock_file)
        assert locked

    small.matchToDisk()
    state = small.getState()
    assert small.dh.trajectory_db.getJournalEntries() == []
    assert findProblems(state, obs_ids) == []
    assert validIDs(state) == ['ID_ABD']
    small.stop()



def testMonteCarloRowWhichCannotBeUpdated(tmp_path, monkeypatch):
    """ Check that a Monte Carlo solution whose row cannot be updated, as another solution has its reference
        time, stays in the queue and leaves nothing in the journal.
    """

    small, _, action = monteCarlo(tmp_path, monkeypatch, 300)
    other_traj = makeSolution([OBS_C, OBS_D], phase_1_only=False, dt_ms=300)
    small.dh.saveTrajectoryResults(other_traj, False)
    small.dh.addTrajectory(other_traj)
    input_names = small.getState()['queues']['phase1']

    for _ in range(3):
        action()
        assert small.dh.trajectory_db.getJournalEntries() == []
        small.start()

    state = small.getState()
    assert state['queues']['phase1'] == input_names
    assert validIDs(state) == ['ID_AB', 'ID_CD']
    assert state['hidden'] == []
    small.stop()



@pytest.mark.parametrize('damage', ['missing', 'empty', 'other'])
def testDamagedPublicationIsUndone(tmp_path, monkeypatch, damage):
    """ Check that an entry of the journal whose solution was removed, damaged or replaced on the disk is
        closed, and that its observations are free again.
    """

    small, _, _ = newMeteor(tmp_path, monkeypatch, MCMODE_SIMPLE)
    traj = makeSolution([OBS_A, OBS_B])
    small.dh.beginPublication(traj, matched_obs=[(None, types.SimpleNamespace(id=obs_id), None) \
        for obs_id in traj.obs_ids], queue_input=True)
    small.dh.saveTrajectoryResults(traj, False, save_phase1=True, publish_phase1=False)
    small.dh.confirmPublication()
    small.dh.observations_db.addPairedObservations(traj.obs_ids, [traj.jdt_ref]*2)

    traj_path, = glob.glob(os.path.join(small.dh.getStagedDir(small.dh.publication[1]), '*.pickle'))
    if damage == 'missing':
        os.remove(traj_path)
    elif damage == 'empty':
        open(traj_path, 'w').close()
    else:
        savePickle(makeSolution([OBS_A, OBS_C]), *os.path.split(traj_path))

    small.start()
    state = small.getState()
    assert small.dh.trajectory_db.getJournalEntries() == []
    assert (state['folders'], state['hidden'], state['rows'], state['paired']) == ({}, [], [], [])
    small.stop()



def testDamagedPublicationOfARemovedSolution(tmp_path, monkeypatch):
    """ Check that the observations of the old solution are free too if it was removed before the files of the
        new one were damaged, also if only the added observation was to be paired.
    """

    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    traj, orig_traj = makeSolution(obs_ids), makeSolution([OBS_A, OBS_B])
    orig_traj.traj_file_path = os.path.join(small.output_dir, small.getState()['rows'][0][2])

    small.dh.beginPublication(traj, orig_traj=orig_traj, \
        matched_obs=[(None, types.SimpleNamespace(id=OBS_D))])
    small.dh.saveTrajectoryResults(traj, False, save_phase1=True, publish_phase1=False)
    small.dh.confirmPublication()
    small.dh.observations_db.addPairedObservations([OBS_D], [traj.jdt_ref])
    small.dh.removeTrajectory(orig_traj, remove_phase1=True)
    traj_path, = glob.glob(os.path.join(small.dh.getStagedDir(small.dh.publication[1]), '*.pickle'))
    open(traj_path, 'w').close()

    small.start()
    assert small.getState()['paired'] == []

    action()
    state = small.getState()
    assert (findProblems(state, obs_ids), validIDs(state)) == ([], ['ID_ABD'])
    small.stop()



@pytest.mark.parametrize('entry_str', ["{'kind': ", "", None, "[1, 2]", '{"traj_id": "X", "mc_mode": 5}', \
    '{"kind": "solution", "traj_id": "X"}', '{"kind": "removal", "traj_id": "X", "mc_mode": 5}', \
    json.dumps(dict(dict.fromkeys(correlate_rms.PUBLICATION_FIELDS), kind='solution')), \
    json.dumps(dict(dict.fromkeys(correlate_rms.JOURNAL_FIELDS['import'], ""), kind='import', \
    traj_file_path='trajectories/2026/202612/20261203/A/a_trajectory.pickle')), \
    json.dumps(dict(dict.fromkeys(correlate_rms.JOURNAL_FIELDS['import']), kind='import'))], \
    ids=['not JSON', 'empty', 'NULL', 'list', 'no kind', 'no fields', 'no fields, removal', 'no path', \
    'no upload', 'empty upload'])
def testDamagedEntryIsSetAside(tmp_path, monkeypatch, caplog, entry_str):
    """ Check that a damaged entry of the journal is logged once, and that the correlator still starts,
        publishes and finishes the other changes.
    """

    monkeypatch.setattr(logging.getLogger('wmpl_logger'), 'propagate', True)

    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    small.dh.trajectory_db.dbhandle.execute('insert into publish_journal (started, entry) values (?, ?)', \
        ('2026-12-03 05:00:00', entry_str))
    small.dh.trajectory_db.dbhandle.commit()

    stopBefore(small, monkeypatch, 'installPublication', action)
    small.start()
    small.matchToDisk()

    state = small.getState()
    assert (findProblems(state, obs_ids), validIDs(state)) == ([], ['ID_ABD'])
    assert small.dh.trajectory_db.getJournalEntries() == []
    assert small.dh.trajectory_db.dbhandle.execute('select status, entry from publish_journal').fetchall() \
        == [(0, entry_str)]
    assert len([record for record in caplog.records if 'is damaged' in record.getMessage()]) == 1
    small.stop()



def testEntryOfANewerVersionIsKept(tmp_path, monkeypatch, caplog):
    """ Check that an entry of an unknown kind is left alone without a warning. """

    monkeypatch.setattr(logging.getLogger('wmpl_logger'), 'propagate', True)

    small, obs_ids, action = newMeteor(tmp_path, monkeypatch, MCMODE_SIMPLE)
    small.dh.trajectory_db.addJournalEntry({'kind': 'unknown'})
    action()
    small.start()

    assert findProblems(small.getState(), obs_ids) == []
    assert [entry for _, _, entry in small.dh.trajectory_db.getJournalEntries()] == [{'kind': 'unknown'}]
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []
    small.stop()



def testSolutionsOnAnotherDisk(tmp_path, monkeypatch):
    """ Check that a solution can be published if the folder of the year is on another disk. """

    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    year_dir = os.path.join(small.output_dir, 'trajectories', '2026', '')
    real_rename = os.rename

    def renameOnOneDisk(src_path, dst_path):
        """ Refuse to rename from one disk to another. """

        if str(src_path).startswith(year_dir) != str(dst_path).startswith(year_dir):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_rename(src_path, dst_path)


    monkeypatch.setattr(os, 'rename', renameOnOneDisk)
    action()

    state = small.getState()
    assert (findProblems(state, obs_ids), validIDs(state)) == ([], ['ID_ABD'])
    small.stop()



@pytest.mark.parametrize('n_refused', [5, correlate_rms.INSTALL_TRIES])
@pytest.mark.parametrize('change', ['station, one process, new folder', 'Monte Carlo, new folder'])
def testRefusedMoveIsTriedAgain(tmp_path, monkeypatch, caplog, change, n_refused):
    """ Check that the correlator goes on if the new folder cannot be moved into its place for a while, also
        if only the recovery moves it.
    """

    monkeypatch.setattr(logging.getLogger('wmpl_logger'), 'propagate', True)
    monkeypatch.setattr(correlate_rms, 'INSTALL_WAIT', 0.0)
    prepare, args = CHANGES[change]
    small, obs_ids, action = prepare(tmp_path, monkeypatch, *args)
    real_replace, refused = correlate_rms.replaceDir, []

    def refuseToReplace(src_dir, dst_dir):
        """ Refuse to move the folder at first. """

        if len(refused) < n_refused:
            refused.append(src_dir)
            raise PermissionError(errno.EACCES, "Access is denied")
        real_replace(src_dir, dst_dir)


    monkeypatch.setattr(correlate_rms, 'replaceDir', refuseToReplace)
    action()

    assert len(refused) == n_refused
    assert ('was published after an error' in caplog.text) == (n_refused == correlate_rms.INSTALL_TRIES)
    assert small.dh.trajectory_db.getJournalEntries() == []
    assert findProblems(small.getState(), obs_ids) == []
    small.stop()



def testIncompleteSolutionIsNotConfirmed(tmp_path, monkeypatch):
    """ Check that the old solution is kept if the files of the new one are gone before it is published. """

    small, _, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    state = small.getState()
    real_confirm = small.dh.confirmPublication

    def confirmWithoutFiles():
        """ Remove the files first. """

        shutil.rmtree(small.dh.getStagedDir(small.dh.publication[1]))

        return real_confirm()


    monkeypatch.setattr(small.dh, 'confirmPublication', confirmWithoutFiles)
    with pytest.raises(RuntimeError):
        action()

    assert small.getState() == state
    small.stop()



def testEmptyPathDeletesNothing(tmp_path, monkeypatch):
    """ Check that the files of other meteors stay if the path of a removed solution is empty. """

    small, _, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    other_dir = os.path.join(small.output_dir, 'trajectories', '2025', '202511', '20251111', \
        '20251111_111111.111_CA')
    os.makedirs(other_dir)
    small.dh.trajectory_db.dbhandle.execute("update trajectories set traj_file_path=''")
    small.dh.trajectory_db.dbhandle.commit()

    # Stop the publication after the old solution was removed
    stopBefore(small, monkeypatch, 'installPublication', action)
    small.start()
    assert validIDs(small.getState()) == ['ID_ABD']
    assert os.path.isdir(other_dir)

    # Remove a duplicate
    for traj_file_path in ('', 'trajectories/2025/202511/20251111/'):
        small.dh.retireTrajectory('ID_X', 1, [], \
            traj_file_path=os.path.join(small.output_dir, traj_file_path))
        assert os.path.isdir(other_dir)
    small.stop()



def testModeIsKeptIfTheDatabaseCannotBeOpened(tmp_path, monkeypatch):
    """ Check that the Monte Carlo stage stays in its mode if it cannot open the database of the observations
        to undo a publication of the simple stage, and undoes it later.
    """

    small, _, action = newMeteor(tmp_path, monkeypatch, MCMODE_SIMPLE)
    stopBefore(small, monkeypatch, 'confirmPublication', action)

    with monkeypatch.context() as patch:

        def failOpening(*args, **kwargs):
            """ The database cannot be opened. """

            raise sqlite3.OperationalError("disk I/O error")


        patch.setattr(correlate_rms, 'ObservationsDatabase', failOpening)
        small.start(MCMODE_PHASE2)
        assert (small.dh.mc_mode, small.dh.observations_db) == (MCMODE_PHASE2, None)
        assert len(small.dh.trajectory_db.getJournalEntries()) == 1

    small.start()
    assert (small.dh.mc_mode, small.dh.observations_db) == (MCMODE_PHASE2, None)
    assert small.dh.trajectory_db.getJournalEntries() == []
    small.stop()



def testRecoveryWaitsForTheDisk(tmp_path, monkeypatch, caplog):
    """ Check that nothing is undone while the disk of the trajectories is not mounted, and that this is
        logged once.
    """

    monkeypatch.setattr(logging.getLogger('wmpl_logger'), 'propagate', True)

    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_D)
    stopBefore(small, monkeypatch, 'installPublication', action)
    disk_dir = small.output_dir + '_disk'
    os.rename(small.output_dir, disk_dir)

    os.makedirs(small.output_dir)
    small.start()
    small.matchToDisk()
    assert len(small.dh.trajectory_db.getJournalEntries()) == 1
    assert len([record for record in caplog.records if 'when it is back' in record.getMessage()]) == 1

    shutil.rmtree(small.output_dir)
    os.rename(disk_dir, small.output_dir)
    small.matchToDisk()
    state = small.getState()
    assert (findProblems(state, obs_ids), validIDs(state)) == ([], ['ID_ABD'])
    small.stop()



def testFirstImportIsFinished(tmp_path, monkeypatch):
    """ Check that the import of the first solution of all is finished, although there is no folder of
        trajectories yet.
    """

    small, obs_ids, _ = newMeteor(tmp_path, monkeypatch, MCMODE_SIMPLE)
    traj = makeSolution(obs_ids)
    pickle_name = traj.file_name + '_trajectory.pickle'
    traj.traj_file_path = os.path.join(small.output_dir, 'trajectories', '2026', '202612', '20261203', \
        traj.longname, pickle_name)

    # The row of the upload was merged and its files were claimed
    claim_path = str(tmp_path/(traj.longname + '.importing_1_2_3'))
    savePickle(traj, claim_path, pickle_name)
    small.dh.addTrajectory(traj)
    small.dh.trajectory_db.dbhandle.execute("update trajectories set status=2, claim_owner='importing'")
    small.dh.trajectory_db.dbhandle.commit()
    small.dh.trajectory_db.addJournalEntry({'kind': 'import', 'mc_mode': MCMODE_SIMPLE, \
        'traj_id': traj.traj_id, 'traj_version': 1, 'phase_1_only': True, 'claim_path': claim_path, \
        'old_dir': None, 'traj_file_path': small.dh.relativeTrajPath(traj.traj_file_path)})

    small.start()
    state = small.getState()
    assert (len(state['folders']), validIDs(state), state['paired']) == (1, ['ID_AB'], obs_ids)
    assert small.dh.trajectory_db.getJournalEntries() == []
    small.stop()



def testOldHiddenFolderIsDeleted(tmp_path, monkeypatch):
    """ Check that a hidden folder which is not in the journal is deleted after a day, e.g. if the databases
        were deleted after a crash.
    """

    small, _, action = newMeteor(tmp_path, monkeypatch, MCMODE_SIMPLE)
    stopBefore(small, monkeypatch, 'confirmPublication', action)
    shutil.rmtree(small.db_dir)
    os.makedirs(small.db_dir)

    small.start()
    small.matchToDisk()
    hidden_dir, = glob.glob(os.path.join(small.output_dir, 'trajectories', '*', '*', '*', '.*'))
    assert small.getState()['rows'] == []

    os.utime(hidden_dir, (time.time() - 2*correlate_rms.STAGING_MAX_AGE,)*2)
    small.dh.trajectory_db.dbhandle.execute('delete from disk_sync')
    small.dh.trajectory_db.dbhandle.commit()
    small.matchToDisk()
    assert (small.getState()['folders'], small.getState()['hidden']) == ({}, [])
    small.stop()



def testLogOfTheRecovery(tmp_path, monkeypatch, caplog):
    """ Check that the log tells which publication was interrupted, and if it was finished or undone. """

    monkeypatch.setattr(logging.getLogger('wmpl_logger'), 'propagate', True)

    outcomes = set()
    for _ in stopAtEveryStep(tmp_path, 'station'):
        for record in caplog.records:
            if record.getMessage().endswith("which was interrupted"):
                outcomes.add(record.getMessage().split(" begun at ")[0])
        caplog.clear()

    assert outcomes == set(["finished the publication of ID_ABC", "undid the publication of ID_ABC"])



@pytest.mark.parametrize('rms_dirs', [False, True])
def testReportHasOnlyThePublishedSolution(tmp_path, solvedTrajectory, rms_dirs):
    """ Check that the reports do not count a meteor twice while its new solution is being published. """

    archive_dir = str(tmp_path/correlate_rms.OUTPUT_TRAJ_DIR)
    traj_path = writeTrajectory(archive_dir, solvedTrajectory, 0, 'published')

    # Write the new solution, and the old folder while it is out of its place
    staged_dir = correlate_rms.RMSDataHandle.getStagedDir(types.SimpleNamespace(output_dir=str(tmp_path)), \
        {'traj_file_path': os.path.relpath(traj_path, str(tmp_path)), 'staging_name': '12345678'})
    for dir_path in (staged_dir, staged_dir + '.old'):
        savePickle(solvedTrajectory, dir_path, os.path.basename(traj_path))

    traj_dt = jd2Date(solvedTrajectory.jdt_ref, dt_obj=True)
    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), filter_duplicates=False, \
        time_beg=traj_dt - datetime.timedelta(hours=1), time_end=traj_dt + datetime.timedelta(hours=1), \
        walk_rms_traj_dirs=rms_dirs)

    assert [traj.traj_id for traj in traj_list] == ['published']



def testObservationsOfADiscardedSolutionArePaired(tmp_path, monkeypatch):
    """ The observations of a valid solution, which were left unpaired by a killed process, are paired again
        when they are solved once more. The ones which no solution uses stay free.
    """

    small = solvePair(tmp_path, monkeypatch)
    small.saveCandidate([OBS_A, OBS_B, OBS_C], rebuilt='ID_AB')
    small.solve()
    state = small.getState()
    assert findProblems(state, [OBS_A, OBS_B, OBS_C]) == []

    # The process was killed before the solution with another station was published
    small.dh.observations_db.unpairObs([OBS_A, OBS_B, OBS_C])
    small.start()
    small.saveCandidate([OBS_A, OBS_B])
    small.solve()

    new_state = small.getState()
    assert new_state['paired'] == [OBS_A, OBS_B]
    assert new_state['folders'] == state['folders']
    assert new_state['rows'] == state['rows']

    # A discarded solution with an observation which the valid one does not have
    monkeypatch.setattr(small.dh, 'isSupersededUpload', lambda *args: True)
    small.saveCandidate([OBS_C, OBS_D])
    small.solve()
    assert small.getState()['paired'] == [OBS_A, OBS_B, OBS_C]



def testDatabaseWithoutTheJournal(tmp_path):
    """ Check that a database of the earlier versions gets the journal when it is opened. """

    db = TrajectoryDatabase(str(tmp_path))
    db.dbhandle.execute('drop table publish_journal')
    db.closeTrajDatabase()

    db = TrajectoryDatabase(str(tmp_path))
    assert db.getJournalEntries() == []

    entry_id = db.addJournalEntry({'kind': 'removal', 'traj_id': 'a'})
    assert db.updateJournalEntry(entry_id, {'kind': 'removal', 'traj_id': 'b'})
    (found_id, _, entry), = db.getJournalEntries()
    assert (found_id, entry['traj_id']) == (entry_id, 'b')
    assert db.removeJournalEntry(entry_id)
    assert db.getJournalEntries() == []
    db.closeTrajDatabase()
