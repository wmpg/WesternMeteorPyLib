""" Tests of the permanent trajectory IDs, and of the trial which only records them. """

from __future__ import print_function, division, absolute_import

import itertools
import logging
import os
import subprocess
import sys
import threading

import pytest

import wmpl.Trajectory.CorrelateRMS as correlate_rms
from wmpl.Trajectory.CorrelateDB import TrajectoryDatabase, TrajectoryIDDatabase, makePermanentID
from wmpl.Trajectory.CorrelateEngine import MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.Tests.InterruptedCorrelator import OBS_A, OBS_B, OBS_C, OBS_D, Killed, \
    SmallCorrelator, findProblems, makeSolution, readTable
from wmpl.Trajectory.Tests.test_CorrelateChildProtocol import ARRIVALS, makeNetwork
from wmpl.Trajectory.Tests.test_CorrelateJournal import MCMODE_SIMPLE, addedStation, secondSolution, \
    stopAtEveryStep
from wmpl.Trajectory.Tests.test_TrajectoryIDs import addSolution
from wmpl.Utils.Pickling import savePickle


# Query which lists the tables of the trial
TRIAL_TABLES = "select name from sqlite_master where name like 'trial%'"



def makeTimedObsID(name):
    """ Make the ID of an observation with a one-letter name, which is 1 s later than the one of the letter
        before.
    """

    return 'US000{:s}_20261213-0102{:02d}.500000_1234'.format(name, ord(name) - ord('A'))



def makeTrialID(name, n_taken=0):
    """ Make the permanent ID of a meteor whose first observation has the given one-letter name. """

    return makePermanentID(makeTimedObsID(name), n_taken=n_taken)



class PublishedSolutions(object):
    def __init__(self, dir_path):
        """ Published solutions whose permanent IDs are recorded, without the rest of the correlator.

        Arguments:
            dir_path: [str] Folder of the database of the IDs.
        """

        os.makedirs(str(dir_path), exist_ok=True)
        self.id_db = TrajectoryIDDatabase(str(dir_path))
        self.solutions, self.valid_ids = {}, set()



    def publish(self, traj_id, obs, ign_obs="", replaced_id=None):
        """ Publish a solution.

        Arguments:
            traj_id: [str] ID of the solution.
            obs: [str] One letter for every used observation.

        Keyword arguments:
            ign_obs: [str] One letter for every rejected observation. Empty by default.
            replaced_id: [str] ID of the solution which it replaces. None by default.

        Return:
            [tuple] The permanent ID and the ones merged into it.
        """

        self.solutions[traj_id] = tuple([traj_id] + [[makeTimedObsID(name) for name in names] \
            for names in (obs, ign_obs)])
        self.valid_ids.discard(replaced_id)
        self.valid_ids.add(traj_id)

        return self.assign(traj_id, replaced=self.solutions.get(replaced_id))



    def assign(self, traj_id, **kwargs):
        """ Assign the permanent ID of a solution, see TrajectoryIDDatabase.assignPermanentID(). """

        return self.id_db.assignPermanentID(self.solutions[traj_id], self.valid_ids.__contains__, **kwargs)



    def removeDuplicate(self, kept_id, removed_id):
        """ Remove a duplicate of another solution, as the clean-up does.

        Arguments:
            kept_id: [str] ID of the solution which is kept.
            removed_id: [str] ID of the duplicate.

        Return:
            [tuple] The permanent ID of the kept solution and the ones merged into it.
        """

        self.valid_ids.remove(removed_id)

        return self.assign(kept_id, removed=self.solutions[removed_id])



    def read(self, table_name):
        """ Read the rows of a table without the dates. """

        cols = {'trial_solutions': 'traj_id, perm_id', 'trial_links': 'old_id, new_id, kind'}

        return self.id_db.dbhandle.execute('select {} from {}'.format(cols.get(table_name, '*'), \
            table_name)).fetchall()



@pytest.fixture
def published(tmp_path):
    """ Published solutions with an empty database of the IDs. """

    solutions = PublishedSolutions(tmp_path)
    yield solutions
    solutions.id_db.closeIDDatabase()



def readTrial(db_dir):
    """ Read the permanent IDs of all solutions, which are empty if the trial recorded nothing.

    Arguments:
        db_dir: [str] Folder of the databases.

    Return:
        (solutions, links):
            - solutions: [dict] Permanent ID of every trajectory ID.
            - links: [list] A (old_id, new_id, kind) tuple of every merge and split.
    """

    db_path = os.path.join(db_dir, 'trajectory_ids.db')
    if not readTable(db_path, TRIAL_TABLES):
        return {}, []

    return dict(readTable(db_path, 'select traj_id, perm_id from trial_solutions')), \
        readTable(db_path, 'select old_id, new_id, kind from trial_links')



@pytest.fixture
def trialOn(monkeypatch):
    """ Run the trial in the test correlators, and log its errors as in a new process. """

    monkeypatch.setattr(SmallCorrelator, 'trial_ids', True)
    monkeypatch.setattr(correlate_rms, 'trial_errors', set())



def testFormOfThePermanentID():
    """ The ID has the time of the observation to the second and 5 characters, as the present ones. """

    perm_id = makePermanentID('US0001_20261213-010203.999999_1234')
    assert perm_id.startswith('20261213010203_') and (len(perm_id) == 20)
    assert perm_id.split('_')[1].isalnum()

    # It depends only on the observation, and another one is made if it is taken
    assert makePermanentID('US0001_20261213-010203.999999_1234') == perm_id
    others = [makePermanentID('US0001_20261213-010203.999999_1234', n_taken=n) for n in (1, 2)] \
        + [makePermanentID('US0002_20261213-010203.999999_1234')]
    assert len(set(others + [perm_id])) == 4



def testAddedStationsKeepTheID(published):
    """ The ID is made from the earliest observation, and stays when stations are added, also earlier ones or
        when the solver rejects the first one.
    """

    perm_id = makeTrialID('C')
    assert published.publish('t1', 'DC') == (perm_id, [])
    assert published.publish('t2', 'CDE', replaced_id='t1') == (perm_id, [])
    assert published.publish('t3', 'DEF', 'C', replaced_id='t2') == (perm_id, [])
    assert published.publish('t4', 'ADEF', 'BC', replaced_id='t3') == (perm_id, [])

    # The same observations with another solution
    assert published.publish('t5', 'ABCDEF', replaced_id='t4') == (perm_id, [])

    # Not one observation is left
    assert published.publish('t6', 'GH', replaced_id='t5') == (perm_id, [])
    assert published.read('trial_links') == []



def testRejectedFirstObservation(published):
    """ The ID of a new meteor is made from the earliest observation even if the solver rejected it. """

    assert published.publish('t1', 'BC', 'A') == (makeTrialID('A'), [])



def testFailedRebuild(published):
    """ A solution which failed is not published, so the ID stays with the old one and the next one. """

    published.publish('t1', 'AB')
    assert published.assign('t1') == (makeTrialID('A'), [])
    assert published.publish('t3', 'ABD', replaced_id='t1') == (makeTrialID('A'), [])



@pytest.mark.parametrize('replaced_id, removed_id', [('t1', 't2'), ('t2', 't1')])
def testMergeOfTwoMeteors(published, caplog, replaced_id, removed_id):
    """ Two published meteors which became one keep the ID with the earliest first observation, whichever of
        them was solved again. The other ID leads to it.
    """

    published.publish('t1', 'CD')
    published.publish('t2', 'AB')
    published.valid_ids.remove(removed_id)
    with caplog.at_level(logging.INFO):
        assert published.publish('t3', 'ABCD', replaced_id=replaced_id) == (makeTrialID('A'), \
            [makeTrialID('C')])

    assert published.read('trial_links') == [(makeTrialID('C'), makeTrialID('A'), 'merged')]
    assert set(perm_id for _, perm_id in published.read('trial_solutions')) == set([makeTrialID('A')])

    # Only the merge is logged, in one line
    message, = [record.getMessage() for record in caplog.records]
    assert message == "trial of the permanent IDs: t3 gets {:s}; merged with {:s}".format( \
        makeTrialID('A'), makeTrialID('C'))



def testDuplicateIsRemoved(published):
    """ The clean-up keeps one of two solutions. It gets the earliest ID if it has the observations of the
        other one, and that ID stays unused if it has not.
    """

    # The overlapping solutions have different IDs while both of them are valid
    published.publish('t1', 'AB')
    assert published.publish('t2', 'ABC') == (makeTrialID('A', n_taken=1), [])
    assert published.read('trial_links') == [(makeTrialID('A'), makeTrialID('A', n_taken=1), 'split')]

    # Both IDs have the same first observation, so the older one stays
    assert published.removeDuplicate('t2', 't1') == (makeTrialID('A'), [makeTrialID('A', n_taken=1)])
    assert published.read('trial_links') == [(makeTrialID('A', n_taken=1), makeTrialID('A'), 'merged')]

    # Only one of three observations is of the kept solution
    published.publish('t3', 'KLM')
    published.publish('t4', 'MNOP')
    assert published.removeDuplicate('t4', 't3') == (makeTrialID('M'), [])

    # The ID comes back with the observations which were released
    assert published.publish('t5', 'KL') == (makeTrialID('K'), [])

    # The two shared observations count for the ID of the removed solution, which had three
    published.publish('t6', 'QRS')
    assert published.publish('t7', 'RSTU') == (makeTrialID('R'), [])
    assert published.removeDuplicate('t7', 't6') == (makeTrialID('Q'), [makeTrialID('R')])



def testOlderIDStays(published):
    """ The older one of two IDs with the same first observation stays, for any hash of the IDs. """

    for i, name in enumerate('ADGJMPSV'):
        obs = "".join(chr(ord(name) + j) for j in range(3))
        old_id, new_id = 'old{:d}'.format(i), 'new{:d}'.format(i)
        published.publish(old_id, obs[:2])
        published.publish(new_id, obs)
        assert published.removeDuplicate(new_id, old_id)[0] == makeTrialID(name)



@pytest.mark.parametrize('first', ['AB', 'CD'])
def testSplit(published, caplog, first):
    """ The part with the first observation keeps the ID and the other one gets a new ID with a link, in any
        order of the parts.
    """

    published.publish('t1', 'ABCD')
    published.valid_ids.remove('t1')
    with caplog.at_level(logging.INFO):
        published.publish('t2', first)
        published.publish('t3', 'AB' if first == 'CD' else 'CD')

    perm_ids = dict((tuple(published.solutions[traj_id][1]), perm_id) \
        for traj_id, perm_id in published.read('trial_solutions'))
    assert perm_ids[tuple(makeTimedObsID(name) for name in 'AB')] == makeTrialID('A')
    assert perm_ids[tuple(makeTimedObsID(name) for name in 'CD')] == makeTrialID('C')
    assert published.read('trial_links') == [(makeTrialID('A'), makeTrialID('C'), 'split')]
    assert len([record for record in caplog.records if 'split from' in record.getMessage()]) == 1



def testSplitWithoutTheFirstObservation(published):
    """ A part with more than half of the observations gets the ID if it is solved before the part with the
        first one, which gets a new ID then. Both are reported as solutions to look at.
    """

    published.publish('t1', 'ABCDE')
    published.valid_ids.remove('t1')
    assert published.publish('t2', 'CDE') == (makeTrialID('A'), [])
    assert published.publish('t3', 'AB') == (makeTrialID('A', n_taken=1), [])

    notes = dict(published.id_db.dbhandle.execute('select traj_id, note from trial_solutions'))
    assert notes == {'t1': None, \
        't2': "has 3 of the 5 observations of {:s}, but does not use the first one".format( \
            makeTrialID('A')), \
        't3': "has 2 of the 5 observations of {:s}, which is still valid as t2".format(makeTrialID('A'))}



@pytest.mark.parametrize('obs, ign_obs, keeps_id', [('AF', "", True), ('CDF', 'A', True), \
    ('BCD', "", True), ('BC', "", False), ('FG', 'A', False), ('FG', 'AB', False)])
def testRemovedSolutionIsSolvedAgain(published, obs, ign_obs, keeps_id):
    """ An ID without a valid solution, e.g. as all rows were deleted, needs its first observation or more
        than half of the observations. A rejected first observation can be of another meteor.
    """

    published.publish('t1', 'ABCD')
    published.valid_ids.clear()
    perm_id, merged_ids = published.publish('t2', obs, ign_obs)
    assert (perm_id == makeTrialID('A')) == keeps_id
    assert merged_ids == []
    assert len(published.read('trial_links')) == (0 if keeps_id else 1)



def testOrderOfTheStations(tmp_path):
    """ The ID of a meteor whose stations arrive in any order is the one of the first solution, and the merge
        of two halves gives the same ID in any order.
    """

    for i, order in enumerate(itertools.permutations('ABCDE')):
        published = PublishedSolutions(tmp_path/"one{:d}".format(i))
        perm_ids = [published.publish('t2', order[:2])[0]]
        for n in range(3, 6):
            perm_ids.append(published.publish('t{:d}'.format(n), order[:n], \
                replaced_id='t{:d}'.format(n - 1))[0])
        assert perm_ids == [makeTrialID(min(order[:2]))]*4
        published.id_db.closeIDDatabase()

    for i, order in enumerate(itertools.permutations(['AB', 'CD', 'EF'])):
        published = PublishedSolutions(tmp_path/"merged{:d}".format(i))
        for obs in order:
            published.publish(obs, obs)
        published.valid_ids.discard(order[1])
        published.publish('t1', order[0] + order[1], replaced_id=order[0])
        published.valid_ids.discard(order[2])
        assert published.publish('t2', 'ABCDEF', replaced_id='t1') == (makeTrialID('A'), \
            sorted([makeTrialID('C'), makeTrialID('E')]))
        assert set(link[1:] for link in published.read('trial_links')) == set([(makeTrialID('A'), \
            'merged')])
        published.id_db.closeIDDatabase()



def testRepeatedCalls(published):
    """ A repeated call for the same solution, e.g. after a crash, gives the same and changes nothing. """

    calls = [('t1', 'AB', "", None), ('t2', 'CD', "", None), ('t3', 'ABC', 'D', 't1'), \
        ('t4', 'CE', "", None), ('t5', 'ABCD', 'E', 't3')]
    tables = ['trial_ids', 'trial_solutions', 'trial_observations', 'trial_links']
    for traj_id, obs, ign_obs, replaced_id in calls:
        if traj_id == 't3':
            published.valid_ids.remove('t2')
        result = published.publish(traj_id, obs, ign_obs, replaced_id=replaced_id)
        rows = [published.read(table_name) for table_name in tables]
        if traj_id != 't5':
            assert published.publish(traj_id, obs, ign_obs, replaced_id=replaced_id) == result
            assert published.publish(traj_id, obs[::-1], ign_obs, replaced_id=replaced_id) == result
            assert [published.read(table_name) for table_name in tables] == rows



def testSolutionsFromBeforeTheTrial(published):
    """ A solution without a permanent ID keeps the present one when it is replaced or removed. """

    published.solutions['old'] = ('old', [makeTimedObsID('B'), makeTimedObsID('C')], None)
    assert published.publish('t1', 'ABC', replaced_id='old') == ('old', [])

    # Old solutions have the numbers of the observations, or none
    published.solutions['numbers'] = ('numbers', [1, 2], [])
    published.solutions['empty'] = ('empty', None, None)
    assert published.publish('t2', 'KL', replaced_id='numbers') == ('numbers', [])
    assert published.publish('t3', 'MN', replaced_id='empty') == ('empty', [])
    assert published.publish('t4', "") == ('t4', [])

    # The clean-up keeps the solution with the earlier first observation, so the ID of the other one is merged
    for traj_id, obs in [('kept', 'PQR'), ('removed', 'QR')]:
        published.solutions[traj_id] = (traj_id, [makeTimedObsID(name) for name in obs], [])
        published.valid_ids.add(traj_id)
    assert published.removeDuplicate('kept', 'removed') == ('kept', ['removed'])



def testReplacementWithoutTheOldStations(published):
    """ A solution which uses no observation of the one it replaces keeps the ID, but has to be looked at. """

    published.publish('t1', 'AB')
    assert published.publish('t2', 'CD', ign_obs='AB', replaced_id='t1') == (makeTrialID('A'), [])
    notes = published.id_db.dbhandle.execute('select traj_id, note from trial_solutions').fetchall()
    assert notes == [('t1', None), ('t2', "uses no observation which t1 used")]



def testTwoProcessesAtOnce(tmp_path):
    """ Workers with their own connections, which record the solutions of the same meteors at the same time,
        give one ID to each.
    """

    TrajectoryIDDatabase(str(tmp_path)).closeIDDatabase()
    obs = 'ABCDEFGHIJKLMNOP'
    errors = []

    def record(i_worker):
        """ Record the same solutions as the other workers, in another order. """

        try:
            published = PublishedSolutions(tmp_path)
            for i in range(len(obs) - 1):
                j = (i*3 + i_worker*5)%(len(obs)//2)*2
                published.publish('t{:d}'.format(j), obs[j:j + 2])
            published.id_db.closeIDDatabase()
        except Exception as e:
            errors.append(e)


    workers = [threading.Thread(target=record, args=(i,)) for i in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert errors == []
    assert readTrial(str(tmp_path)) == (dict(('t{:d}'.format(j), makeTrialID(obs[j])) \
        for j in range(0, len(obs), 2)), [])



@pytest.mark.parametrize('order', [[OBS_A, OBS_B, OBS_C, OBS_D], [OBS_D, OBS_C, OBS_B, OBS_A], \
    [OBS_C, OBS_A, OBS_D, OBS_B]])
def testStationsArriveInDifferentOrders(tmp_path, monkeypatch, trialOn, order):
    """ The present ID changes with every station and the permanent one does not, through all stages. """

    small = SmallCorrelator(tmp_path, monkeypatch, MCMODE_SIMPLE, mc_shift=7)
    for n in range(2, 5):
        small.pairAndSolve(order[:n])

        # Run the Monte Carlo stage and the clean-up between the stations
        small.start(MCMODE_PHASE2)
        small.solve()
        small.start(MCMODE_SIMPLE)
        small.matchToDisk()

    assert findProblems(small.getState(), order) == []
    solutions, links = readTrial(small.db_dir)
    assert (len(solutions), links) == (3, [])
    assert set(solutions.values()) == set([makePermanentID(min(order[:2], \
        key=lambda obs_id: obs_id.split('_')[1]))])
    small.stop()



@pytest.mark.parametrize('arrivals', sorted(ARRIVALS))
def testSolutionsOfChildNodes(tmp_path, monkeypatch, trialOn, arrivals):
    """ The parent records the solutions of its child nodes under one permanent ID, and the nodes record
        nothing.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    obs_ids = []
    for i in range(20):
        if i < len(ARRIVALS[arrivals]):
            obs_ids += ARRIVALS[arrivals][i]
        parent.runParent(obs_ids)
        simple_node.runPass()
        mc_node.runPass()
    parent.runParent(obs_ids)

    solutions, links = readTrial(parent.db_dir)
    valid_id, = [row[0] for row in parent.getState()['rows'] if row[1] == 1]
    assert valid_id in solutions
    assert (len(set(solutions.values())), links) == (1, [])

    for node in (simple_node, mc_node):
        node.dh.recordTrialID(makeSolution([OBS_A, OBS_B]))
        assert readTable(os.path.join(node.db_dir, 'trajectory_ids.db'), TRIAL_TABLES) == []
    for small in (parent, simple_node, mc_node):
        small.stop()



@pytest.mark.parametrize('stopped', [False, True])
def testUploadWithoutAStation(tmp_path, monkeypatch, trialOn, stopped):
    """ An uploaded solution keeps the ID of the one which was solved again, also if it does not have all
        observations of that one, and if the process stops before the publication is finished.
    """

    def stopProcess(*args, **kwargs):
        """ Stop the process. """

        raise Killed()



    small, _, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_C)
    action()
    first_ids, _ = readTrial(small.db_dir)

    # Upload a solution with a new station and only one of the three old ones
    traj = makeSolution([OBS_C, OBS_D])
    traj_name = os.path.basename(small.dh.generateTrajOutputDirectoryPath(traj))
    claim_path = os.path.join(str(tmp_path), 'upload', traj_name)
    os.makedirs(claim_path)
    savePickle(traj, claim_path, traj.file_name + '_trajectory.pickle')
    if stopped:
        monkeypatch.setattr(small.dh, 'recordTrialID', stopProcess)
        with pytest.raises(Killed):
            small.dh._publishUpload(traj, claim_path, base_id='ID_ABC')
        assert readTrial(small.db_dir)[0] == first_ids
        small.start()
    else:
        assert small.dh._publishUpload(traj, claim_path, base_id='ID_ABC')

    solutions, _ = readTrial(small.db_dir)
    assert [row[0] for row in small.getState()['rows'] if row[1] == 1] == ['ID_CD']
    assert solutions['ID_CD'] == first_ids['ID_ABC']
    small.stop()



@pytest.mark.parametrize('change', ['new meteor, one process', 'station', \
    'station, one process, new folder', 'duplicate', 'overlap'])
def testStoppedChange(tmp_path, monkeypatch, trialOn, change):
    """ A change which was stopped after any step gives the same permanent IDs after the next pass, and two
        valid solutions never have the same one.
    """

    results = set()
    for small, _, action, step, _ in stopAtEveryStep(tmp_path, change):
        for _ in range(2):
            solutions = readTrial(small.db_dir)[0]
            valid_ids = [row[0] for row in small.getState()['rows'] if row[1] != 0]
            perm_ids = [solutions[traj_id] for traj_id in valid_ids if traj_id in solutions]
            assert len(set(perm_ids)) == len(perm_ids), step
            action()

        solutions, links = readTrial(small.db_dir)
        assert [row[0] for row in small.getState()['rows'] if (row[1] != 0) and (row[0] not in solutions)] \
            == [], step
        assert small.dh.trajectory_db.getJournalEntries() == []
        results.add((tuple(sorted(solutions.items())), tuple(links)))

    assert len(results) == 1



@pytest.mark.parametrize('mc_mode', [MCMODE_SIMPLE, MCMODE_PHASE2])
def testMissingRowIsAddedAgain(tmp_path, monkeypatch, trialOn, mc_mode):
    """ A solution whose row is missing gets a permanent ID when the row is added again, from the folder of
        the solution or from its input of the Monte Carlo stage.
    """

    monkeypatch.setattr(SmallCorrelator, 'trial_ids', False)
    small = SmallCorrelator(tmp_path, monkeypatch, MCMODE_SIMPLE)
    small.pairAndSolve([OBS_A, OBS_B])
    small.dh.trajectory_db.dbhandle.execute('delete from trajectories')
    small.dh.trajectory_db.dbhandle.commit()

    monkeypatch.setattr(SmallCorrelator, 'trial_ids', True)
    small.start(mc_mode)
    if mc_mode == MCMODE_SIMPLE:
        small.matchToDisk()

    assert [row[0] for row in small.getState()['rows'] if row[1] != 0] == ['ID_AB']
    assert readTrial(small.db_dir) == ({'ID_AB': makePermanentID(OBS_A)}, [])
    small.stop()



@pytest.mark.parametrize('problem', ['missing', 'damaged', 'locked', 'error'])
def testProblemWithTheDatabase(tmp_path, monkeypatch, trialOn, caplog, problem):
    """ The solutions are published without the database of the IDs, and the error is logged once. """

    monkeypatch.setattr(correlate_rms, 'trial_errors', set())
    small, obs_ids, action = addedStation(tmp_path, monkeypatch, MCMODE_SIMPLE, OBS_C)
    db_path = os.path.join(small.db_dir, 'trajectory_ids.db')
    blocker = None
    if problem == 'missing':
        os.remove(db_path)
    elif problem == 'damaged':
        with open(db_path, 'wb') as f:
            f.write(b'not a database'*1000)
    elif problem == 'locked':
        small.dh.trial_timeout = 0.1
        blocker = TrajectoryIDDatabase(small.db_dir)
        blocker.dbhandle.execute('begin immediate')
    else:
        monkeypatch.setattr(TrajectoryIDDatabase, '_assignTrialID', lambda *args, **kwargs: 1/0)

    # The database of the present IDs has its own message
    monkeypatch.setattr(small.dh, 'linkReplacedID', lambda *args: None)
    with caplog.at_level(logging.WARNING):
        action()
        small.pairAndSolve(obs_ids + [OBS_D])

    messages = [record for record in caplog.records if 'in the trial' in record.getMessage()]
    assert len(messages) == 1
    assert messages[0].exc_info is not None
    assert findProblems(small.getState(), obs_ids + [OBS_D]) == []
    assert [row[0] for row in small.getState()['rows'] if row[1] == 1] == ['ID_ABCD']
    assert os.path.isfile(db_path) == (problem != 'missing')

    # The rest of the pass does not wait for the database again
    assert small.dh.trial_timeout == 0

    if blocker is not None:
        blocker.closeIDDatabase()
    small.stop()



def testTrialChangesNothingElse(tmp_path, monkeypatch):
    """ The folders, the rows and the queues are the same with the trial and without it, which does not touch
        the database of the IDs. A missing one is not made.
    """

    states = []
    for trial_ids in (False, True):
        monkeypatch.setattr(SmallCorrelator, 'trial_ids', trial_ids)
        small, obs_ids, action = secondSolution(tmp_path/str(trial_ids), monkeypatch, \
            [OBS_B, OBS_C, OBS_D])
        db_path = os.path.join(small.db_dir, 'trajectory_ids.db')
        assert os.path.isfile(db_path) == trial_ids

        action()
        small.pairAndSolve(obs_ids)
        states.append(small.getState())
        assert os.path.isfile(db_path) == trial_ids
        small.stop()

    assert states[0] == states[1]

    # Without the trial, the tables are not added to the existing database
    monkeypatch.setattr(SmallCorrelator, 'trial_ids', False)
    base = tmp_path/'existing'
    os.makedirs(str(base/'db'))
    TrajectoryIDDatabase(str(base/'db')).closeIDDatabase()
    small, _, action = addedStation(base, monkeypatch, MCMODE_SIMPLE, OBS_C)
    action()
    small.stop()
    assert readTable(str(base/'db'/'trajectory_ids.db'), TRIAL_TABLES) == []



def testReport(tmp_path):
    """ The report counts the permanent IDs of the published solutions and lists the ones to look at. """

    dir_path = str(tmp_path)

    def runReport():
        """ Run the report from the command line. """

        return subprocess.run([sys.executable, '-m', 'wmpl.Trajectory.CorrelateDB', '--dir_path', dir_path, \
            '--database', 'trajectory_ids', '--action', 'report'], stdout=subprocess.PIPE, text=True)


    assert runReport().returncode == 1
    trajdb = TrajectoryDatabase(dir_path)
    published = PublishedSolutions(tmp_path)
    assert "There was no trial" in runReport().stdout

    # Add a solution from before the trial, and the first one of the trial with one which replaced it and was
    #   not recorded
    addSolution(trajdb, 'old', 'YZ')
    addSolution(trajdb, 'first', 'TU')
    published.publish('first', 'TU')
    published.valid_ids.remove('first')
    addSolution(trajdb, 'missing', 'TUV', removed_ids=['first'])

    # Add a chain, a merge and a split into three parts
    for traj_id, obs, replaced_ids in [('t1', 'AB', []), ('t2', 'ABC', ['t1']), ('m1', 'EF', []), \
        ('m2', 'GH', []), ('m3', 'EFGH', ['m1', 'm2']), ('s1', 'KLMNOP', []), ('s2', 'KL', ['s1']), \
        ('s3', 'MN', []), ('s4', 'OP', [])]:

        addSolution(trajdb, traj_id, obs, removed_ids=replaced_ids)
        published.valid_ids.difference_update(replaced_ids)
        published.publish(traj_id, obs, replaced_id=(replaced_ids + [None])[0])
    trajdb.closeTrajDatabase()

    result = runReport()
    assert result.returncode == 0
    lines = result.stdout.splitlines()
    counts = dict((line[11:].split(',')[0], int(line[:10])) for line in lines if line[:10].strip().isdigit())
    assert counts == {'solutions with a permanent ID': 10, 'permanent IDs': 6, \
        'permanent IDs whose meteor had several IDs until now': 3, 'merged permanent IDs': 1, \
        'split permanent IDs': 2, 'solutions to look at': 2, 'permanent IDs without a valid solution': 1, \
        'permanent IDs lost when their solution was replaced': 0, \
        'permanent IDs shared by several valid solutions': 0, \
        'valid solutions since the trial began without a permanent ID': 1, \
        'valid solutions from before the trial without a permanent ID': 1}
    assert any("missing has no permanent ID" in line for line in lines)
    assert any(line.endswith("{:s} -> {:s}  merged".format(makeTrialID('G'), makeTrialID('E'))) \
        for line in lines)
    assert any(line.endswith("{:s} -> {:s}  split".format(makeTrialID('K'), makeTrialID('M'))) \
        for line in lines)

    # Two valid solutions with one ID are an error
    published.id_db.dbhandle.execute('update trial_solutions set perm_id=?', (makeTrialID('A'),))
    published.id_db.dbhandle.commit()
    published.id_db.closeIDDatabase()
    lines = runReport().stdout.splitlines()
    assert "         1 permanent IDs shared by several valid solutions, should be 0" in lines
    assert any("{:s} is shared by t2, m3, s2, s3, s4".format(makeTrialID('A')) in line for line in lines)
