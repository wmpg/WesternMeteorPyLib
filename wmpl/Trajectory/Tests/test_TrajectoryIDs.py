""" Tests of the database with the history of the trajectory IDs. """

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys

import numpy as np
import pytest

import wmpl.Trajectory.CorrelateDB as CorrelateDB
from wmpl.Trajectory.CorrelateDB import DummyTrajReduced, TrajectoryDatabase, TrajectoryIDDatabase, \
    splitObservationID
from wmpl.Utils.TrajConversions import date2JD


JDT_REF = date2JD(2026, 12, 13, 1, 2, 3)


def makeObsID(name):
    """ Make the ID of an observation of a station with a one-letter name. """

    return 'US000{:s}_20261213-010203.500000_1234'.format(name)



def makeSolution(traj_id, obs, ign_obs, jdt_ref):
    """ Make a reduced trajectory for the trajectory database.

    Arguments:
        traj_id: [str] Trajectory ID.
        obs: [str] One letter for every used observation.
        ign_obs: [str] One letter for every rejected observation.
        jdt_ref: [float] Reference time.

    Return:
        [DummyTrajReduced object] Reduced trajectory.
    """

    traj_reduced = DummyTrajReduced(jdt_ref=jdt_ref, traj_id=traj_id)
    traj_reduced.obs_ids = [makeObsID(name) for name in obs]
    traj_reduced.ign_obs_ids = [makeObsID(name) for name in ign_obs]
    traj_reduced.radiant_eci_mini = None
    traj_reduced.state_vect_mini = None
    traj_reduced.phase_1_only = 0

    return traj_reduced



def addSolution(trajdb, traj_id, obs, ign_obs="", removed_ids=(), jdt_ref=None):
    """ Remove the previous solutions of a meteor and add a new one, as the correlator does.

    Arguments:
        trajdb: [TrajectoryDatabase object] Database to change.
        traj_id: [str] ID of the new solution.
        obs: [str] One letter for every used observation.

    Keyword arguments:
        ign_obs: [str] One letter for every rejected observation. Empty by default.
        removed_ids: [iterable] IDs of the previous solutions. Empty by default.
        jdt_ref: [float] Reference time. By default, it is different for every solution.
    """

    for removed_id in removed_ids:
        trajdb.removeTrajectoryById(removed_id)

    if jdt_ref is None:
        n_rows = trajdb.dbhandle.execute('select ifnull(max(rowid), 0) from trajectories').fetchone()[0]
        jdt_ref = JDT_REF + 1e-6*(n_rows + 1)

    assert trajdb.addTrajectory(makeSolution(traj_id, obs, ign_obs, jdt_ref)) == 1



def fillIDs(dir_path, archive_paths=None):
    """ Fill the database of IDs from the trajectory database in the same folder.

    Arguments:
        dir_path: [str] Folder of the databases.

    Keyword arguments:
        archive_paths: [list] Archives of the trajectory database. None by default.
    """

    iddb = TrajectoryIDDatabase(dir_path)
    try:
        iddb.fillFromTrajDatabase(os.path.join(dir_path, 'trajectories.db'), archive_paths=archive_paths)
    finally:
        iddb.closeIDDatabase()



def readIDs(dir_path, dates=False):
    """ Read everything in the database of IDs.

    Arguments:
        dir_path: [str] Folder of the databases.

    Keyword arguments:
        dates: [bool] Include the dates of the links. False by default.

    Return:
        [list] Rows of the ids, observations and links tables.
    """

    iddb = TrajectoryIDDatabase(dir_path)
    rws = [iddb.dbhandle.execute('select {} from {}'.format(cols, table_name)).fetchall() \
        for cols, table_name in [('*', 'ids'), ('*', 'observations'), \
            ('*' if dates else 'old_id, new_id, kind', 'links')]]
    iddb.closeIDDatabase()

    return rws



def lookupID(dir_path, traj_id):
    """ Look up an ID.

    Arguments:
        dir_path: [str] Folder of the databases.
        traj_id: [str] Trajectory ID.

    Return:
        (current_ids, links):
            - current_ids: [list] Valid IDs.
            - links: [list] A (old_id, new_id, kind) tuple of every link.
    """

    iddb = TrajectoryIDDatabase(dir_path)
    current_ids, links = iddb.lookupID(traj_id)
    iddb.closeIDDatabase()

    return current_ids, [link[:3] for link in links]



@pytest.mark.parametrize('daily', [True, False])
def testChainOfFourChanges(tmp_path, daily):
    """ A meteor whose solution was replaced four times has one chain of links, if the IDs are recorded after
        every change or only at the end. All its IDs lead to the current one.
    """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)

    # The second solution rejects both observations of the first one
    solutions = [('t1', 'AB', ""), ('t2', 'CD', 'AB'), ('t3', 'BCD', 'A'), ('t4', 'BCDE', 'A'), \
        ('t5', 'EF', 'ABCD')]
    for i, (traj_id, obs, ign_obs) in enumerate(solutions):
        addSolution(trajdb, traj_id, obs, ign_obs, removed_ids=[sol[0] for sol in solutions[:i][-1:]])
        if daily or (traj_id == 't5'):
            fillIDs(dir_path)
    trajdb.closeTrajDatabase()

    links = [('t1', 't2', 'replaced'), ('t2', 't3', 'replaced'), ('t3', 't4', 'replaced'), \
        ('t4', 't5', 'replaced')]
    for traj_id, _, _ in solutions:
        assert lookupID(dir_path, traj_id) == (['t5'], links)

    assert lookupID(dir_path, 't6') == (None, [])



def testMergeAndSplit(tmp_path):
    """ Two solutions which became one are merged, and the parts of one which became two are split. """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)

    # Join two solutions, of which the second one is removed later than the first one
    addSolution(trajdb, 'm1', 'AB')
    addSolution(trajdb, 'm2', 'CD')
    addSolution(trajdb, 'm3', 'ABCD', removed_ids=['m1'])
    fillIDs(dir_path)
    trajdb.removeTrajectoryById('m2')

    # Solve the observations of a removed solution as two meteors, of which the second one is solved later
    addSolution(trajdb, 's1', 'EFGH')
    addSolution(trajdb, 's2', 'EF', 'G', removed_ids=['s1'])
    fillIDs(dir_path)
    addSolution(trajdb, 's3', 'GH')
    fillIDs(dir_path)
    trajdb.closeTrajDatabase()

    merged_links = [('m1', 'm3', 'merged'), ('m2', 'm3', 'merged')]
    for traj_id in ['m1', 'm2', 'm3']:
        assert lookupID(dir_path, traj_id) == (['m3'], merged_links)

    assert lookupID(dir_path, 's1') == (['s2', 's3'], [('s1', 's2', 'split'), ('s1', 's3', 'split')])
    assert lookupID(dir_path, 's3') == (['s3'], [('s1', 's3', 'split')])



def testDuplicateOfAnEarlierSolution(tmp_path):
    """ A later duplicate which was removed is merged into the solution which was kept. The links do not make
        a loop when that solution is replaced too.
    """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)
    addSolution(trajdb, 't1', 'ABC')
    addSolution(trajdb, 't2', 'AB')
    trajdb.removeTrajectoryById('t2')
    fillIDs(dir_path)
    assert lookupID(dir_path, 't2') == (['t1'], [('t2', 't1', 'merged')])

    # Without a new solution, no ID is current
    trajdb.removeTrajectoryById('t1')
    fillIDs(dir_path)
    assert lookupID(dir_path, 't2') == ([], [('t2', 't1', 'merged')])

    # The ID is current again if its solution comes back, e.g. from the disk
    addSolution(trajdb, 't1', 'ABC')
    fillIDs(dir_path)
    assert lookupID(dir_path, 't2') == (['t1'], [('t2', 't1', 'merged')])

    addSolution(trajdb, 't3', 'ABCD', removed_ids=['t1'])
    fillIDs(dir_path)
    for traj_id in ['t1', 't2', 't3']:
        assert lookupID(dir_path, traj_id) == (['t3'], [('t1', 't3', 'replaced'), ('t2', 't1', 'merged')])

    # A duplicate with an observation which the replacement of the first solution rejected is not a split
    addSolution(trajdb, 'd1', 'EF')
    addSolution(trajdb, 'd2', 'FG', 'E', removed_ids=['d1'])
    addSolution(trajdb, 'd3', 'FGH', 'E', removed_ids=['d2'])
    addSolution(trajdb, 'd4', 'EH')
    trajdb.removeTrajectoryById('d4')
    trajdb.closeTrajDatabase()
    fillIDs(dir_path)
    assert lookupID(dir_path, 'd1') == (['d3'], [('d1', 'd2', 'replaced'), ('d2', 'd3', 'merged'), \
        ('d4', 'd3', 'merged')])



def testRemovedIDsWithoutASuccessor(tmp_path):
    """ A removed ID is not linked if no other solution has its observations, if it has none, or if only some
        of them were rejected by another solution, which can be of another meteor.
    """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)
    addSolution(trajdb, 'rejected', 'AB')
    addSolution(trajdb, 'partly', 'CD')
    addSolution(trajdb, 'empty', "")
    addSolution(trajdb, 'numbers', "")
    addSolution(trajdb, 'other', 'EF', 'C', removed_ids=['rejected', 'partly', 'empty', 'numbers'])
    addSolution(trajdb, 'other_numbers', "")

    # Old solutions have the numbers of the observations, which are the same for different meteors
    trajdb.dbhandle.execute("update trajectories set obs_ids='[1, 2]' where traj_id like '%numbers'")
    trajdb.closeTrajDatabase()
    fillIDs(dir_path)

    ids, observations, links = readIDs(dir_path)
    assert links == []
    assert len(ids) == 6
    assert len(observations) == 7
    for traj_id in ['rejected', 'partly', 'empty', 'numbers']:
        assert lookupID(dir_path, traj_id) == ([], [])

    # The station and the time of the observations are recorded
    station_id, obs_jd = splitObservationID(makeObsID('A'))
    assert ('rejected', makeObsID('A'), station_id, obs_jd, 0) in observations
    assert ('other', makeObsID('C'), 'US000C', obs_jd, 1) in observations
    assert np.isclose(obs_jd, date2JD(2026, 12, 13, 1, 2, 3, 500), rtol=0, atol=1e-9)
    assert splitObservationID('US000A_1') == (None, None)



@pytest.mark.parametrize('stop_at, n_calls', [('splitObservationID', 8), ('_linkRemovedID', 4), \
    ('_setLinkKinds', 4)])
def testInterruptedAndRepeatedRuns(tmp_path, monkeypatch, stop_at, n_calls):
    """ A run which was interrupted at any step is completed by the next one, and one more run changes
        nothing.
    """

    # Make the same source in two folders
    dir_paths = [str(tmp_path/name) for name in ['complete', 'interrupted']]
    for dir_path in dir_paths:
        os.makedirs(dir_path)
        trajdb = TrajectoryDatabase(dir_path)
        for i in range(5):
            addSolution(trajdb, 'a{:d}'.format(i), 'ABCDEFG'[:i + 2], removed_ids=['a{:d}'.format(i - 1)])
        addSolution(trajdb, 'b1', 'HI')
        addSolution(trajdb, 'b2', 'JK')
        addSolution(trajdb, 'b3', 'HIJK', removed_ids=['b1', 'b2'])
        trajdb.closeTrajDatabase()

    monkeypatch.setattr(CorrelateDB, 'ID_BATCH_SIZE', 2)
    fillIDs(dir_paths[0])

    # Stop the run at the given call of the function
    owner = CorrelateDB if stop_at == 'splitObservationID' else TrajectoryIDDatabase
    func_orig = getattr(owner, stop_at)
    calls = []

    def stoppingFunc(*args):
        calls.append(args)
        if len(calls) == n_calls:
            raise KeyboardInterrupt
        return func_orig(*args)

    monkeypatch.setattr(owner, stop_at, stoppingFunc)
    with pytest.raises(KeyboardInterrupt):
        fillIDs(dir_paths[1])
    monkeypatch.setattr(owner, stop_at, func_orig)

    # Only a part is recorded, but every recorded ID has all its observations
    ids, observations, _ = readIDs(dir_paths[1])
    assert len(ids) > 0
    assert readIDs(dir_paths[1]) != readIDs(dir_paths[0])
    assert observations == [rw for rw in readIDs(dir_paths[0])[1] if rw[0] in [id_row[1] for id_row in ids]]

    # The links are completed even if the rows were purged in the meantime
    if stop_at != 'splitObservationID':
        trajdb = TrajectoryDatabase(dir_paths[1])
        trajdb.purgeTrajDatabase(archdate_jd=JDT_REF + 1)
        trajdb.closeTrajDatabase()

    fillIDs(dir_paths[1])
    assert readIDs(dir_paths[1]) == readIDs(dir_paths[0])

    # The dates of the links do not change either
    rws = readIDs(dir_paths[1], dates=True)
    fillIDs(dir_paths[1])
    assert readIDs(dir_paths[1], dates=True) == rws



def testRowsDeletedFromTheSource(tmp_path):
    """ The IDs whose rows were overwritten or purged between two runs stay recorded and are linked to the
        solutions which replaced them.
    """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)
    addSolution(trajdb, 't1', 'AB', jdt_ref=JDT_REF)
    addSolution(trajdb, 'kept', 'XY')
    fillIDs(dir_path)

    # A solution with the same reference time overwrites the row of the removed one
    addSolution(trajdb, 't2', 'ABC', removed_ids=['t1'], jdt_ref=JDT_REF)
    assert trajdb.dbhandle.execute("select * from trajectories where traj_id='t1'").fetchall() == []
    fillIDs(dir_path)
    assert lookupID(dir_path, 't1') == (['t2'], [('t1', 't2', 'replaced')])

    # The purge does not remove the recorded IDs, and the valid ones stay valid
    rws = readIDs(dir_path, dates=True)
    assert trajdb.purgeTrajDatabase(archdate_jd=JDT_REF + 1)
    assert trajdb.dbhandle.execute('select count(*) from trajectories').fetchone()[0] == 0
    fillIDs(dir_path)
    assert readIDs(dir_path, dates=True) == rws

    # The meteor is solved again after its row was purged
    addSolution(trajdb, 't3', 'ABC')
    trajdb.closeTrajDatabase()
    fillIDs(dir_path)
    assert lookupID(dir_path, 't1') == (['t3'], [('t1', 't2', 'replaced'), ('t2', 't3', 'replaced')])
    assert lookupID(dir_path, 'kept') == (['kept'], [])



def testArchives(tmp_path):
    """ The monthly archives and old copies of the trajectory database are read before it. They give the IDs
        whose rows were overwritten or purged since, but do not make a removed ID valid again.
    """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)

    # The new stations saw the meteor earlier, so the reference times are in the opposite order
    addSolution(trajdb, 'a1', 'AB', jdt_ref=JDT_REF + 2e-6)
    addSolution(trajdb, 'a2', 'ABC', removed_ids=['a1'], jdt_ref=JDT_REF + 1e-6)
    addSolution(trajdb, 'a3', 'ABCG', removed_ids=['a2'], jdt_ref=JDT_REF)
    assert trajdb.archiveTrajDatabase(dir_path, '202612', JDT_REF + 1)
    archive_paths = [os.path.join(dir_path, '202612_trajectories.db')]

    # Copy the database before and after the first solution is overwritten, and purge the second one
    addSolution(trajdb, 't1', 'DE', jdt_ref=JDT_REF)
    addSolution(trajdb, 'removed', 'XY')
    for name in ['copy1.db', 'copy2.db']:
        archive_paths.append(os.path.join(dir_path, name))
        trajdb.dbhandle.execute('vacuum into ?', (archive_paths[-1],))
        addSolution(trajdb, 't2', 'DEF', removed_ids=['t1'], jdt_ref=JDT_REF)
    trajdb.dbhandle.execute("delete from trajectories where traj_id='t2'")
    trajdb.removeTrajectoryById('removed')

    for _ in range(2):
        fillIDs(dir_path, archive_paths=archive_paths)
        assert lookupID(dir_path, 'a1') == (['a3'], [('a1', 'a2', 'replaced'), ('a2', 'a3', 'replaced')])
        assert lookupID(dir_path, 't1') == (['t2'], [('t1', 't2', 'replaced')])
        assert lookupID(dir_path, 'removed') == ([], [])
        assert trajdb.purgeTrajDatabase(archdate_jd=JDT_REF + 1)

    trajdb.closeTrajDatabase()



def testMonteCarloChangesTheObservations(tmp_path):
    """ A solution which is being processed is still valid. If the Monte Carlo solution uses an observation
        which was rejected before, or a new one, the removed solutions with it are linked to its ID.
    """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)

    # The valid solution rejects only one observation of the first one, so it can be of another meteor
    addSolution(trajdb, 't1', 'AB')
    addSolution(trajdb, 't2', 'EF')
    addSolution(trajdb, 't3', 'CD', ign_obs='A', removed_ids=['t1', 't2'], jdt_ref=JDT_REF)
    assert trajdb.markBeingProcessed('t3')

    fillIDs(dir_path)
    assert lookupID(dir_path, 't3') == (['t3'], [])
    assert lookupID(dir_path, 't1') == ([], [])
    assert lookupID(dir_path, 't2') == ([], [])

    # Use the rejected observation
    assert trajdb.updateTrajectoryAfterMC(makeSolution('t3', 'ACD', "", JDT_REF))
    fillIDs(dir_path)
    assert lookupID(dir_path, 't1')[0] == ['t3']
    assert lookupID(dir_path, 't2') == ([], [])

    # Add a new observation
    assert trajdb.updateTrajectoryAfterMC(makeSolution('t3', 'ACDE', "", JDT_REF))
    fillIDs(dir_path)
    assert lookupID(dir_path, 't2')[0] == ['t3']

    trajdb.closeTrajDatabase()



def testOverlappingRuns(tmp_path, monkeypatch):
    """ The IDs which another run records while the links are made are linked by the next run. """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)
    addSolution(trajdb, 't1', 'AB')
    addSolution(trajdb, 'other', 'XY', removed_ids=['t1'])

    # Record the new solution in another run while the first one makes its links
    original_function = TrajectoryIDDatabase._linkRemovedID

    def recordNewSolution(iddb, *args):
        original_function(iddb, *args)
        addSolution(trajdb, 't2', 'ABC')
        iddb._addTrajectories(os.path.join(dir_path, 'trajectories.db'))

    with monkeypatch.context() as context:
        context.setattr(TrajectoryIDDatabase, '_linkRemovedID', recordNewSolution)
        fillIDs(dir_path)

    fillIDs(dir_path)
    assert lookupID(dir_path, 't1') == (['t2'], [('t1', 't2', 'replaced')])

    trajdb.closeTrajDatabase()



def testSourceIsNotChanged(tmp_path):
    """ The trajectory database is not changed or locked while another process is writing to it. """

    dir_path = str(tmp_path)
    trajdb = TrajectoryDatabase(dir_path)
    addSolution(trajdb, 't1', 'AB')
    addSolution(trajdb, 't2', 'ABC', removed_ids=['t1'])

    # Leave a transaction open, whose changes must not be seen
    trajdb.dbhandle.execute('update trajectories set status=0')

    def readSource():
        return [(tmp_path/name).read_bytes() for name in ['trajectories.db', 'trajectories.db-wal']]

    source = readSource()
    fillIDs(dir_path)
    assert readSource() == source
    assert lookupID(dir_path, 't1') == (['t2'], [('t1', 't2', 'replaced')])

    trajdb.dbhandle.commit()
    trajdb.closeTrajDatabase()

    # A database which no other process has open is not changed either
    source = (tmp_path/'trajectories.db').read_bytes()
    fillIDs(dir_path)
    assert (tmp_path/'trajectories.db').read_bytes() == source
    assert lookupID(dir_path, 't1') == ([], [('t1', 't2', 'replaced')])



def testCommandLine(tmp_path):
    """ The IDs are recorded and looked up from the command line, and a wrong folder is not filled. """

    dir_path = str(tmp_path)

    def runAction(*args):
        return subprocess.run([sys.executable, '-m', 'wmpl.Trajectory.CorrelateDB', '--dir_path', dir_path, \
            '--database', 'trajectory_ids', '--action'] + list(args), stdout=subprocess.PIPE, text=True)

    assert runAction('lookup').returncode == 2
    for args in [('fill', ), ('lookup', '--traj_id', 't1')]:
        assert runAction(*args).returncode == 1
    assert not (tmp_path/'trajectory_ids.db').exists()

    trajdb = TrajectoryDatabase(dir_path)
    addSolution(trajdb, 't1', 'AB')
    addSolution(trajdb, 't2', 'ABC', removed_ids=['t1'])
    trajdb.closeTrajDatabase()

    result = runAction('fill')
    assert result.returncode == 0
    assert '1 replaced IDs' in result.stdout

    result = runAction('lookup', '--traj_id', 't1')
    assert 'Current ID: t2\nt1 -> t2  replaced  20' in result.stdout
    assert 't3 is not recorded' in runAction('lookup', '--traj_id', 't3').stdout
    assert os.listdir(str(tmp_path/'logs')) == ['correlate_db_trajectory_ids.log']
