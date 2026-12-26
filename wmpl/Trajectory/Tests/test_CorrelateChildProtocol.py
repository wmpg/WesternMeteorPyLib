""" Tests of what the parent correlator and its child nodes exchange with the solutions: the version of the
    database tables, the uploaded files, and the assignment of a trajectory to a child.
"""

from __future__ import print_function, division, absolute_import

import glob
import json
import logging
import os
import shutil
import time

import pytest

import wmpl.Trajectory.CorrelateRMS as correlate_rms
import wmpl.Utils.remoteDataHandling as rdh_mod
from wmpl.Trajectory.CorrelateDB import TrajectoryIDDatabase
from wmpl.Trajectory.CorrelateEngine import MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.SolverVersion import TRAJ_DB_VERSION
from wmpl.Trajectory.Tests.InterruptedCorrelator import OBS_A, OBS_B, OBS_C, OBS_D, ChildNode, \
    SmallCorrelator, StepCounter, connectNodes, findProblems, makeMatched, makeSolution
from wmpl.Trajectory.Tests.test_CorrelateDistributed import FakeSFTP, _addTrajRow, _fakeTraj, _makeChild, \
    _makeNodeHome, _makeParent, _uploadSimpleSolution, officialChildCode
from wmpl.Trajectory.Tests.test_CorrelateVersions import setDatabaseValues
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.remoteDataHandling import SOLVER_VERSION_FILE, UPLOAD_COMPLETE_MARKER, UPLOAD_WAIT_TIME, \
    makeDispatchedPhase1Name


# Folder of the test meteor, also with a station from another country, its place in the output folder and the
#   reference Julian date
LONG_NAME = '20261201_000000.000_CA'
NEW_LONG_NAME = '20261201_000000.000_CA_US'
DAY_DIR = os.path.join('trajectories', '2026', '202612', '20261201')
PICKLE_NAME = '20261201_000000_trajectory.pickle'
JDT_REF = 2461375.5



@pytest.fixture
def makeParent(tmp_path):
    """ Make a parent with one child node.

    Arguments:
        tmp_path: [Path] Temporary folder of the test.

    Return:
        [function] Makes the data handle of the parent and the home folder of the node in the given mode.
    """

    handles = []

    def _make(node_mode):
        home = _makeNodeHome(str(tmp_path), 'node1')
        dh = _makeParent(str(tmp_path), [('node1', home, 200, node_mode)])
        handles.append(dh)

        return dh, home


    yield _make

    for dh in handles:
        dh.trajectory_db.closeTrajDatabase()
        dh.observations_db.closeObsDatabase()
        dh.candidate_db.closeCandDatabase()



def reportTables(home, traj_db_version):
    """ Change the version of the database tables in the report of a node.

    Arguments:
        home: [str] Home folder of the node on the parent.
        traj_db_version: [int] Version to report, or None to report none as the older code.
    """

    report_path = os.path.join(home, 'files', SOLVER_VERSION_FILE)
    with open(report_path) as f:
        report = json.load(f)

    report.pop('traj_db_version', None)
    if traj_db_version is not None:
        report['traj_db_version'] = traj_db_version

    with open(report_path, 'w') as f:
        json.dump(report, f)



def listFiles(dir_path):
    """ List the files in a folder and its subfolders.

    Arguments:
        dir_path: [str] Path to the folder.

    Return:
        [list] Sorted paths relative to the folder.
    """

    return sorted(os.path.relpath(path, dir_path) for path in glob.glob(os.path.join(dir_path, '**'), \
        recursive=True) if os.path.isfile(path))



def testChildReportsTheVersionOfItsTables(tmp_path):
    """ Check that a child reports the version of its database tables, and that a report without one is read
        as the first version.
    """

    home = _makeNodeHome(str(tmp_path), 'node1')
    child, _ = _makeChild(str(tmp_path), 'node1', home)
    child.getSFTPConnection()
    child._reportSolverVersionOpen()
    files_dir = os.path.join(home, 'files')
    assert rdh_mod.readNodeReport(files_dir)['traj_db_version'] == TRAJ_DB_VERSION

    reportTables(home, None)
    assert rdh_mod.readNodeReport(files_dir)['traj_db_version'] == 1

    child.closeSFTPConnection()



@pytest.mark.parametrize('node_mode', [MCMODE_PHASE1, MCMODE_PHASE2])
def testNewerNodeIsSkipped(makeParent, monkeypatch, caplog, node_mode):
    """ Check that the results of a node with newer database tables stay in its folder until the parent is
        updated, also the ones of a Monte Carlo node which sends no database, and that it gets no new work.
    """

    monkeypatch.setattr(logging.getLogger('wmpl_logger'), 'propagate', True)
    dh, home = makeParent(node_mode)
    files_dir = os.path.join(home, 'files')

    if node_mode == MCMODE_PHASE1:
        _uploadSimpleSolution(os.path.dirname(home), home, 'meteor', LONG_NAME, JDT_REF, ['a', 'b'])

    # Give the Monte Carlo node an input, which it solves
    else:
        traj_path = os.path.join(DAY_DIR, LONG_NAME, PICKLE_NAME)
        savePickle(_fakeTraj('meteor', LONG_NAME), *os.path.split(os.path.join(dh.output_dir, traj_path)))
        _addTrajRow(dh, 'meteor', JDT_REF, status=2, rel_path=traj_path, claim_owner='node1', \
            claim_token='token')
        traj = _fakeTraj('meteor', LONG_NAME, phase_1_only=False)
        traj.assignment_token = 'token'
        setDatabaseValues(traj)
        savePickle(traj, os.path.join(files_dir, 'trajectories', LONG_NAME), PICKLE_NAME)
        open(os.path.join(files_dir, 'trajectories', LONG_NAME, UPLOAD_COMPLETE_MARKER), 'w').close()
        savePickle(traj, os.path.join(files_dir, 'phase1', 'processed'), \
            makeDispatchedPhase1Name(LONG_NAME + '_trajectory.pickle', 'meteor', token='token'))

    reportTables(home, TRAJ_DB_VERSION + 1)
    uploaded = listFiles(files_dir)
    row_query = 'select traj_id, status, claim_owner, phase_1_only from trajectories'
    rows = dh.trajectory_db.dbhandle.execute(row_query).fetchall()

    # Offer it new work of its mode too
    _addTrajRow(dh, 'other', JDT_REF + 1)
    rows.append(('other', 1, None, 1))
    for _ in range(2):
        dh.moveUploadedData()
        dh.checkAndRedistribCands()
        dh.saveCandOrTraj(_fakeTraj('other', LONG_NAME[:-2] + 'US'), 'other_trajectory.pickle', 'phase1')

        assert listFiles(files_dir) == uploaded
        assert dh.trajectory_db.dbhandle.execute(row_query).fetchall() == rows

    warnings = [record for record in caplog.records if 'newer version of WMPL' in record.getMessage()]
    assert len(warnings) == 1

    # Update the parent
    monkeypatch.setattr(rdh_mod, 'TRAJ_DB_VERSION', TRAJ_DB_VERSION + 1)
    dh.moveUploadedData()
    assert os.path.isfile(os.path.join(dh.output_dir, DAY_DIR, LONG_NAME, PICKLE_NAME))
    assert not os.path.isdir(os.path.join(files_dir, 'trajectories', LONG_NAME))
    assert (dh.trajectory_db.getTrajStatus('meteor'), dh.trajectory_db.getTrajStatus('other')) == (1, 1)



def publishOldSolution(dh):
    """ Give the parent a simple solution of the test meteor from two stations.

    Arguments:
        dh: [RMSDataHandle object] The data handle of the parent.
    """

    traj_path = os.path.join(DAY_DIR, LONG_NAME, PICKLE_NAME)
    traj = _fakeTraj('old', LONG_NAME, JDT_REF)
    savePickle(traj, *os.path.split(os.path.join(dh.output_dir, traj_path)))
    savePickle(traj, dh.phase1_dir, LONG_NAME + '_trajectory.pickle')
    _addTrajRow(dh, 'old', JDT_REF, rel_path=traj_path)
    dh.observations_db.addPairedObservations(['a', 'b'], [JDT_REF]*2)



def getState(dh):
    """ Read which solutions of the test meteor the parent has.

    Arguments:
        dh: [RMSDataHandle object] The data handle of the parent.

    Return:
        [tuple] IDs and statuses in the database, names of the folders and of the Monte Carlo inputs, and the
            paired observations.
    """

    rows = dh.trajectory_db.dbhandle.execute('select traj_id, status from trajectories').fetchall()
    folders = [os.path.basename(path) for path in glob.glob(os.path.join(dh.output_dir, DAY_DIR, '*'))]
    inputs = [os.path.basename(path).split('_trajectory')[0] for path in glob.glob(os.path.join( \
        dh.phase1_dir, '*.pickle'))]

    return rows, folders, inputs, [obs_id for obs_id in 'abc' if dh.observations_db.checkObsPaired(obs_id)]



# States of the parent with the old and with the new solution
OLD_STATE = ([('old', 1)], [LONG_NAME], [LONG_NAME], ['a', 'b'])
NEW_STATE = ([('new', 1)], [NEW_LONG_NAME], [NEW_LONG_NAME], ['a', 'b', 'c'])



@pytest.mark.parametrize('same_folder', [False, True])
@pytest.mark.parametrize('files', ['good', 'late', 'incomplete', 'damaged'])
def testOldSolutionStaysUntilTheNewOneArrives(makeParent, files, same_folder):
    """ Check that a solution of the parent stays valid until all files of the one which replaces it have
        arrived and could be read, and that it is replaced together with its folder and Monte Carlo input.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    publishOldSolution(dh)
    assert getState(dh) == OLD_STATE

    longname = LONG_NAME if same_folder else NEW_LONG_NAME
    new_state = ([('new', 1)], [longname], [longname], ['a', 'b', 'c'])
    _uploadSimpleSolution(os.path.dirname(home), home, 'new', longname, JDT_REF, ['a', 'b', 'c'])
    upload_dir = os.path.join(home, 'files', 'trajectories', longname)
    input_path = os.path.join(home, 'files', 'phase1', longname + '_trajectory.pickle')
    marker_path = os.path.join(upload_dir, UPLOAD_COMPLETE_MARKER)

    # The child sends its database and the Monte Carlo input also if the upload of the folder failed
    if files == 'late':
        shutil.move(upload_dir, home)
    elif files == 'incomplete':
        os.remove(marker_path)
    elif files == 'damaged':
        for path in (os.path.join(upload_dir, PICKLE_NAME), input_path):
            with open(path, 'wb') as f:
                f.write(b'damaged')

    dh.moveUploadedData()
    assert getState(dh) == (new_state if files == 'good' else OLD_STATE)
    dh.moveUploadedData()
    assert getState(dh) == (new_state if files == 'good' else OLD_STATE)
    if files == 'damaged':
        assert not os.path.isdir(upload_dir)
        return

    if files == 'late':
        shutil.move(os.path.join(home, longname), upload_dir)
    elif files == 'incomplete':
        open(marker_path, 'w').close()

    dh.moveUploadedData()
    assert getState(dh) == new_state
    assert not os.path.isdir(upload_dir)
    assert not os.path.isfile(input_path)



def testObservationsDatabaseIsNotUsed(makeParent, tmp_path):
    """ Check that a node does not upload its observations database, which the parent does not read, and that
        the parent deletes the one of a node with older code, also if it came alone.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    obs_path = os.path.join(home, 'files', 'observations-1.db')
    open(obs_path, 'w').close()
    dh.moveUploadedData()
    assert not os.path.isfile(obs_path)

    handler, output_dir = _makeChild(str(tmp_path), 'node1', home)
    for db_name in ('observations', 'trajectories'):
        open(os.path.join(output_dir, db_name + '.db'), 'w').close()
    assert handler.uploadToRemote(output_dir)
    db_path, = glob.glob(os.path.join(home, 'files', '*.db'))
    assert os.path.basename(db_path).startswith('trajectories-')



@pytest.mark.parametrize('files_come', [True, False])
def testRowOfOlderCodeIsDeleted(makeParent, files_come):
    """ Check that a row which the older code added for an upload without files is deleted at the start with
        its paired observations, and that the solution is imported if its files come later.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    _addTrajRow(dh, 'new', JDT_REF, status=2, obs_ids=['a', 'b', 'c'], claim_owner='importing')
    dh.observations_db.addPairedObservations(['a', 'b', 'c'], [JDT_REF]*3)
    dh.recoverAtStart()
    assert getState(dh) == ([], [], [], [])

    if files_come:
        _uploadSimpleSolution(os.path.dirname(home), home, 'new', NEW_LONG_NAME, JDT_REF, ['a', 'b', 'c'])
    dh.moveUploadedData()
    assert getState(dh) == (NEW_STATE if files_come else ([], [], [], []))



@pytest.mark.parametrize('obs_ids', [['a', 'b', 'c'], ['a', 'c']])
def testImportRecordsTheReplacedID(makeParent, obs_ids):
    """ Check that the history of the trajectory IDs gets the link from the solution which was replaced by the
        one of a child.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    TrajectoryIDDatabase(dh.db_dir).closeIDDatabase()
    publishOldSolution(dh)
    _uploadSimpleSolution(os.path.dirname(home), home, 'new', NEW_LONG_NAME, JDT_REF, obs_ids)
    dh.moveUploadedData()

    id_db = TrajectoryIDDatabase(dh.db_dir)
    links = id_db.dbhandle.execute('select old_id, new_id, kind from links').fetchall()
    id_db.closeIDDatabase()
    assert links == [('old', 'new', 'replaced')]



@pytest.mark.parametrize('traj_id, traj_version, longname, jdt_shift', [ \
    ('new', 1, LONG_NAME, 0.0003/86400), \
    ('old', 2, LONG_NAME.replace('_000000', '_030000'), 0.125)])
def testUploadReplacesTheSameFolderOrID(makeParent, traj_id, traj_version, longname, jdt_shift):
    """ Check that an uploaded solution replaces the one in the same folder, whose reference time differs by
        less than 1 ms, and the older version of the same trajectory, whose folder has another name.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    publishOldSolution(dh)
    _uploadSimpleSolution(os.path.dirname(home), home, traj_id, longname, JDT_REF + jdt_shift, ['a', 'c'])
    for path in glob.glob(os.path.join(home, 'files', '**', '*.pickle'), recursive=True):
        traj = loadPickle(*os.path.split(path))
        traj.traj_version = traj_version
        savePickle(traj, *os.path.split(path))

    dh.moveUploadedData()
    rows, folders, inputs, paired = getState(dh)
    assert [row for row in rows if row[1] == 1] == [(traj_id, 1)]
    assert (folders, inputs, paired) == ([longname], [longname], ['a', 'c'])



@pytest.mark.parametrize('longname, jdt_shift', [(NEW_LONG_NAME, 0), (LONG_NAME, 0.0003/86400)])
def testNewSolutionWaitsForTheRunOfTheOldOne(makeParent, longname, jdt_shift):
    """ Check that the files of a new solution wait while the Monte Carlo stage has claimed the old one, which
        has the same reference time or the same folder.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    publishOldSolution(dh)
    _uploadSimpleSolution(os.path.dirname(home), home, 'new', longname, JDT_REF + jdt_shift, ['a', 'b', 'c'])

    assert dh.trajectory_db.markBeingProcessed('old')
    dh.moveUploadedData()
    assert getState(dh)[0] == [('old', 2)]
    assert os.path.isdir(os.path.join(home, 'files', 'trajectories', longname))
    assert dh.trajectory_db.getJournalEntries() == []

    assert dh.trajectory_db.unmarkBeingProcessed('old')
    dh.moveUploadedData()
    rows, folders, inputs, paired = getState(dh)
    assert [row for row in rows if row[1] == 1] == [('new', 1)]
    assert (folders, inputs, paired) == ([longname], [longname], ['a', 'b', 'c'])



def listUploads(node):
    """ Load the solutions which a child node uploaded.

    Arguments:
        node: [ChildNode] The node.

    Return:
        [list] Trajectory objects of the folders, and of the Monte Carlo inputs or the receipts.
    """

    files_dir = os.path.join(node.home, 'files')
    paths = sorted(glob.glob(os.path.join(files_dir, 'trajectories', '*', '*.pickle')))
    for name in ('phase1', os.path.join('phase1', 'processed')):
        paths += sorted(glob.glob(os.path.join(files_dir, name, '*.pickle')))

    return [loadPickle(*os.path.split(path)) for path in paths]



@pytest.mark.parametrize('assignment', [None, {'traj_id': 'ID_AB', 'added_later': 2}])
@pytest.mark.parametrize('node_mode', [MCMODE_PHASE1, MCMODE_PHASE2])
def testChildReturnsTheAssignment(tmp_path, monkeypatch, node_mode, assignment):
    """ Check that a child returns everything which the parent gave it with the work, also what a newer parent
        adds, and that it solves the work of an older parent, which gives nothing.
    """

    node = ChildNode(tmp_path, monkeypatch, 'node1', node_mode)
    if node_mode == MCMODE_PHASE1:
        candidate = makeMatched([OBS_A, OBS_B, OBS_C])
        if assignment is not None:
            candidate = {'observations': candidate, 'assignment': dict(assignment)}
        savePickle(candidate, os.path.join(node.home, 'files', 'candidates'), 'cand__disp_1.pickle')

    else:
        traj = makeSolution([OBS_A, OBS_B, OBS_C])
        if assignment is not None:
            traj.assignment = dict(assignment)
        savePickle(traj, os.path.join(node.home, 'files', 'phase1'), makeDispatchedPhase1Name( \
            traj.longname + '_trajectory.pickle', traj.traj_id, token='token'))

    node.runPass()
    node.stop()

    trajs = listUploads(node)
    assert [traj.traj_id for traj in trajs] == ['ID_ABC']*2
    assert [getattr(traj, 'assignment', None) for traj in trajs] == [assignment]*2



@pytest.mark.parametrize('has_assignment, obs_ids, valid_ids', [ \
    (False, ['a', 'c'], ['new', 'old']), \
    (True, ['a', 'c'], ['new']), \
    (True, ['a', 'b', 'c'], ['new'])])
def testResultReplacesTheSolutionItWasMadeFrom(makeParent, monkeypatch, has_assignment, obs_ids, valid_ids):
    """ Check that the solution of a child replaces the one from which it was computed. A child with older
        code does not tell which one it was, so both stay until the parent removes the duplicates.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    publishOldSolution(dh)

    # The time of the first station was corrected, so the two solutions are only connected by the assignment
    jdt_ref = JDT_REF + 0.125
    longname = NEW_LONG_NAME.replace('_000000', '_030000')
    _uploadSimpleSolution(os.path.dirname(home), home, 'new', longname, jdt_ref, obs_ids)
    if has_assignment:
        for path in glob.glob(os.path.join(home, 'files', '**', '*.pickle'), recursive=True):
            traj = loadPickle(*os.path.split(path))
            traj.assignment = {'traj_id': 'old'}
            savePickle(traj, *os.path.split(path))

        # The solution which it replaces is not removed while it is being processed
        assert dh.trajectory_db.markBeingProcessed('old')
        dh.moveUploadedData()
        assert getState(dh)[0] == [('old', 2)]
        assert dh.trajectory_db.unmarkBeingProcessed('old')

        # Also not while the files of the new one cannot be copied
        with monkeypatch.context() as patch:
            patch.setattr(correlate_rms, 'safeCopyOrMove', lambda *args, **kwargs: False)
            dh.moveUploadedData()
        assert getState(dh) == OLD_STATE

    dh.moveUploadedData()
    rows, folders, inputs, paired = getState(dh)
    assert sorted(traj_id for traj_id, status in rows if status == 1) == valid_ids
    names = {'old': LONG_NAME, 'new': longname}
    assert sorted(folders) == sorted(inputs) == sorted(names[traj_id] for traj_id in valid_ids)
    assert paired == sorted(set((['a', 'b'] if 'old' in valid_ids else []) + obs_ids))
    assert glob.glob(os.path.join(home, 'files', '**', '*.pickle'), recursive=True) == []



# Order in which the stations of the meteor upload their data, one entry for every pass of the parent
ARRIVALS = { \
    'one by one': ([OBS_A, OBS_B], [], [OBS_C], [], [OBS_D]), \
    'another country first': ([OBS_A, OBS_D], [OBS_B], [], [], [OBS_C]), \
    'in every pass': ([OBS_C], [OBS_D], [OBS_A], [OBS_B]), \
    'all at once': ([OBS_A, OBS_B, OBS_C, OBS_D],), \
    }



def makeNetwork(tmp_path, monkeypatch):
    """ Make a parent with only the candidate stage and a child node for each of the other stages.

    Arguments:
        tmp_path: [Path] Temporary folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.

    Return:
        [tuple] The parent, the node with the simple stage and the one with the Monte Carlo stage.
    """

    parent = SmallCorrelator(tmp_path/'parent', monkeypatch, MCMODE_CANDS)
    simple_node = ChildNode(tmp_path, monkeypatch, 'simple', MCMODE_PHASE1)
    mc_node = ChildNode(tmp_path, monkeypatch, 'mc', MCMODE_PHASE2)
    connectNodes(parent, [simple_node, mc_node])

    return parent, simple_node, mc_node



@pytest.mark.parametrize('mc_shift', [0, 1])
@pytest.mark.parametrize('n_late', [1, 2, 3])
@pytest.mark.parametrize('arrivals', sorted(ARRIVALS))
def testMeteorIsSolvedOnTwoNodes(tmp_path, monkeypatch, arrivals, n_late, mc_shift):
    """ Check that a meteor whose stations arrive in different orders ends with one solution with all of them,
        also if the nodes only run after every second or third pass of the parent.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    obs_ids = []
    for i in range(40):
        if i < len(ARRIVALS[arrivals]):
            obs_ids += ARRIVALS[arrivals][i]
        parent.runParent(obs_ids)

        # The folders always fit the database, and duplicates are removed in the next pass
        problems = findProblems(parent.getState(), obs_ids)
        assert not [problem for problem in problems if not problem.startswith(("claim left", \
            "missing in the Monte Carlo", "solution which waits", "two solutions"))]
        if i%n_late == 0:
            simple_node.runPass()
        if i%(n_late + 1) == 0:

            # Every run shifts the time by another amount
            mc_node.mc_shift = i*mc_shift
            mc_node.runPass()

    # One Monte Carlo solution is left
    state = parent.getState()
    valid_row, = [row for row in state['rows'] if row[1] == 1]
    assert (sorted(json.loads(valid_row[4])), valid_row[3]) == ([OBS_A, OBS_B, OBS_C, OBS_D], 0)
    assert findProblems(state, obs_ids) == []
    assert (listUploads(simple_node), listUploads(mc_node)) == ([], [])

    for small in (parent, simple_node, mc_node):
        small.stop()



def testParentSendsTheAssignment(tmp_path, monkeypatch):
    """ Check that the parent gives a child the ID of the trajectory with a candidate which solves it again,
        and that a new meteor has none.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    cand_dir = os.path.join(simple_node.home, 'files', 'candidates')
    parent.runParent([OBS_A, OBS_B])
    cand_path, = glob.glob(os.path.join(cand_dir, '*.pickle'))
    assert isinstance(loadPickle(*os.path.split(cand_path)), list)

    # The Monte Carlo stage has the ID in its input
    simple_node.runPass()
    parent.runParent([OBS_A, OBS_B])
    mc_node.runPass()

    # A new station
    parent.runParent([OBS_A, OBS_B, OBS_C])
    parent.runParent([OBS_A, OBS_B, OBS_C])
    cand_path, = glob.glob(os.path.join(cand_dir, '*.pickle'))
    assert loadPickle(*os.path.split(cand_path))['assignment'] == {'traj_id': 'ID_AB'}
    simple_node.runPass()
    assert [(traj.traj_id, traj.assignment) for traj in listUploads(simple_node)] \
        == [('ID_ABC', {'traj_id': 'ID_AB'})]*2

    for small in (parent, simple_node, mc_node):
        small.stop()



@pytest.mark.parametrize('one_pass', [True, False])
@pytest.mark.parametrize('first, second', [([OBS_A, OBS_B], [OBS_A, OBS_B, OBS_C]), \
    ([OBS_A, OBS_B, OBS_C], [OBS_A, OBS_B]), ([OBS_A, OBS_B, OBS_D], [OBS_A, OBS_B])])
def testChildKeepsAnUnsentSolution(tmp_path, monkeypatch, first, second, one_pass):
    """ Check that a child which gets two candidates of a meteor, whose solutions have the same reference
        time and mostly the same folder name, does not write one folder over the other, neither before it
        uploads the first one nor before the parent has taken it.
    """

    full_id = 'ID_' + ''.join([obs_id[-1] for obs_id in max(first, second, key=len)])

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    cand_dir = os.path.join(simple_node.home, 'files', 'candidates')
    for i, obs_ids in enumerate([first, second]):
        savePickle(makeMatched(obs_ids), cand_dir, 'cand{0}__disp_{0}.pickle'.format(i))
        if not one_pass:
            simple_node.runPass()

    if one_pass:
        simple_node.runPass()

    # The folder of the first solution is on the parent, and the second candidate is not reported as done
    if OBS_D not in first:
        upload_path, = glob.glob(os.path.join(simple_node.home, 'files', 'trajectories', '*', '*.pickle'))
        assert sorted(loadPickle(*os.path.split(upload_path)).obs_ids) == first
        assert os.listdir(os.path.join(cand_dir, 'processed')) == ['cand0__disp_0.pickle']

    # The plots and the report also belong to the solution
    for _ in range(4):
        parent.runParent([])
        assert not [problem for problem in findProblems(parent.getState(), first + second) \
            if problem.startswith(('plot', 'report', 'row', 'folder', 'two'))]
        simple_node.runPass()
        mc_node.runPass()

    parent.runParent([])
    state = parent.getState()
    assert [row[0] for row in state['rows'] if row[1] == 1] == [full_id]
    assert findProblems(state, first + second) == []
    assert listUploads(simple_node) == []

    for small in (parent, simple_node, mc_node):
        small.stop()



def passHours(base):
    """ Make the files look as if hours passed since the last pass, so the parent looks for the solutions
        which are missing from the Monte Carlo queue and for interrupted imports.

    Arguments:
        base: [Path] Folder of the test.
    """

    correlate_rms.last_requeue_times.clear()
    for path in glob.glob(str(base/'parent'/'out'/'trajectories'/'**'/'*.pickle'), recursive=True):
        os.utime(path, (time.time() - 4*3600,)*2)
    for path in glob.glob(str(base/'homes'/'**'/'*.importing_*'), recursive=True):
        os.rename(path, path.split('.importing_')[0])



def runNetwork(parent, simple_node, mc_node, obs_ids, n_pass=6):
    """ Run several passes of a parent and its nodes, and check that nothing waits for something which never
        comes.

    Arguments:
        parent: [SmallCorrelator] The parent.
        simple_node: [ChildNode] The node with the simple stage.
        mc_node: [ChildNode] The node with the Monte Carlo stage.
        obs_ids: [list] Observations of the meteor which have arrived.

    Keyword arguments:
        n_pass: [int] Number of passes. 6 by default.

    Return:
        [list] IDs of the valid Monte Carlo solutions.
    """

    for _ in range(n_pass):
        parent.runParent(obs_ids)
        simple_node.runPass()
        mc_node.runPass()
    parent.runParent(obs_ids)

    assert (listUploads(simple_node), listUploads(mc_node)) == ([], [])
    assert not simple_node.dh.remote_data_handler.pendingUpload(simple_node.output_dir, \
        db_dir=simple_node.db_dir, check_phase1=True)
    for name in ('', 'inprogress'):
        assert glob.glob(os.path.join(simple_node.home, 'files', 'candidates', name, '*.pickle')) == []

    state = parent.getState()
    for small in (parent, simple_node, mc_node):
        small.stop()

    return [row[0] for row in state['rows'] if (row[1] == 1) and (row[3] == 0)]



@pytest.mark.parametrize('n_run', [1, 2])
@pytest.mark.parametrize('candidates', [([OBS_A, OBS_B], [OBS_B, OBS_C]), ([OBS_A, OBS_B, OBS_C], \
    [OBS_B, OBS_C]), ([OBS_A, OBS_B], [OBS_A, OBS_B, OBS_C])])
def testCandidatesOfOneMeteorOnOneNode(tmp_path, monkeypatch, candidates, n_run):
    """ Check that a node which holds two overlapping candidates of a meteor and runs twice before the parent
        imports the first solution does not wait forever, although its database keeps only one of the two.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    parent.start()
    for obs_ids in candidates:
        parent.saveCandidate(obs_ids)
    for _ in range(n_run):
        simple_node.runPass()

    assert runNetwork(parent, simple_node, mc_node, [OBS_A, OBS_B, OBS_C]) == ['ID_ABC']



@pytest.mark.parametrize('first', [[OBS_A, OBS_B], [OBS_A, OBS_C], [OBS_B, OBS_C]])
def testConnectionBreaksBeforeTheDatabases(tmp_path, monkeypatch, first):
    """ Check that solutions are imported whose databases were not uploaded, as the connection broke after the
        folders, and which a later solution replaced in the database of the node.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    parent.runParent(first)
    parent.runParent([OBS_A, OBS_B, OBS_C])

    real_put = FakeSFTP.put

    def put(self, local, rem):
        """ Upload only the folders and the inputs of the Monte Carlo stage. """

        if rem.startswith(('files/trajectories-', 'files/observations-')) or ('/processed/' in rem):
            raise IOError("connection lost")
        real_put(self, local, rem)


    with monkeypatch.context() as patch:
        patch.setattr(rdh_mod.time, 'sleep', lambda duration: None)
        patch.setattr(FakeSFTP, 'put', put)
        simple_node.runPass()

    assert runNetwork(parent, simple_node, mc_node, [OBS_A, OBS_B, OBS_C]) == ['ID_ABC']



@pytest.mark.parametrize('n_damaged', [1, 3])
@pytest.mark.parametrize('has_old', [False, True])
def testDamagedUploadIsSolvedAgain(tmp_path, monkeypatch, has_old, n_damaged):
    """ Check that a meteor whose uploaded files were damaged is solved again, but only once, as the files can
        be damaged every time, and that its older solution stays until then.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    obs_ids = [OBS_A, OBS_B]
    if has_old:
        for _ in range(3):
            parent.runParent(obs_ids)
            simple_node.runPass()
            mc_node.runPass()
        parent.runParent(obs_ids)
        obs_ids = obs_ids + [OBS_C]

    n_solved = 0
    for _ in range(6):
        parent.runParent(obs_ids)
        simple_node.runPass()
        mc_node.runPass()
        paths = glob.glob(os.path.join(simple_node.home, 'files', 'trajectories', '*', '*.pickle')) \
            + glob.glob(os.path.join(simple_node.home, 'files', 'phase1', '*.pickle'))
        n_solved += os.path.isdir(os.path.join(simple_node.home, 'files', 'trajectories', \
            makeSolution(obs_ids).longname))
        if n_solved <= n_damaged:
            for path in paths:
                with open(path, 'wb') as f:
                    f.write(b'damaged')
    parent.runParent(obs_ids)

    assert n_solved == 2
    valid_ids = [row[0] for row in parent.getState()['rows'] if row[1] == 1]
    if n_damaged == 1:
        assert valid_ids == ['ID_ABC' if has_old else 'ID_AB']
    else:
        assert valid_ids == (['ID_AB'] if has_old else [])

    for small in (parent, simple_node, mc_node):
        small.stop()



@pytest.fixture
def waitingFolder(tmp_path):
    """ Make a node which has a new solution to upload, whose folder has the name of one on the parent.

    Arguments:
        tmp_path: [Path] Temporary folder of the test.

    Return:
        [tuple] The data handler of the node, its output folder, and the folder on the parent.
    """

    home = _makeNodeHome(str(tmp_path), 'node1')
    handler, output_dir = _makeChild(str(tmp_path), 'node1', home)
    remote_dir = os.path.join(home, 'files', 'trajectories', LONG_NAME)
    savePickle('old', remote_dir, PICKLE_NAME)
    for file_name in ('old_plot.png', UPLOAD_COMPLETE_MARKER):
        open(os.path.join(remote_dir, file_name), 'w').close()
    savePickle('new', os.path.join(output_dir, DAY_DIR, LONG_NAME), PICKLE_NAME)

    yield handler, output_dir, remote_dir

    handler.closeSFTPConnection()



def testWaitingFolderIsNotOverwrittenForAWhile(waitingFolder):
    """ Check that a node does not overwrite a complete folder which the parent has not taken yet, but that it
        does not wait forever, as a parent with older code never takes a folder without a database row. The
        files of the old solution are then removed.
    """

    handler, output_dir, remote_dir = waitingFolder
    marker_path = os.path.join(remote_dir, UPLOAD_COMPLETE_MARKER)

    for age, content in [(0, 'old'), (UPLOAD_WAIT_TIME - 3600, 'old'), (UPLOAD_WAIT_TIME + 3600, 'new')]:
        os.utime(marker_path, (time.time() - age,)*2)
        assert bool(handler.uploadToRemote(output_dir, db_names=())) == (content == 'new')
        assert loadPickle(remote_dir, PICKLE_NAME) == content
        assert sorted(os.listdir(remote_dir)) == sorted([PICKLE_NAME, UPLOAD_COMPLETE_MARKER] \
            + (['old_plot.png'] if content == 'old' else []))



def testConnectionDropsBeforeTheUploadOfAFolder(waitingFolder, monkeypatch):
    """ Check that a node connects again if the connection drops while it looks for a folder which waits on
        the parent, so the folders after it are uploaded in the same pass.
    """

    handler, output_dir, remote_dir = waitingFolder
    shutil.rmtree(remote_dir)
    real_stat = FakeSFTP.stat
    dropped = []

    def stat(self, path):
        """ Drop the connection when the first marker is looked for. """

        if (not dropped) and path.endswith(UPLOAD_COMPLETE_MARKER):
            dropped.append(self)
        if self in dropped:
            raise OSError("Socket is closed")

        return real_stat(self, path)


    monkeypatch.setattr(FakeSFTP, 'stat', stat)
    assert handler.uploadToRemote(output_dir, db_names=())
    assert len(dropped) == 1
    assert loadPickle(remote_dir, PICKLE_NAME) == 'new'



@pytest.mark.parametrize('second', [(1, 'token1'), (1, 'token2'), (2, 'token2')])
def testChildKeepsAnUnsentMonteCarloSolution(tmp_path, monkeypatch, second):
    """ Check that a Monte Carlo solution which could not be uploaded is not overwritten by the one of another
        assignment or version of the trajectory, while the same input is saved again.
    """

    node = ChildNode(tmp_path, monkeypatch, 'mc', MCMODE_PHASE2)
    phase1_dir = os.path.join(node.home, 'files', 'phase1')
    first = (1, 'token1')
    for i, (traj_version, token) in enumerate([first, second]):
        traj = makeSolution([OBS_A, OBS_B])
        traj.traj_version, traj.assignment_token = traj_version, token
        savePickle(traj, phase1_dir, makeDispatchedPhase1Name(traj.longname + '_trajectory.pickle', \
            traj.traj_id, token=token))

        # The connection drops before the first solution is uploaded
        node.start()
        node.online = i > 0
        node.solve()
        node.online = True

    node.upload()
    node.stop()
    trajs = [traj for traj in listUploads(node) if not traj.phase_1_only]
    assert [(traj.traj_version, traj.assignment_token) for traj in trajs] == [first]*2
    assert len(glob.glob(os.path.join(phase1_dir, 'inprogress', '*.pickle'))) == int(second != first)
    assert len(glob.glob(os.path.join(phase1_dir, 'processed', '*.pickle'))) == 1



def getFiles(dir_path):
    """ Read all files under a folder, without the databases and what a node reports in every pass.

    Arguments:
        dir_path: [str] The folder.

    Return:
        [dict] Contents of the files by their path.
    """

    files = {}
    for path in glob.glob(os.path.join(dir_path, '**', '*'), recursive=True):
        if os.path.isfile(path) and ('rejected' not in path) and (not path.endswith(('.db', '.json', \
            'heartbeat'))):
            with open(path, 'rb') as f:
                files[os.path.relpath(path, dir_path)] = f.read()

    return files



def getNetworkState(parent, nodes):
    """ Read everything which a repeated upload must not change.

    Arguments:
        parent: [SmallCorrelator] The parent.
        nodes: [list] ChildNode objects.

    Return:
        [list] Rows of the databases, files of the parent and files in the home folders of the nodes.
    """

    rows = [db.dbhandle.execute('select {}'.format(query)).fetchall() for db, query in \
        [(parent.dh.trajectory_db, '* from trajectories'), \
        (parent.dh.observations_db, 'obs_id, status from paired_obs order by obs_id'), \
        (parent.dh.candidate_db, '* from candidates')]]

    return rows + [getFiles(parent.output_dir)] + [getFiles(node.home) for node in nodes]



@pytest.mark.parametrize('mc_shift', [0, 7])
@pytest.mark.parametrize('n_later', [0, 1, 2, 3])
@pytest.mark.parametrize('is_simple', [True, False])
def testRepeatedUploadChangesNothing(tmp_path, monkeypatch, is_simple, n_later, mc_shift):
    """ Check that a second copy of an upload of either stage is discarded, right after the first one, or
        after the Monte Carlo stage or a new station gave a new solution.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    mc_node.mc_shift = mc_shift
    nodes = [simple_node, mc_node]
    files_dir = os.path.join(nodes[0 if is_simple else 1].home, 'files')
    sent_dir = str(tmp_path/'sent')

    # Keep a copy of the first upload
    obs_ids = [OBS_A, OBS_B]
    parent.runParent(obs_ids)
    simple_node.runPass()
    if not is_simple:
        parent.runParent(obs_ids)
        mc_node.runPass()
    shutil.copytree(files_dir, sent_dir)
    parent.runParent(obs_ids)

    # The next solutions of the meteor are from the other stage and from a new station
    stages = [mc_node, simple_node, mc_node] if is_simple else [simple_node, mc_node, simple_node]
    for i in range(n_later):
        if stages[i] == simple_node:
            obs_ids = obs_ids + [[OBS_C, OBS_D][i//2]]
        parent.runParent(obs_ids)
        stages[i].runPass()
        parent.runParent(obs_ids)
    parent.runParent(obs_ids)

    # Send it again
    state = getNetworkState(parent, nodes)
    for name in (['phase1', 'trajectories', os.path.join('candidates', 'processed')] if is_simple \
        else ['trajectories', os.path.join('phase1', 'processed')]):
        shutil.copytree(os.path.join(sent_dir, name), os.path.join(files_dir, name), dirs_exist_ok=True)
    for db_path in glob.glob(os.path.join(sent_dir, '*.db')):
        shutil.copy(db_path, files_dir)

    for _ in range(2):
        parent.runParent(obs_ids)
        assert getNetworkState(parent, nodes) == state

    for small in (parent, simple_node, mc_node):
        small.stop()



def testLateReceiptKeepsTheClaimOfAnother(makeParent):
    """ Check that a late receipt of a candidate which was taken back does not release the claim of the
        process which solves it now.
    """

    dh, home = makeParent(MCMODE_PHASE1)
    receipt_dir = os.path.join(home, 'files', 'candidates', 'processed')
    for owner, is_claimed in [('local', True), ('node2', True), ('node1', False)]:
        cand_id = '20261201_000000_{}'.format(owner)
        dh.candidate_db.checkAndAddCand(cand_id, 0.0, ['a', 'b'])
        assert dh.candidate_db.markBeingProcessed(cand_id, owner=owner)
        savePickle([], receipt_dir, cand_id + '__disp_1.pickle')
        dh.moveUploadedData()
        assert os.listdir(receipt_dir) == []
        assert dh.candidate_db.getClaimOwner(cand_id) == (owner if is_claimed else None)



def testInputIsNotSolvedTwice(tmp_path, monkeypatch):
    """ Check that the input of the Monte Carlo stage which the parent gave to a node just before it stopped,
        and which is still in its own queue, is not given out again after the node has solved it.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    parent.runParent([OBS_A, OBS_B])
    simple_node.runPass()
    parent.runParent([OBS_A, OBS_B])

    input_path, = glob.glob(os.path.join(mc_node.home, 'files', 'phase1', '*.pickle'))
    traj = loadPickle(*os.path.split(input_path))
    savePickle(traj, parent.dh.phase1_dir, traj.longname + '_trajectory.pickle')

    # An unfinished file of an interrupted run is not published either
    mc_node.runPass()
    open(os.path.join(mc_node.home, 'files', 'trajectories', traj.longname, '_tmp_1'), 'w').close()

    for _ in range(3):
        parent.runParent([OBS_A, OBS_B])
        assert findProblems(parent.getState(), [OBS_A, OBS_B]) == []
        assert not glob.glob(os.path.join(mc_node.home, 'files', 'phase1', '*.pickle'))

    for small in (parent, simple_node, mc_node):
        small.stop()



@pytest.fixture
def importedSolution(tmp_path, monkeypatch):
    """ Make a parent and its nodes, with a simple solution which was imported and waits in the queue.

    Arguments:
        tmp_path: [Path] Temporary folder of the test.
        monkeypatch: [MonkeyPatch object] Changes attributes until the test ends.

    Return:
        [tuple] The parent, the node with the simple stage, the node with the Monte Carlo stage, and the path
            to the input of the Monte Carlo stage.
    """

    parent, simple_node, mc_node = makeNetwork(tmp_path, monkeypatch)
    parent.runParent([OBS_A, OBS_B])
    simple_node.runPass()
    parent.start()
    parent.dh.moveUploadedData()
    input_path, = glob.glob(os.path.join(parent.dh.phase1_dir, '*.pickle'))

    yield parent, simple_node, mc_node, input_path

    for small in (parent, simple_node, mc_node):
        small.stop()



@pytest.mark.parametrize('old_import', [True, False])
def testMissingInputIsQueuedAgain(tmp_path, importedSolution, old_import):
    """ Check that a parent without the simple stage gives a solution to the Monte Carlo stage if it was
        stopped while it imported the solution with older code, which leaves the input on the node, or while
        it gave the input to a node, which leaves the solution claimed.
    """

    parent, simple_node, mc_node, input_path = importedSolution
    if old_import:
        shutil.move(input_path, os.path.join(simple_node.home, 'files', 'phase1'))
    else:
        assert parent.dh.trajectory_db.markBeingProcessed('ID_AB', owner='mc', token='token')

    passHours(tmp_path)
    assert runNetwork(parent, simple_node, mc_node, [OBS_A, OBS_B]) == ['ID_AB']



@pytest.mark.parametrize('place', ['phase1', 'phase1/inprogress', 'phase1/processed', 'local'])
def testRunningInputIsNotQueuedAgain(tmp_path, importedSolution, place):
    """ Check that a parent without the simple stage does not take back the input which a node or another
        process on the parent works on.
    """

    parent, simple_node, mc_node, input_path = importedSolution
    if place == 'local':
        parent.dh.trajectory_db.markBeingProcessed('ID_AB', owner='local')
        os.remove(input_path)
    else:
        parent.dh.checkAndRedistribCands()
        sent_path, = glob.glob(os.path.join(mc_node.home, 'files', 'phase1', '*.pickle'))
        shutil.move(sent_path, os.path.join(mc_node.home, 'files', place, os.path.basename(sent_path)))
        assert not os.path.isfile(input_path)

    for _ in range(2):
        passHours(tmp_path)
        parent.matchToDisk()
        state = parent.getState()
        assert [(row[1], row[5]) for row in state['rows']] == [(2, 'local' if place == 'local' else 'mc')]
        assert state['queues']['phase1'] == []



@pytest.mark.parametrize('new_obs', [OBS_C, OBS_D])
@pytest.mark.parametrize('n_pass', [0, 1, 2, 3])
def testMeteorSurvivesAStop(tmp_path, monkeypatch, n_pass, new_obs):
    """ Stop the simple node, the parent which imports its solution, the Monte Carlo node or the parent which
        imports its solution, while the solution of a meteor is replaced by one with a new station. Check that
        the meteor is in the folders and the database all the time and ends with one Monte Carlo solution.
    """

    n_stop = 3
    while n_stop is not None:
        with monkeypatch.context() as patch:
            base = tmp_path/str(n_stop)
            base.mkdir()
            counter = StepCounter(patch, str(base))
            parent, simple_node, mc_node = makeNetwork(base, patch)
            mc_node.mc_shift = 7

            # Solve the meteor from two stations, and give the simple node the candidate with the new one
            obs_ids = [OBS_A, OBS_B]
            for node in (simple_node, mc_node):
                parent.runParent(obs_ids)
                node.runPass()
            parent.runParent(obs_ids)
            obs_ids = [OBS_A, OBS_B, new_obs]
            parent.runParent(obs_ids)

            def runParent():
                """ Run a pass of the parent. """

                parent.runParent(obs_ids)


            passes = [(simple_node, simple_node.runPass), (parent, runParent), (mc_node, mc_node.runPass), \
                (parent, runParent)]
            for _, run in passes[:n_pass]:
                run()

            # Stop it after more steps every time, until the pass ends before that
            small, run = passes[n_pass]
            stopped = counter.run(run, stop_after=n_stop)
            n_stop = (n_stop + 13) if stopped else None
            if stopped:
                small.dh = None

            for _ in range(6):
                parent.start()
                parent.matchToDisk()
                state = parent.getState()
                assert not [problem for problem in findProblems(state, obs_ids) if problem.startswith(( \
                    'folder', 'row', 'report', 'plot', 'hidden', 'temporary'))]
                assert len([row for row in state['rows'] if row[1] != 0]) > 0

                passHours(base)
                parent.runParent(obs_ids)
                simple_node.runPass()
                mc_node.runPass()

            parent.runParent(obs_ids)
            state = parent.getState()
            valid_row, = [row for row in state['rows'] if row[1] == 1]
            assert (json.loads(valid_row[4]), valid_row[3]) == (obs_ids, 0)
            assert findProblems(state, obs_ids) == []
            for small in (parent, simple_node, mc_node):
                small.stop()
