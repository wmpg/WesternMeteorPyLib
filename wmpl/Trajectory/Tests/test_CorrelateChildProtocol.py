""" Tests of what the parent correlator and its child nodes exchange with the solutions: the version of the
    database tables, the uploaded files, and the assignment of a trajectory to a child.
"""

from __future__ import print_function, division, absolute_import

import glob
import json
import logging
import os
import shutil

import pytest

import wmpl.Trajectory.CorrelateRMS as correlate_rms
import wmpl.Utils.remoteDataHandling as rdh_mod
from wmpl.Trajectory.CorrelateDB import TrajectoryIDDatabase
from wmpl.Trajectory.CorrelateEngine import MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.SolverVersion import TRAJ_DB_VERSION
from wmpl.Trajectory.Tests.InterruptedCorrelator import OBS_A, OBS_B, OBS_C, ChildNode, SmallCorrelator, \
    connectNodes, makeMatched, makeSolution
from wmpl.Trajectory.Tests.test_CorrelateDistributed import _addTrajRow, _fakeTraj, _makeChild, \
    _makeNodeHome, _makeParent, _uploadSimpleSolution, officialChildCode
from wmpl.Trajectory.Tests.test_CorrelateVersions import setDatabaseValues
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.remoteDataHandling import SOLVER_VERSION_FILE, UPLOAD_COMPLETE_MARKER, \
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



def testNewSolutionWaitsForTheRunOfTheOldOne(makeParent):
    """ Check that the files of a new solution wait while the Monte Carlo stage has claimed the old one. """

    dh, home = makeParent(MCMODE_PHASE1)
    publishOldSolution(dh)
    _uploadSimpleSolution(os.path.dirname(home), home, 'new', NEW_LONG_NAME, JDT_REF, ['a', 'b', 'c'])

    assert dh.trajectory_db.markBeingProcessed('old')
    dh.moveUploadedData()
    assert getState(dh)[0] == [('old', 2)]
    assert os.path.isdir(os.path.join(home, 'files', 'trajectories', NEW_LONG_NAME))
    assert dh.trajectory_db.getJournalEntries() == []

    assert dh.trajectory_db.unmarkBeingProcessed('old')
    dh.moveUploadedData()
    assert getState(dh) == NEW_STATE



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
