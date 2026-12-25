""" Tests of what the parent correlator and its child nodes exchange with the solutions: the version of the
    database tables, the uploaded files, and the assignment of a trajectory to a child.
"""

from __future__ import print_function, division, absolute_import

import glob
import json
import logging
import os

import pytest

import wmpl.Utils.remoteDataHandling as rdh_mod
from wmpl.Trajectory.CorrelateEngine import MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.SolverVersion import TRAJ_DB_VERSION
from wmpl.Trajectory.Tests.InterruptedCorrelator import OBS_A, OBS_B, OBS_C, ChildNode, makeMatched, \
    makeSolution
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
