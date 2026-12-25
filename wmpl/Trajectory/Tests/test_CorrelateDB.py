# The MIT License

# Copyright (c) 2024 Mark McIntyre

# Various tests for the CorrelateDB classes

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

""" Unit tests for the CorrelateDB SQLite database classes.

Every CandidateDatabase test below opens the fixture with keep=0 because the default keep=21 purges rows
older than 21 days on open, which would empty the 20 July 2026 fixture once the calendar moves past it;
purging on open is exercised explicitly in testCandDbKeepPurgesOnOpen.
"""

from __future__ import print_function, division, absolute_import

import datetime
import glob
import json
import ntpath
import os
import pathlib
import posixpath
import shutil
import sqlite3
import threading
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from wmpl.Trajectory.CorrelateDB import TRAJ_DB_VERSION, TrajectoryDatabase, CandidateDatabase, \
    ObservationsDatabase, DummyTrajReduced, readTrajObservations
from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator
from wmpl.Trajectory.CorrelateRMS import TrajectoryReduced, RMSDataHandle
from wmpl.Utils.TrajConversions import date2JD, datetime2JD
from wmpl.Utils.Pickling import loadPickle

dbloc = os.path.split(__file__)[0]
jdt_beg = date2JD(2026, 7, 2, 0, 0, 0)
jdt_end = date2JD(2026, 7, 15, 0, 0, 0)
exact_jdt_succ = 2461236.5589184340
exact_jdt_fail = 2461245.5424379872
exact_jdt_fail_1 = 2461228.5865266793
test_traj_id = '20260718225156_h23G2'
failed_traj_id = '20260712222653_4D7Xl'
loaded_traj_path = '20260712_222508_trajectory.pickle'
loaded_traj_id = '20260712222508_r89he'

# Extract the test data from the zip archive
with ZipFile(os.path.join(dbloc, 'test_dbs.zip'), 'r') as zip_ref:
    zip_ref.extractall(dbloc)

###################################################
# Candidate database tests
# Open fixtures with keep=0 so age-based purging on open does not empty them



def testCandDb():
    """ Test adding, querying, and removing candidates in CandidateDatabase. """

    cdb = CandidateDatabase(dbloc, 'test_cands.db', keep=0)
    cand_id = '1784513127.942391_UK'
    ref_dt = 1784513127.942391
    obs_ids = ["UK00A0_20260720-020528.036771_4176", "UK005M_20260720-020528.102589_3959", \
        "UK00AN_20260720-020528.099155_2335"]

    # Cand already exists
    assert cdb.checkAndAddCand(cand_id, ref_dt, obs_ids) is False

    obslist = cdb.getCandidateObs(cand_id)
    assert len(obslist) == 3
    assert 'UK00A0_20260720-020528.036771_4176' in obslist

    # New cand
    cand_id = 'abc123456'
    ref_dt = 12345
    obs_ids = ['a', 'b']
    assert cdb.checkAndAddCand(cand_id, ref_dt, obs_ids) is True

    obslist = cdb.getCandidateObs(cand_id)
    assert len(obslist) == 2
    assert 'a' in obslist

    # Cleanup
    cdb.dbhandle.execute("delete from candidates where cand_id = '{}'".format(cand_id))

    # Check nonexistent candidate
    obslist = cdb.getCandidateObs('potato_123')
    assert len(obslist) == 0

    # Tests for setting, unsetting and checking the cand's processing status
    real_cand_ids = ['1784502166.566642_UK', '1784499242.627764_UK.pickle', \
        os.path.join(os.sep, 'tmp', 'candidates', '1784499242.627764_UK.pickle')]
    for real_cand_id in real_cand_ids:
        assert cdb.isBeingProcessed(real_cand_id) is False

        assert cdb.markBeingProcessed(real_cand_id)
        assert cdb.isBeingProcessed(real_cand_id) is True

        assert cdb.unmarkBeingProcessed(real_cand_id)
        assert  cdb.isBeingProcessed(real_cand_id) is False

    # Also test with nonsense ID
    bad_cand_id = r"foo#'%4$#111"

    assert cdb.isBeingProcessed(bad_cand_id) is False
    assert cdb.markBeingProcessed(bad_cand_id) is False
    assert cdb.unmarkBeingProcessed(bad_cand_id) is False

    cdb.closeCandDatabase()



def testArchAndPurgeCandDb():
    """ Test archiving and purging candidates in CandidateDatabase. """

    shutil.copyfile(os.path.join(dbloc, 'test_cands.db'), os.path.join(dbloc, 'candidates.db'))
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=0)
    rws = cdb.dbhandle.execute('select ref_dt from candidates order by ref_dt asc').fetchall()
    arch_dt = (float(rws[-1][0]) + float(rws[0][0]))/2.0
    arch_jd = datetime2JD(datetime.datetime.fromtimestamp(arch_dt))
    sts = cdb.archiveCandDatabase(dbloc, 'arch', arch_jd)
    rws = cdb.dbhandle.execute('select count(*) from candidates').fetchall()
    assert rws[0][0] == 52
    cdb.closeCandDatabase()
    cdb = CandidateDatabase(dbloc, 'arch_candidates.db', keep=0)
    rws = cdb.dbhandle.execute('select count(*) from candidates').fetchall()
    assert rws[0][0] == 48
    cdb.closeCandDatabase()
    os.remove(os.path.join(dbloc, 'candidates.db'))
    os.remove(os.path.join(dbloc, 'arch_candidates.db'))

    shutil.copyfile(os.path.join(dbloc, 'test_cands.db'), os.path.join(dbloc, 'candidates.db'))
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=0)
    sts = cdb.archiveCandDatabase(dbloc, None, arch_jd)
    rws = cdb.dbhandle.execute('select count(*) from candidates').fetchall()
    assert rws[0][0] == 52
    cdb.closeCandDatabase()
    os.remove(os.path.join(dbloc, 'candidates.db'))



def testMergeCandDb():
    """ Test merging a source candidate database into the main CandidateDatabase. """

    shutil.copyfile(os.path.join(dbloc, 'test_cands.db'), os.path.join(dbloc, 'candidates.db'))
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=0)
    assert cdb.mergeCandDatabase(os.path.join(dbloc, 'test_mc.db'))
    rws = cdb.dbhandle.execute('select count(*) from candidates').fetchall()
    assert rws[0][0] == 131
    cdb.closeCandDatabase()
    os.remove(os.path.join(dbloc, 'candidates.db'))



def testCandDbKeepPurgesOnOpen():
    """ Opening with a keep window drops rows older than it, and keep=0 disables that. """

    shutil.copyfile(os.path.join(dbloc, 'test_cands.db'), os.path.join(dbloc, 'candidates.db'))

    # Keep=0 leaves the fixture alone, however old it is
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=0)
    n_all = cdb.dbhandle.execute('select count(*) from candidates').fetchall()[0][0]
    cdb.closeCandDatabase()
    assert n_all == 100

    # A keep window shorter than the age of the 20 July 2026 fixture empties the database
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=3)
    n_kept = cdb.dbhandle.execute('select count(*) from candidates').fetchall()[0][0]
    cdb.closeCandDatabase()
    assert n_kept == 0

    os.remove(os.path.join(dbloc, 'candidates.db'))


###################################################
# Observations database tests



def testPairinAndUnpairingObs():
    """ Test pairing and unpairing observations in ObservationsDatabase. """

    odb = ObservationsDatabase(dbloc, 'test_obs.db')

    # Test checking for a nonexistent and real already-paired observation
    assert odb.checkObsPaired('abcdedgf') is False
    assert odb.checkObsPaired('UK00A5_20260702-225405.573159_1605')

    # Special characters, bad values and sql-injection type stuff
    assert odb.checkObsPaired("abcd'edgf") is False
    assert odb.checkObsPaired(r"abcd,edgf") is False
    assert odb.checkObsPaired(r"abcd%edgf") is False
    assert odb.checkObsPaired(r"abcd;drop table banana") is False

    # Test unpairing a nonsense value and then a two real observations
    assert odb.unpairObs(['nonsense_value'])
    assert odb.unpairObs(['UK009K_20260713-022400.679677_6047', 'UK009K_20260712-012935.530139_4333'])

    # Confirm the obs got unpaired
    assert odb.checkObsPaired('UK009K_20260713-022400.679677_6047') is False
    assert odb.checkObsPaired('UK009K_20260712-012935.530139_4333') is False

    # Now add them back
    odb.addPairedObservations(['UK009K_20260713-022400.679677_6047', 'UK009K_20260712-012935.530139_4333'], \
        [2461234.6000050465, 2461233.562214929])

    # Confirm the obs got re=paired
    assert odb.checkObsPaired('UK009K_20260713-022400.679677_6047')
    assert odb.checkObsPaired('UK009K_20260712-012935.530139_4333')

    # Special characters, bad values and sql-injection type stuff
    assert odb.unpairObs([r"foo'bar"])
    assert odb.unpairObs([r"foo,bar"])
    assert odb.unpairObs([r"foo%bar"])
    assert odb.unpairObs([r"foo;bar"])
    assert odb.unpairObs([r"foo;drop table banana"])

    # Check we can retrieve linked obs with a real jdt
    vals = odb.getLinkedObservations(2461234.6000050465)
    assert len(vals) == 2
    assert 'UK009K_20260713-022400.679677_6047' in vals

    # And a nonexistent observation set
    vals = odb.getLinkedObservations(2461234.6)
    assert len(vals) == 0

    odb.closeObsDatabase()



def testCreateObsDatabase():
    """ Test creating a new ObservationsDatabase schema on disk. """

    odb = ObservationsDatabase(dbloc, 'dummy.db')
    assert os.path.isfile(os.path.join(dbloc, 'dummy.db'))
    odb.closeObsDatabase()
    os.remove(os.path.join(dbloc, 'dummy.db'))
    return



def testArchAndPurgeObsDb():
    """ Test archiving and purging observations in ObservationsDatabase. """

    # Test archiving half the data
    shutil.copyfile(os.path.join(dbloc, 'test_obs.db'), os.path.join(dbloc, 'observations.db'))
    cdb = ObservationsDatabase(dbloc, 'observations.db')
    rws = cdb.dbhandle.execute('select obs_dt from paired_obs order by obs_dt asc').fetchall()
    arch_jd = (float(rws[-1][0]) + float(rws[0][0]))/2.0
    assert cdb.archiveObsDatabase(dbloc, 'arch', arch_jd)
    rws = cdb.dbhandle.execute('select count(*) from paired_obs').fetchall()
    assert rws[0][0] == 74
    cdb.closeObsDatabase()
    cdb = ObservationsDatabase(dbloc, 'arch_observations.db')
    rws = cdb.dbhandle.execute('select count(*) from paired_obs').fetchall()
    assert rws[0][0] == 26
    cdb.closeObsDatabase()
    os.remove(os.path.join(dbloc, 'observations.db'))
    os.remove(os.path.join(dbloc, 'arch_observations.db'))

    # Test passing None for arch_prefix which purges without archiving
    shutil.copyfile(os.path.join(dbloc, 'test_obs.db'), os.path.join(dbloc, 'observations.db'))
    cdb = ObservationsDatabase(dbloc, 'observations.db')
    assert cdb.archiveObsDatabase(dbloc, None, arch_jd)
    rws = cdb.dbhandle.execute('select count(*) from paired_obs').fetchall()
    assert rws[0][0] == 74
    cdb.closeObsDatabase()
    os.remove(os.path.join(dbloc, 'observations.db'))



def testMergeObsDb():
    """ Test merging a source observations database into the main ObservationsDatabase. """

    shutil.copyfile(os.path.join(dbloc, 'test_obs.db'), os.path.join(dbloc, 'observations.db'))
    cdb = ObservationsDatabase(dbloc, 'observations.db')
    assert cdb.mergeObsDatabase(os.path.join(dbloc, 'test_mo.db'))
    rws = cdb.dbhandle.execute('select count(*) from paired_obs').fetchall()
    assert rws[0][0] == 146
    cdb.closeObsDatabase()
    os.remove(os.path.join(dbloc, 'observations.db'))

############################################
# Trajectories Database Tests



def resetTrajDb(trajdb):
    """ Reset test trajectory rows added or modified during TrajectoryDatabase tests.

    Arguments:
        trajdb: [TrajectoryDatabase object] Trajectory database handle to reset.
    """

    # Delete any previously-added or modified traj just in case
    trajdb.dbhandle.execute("delete from trajectories where traj_id = '{}'".format(loaded_traj_id))
    trajdb.dbhandle.execute("delete from failed_trajectories where traj_id = '{}'".format(loaded_traj_id))
    trajdb.dbhandle.execute("update trajectories set status=1 where jdt_ref = {}".format(exact_jdt_succ))
    trajdb.dbhandle.execute("update failed_trajectories set status=1 where jdt_ref = {}".format( \
        exact_jdt_fail))

    trajdb.dbhandle.execute("delete from failed_trajectories where traj_id = '{}'".format(loaded_traj_id))
    trajdb.dbhandle.execute("delete from trajectories where traj_id = '{}'".format(loaded_traj_id))
    trajdb.dbhandle.execute('commit')



def testCreateTrajDatabase():
    """ Test creating a new TrajectoryDatabase schema on disk. """

    odb = TrajectoryDatabase(dbloc, 'dummy.db')
    assert os.path.isfile(os.path.join(dbloc, 'dummy.db'))
    odb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'dummy.db'))
    return



def testGetTrajectories():
    """ Test querying trajectories by date range and status from TrajectoryDatabase. """

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')
    resetTrajDb(trajdb)

    # Single date, non-failed, not including logically deleted
    trajs = trajdb.getTrajectories('.', [jdt_beg, None], failed=False, inc_deleted=False, verbose=False)
    assert len(trajs) == 45

    # Single date, non-failed, including logically deleted
    trajs = trajdb.getTrajectories('.', [jdt_beg, None], failed=False, inc_deleted=True, verbose=False)
    assert len(trajs) == 47

    # Two dates, non-failed, not including logically deleted
    trajs = trajdb.getTrajectories('.', [jdt_beg, jdt_end], failed=False, inc_deleted=False, verbose=False)
    assert len(trajs) == 30

    # Two dates, non-failed,  including logically deleted
    trajs = trajdb.getTrajectories('.', [jdt_beg, jdt_end], failed=False, inc_deleted=True, verbose=False)
    assert len(trajs) == 31

    # Failed traj, one date, ignoring logically deleted (which should never appear in this table)
    trajs = trajdb.getTrajectories('.', [jdt_beg, None], failed=True, inc_deleted=False, verbose=False)
    assert len(trajs) == 48

    # Failed traj, two dates, ignoring logically deleted (which never appear in this table)
    trajs = trajdb.getTrajectories('.', [jdt_beg, jdt_end], failed=True, inc_deleted=False, verbose=False)
    assert len(trajs) == 15

    # Try inverted dates
    trajs = trajdb.getTrajectories('.', [jdt_end, jdt_beg], failed=False, inc_deleted=False, verbose=False)
    assert len(trajs) == 0

    # Try two bad dates in the far past
    trajs = trajdb.getTrajectories('.', [1, 2], failed=False, inc_deleted=False, verbose=False)
    assert len(trajs) == 0

    # Try one date in the future
    trajs = trajdb.getTrajectories('.', [5555555, None], failed=False, inc_deleted=False, verbose=False)
    assert len(trajs) == 0

    # Non-numeric and hackery
    trajs = trajdb.getTrajectories('.', ["jdt_beg", None], failed=False, inc_deleted=False, verbose=False)
    assert len(trajs) == 0
    trajs = trajdb.getTrajectories('.', ["1;drop table foo", None], failed=False, inc_deleted=False, \
        verbose=False)
    assert len(trajs) == 0

    trajdb.closeTrajDatabase()



def testProcessingFlags():
    """ Test setting and clearing processing flags in TrajectoryDatabase. """

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')
    resetTrajDb(trajdb)

    # Tests for setting, unsetting and checking the cand's processing status
    real_traj_id  = '20260719003629_16xBY'
    assert trajdb.isBeingProcessed(real_traj_id) is False

    res = trajdb.markBeingProcessed(real_traj_id)
    assert trajdb.isBeingProcessed(real_traj_id) is True

    res = trajdb.unmarkBeingProcessed(real_traj_id)
    assert  trajdb.isBeingProcessed(real_traj_id) is False

    # Also test with nonsense ID
    bad_cand_id = r"foo#'%4$#111"

    assert trajdb.isBeingProcessed(bad_cand_id) is False
    assert trajdb.markBeingProcessed(bad_cand_id) is False
    assert trajdb.unmarkBeingProcessed(bad_cand_id) is False

    trajdb.closeTrajDatabase()



############################################
def testGetTrajBasics():
    """ Tests for getTrajBasics. """

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')
    resetTrajDb(trajdb)

    # Retrieve from success table
    rows = trajdb.getTrajBasics('.', [None, None])
    assert len(rows) == 47
    rows = trajdb.getTrajBasics('.', [exact_jdt_succ, None])
    assert len(rows) == 1
    rows = trajdb.getTrajBasics('.', [jdt_beg, jdt_end])
    assert len(rows) == 30

    # Retrieve from failed table
    rows = trajdb.getTrajBasics('.', [None, None], failed=True)
    assert len(rows) == 48
    rows = trajdb.getTrajBasics('.', [exact_jdt_fail, None], failed=True)
    assert len(rows) == 1
    rows = trajdb.getTrajBasics('.', [jdt_beg, jdt_end], failed=True)
    assert len(rows) == 15

    # A variety of bad dates, dates backwards, far future, far past
    rows = trajdb.getTrajBasics('.', [jdt_end, jdt_beg])
    assert len(rows) == 0
    rows = trajdb.getTrajBasics('.', [5555555, None])
    assert len(rows) == 0
    rows = trajdb.getTrajBasics('.', [1, 2])
    assert len(rows) == 0

    # And some non-numeric or dangerous values
    rows = trajdb.getTrajBasics('.', ['bob', None])
    assert len(rows) == 0
    rows = trajdb.getTrajBasics('.', ['bob', r"12345;delete foo from bar"])
    assert len(rows) == 0

    trajdb.closeTrajDatabase()



############################################
def testCheckTrajIfFailed():
    """ Tests for checkTrajIfFailed. """

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')
    resetTrajDb(trajdb)

    # Test for a failed traj with status = 1 (not logically deleted)
    trajs = trajdb.getTrajectories('.', [exact_jdt_fail_1, exact_jdt_fail_1], failed=True, \
        inc_deleted=False, verbose=False)
    assert len(trajs) == 1

    traj_reduced = TrajectoryReduced(None, json_dict=trajs[0])
    res = trajdb.checkTrajIfFailed(traj_reduced, verbose=True)
    assert res is True

    # Test for a failed traj, including logically deleted
    trajs = trajdb.getTrajectories('.', [exact_jdt_fail, exact_jdt_fail], failed=True, inc_deleted=True, \
        verbose=False)
    assert len(trajs) == 1

    traj_reduced = TrajectoryReduced(None, json_dict=trajs[0])
    res = trajdb.checkTrajIfFailed(traj_reduced, verbose=True)
    assert res is True

    # Now test for a non-failed traj
    trajs = trajdb.getTrajectories('.', [exact_jdt_succ, exact_jdt_succ], failed=False, inc_deleted=False, \
        verbose=False)
    assert len(trajs) == 1

    traj_reduced = TrajectoryReduced(None, json_dict=trajs[0])
    res = trajdb.checkTrajIfFailed(traj_reduced, verbose=True)
    assert res is False

    # Now test for a nonexistent traj - bad data
    json_data = {'no_data': 'none'}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    res = trajdb.checkTrajIfFailed(traj_reduced)
    assert res is False

    # jdt_ref is not in the table
    json_data = {'jdt_ref': exact_jdt_fail - 0.0001, 'participating_stations': "", 'ignored_stations': ""}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    res = trajdb.checkTrajIfFailed(traj_reduced)
    assert res is False

    # jdt_ref is good but participating or ignored stations dont match
    json_data = {'jdt_ref': exact_jdt_fail, 'participating_stations': 'UK0005,UK002F', \
        'ignored_stations': 'UK000S'}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    res = trajdb.checkTrajIfFailed(traj_reduced)
    assert res is False

    trajdb.closeTrajDatabase()



############################################
def testAddTrajectory():
    """ Tests for addTrajectory. """

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')
    resetTrajDb(trajdb)

    # Add to successful table
    traj_reduced = TrajectoryReduced(traj_file_path=os.path.join(dbloc, loaded_traj_path))
    assert trajdb.addTrajectory(traj_reduced, failed=False) == 1

    cur = trajdb.dbhandle.execute("select count(*) from trajectories where traj_id = '{}'".format( \
        traj_reduced.traj_id))
    dta = cur.fetchall()
    numrows = dta[0][0]
    assert numrows == 1

    # Add malformed trajectory with missing elements
    json_data = {'jdt_ref': exact_jdt_fail, 'participating_stations': ['UK0005,UK002F'], \
        'ignored_stations': ['UK000S']}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    assert trajdb.addTrajectory(traj_reduced, failed=False) == 0

    # Trying add to failed table
    traj_failed = TrajectoryReduced(traj_file_path=os.path.join(dbloc, loaded_traj_path))
    assert trajdb.addTrajectory(traj_failed, failed=True) == 1

    res = trajdb.checkTrajIfFailed(traj_failed)
    assert res is True

    # Add malformed traj to the table with bad data or hackery
    json_data = {'jdt_ref': exact_jdt_fail, 'participating_stations': ['UK0005,UK002F'], \
        'ignored_stations': ['UK000S']}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    assert trajdb.addTrajectory(traj_reduced, failed=False) == 0

    json_data = {'jdt_ref': "notadate", 'participating_stations': ['UK0005,UK002F'], \
        'ignored_stations': ['UK000S']}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    assert trajdb.addTrajectory(traj_reduced, failed=False) == 0

    json_data = {'jdt_ref': "2345678;drop table foo", 'participating_stations': ['UK0005,UK002F'], \
        'ignored_stations': ['UK000S']}
    traj_reduced = TrajectoryReduced(None, json_dict=json_data)
    assert trajdb.addTrajectory(traj_reduced, failed=False) == 0

    trajdb.closeTrajDatabase()



############################################
def testRemoveTrajectoryById():
    """ Tests for removeTrajectoryById. """

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')
    resetTrajDb(trajdb)

    # Test a real successful trajectory
    trajdb.removeTrajectoryById('{}'.format(test_traj_id))
    cur = trajdb.dbhandle.execute( \
        "select count(*) from trajectories where traj_id = '{}' and status=0".format(test_traj_id))
    dta = cur.fetchall()
    numrows = dta[0][0]
    assert numrows == 1

    # And from the failed table
    trajdb.removeTrajectoryById(failed_traj_id, failed=True)
    cur = trajdb.dbhandle.execute("select count(*) from failed_trajectories where traj_id = '{}' and " \
        "status=0".format(failed_traj_id))
    dta = cur.fetchall()
    numrows = dta[0][0]
    assert numrows == 1

    # And passing None - this returns False
    assert trajdb.removeTrajectoryById(None) is False

    # Test for removing a nonexistent or illegal ID - this will return True
    assert trajdb.removeTrajectoryById('20260712123456_ZZZZZZZ')
    assert trajdb.removeTrajectoryById(r'20260712%123456_ZZZZZZZ')
    assert trajdb.removeTrajectoryById(r'20260712;drop table frobozz')

    trajdb.closeTrajDatabase()



def testArchAndPurgeTrajDb():
    """ Test archiving and purging trajectories in TrajectoryDatabase. """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    cdb = TrajectoryDatabase(dbloc, 'trajectories.db')
    rws = cdb.dbhandle.execute('select jdt_ref from trajectories order by jdt_ref asc').fetchall()
    arch_jd = (float(rws[-1][0]) + float(rws[0][0]))/2.0
    assert cdb.archiveTrajDatabase(dbloc, 'arch', arch_jd)
    rws = cdb.dbhandle.execute('select count(*) from trajectories').fetchall()
    assert rws[0][0] == 34
    cdb.closeTrajDatabase()
    cdb = TrajectoryDatabase(dbloc, 'arch_trajectories.db')
    rws = cdb.dbhandle.execute('select count(*) from trajectories').fetchall()
    assert rws[0][0] == 15
    cdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))
    os.remove(os.path.join(dbloc, 'arch_trajectories.db'))

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    cdb = TrajectoryDatabase(dbloc, 'trajectories.db')
    assert cdb.archiveTrajDatabase(dbloc, None, arch_jd)
    rws = cdb.dbhandle.execute('select count(*) from trajectories').fetchall()
    assert rws[0][0] == 34
    cdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))



def testPurgeTrajDbClearsBothTables():
    """ Purging must empty failed_trajectories as well as trajectories.

    Archiving copies rows out and then calls purge to delete them, so a purge that stops after the
    first table leaves the failed trajectories behind and re-copies them into the archive on every
    later run.
    """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    trajdb = TrajectoryDatabase(dbloc, 'trajectories.db')

    def counts():
        return tuple(trajdb.dbhandle.execute( \
            'select count(*) from {:s}'.format(t)).fetchall()[0][0] \
            for t in ['trajectories', 'failed_trajectories'])

    assert counts() == (49, 49)

    # A cutoff past every row in either table purges all completed/removed trajectories and all failed
    #   trajectories, while keeping active phase-1-only rows awaiting Monte Carlo (1 row in test_traj.db)
    latest = max(trajdb.dbhandle.execute( \
        'select max(jdt_ref) from {:s}'.format(t)).fetchall()[0][0] \
        for t in ['trajectories', 'failed_trajectories'])

    assert trajdb.purgeTrajDatabase(archdate_jd=latest + 1)
    assert counts() == (1, 0)

    trajdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))



def testClearProcessingFlagResetsAndReports():
    """ Rows left mid-processing by a crash are returned to the live state, and success is reported. """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    trajdb = TrajectoryDatabase(dbloc, 'trajectories.db')

    trajdb.dbhandle.execute('update trajectories set status=2 where status=1')
    trajdb.dbhandle.commit()
    n_stuck = trajdb.dbhandle.execute('select count(*) from trajectories where status=2').fetchall()[0][0]
    assert n_stuck > 0

    assert trajdb.clearProcessingFlag() is True
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=2').fetchall()[0][0] == 0
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()[0][0] \
        == n_stuck

    trajdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))



def testDatabasesAreDetachedAfterMergeAndArchive():
    """ Every attached database is detached again, whichever name it was attached under.

    A merge attaches the other database as "sourcedb" and an archive attaches as "archdb". Leaving
    either attached keeps a file handle open and makes the next attach of the same name fail.
    """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    trajdb = TrajectoryDatabase(dbloc, 'trajectories.db')

    def attached(db):
        return sorted(row[1] for row in db.dbhandle.execute('pragma database_list').fetchall())

    assert trajdb.mergeTrajDatabase(os.path.join(dbloc, 'test_mt.db'))
    assert attached(trajdb) == ['main'], 'sourcedb left attached after a merge'

    latest = trajdb.dbhandle.execute('select max(jdt_ref) from trajectories').fetchall()[0][0]
    assert trajdb.archiveTrajDatabase(dbloc, 'arch', latest + 1)
    assert attached(trajdb) == ['main'], 'archdb left attached after an archive'

    trajdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))
    os.remove(os.path.join(dbloc, 'arch_trajectories.db'))

    # The candidate database attaches under the same two names
    shutil.copyfile(os.path.join(dbloc, 'test_cands.db'), os.path.join(dbloc, 'candidates.db'))
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=0)

    assert cdb.mergeCandDatabase(os.path.join(dbloc, 'test_mc.db'))
    assert attached(cdb) == ['main'], 'sourcedb left attached after a candidate merge'

    cdb.closeCandDatabase()
    os.remove(os.path.join(dbloc, 'candidates.db'))



def testArchivingLosesNoRecordAddedWhileItRuns(tmp_path):
    """ A paired observation added by another process while the old records are archived is neither copied
        and lost nor deleted without being copied: archiving holds the write lock from the copy to the
        deletion, so the other process waits.
    """

    db_dir = str(tmp_path)
    obsdb = ObservationsDatabase(db_dir, 'observations.db')
    obsdb.addPairedObservations(['old_1', 'old_2'], [2460000.5, 2460001.5])

    # Another process adds an old record just as the old records are deleted
    added = []

    def addRecordFromAnotherProcess(statement):
        if (not added) and statement.strip().lower().startswith('delete from paired_obs'):
            other = sqlite3.connect(os.path.join(db_dir, 'observations.db'), timeout=0.1)
            try:
                other.execute("insert into paired_obs values ('late', 2460002.5, 1)")
                other.commit()
                added.append(True)
            except sqlite3.OperationalError:
                added.append(False)
            other.close()

    obsdb.dbhandle.set_trace_callback(addRecordFromAnotherProcess)
    assert obsdb.archiveObsDatabase(db_dir, 'arch', 2460010.5)
    obsdb.dbhandle.set_trace_callback(None)

    # The other process had to wait, and adds its record once the archiving is done
    assert added == [False]
    obsdb.addPairedObservations(['late'], [2460002.5])

    archdb = sqlite3.connect(os.path.join(db_dir, 'arch_observations.db'))
    archived = set(row[0] for row in archdb.execute('select obs_id from paired_obs'))
    archdb.close()
    kept = set(row[0] for row in obsdb.dbhandle.execute('select obs_id from paired_obs'))
    obsdb.closeObsDatabase()

    assert archived == set(['old_1', 'old_2'])
    assert 'late' in (archived | kept)



def testFailedMergeStillDetachesTheSource():
    """ A merge that fails must leave nothing attached, or the next merge cannot attach the name.

    The success path detaches explicitly, so only a failure reaches safeDetachDatabase. A source
    database whose table does not match is the realistic case: it comes from a node running a
    different version.
    """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    trajdb = TrajectoryDatabase(dbloc, 'trajectories.db')

    # A source with the right table name but the wrong columns, so the insert fails
    bad_src = os.path.join(dbloc, 'mismatched_source.db')
    bad_db = sqlite3.connect(bad_src)
    bad_db.execute('create table trajectories (jdt_ref real)')
    bad_db.execute('create table failed_trajectories (jdt_ref real)')
    bad_db.commit()
    bad_db.close()

    assert trajdb.mergeTrajDatabase(bad_src) is False
    assert sorted(row[1] for row in trajdb.dbhandle.execute( \
        'pragma database_list').fetchall()) == ['main'], 'the failed source is still attached'

    # The real consequence: the next merge has to be able to attach the same name again
    assert trajdb.mergeTrajDatabase(os.path.join(dbloc, 'test_mt.db'))

    trajdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))
    os.remove(bad_src)



def testSafeDetachDatabaseDetachesTheNameItIsGiven():
    """ safeDetachDatabase must detach the database it is asked to, under either name.

    It runs on the error paths of the merge and archive functions, which attach as "sourcedb" and
    "archdb" respectively. Those paths are hard to reach from outside, so the helper is exercised
    directly: a version that detaches a fixed name, or the literal string "dbname", leaves the other
    one attached and the next attach of that name then fails.
    """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    shutil.copyfile(os.path.join(dbloc, 'test_cands.db'), os.path.join(dbloc, 'candidates.db'))

    trajdb = TrajectoryDatabase(dbloc, 'trajectories.db')
    cdb = CandidateDatabase(dbloc, 'candidates.db', keep=0)

    def attached(db):
        return sorted(row[1] for row in db.dbhandle.execute('pragma database_list').fetchall())

    for db, other in [(trajdb, os.path.join(dbloc, 'test_mt.db')), \
        (cdb, os.path.join(dbloc, 'test_mc.db'))]:

        for name in ['sourcedb', 'archdb']:
            db.dbhandle.execute("attach database ? as {:s}".format(name), (other,))
            assert name in attached(db)

            db.safeDetachDatabase(name)
            assert attached(db) == ['main'], '{:s} was not detached'.format(name)

            # The point of detaching: the same name has to be usable again
            db.dbhandle.execute("attach database ? as {:s}".format(name), (other,))
            db.safeDetachDatabase(name)
            assert attached(db) == ['main']

    trajdb.closeTrajDatabase()
    cdb.closeCandDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))
    os.remove(os.path.join(dbloc, 'candidates.db'))



def testAddTrajectoryOnlyFlagsARealDuplicate(tmp_path):
    """ A second on-disk copy with the same traj_id is a duplicate (-1) only while the copy the
        database points at exists. If that copy is gone, the row is stale and is pointed at the new copy.

    updateTrajectoryDatabase deletes a folder when addTrajectory returns -1, so a -1 for a stale row
    deletes the only remaining copy of the trajectory.
    """

    day_dir = os.path.join(str(tmp_path), 'trajectories', '2026', '202607', '20260712')
    copies = {}
    for name in ['20260712_222508.099_UK', '20260712_222508.100_UK']:
        os.makedirs(os.path.join(day_dir, name))
        copies[name] = os.path.join(day_dir, name, loaded_traj_path)
        shutil.copyfile(os.path.join(dbloc, loaded_traj_path), copies[name])

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')

    first = TrajectoryReduced(traj_file_path=copies['20260712_222508.099_UK'])
    second = TrajectoryReduced(traj_file_path=copies['20260712_222508.100_UK'])
    assert first.traj_id == second.traj_id

    assert trajdb.addTrajectory(first, force_add=False) == 1
    assert trajdb.addTrajectory(first, force_add=False) == 0, 'same path is already present'
    assert trajdb.addTrajectory(second, force_add=False) == -1, \
        'the first copy exists, so this is a duplicate'

    # The recorded copy disappears: the row is now stale, and the second copy must be adopted, not deleted
    shutil.rmtree(os.path.dirname(copies['20260712_222508.099_UK']))
    assert trajdb.addTrajectory(second, force_add=False) == 1

    rows = trajdb.dbhandle.execute('select traj_file_path from trajectories where traj_id=? and status=1', \
        (second.traj_id,)).fetchall()
    assert len(rows) == 1
    assert pathlib.PurePosixPath(rows[0][0]).parent.name == '20260712_222508.100_UK'

    trajdb.closeTrajDatabase()



def testDiskScanKeepsSupersetAtSameReferenceTime(tmp_path):
    """ A disk scan which finds an older subset solution of a meteor next to its superset at the same
        reference time does not replace the superset row, and never replaces a trajectory being processed.
    """

    day_dir = os.path.join(str(tmp_path), 'trajectories', '2026', '202607', '20260712')
    copies = {}
    for name in ['20260712_222508.099_UK', '20260712_222508.099_UK_IE']:
        os.makedirs(os.path.join(day_dir, name))
        copies[name] = os.path.join(day_dir, name, loaded_traj_path)
        shutil.copyfile(os.path.join(dbloc, loaded_traj_path), copies[name])

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')

    # Subset A/B and superset A/B/C of the same meteor, solved at the same reference time
    sub = TrajectoryReduced(traj_file_path=copies['20260712_222508.099_UK'])
    sup = TrajectoryReduced(traj_file_path=copies['20260712_222508.099_UK_IE'])
    sub.traj_id, sup.traj_id = 'T_AB', 'T_ABC'
    sub.obs_ids, sup.obs_ids = ['A', 'B'], ['A', 'B', 'C']
    sub.ign_obs_ids, sup.ign_obs_ids = [], []
    assert sub.jdt_ref == sup.jdt_ref

    assert trajdb.addTrajectory(sup) == 1

    # The subset folder is an older solution, so it is flagged for deletion and the superset is kept
    assert trajdb.addTrajectory(sub, force_add=False) == -1
    assert trajdb.getTrajStatus('T_ABC') == 1
    assert trajdb.getTrajStatus('T_AB') is None

    # A different solution at the same time does not replace a trajectory being processed
    other = TrajectoryReduced(traj_file_path=copies['20260712_222508.099_UK'])
    other.traj_id, other.obs_ids, other.ign_obs_ids = 'T_AD', ['A', 'D'], []
    trajdb.markBeingProcessed('T_ABC')
    assert trajdb.addTrajectory(other, force_add=False) == 0
    assert trajdb.getTrajStatus('T_ABC') == 2

    trajdb.closeTrajDatabase()



def testDiskScanKeepsSupersetWithQueuedPhase1Input(tmp_path):
    """ A disk scan does not replace a superset at the same reference time whose folder is missing but whose
        phase1 input waits in the queue, while a superset with neither is replaced.
    """

    day_dir = os.path.join(str(tmp_path), 'trajectories', '2026', '202607', '20260712')
    sub_name, sup_name = '20260712_222508.099_UK', '20260712_222508.099_UK_IE'
    os.makedirs(os.path.join(day_dir, sub_name))
    sub_path = os.path.join(day_dir, sub_name, loaded_traj_path)
    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), sub_path)

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')

    # Superset A/B/C whose folder is not installed
    sup = TrajectoryReduced(traj_file_path=sub_path)
    sup.traj_id, sup.obs_ids, sup.ign_obs_ids = 'T_ABC', ['A', 'B', 'C'], []
    sup.traj_file_path = os.path.join(day_dir, sup_name, loaded_traj_path)
    assert trajdb.addTrajectory(sup) == 1

    # Older subset A/B on disk at the same reference time
    sub = TrajectoryReduced(traj_file_path=sub_path)
    sub.traj_id, sub.obs_ids, sub.ign_obs_ids = 'T_AB', ['A', 'B'], []

    # The superset is kept while its phase1 input is queued
    phase1_dir = os.path.join(str(tmp_path), 'phase1')
    os.makedirs(phase1_dir)
    phase1_file = os.path.join(phase1_dir, sup_name + '_trajectory.pickle')
    open(phase1_file, 'w').close()
    assert trajdb.addTrajectory(sub, force_add=False) == -1
    assert trajdb.getTrajStatus('T_ABC') == 1

    # Without the phase1 input the superset row is stale and the subset on disk is added
    os.remove(phase1_file)
    assert trajdb.addTrajectory(sub, force_add=False) == 1
    assert trajdb.getTrajStatus('T_AB') == 1

    trajdb.closeTrajDatabase()



@pytest.mark.parametrize("mc_mode", [1, 7])
def testUpdateTrajectoryDatabaseKeepsTrajectoriesWithARelativePath(tmp_path, monkeypatch, mc_mode):
    """ A relative data path must not make live trajectories look deleted.

    getTrajBasics returns paths already joined to output_dir. Joining output_dir onto them again is
    harmless when it is absolute, but with a relative one ("data") the checked path becomes
    data/data/trajectories/..., every trajectory looks missing, and removeTrajectory deletes its folder.
    Once no phase1 pickle is pending (after mode 2, and always in mode 7), one pass removed them all.
    """

    import datetime
    from wmpl.Trajectory.CorrelateRMS import RMSDataHandle

    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), os.path.join(str(tmp_path), loaded_traj_path))
    monkeypatch.chdir(tmp_path)

    traj_dir = os.path.join('data', 'trajectories', '2026', '202607', '20260712', '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    os.makedirs(os.path.join('data', 'phase1', 'processed'))
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(loaded_traj_path, traj_file)

    trajdb = TrajectoryDatabase('data', 'trajectories.db')
    assert trajdb.addTrajectory(TrajectoryReduced(traj_file_path=traj_file)) == 1

    # Only the attributes updateTrajectoryDatabase reads
    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.output_dir = 'data'
    dh.db_dir = 'data'
    dh.phase1_dir = os.path.join('data', 'phase1')
    dh.trajectory_db = trajdb
    dh.observations_db = None
    dh.mc_mode = mc_mode
    dh.dt_range = (datetime.datetime(2026, 7, 12, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 7, 13, tzinfo=datetime.timezone.utc))

    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)

    assert os.path.isfile(traj_file), 'the trajectory folder was deleted'
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()[0][0] == 1

    trajdb.closeTrajDatabase()



def testDiskScanDoesNotReadTheFoldersOfKnownTrajectories(tmp_path, monkeypatch):
    """ The disk scan looks for pickles only in the trajectory folders which are not in the database, as
        reading every folder on a network disk takes most of a pass.
    """

    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), os.path.join(str(tmp_path), loaded_traj_path))
    monkeypatch.chdir(tmp_path)

    # A trajectory in the database and a folder which is not
    day_dir = os.path.join('data', 'trajectories', '2026', '202607', '20260712')
    known_dir = os.path.join(day_dir, '20260712_222508.099_UK')
    unknown_dir = os.path.join(day_dir, '20260712_223000.000_UK')
    for dir_path in [known_dir, unknown_dir]:
        os.makedirs(dir_path)
    os.makedirs(os.path.join('data', 'phase1', 'processed'))
    traj_file = os.path.join(known_dir, loaded_traj_path)
    shutil.copyfile(loaded_traj_path, traj_file)

    trajdb = TrajectoryDatabase('data', 'trajectories.db')
    assert trajdb.addTrajectory(TrajectoryReduced(traj_file_path=traj_file)) == 1

    # Only the attributes updateTrajectoryDatabase reads
    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.output_dir = 'data'
    dh.db_dir = 'data'
    dh.phase1_dir = os.path.join('data', 'phase1')
    dh.trajectory_db = trajdb
    dh.observations_db = None
    dh.mc_mode = 1
    dh.dt_range = (datetime.datetime(2026, 7, 12, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 7, 13, tzinfo=datetime.timezone.utc))

    # Record the folders searched for pickles
    glob_orig = glob.glob
    globbed_dirs = []

    def recordGlob(pattern, *args, **kwargs):
        globbed_dirs.append(os.path.dirname(pattern))
        return glob_orig(pattern, *args, **kwargs)

    monkeypatch.setattr(glob, 'glob', recordGlob)
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    monkeypatch.setattr(glob, 'glob', glob_orig)

    assert unknown_dir in globbed_dirs
    assert known_dir not in globbed_dirs
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()[0][0] == 1

    trajdb.closeTrajDatabase()



def testSplitTrajFilePathUsesTheTrajectoriesFolder():
    """ The stored path starts at the last folder named exactly 'trajectories', so an output root whose name
        contains or is 'trajectories' is kept in the root.
    """

    from wmpl.Trajectory.CorrelateDB import splitTrajFilePath

    # The stored relative path always has forward slashes
    rel_parts = ['trajectories', '2026', '202607', '20260712', '20260712_222508.099_UK', loaded_traj_path]
    rel = posixpath.join(*rel_parts)

    for root in [posixpath.join(posixpath.sep, 'data', 'science_trajectories'), \
            posixpath.join(posixpath.sep, 'data', 'trajectories')]:
        assert splitTrajFilePath(posixpath.join(root, rel)) == (posixpath.join(root, ''), rel)

    assert splitTrajFilePath(rel) == ("", rel)
    assert splitTrajFilePath(posixpath.join(posixpath.sep, 'data', 'out', loaded_traj_path)) == (None, None)

    # A path from a Windows node gives the same stored path
    win_root = ntpath.join('C:' + ntpath.sep, 'data', 'out')
    assert splitTrajFilePath(ntpath.join(win_root, *rel_parts)) \
        == (posixpath.join('C:', 'data', 'out', ''), rel)



def testRemovedCandidateIsReactivated(tmp_path):
    """ A candidate removed when its trajectory is rebuilt with new observations is saved again with the new
        observations, instead of being refused as already present.
    """

    cdb = CandidateDatabase(str(tmp_path), 'candidates.db', keep=0)
    cand_id = '20260712_222508_099000_UK_c'

    assert cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b'])
    assert not cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b']), \
        'an active candidate is not added twice'

    cdb.removeCandidate(cand_id)
    assert cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b', 'c'])

    rows = cdb.dbhandle.execute('select obs_ids, status from candidates where cand_id=?', (cand_id, \
        )).fetchall()
    assert len(rows) == 1
    assert sorted(json.loads(rows[0][0])) == ['a', 'b', 'c']
    assert rows[0][1] == 1

    cdb.closeCandDatabase()



def testAddTrajectoryKeepsTheProcessingClaim(tmp_path):
    """ Rediscovering a trajectory which a Monte Carlo worker has marked as being processed does not clear
        the claim.
    """

    traj_dir = os.path.join(str(tmp_path), 'trajectories', '2026', '202607', '20260712', \
        '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), traj_file)

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')
    traj_reduced = TrajectoryReduced(traj_file_path=traj_file)
    assert trajdb.addTrajectory(traj_reduced, force_add=False) == 1

    trajdb.markBeingProcessed(traj_reduced.traj_id)
    assert trajdb.addTrajectory(traj_reduced, force_add=False) == 0

    rows = trajdb.dbhandle.execute('select status from trajectories where traj_id=?', \
        (traj_reduced.traj_id,)).fetchall()
    assert [rw[0] for rw in rows] == [2]

    trajdb.closeTrajDatabase()



def testMarkTrajAsProcessedKeepsTheMonteCarloCopy(tmp_path):
    """ Retiring a phase1 input does not overwrite the completed Monte Carlo trajectory saved under the same
        name, but it still moves the input when no newer copy exists.
    """

    from wmpl.Trajectory.CorrelateRMS import RMSDataHandle

    class FakeTraj(object):
        longname = '20260712_222508.099_UK'
        traj_id = loaded_traj_id

    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.phase1_dir = os.path.join(str(tmp_path), 'phase1')
    dh.db_dir = str(tmp_path)
    dh.trajectory_db = None
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'))

    pickle_name = FakeTraj.longname + '_trajectory.pickle'
    input_file = os.path.join(dh.phase1_dir, pickle_name)
    processed_file = os.path.join(dh.phase1_dir, 'processed', pickle_name)

    # The Monte Carlo copy is saved after the input
    with open(input_file, 'w') as f:
        f.write('input')
    with open(processed_file, 'w') as f:
        f.write('monte carlo')
    os.utime(input_file, (1000, 1000))

    dh.markTrajAsProcessed(FakeTraj())
    assert not os.path.isfile(input_file)
    assert open(processed_file).read() == 'monte carlo'

    # Without a newer copy the input is moved
    with open(input_file, 'w') as f:
        f.write('input')
    os.utime(processed_file, (1000, 1000))

    dh.markTrajAsProcessed(FakeTraj())
    assert not os.path.isfile(input_file)
    assert open(processed_file).read() == 'input'



def testPendingUploadFindsConsumedWork(tmp_path):
    """ A child has output to upload when inputs were consumed, even if no trajectory was solved. """

    from wmpl.Utils.remoteDataHandling import RemoteDataHandler

    rdh = RemoteDataHandler.__new__(RemoteDataHandler)
    out_dir = str(tmp_path)
    assert not rdh.pendingUpload(out_dir)

    # All fits of the batch failed, but the inputs were moved to processed
    with open(os.path.join(out_dir, 'processed_phase1.txt'), 'w') as f:
        f.write('20260712_222508.099_UK_trajectory.pickle\n')
    assert rdh.pendingUpload(out_dir)

    os.remove(os.path.join(out_dir, 'processed_phase1.txt'))
    traj_dir = os.path.join(out_dir, 'trajectories', '2026', '202607', '20260712', '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    assert not rdh.pendingUpload(out_dir), 'empty folders are nothing to upload'

    with open(os.path.join(traj_dir, loaded_traj_path), 'w') as f:
        f.write('x')
    assert rdh.pendingUpload(out_dir)



def testLegacyRecordWithoutNewFieldsIsAdded(tmp_path):
    """ A record of the legacy JSON database, without the candidate ID and the other newer fields, is added.
        """

    legacy_dict = {'jdt_ref': exact_jdt_fail, 'traj_id': failed_traj_id, 'traj_file_path': "", \
        'participating_stations': ['UK0001', 'UK0002'], 'ignored_stations': [], 'radiant_eci_mini': None, \
        'state_vect_mini': None, 'phase_1_only': False, 'v_init': 30000.0, 'gravity_factor': 1.0}

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')
    assert trajdb.addTrajectory(DummyTrajReduced(json_dict=dict(legacy_dict)), failed=True) == 1
    assert trajdb.addTrajectory(DummyTrajReduced(json_dict=dict(legacy_dict))) == 1

    for table_name in ['failed_trajectories', 'trajectories']:
        rows = trajdb.dbhandle.execute('select cand_id from {} where traj_id=?'.format(table_name), \
            (failed_traj_id,)).fetchall()
        assert rows == [(None,)]

    trajdb.closeTrajDatabase()



def testTrajectoryWithoutAnEndPointIsLoadedWithNaN(tmp_path):
    """ A trajectory whose end point is NaN is stored as NULL, so it must be read back as NaN and fail the
        range check of step 1b instead of stopping the correlator.
    """

    traj_dict = {'jdt_ref': exact_jdt_succ, 'traj_id': test_traj_id, 'traj_file_path': "", \
        'participating_stations': ['US0001', 'US0002'], 'ignored_stations': [], 'radiant_eci_mini': None, \
        'state_vect_mini': None, 'phase_1_only': True, 'v_init': 30000.0, 'gravity_factor': 1.0, \
        'v0z': -10000.0, 'v_avg': 29000.0, 'rbeg_jd': exact_jdt_succ, 'rend_jd': exact_jdt_succ, \
        'rbeg_lat': 0.22, 'rbeg_lon': -2.34, 'rbeg_ele': 100000.0, 'rend_lat': np.nan, \
        'rend_lon': np.nan, 'rend_ele': np.nan}

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')
    assert trajdb.addTrajectory(DummyTrajReduced(json_dict=dict(traj_dict))) == 1

    # The end point is stored as NULL and read back as NaN
    row = trajdb.dbhandle.execute('select rend_lat, rend_lon, rend_ele from trajectories').fetchone()
    assert row == (None, None, None)
    trajs = trajdb.getTrajectories('.', [exact_jdt_succ, exact_jdt_succ])
    assert len(trajs) == 1
    assert all(np.isnan(trajs[0][key]) for key in ['rend_lat', 'rend_lon', 'rend_ele'])
    assert trajs[0]['rbeg_lat'] == 0.22

    # The range check rejects the station far from the beginning without raising
    traj_reduced = TrajectoryReduced(None, json_dict=trajs[0])
    corr = SimpleNamespace(traj_constraints=SimpleNamespace(max_station_dist=600.0))
    platepar = SimpleNamespace(lat=45.0, lon=10.0)
    assert not TrajectoryCorrelator.trajectoryRangeCheck(corr, traj_reduced, platepar)

    trajdb.closeTrajDatabase()



def testChangedCandidateIsRequeued(tmp_path):
    """ A candidate whose group of observations changed, e.g. a failed two-station candidate which gained a
        third station, is requeued, while an unchanged one is not.
    """

    cdb = CandidateDatabase(str(tmp_path), 'candidates.db', keep=0)
    cand_id = '20260712_222508_099000_UK_c'

    assert cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b'])
    assert not cdb.checkAndAddCand(cand_id, 1783895108.0, ['b', 'a'])
    assert cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b', 'c'])
    assert sorted(cdb.getCandidateObs(cand_id)) == ['a', 'b', 'c']

    # A candidate being processed is left alone
    cdb.markBeingProcessed(cand_id)
    assert not cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b', 'c', 'd'])

    cdb.closeCandDatabase()



def testMergeKeepsParentProcessingAndRemovedRows(tmp_path):
    """ Merging a child snapshot does not clear the parent's processing claim or bring back a removed
        trajectory, but adds new trajectories.
    """

    parent_dir = os.path.join(str(tmp_path), 'parent')
    child_dir = os.path.join(str(tmp_path), 'child')
    day_dir = os.path.join('trajectories', '2026', '202607', '20260712')

    reduced = {}
    for base_dir in [parent_dir, child_dir]:
        for k, name in enumerate(['20260712_222508.099_UK', '20260712_222508.200_UK', \
            '20260712_222508.300_UK']):
            traj_dir = os.path.join(base_dir, day_dir, name)
            os.makedirs(traj_dir)
            traj_file = os.path.join(traj_dir, loaded_traj_path)
            shutil.copyfile(os.path.join(dbloc, loaded_traj_path), traj_file)
            traj_reduced = TrajectoryReduced(traj_file_path=traj_file)
            traj_reduced.traj_id = name
            traj_reduced.jdt_ref += k/86400.0
            reduced[(base_dir, name)] = traj_reduced

    parentdb = TrajectoryDatabase(parent_dir, 'trajectories.db')
    childdb = TrajectoryDatabase(child_dir, 'trajectories.db')

    # The parent claims one trajectory for Monte Carlo and removed another
    parentdb.addTrajectory(reduced[(parent_dir, '20260712_222508.099_UK')])
    parentdb.addTrajectory(reduced[(parent_dir, '20260712_222508.200_UK')])
    parentdb.markBeingProcessed('20260712_222508.099_UK')
    parentdb.removeTrajectoryById('20260712_222508.200_UK')

    for name in ['20260712_222508.099_UK', '20260712_222508.200_UK', '20260712_222508.300_UK']:
        childdb.addTrajectory(reduced[(child_dir, name)])
    childdb.closeTrajDatabase()

    assert parentdb.mergeTrajDatabase(os.path.join(child_dir, 'trajectories.db'))
    statuses = dict(parentdb.dbhandle.execute('select traj_id, status from trajectories').fetchall())
    assert statuses == {'20260712_222508.099_UK': 2, '20260712_222508.200_UK': 0, '20260712_222508.300_UK': 1}

    parentdb.closeTrajDatabase()



def testMergeChecksSupersetAtomically(tmp_path):
    """ A merge of a subset solution waits for a concurrent merge which commits the superset at the same
        reference time, and then does not replace it.
    """

    parent_dir = os.path.join(str(tmp_path), 'parent')
    child_dir = os.path.join(str(tmp_path), 'child')
    os.makedirs(parent_dir)
    os.makedirs(child_dir)
    jdt_ref = 2461385.5400555558
    rel_path = posixpath.join('trajectories', '2026', '202612', '20261211', '20261211_005740.800_CA', \
        '20261211_005740_trajectory.pickle')
    insert_sql = 'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status, claim_owner) values (?,?,?,?,?,?,?,?)'

    # Child snapshot with the subset A/B
    childdb = TrajectoryDatabase(child_dir, 'trajectories.db')
    childdb.dbhandle.execute(insert_sql, (jdt_ref, 'T_AB', rel_path, 1, json.dumps(['A', 'B']), '[]', 1, \
        None))
    childdb.dbhandle.commit()
    childdb.closeTrajDatabase()

    parentdb = TrajectoryDatabase(parent_dir, 'trajectories.db')

    # Another importer holds the write lock while it inserts the superset A/B/C, and commits it later
    other = sqlite3.connect(os.path.join(parent_dir, 'trajectories.db'), timeout=30.0, \
        check_same_thread=False)
    other.execute('begin immediate')
    other.execute(insert_sql, (jdt_ref, 'T_ABC', rel_path, 1, json.dumps(['A', 'B', 'C']), '[]', 2, \
        'importing'))
    timer = threading.Timer(0.5, other.commit)
    timer.start()

    assert parentdb.mergeTrajDatabase(os.path.join(child_dir, 'trajectories.db'), pending_import=True)
    timer.join()
    other.close()

    # The superset is kept and the subset is rejected
    rows = parentdb.dbhandle.execute('select traj_id from trajectories').fetchall()
    assert rows == [('T_ABC',)]
    assert parentdb.rejected_traj_ids == {'T_AB'}

    parentdb.closeTrajDatabase()



def testClaimNeedsAnActiveRow(tmp_path):
    """ A trajectory can be claimed for processing only once and only while active, so a removed trajectory is
        not brought back and an input without a row is not taken.
    """

    traj_dir = os.path.join(str(tmp_path), 'trajectories', '2026', '202607', '20260712', \
        '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), traj_file)

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')
    traj_reduced = TrajectoryReduced(traj_file_path=traj_file)

    assert not trajdb.markBeingProcessed(traj_reduced.traj_id), 'no row to claim yet'

    trajdb.addTrajectory(traj_reduced)
    assert trajdb.markBeingProcessed(traj_reduced.traj_id)
    assert not trajdb.markBeingProcessed(traj_reduced.traj_id), 'already claimed'
    assert trajdb.unmarkBeingProcessed(traj_reduced.traj_id)

    trajdb.removeTrajectoryById(traj_reduced.traj_id)
    assert not trajdb.markBeingProcessed(traj_reduced.traj_id), 'a removed trajectory is not claimed'
    assert trajdb.getTrajStatus(traj_reduced.traj_id) == 0

    trajdb.closeTrajDatabase()



def testCandidateNeedsSavingDoesNotRecord(tmp_path):
    """ Checking whether a candidate must be saved does not record it, so a save which fails is retried. """

    cdb = CandidateDatabase(str(tmp_path), 'candidates.db', keep=0)
    cand_id = '20260712_222508_099000_UK_c'

    assert cdb.candidateNeedsSaving(cand_id, ['a', 'b'])
    assert cdb.candidateNeedsSaving(cand_id, ['a', 'b']), 'nothing was recorded'

    cdb.checkAndAddCand(cand_id, 1783895108.0, ['a', 'b'])
    assert not cdb.candidateNeedsSaving(cand_id, ['b', 'a'])
    assert cdb.candidateNeedsSaving(cand_id, ['a', 'b', 'c'])

    cdb.closeCandDatabase()



def testMergeSkipsALateResultOfAnOlderCandidate(tmp_path):
    """ A child's result of an older, smaller candidate of a meteor does not replace the parent's newer
        trajectory of the same meteor, but a result with more observations does.
    """

    parent_dir = os.path.join(str(tmp_path), 'parent')
    traj_dir = os.path.join(parent_dir, 'trajectories', '2026', '202607', '20260712', \
        '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), traj_file)

    def makeReduced(traj_id, obs_ids):
        traj_reduced = TrajectoryReduced(traj_file_path=traj_file)
        traj_reduced.traj_id = traj_id
        traj_reduced.obs_ids = obs_ids
        traj_reduced.ign_obs_ids = []
        return traj_reduced

    for child_name, child_obs, expected_id in [('late', ['a', 'b'], 'abc'), ('more', ['a', 'b', 'c', 'd'], \
        'abcd')]:

        parentdb = TrajectoryDatabase(parent_dir, 'trajectories_{}.db'.format(child_name))
        parentdb.addTrajectory(makeReduced('abc', ['a', 'b', 'c']))

        child_dir = os.path.join(str(tmp_path), child_name)
        os.makedirs(child_dir)
        childdb = TrajectoryDatabase(child_dir, 'trajectories.db')
        childdb.addTrajectory(makeReduced(expected_id if child_name == 'more' else 'ab', child_obs))
        childdb.closeTrajDatabase()

        assert parentdb.mergeTrajDatabase(os.path.join(child_dir, 'trajectories.db'))
        rows = parentdb.dbhandle.execute('select traj_id from trajectories where status=1').fetchall()
        assert rows == [(expected_id,)]

        parentdb.closeTrajDatabase()



def testObsUsedByActive(tmp_path):
    """ Only observations of active trajectories count as used, so those of a removed trajectory can be
        released.
    """

    traj_dir = os.path.join(str(tmp_path), 'trajectories', '2026', '202607', '20260712', \
        '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), traj_file)

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')
    traj_reduced = TrajectoryReduced(traj_file_path=traj_file)
    traj_reduced.obs_ids = ['UK0001_a', 'UK0002_b']
    traj_reduced.ign_obs_ids = ['UK0003_c']
    trajdb.addTrajectory(traj_reduced)

    assert trajdb.obsUsedByActive(['UK0001_a', 'UK0003_c', 'UK0004_d']) == {'UK0001_a', 'UK0003_c'}

    trajdb.removeTrajectoryById(traj_reduced.traj_id)
    assert trajdb.obsUsedByActive(['UK0001_a', 'UK0003_c']) == set()

    trajdb.closeTrajDatabase()



def testEmptyDatabasesDoNotBlockTheJsonConversion(tmp_path):
    """ Empty databases, e.g. created by a Monte Carlo stage started before the others, do not count as
        converted, but databases with records do.
    """

    from wmpl.Trajectory.CorrelateRMS import RMSDataHandle

    dh = RMSDataHandle.__new__(RMSDataHandle)
    db_dir = str(tmp_path)
    assert dh.sqliteDatabasesEmpty(db_dir)

    trajdb = TrajectoryDatabase(db_dir)
    obsdb = ObservationsDatabase(db_dir)
    trajdb.closeTrajDatabase()
    assert dh.sqliteDatabasesEmpty(db_dir), 'empty databases'

    obsdb.addPairedObservations(['UK0001_a'], [exact_jdt_succ])
    obsdb.closeObsDatabase()
    assert not dh.sqliteDatabasesEmpty(db_dir)



def testMergeAcceptsANewerReplacementOfARemovedTrajectory(tmp_path):
    """ A child's trajectory with the reference time of a trajectory the parent removed replaces it if it has
        more observations, but a replay of the removed one does not come back.
    """

    parent_dir = os.path.join(str(tmp_path), 'parent')
    traj_dir = os.path.join(parent_dir, 'trajectories', '2026', '202607', '20260712', \
        '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), traj_file)

    def makeReduced(traj_id, obs_ids):
        traj_reduced = TrajectoryReduced(traj_file_path=traj_file)
        traj_reduced.traj_id = traj_id
        traj_reduced.obs_ids = obs_ids
        traj_reduced.ign_obs_ids = []
        return traj_reduced

    for child_name, child_id, child_obs, expected in [('replay', 'ab2', ['a', 'b'], []), \
            ('newer', 'abc', ['a', 'b', 'c'], [('abc',)])]:

        parentdb = TrajectoryDatabase(parent_dir, 'trajectories_{}.db'.format(child_name))
        parentdb.addTrajectory(makeReduced('ab', ['a', 'b']))
        parentdb.removeTrajectoryById('ab')

        child_dir = os.path.join(str(tmp_path), child_name)
        os.makedirs(child_dir)
        childdb = TrajectoryDatabase(child_dir, 'trajectories.db')
        childdb.addTrajectory(makeReduced(child_id, child_obs))
        childdb.closeTrajDatabase()

        assert parentdb.mergeTrajDatabase(os.path.join(child_dir, 'trajectories.db'))
        assert parentdb.dbhandle.execute('select traj_id from trajectories where status=1').fetchall() == expected

        parentdb.closeTrajDatabase()



def testMergeTrajDb():
    """ Test merging a source trajectory database into the main TrajectoryDatabase. """

    shutil.copyfile(os.path.join(dbloc, 'test_traj.db'), os.path.join(dbloc, 'trajectories.db'))
    cdb = TrajectoryDatabase(dbloc, 'trajectories.db')
    assert cdb.mergeTrajDatabase(os.path.join(dbloc, 'test_mt.db'))
    rws = cdb.dbhandle.execute('select count(*) from trajectories').fetchall()
    assert rws[0][0] == 71
    cdb.closeTrajDatabase()
    os.remove(os.path.join(dbloc, 'trajectories.db'))


def makeOldTrajDatabase(db_path):
    """ Extract the example database, which is from before the versions. The extracted one of the other tests
        was already updated by them.

    Arguments:
        db_path: [str] Path to the new database file.

    Return:
        [list] Rows of its trajectories, in the order of their IDs.
    """

    with ZipFile(os.path.join(dbloc, 'test_dbs.zip'), 'r') as zip_ref:
        with open(db_path, 'wb') as f:
            f.write(zip_ref.read('test_traj.db'))

    con = sqlite3.connect(db_path)
    assert con.execute('pragma user_version').fetchone()[0] == 0
    assert 'traj_version' not in [rw[1] for rw in con.execute('pragma table_info(trajectories)')]
    rows = con.execute('select * from trajectories order by traj_id').fetchall()
    con.close()

    return rows



def testSolutionsOfOldDatabasesHaveTheFirstVersion(tmp_path):
    """ Check that the version is added to a database from before the versions, without changing its rows. """

    old_path = str(tmp_path / 'trajectories.db')
    old_rows = makeOldTrajDatabase(old_path)
    assert len(old_rows) > 0

    # Open the database twice, as it is only changed the first time
    for _ in range(2):
        cdb = TrajectoryDatabase(str(tmp_path))
        assert cdb.dbhandle.execute('pragma user_version').fetchone()[0] == TRAJ_DB_VERSION
        cols = [rw[1] for rw in cdb.dbhandle.execute('pragma table_info(trajectories)')]
        assert cols.count('traj_version') == 1

        rows = cdb.dbhandle.execute('select * from trajectories order by traj_id').fetchall()
        assert [rw[:len(old_rows[0])] for rw in rows] == old_rows
        assert set(rw[cols.index('traj_version')] for rw in rows) == {None}
        cdb.closeTrajDatabase()

    # An empty version is read as the first one
    cdb = TrajectoryDatabase(str(tmp_path))
    trajs = cdb.getTrajectories("", (0, None)) + cdb.getTrajectories("", (0, None), failed=True) \
        + cdb.getTrajBasics("", (None, None)) + cdb.getTrajById("", old_rows[0][1])
    assert len(trajs) > 0
    assert set(traj['traj_version'] for traj in trajs) == {1}
    assert TrajectoryReduced(None, json_dict={'traj_id': 'a'}).traj_version == 1

    # It is also read from the trajectory files
    traj = loadPickle(dbloc, loaded_traj_path)
    assert TrajectoryReduced(None, traj_obj=traj).traj_version == 1
    traj.traj_version = 2
    assert TrajectoryReduced(None, traj_obj=traj).traj_version == 2

    # The version of a new solution is saved, also of a failed one
    traj = TrajectoryReduced(None, json_dict=dict(cdb.getTrajectories("", (0, None))[0], traj_version=3))
    for failed in (False, True):
        assert cdb.addTrajectory(traj, failed=failed) == 1
        assert cdb.getTrajById("", traj.traj_id, failed=failed)[0]['traj_version'] == 3
    cdb.closeTrajDatabase()



def testSnapshotOfAnOldChildIsMerged(tmp_path):
    """ Check that the trajectories of a child without the versions are merged as first versions. """

    child_path = str(tmp_path / 'child.db')
    child_rows = makeOldTrajDatabase(child_path)

    cdb = TrajectoryDatabase(str(tmp_path))
    assert cdb.mergeTrajDatabase(child_path)
    trajs = cdb.getTrajectories("", (0, None), inc_deleted=True)
    assert 0 < len(trajs) <= len(child_rows)
    assert set(traj['traj_version'] for traj in trajs) == {1}
    cdb.closeTrajDatabase()



def testDatabaseOfANewerVersionIsNotChanged(tmp_path):
    """ Check that a database which was written by a newer version of WMPL is neither opened nor merged. """

    newer_path = str(tmp_path / 'newer.db')
    makeOldTrajDatabase(newer_path)
    con = sqlite3.connect(newer_path)
    con.execute('pragma user_version={:d}'.format(TRAJ_DB_VERSION + 1))
    con.close()

    def _content():
        con = sqlite3.connect(newer_path)
        content = [con.execute(sql).fetchall() for sql in ('select * from trajectories', \
            'select * from failed_trajectories', 'select sql from sqlite_master', 'pragma user_version')]
        con.close()

        return content


    content = _content()
    assert (len(content[0]) > 0) and (len(content[1]) > 0)

    for purge_records in (False, True):
        with pytest.raises(RuntimeError, match="newer version of WMPL"):
            TrajectoryDatabase(str(tmp_path), 'newer.db', purge_records=purge_records)
        assert _content() == content

    with pytest.raises(RuntimeError, match="newer version of WMPL"):
        readTrajObservations(newer_path)

    cdb = TrajectoryDatabase(str(tmp_path))
    assert not cdb.mergeTrajDatabase(newer_path)
    assert _content() == content

    # The database can still be used after the refused merge
    assert cdb.mergeTrajDatabase(os.path.join(dbloc, 'test_mt.db'))
    cdb.closeTrajDatabase()


def makeVersionedTraj(traj_version, obs_ids=("A", "B"), traj_id='meteor', phase_1_only=False, \
    jdt_ref=2461200.5):
    """ Make a reduced trajectory with a version.

    Arguments:
        traj_version: [int] Version of the solution.

    Keyword arguments:
        obs_ids: [iterable] Observation IDs. Two of them by default.
        traj_id: [str] Trajectory ID.
        phase_1_only: [bool] True for a simple solution. False by default.
        jdt_ref: [float] Reference Julian date.

    Return:
        [TrajectoryReduced object] The trajectory.
    """

    traj = TrajectoryReduced(None, json_dict={'traj_id': traj_id, 'traj_version': traj_version, \
        'jdt_ref': jdt_ref, 'traj_file_path': 'trajectories/{}_v{}.pickle'.format(traj_id, traj_version), \
        'obs_ids': list(obs_ids), 'ign_obs_ids': [], 'participating_stations': ["XX0001", "XX0002"], \
        'ignored_stations': [], 'phase_1_only': phase_1_only, 'v_init': 20000.0, 'gravity_factor': 1.0, \
        'radiant_eci_mini': [0, 0, 1], 'state_vect_mini': [1, 0, 0]})

    return traj



def getRow(traj_db, traj_id='meteor'):
    """ Read the state of a trajectory.

    Arguments:
        traj_db: [TrajectoryDatabase object] The database.

    Keyword arguments:
        traj_id: [str] Trajectory ID.

    Return:
        [tuple] Version, status, number of observations, claim owner and claim token. None if there is no row.
    """

    row = traj_db.dbhandle.execute('select ifnull(traj_version, 1), status, obs_ids, claim_owner, ' \
        'claim_token from trajectories where traj_id=?', (traj_id,)).fetchone()

    return None if row is None else (row[0], row[1], len(json.loads(row[2])), row[3], row[4])



@pytest.mark.parametrize('obs_ids', [("A",), ("A", "B"), ("A", "B", "C"), ("C", "D")])
@pytest.mark.parametrize('status', [0, 1, 2])
def testSolutionOfAnotherVersion(tmp_path, status, obs_ids):
    """ Check that a solution never replaces a newer one of the same trajectory, whichever observations it has
        and also if the newer one was removed, and that a newer one is accepted.
    """

    traj_db = TrajectoryDatabase(str(tmp_path))

    def _reset():
        traj_db.dbhandle.execute('delete from trajectories')
        assert traj_db.addTrajectory(makeVersionedTraj(2)) == 1
        traj_db.dbhandle.execute('update trajectories set status=?', (status,))
        traj_db.dbhandle.commit()

        return getRow(traj_db)


    # The older solution
    row = _reset()
    older = makeVersionedTraj(1, obs_ids)
    assert traj_db.isTrajectoryRejected(older)
    assert traj_db.addTrajectory(older) == traj_db.addTrajectory(older, force_add=False) == 0
    assert not traj_db.updateTrajectoryAfterMC(older)
    assert not traj_db.last_mc_update_error
    assert getRow(traj_db) == row

    # The Monte Carlo solution of the same version is accepted under the same conditions as without versions
    same = makeVersionedTraj(2, obs_ids)
    accepted = (status > 0) and (len(obs_ids) > 1)
    assert traj_db.updateTrajectoryAfterMC(same) == accepted
    assert getRow(traj_db)[:2] == (2, 1 if accepted else status)
    _reset()
    assert traj_db.isTrajectoryRejected(same) == (not accepted)

    # A Monte Carlo solution of a version which was not published yet
    newer = makeVersionedTraj(3, obs_ids)
    assert not traj_db.updateTrajectoryAfterMC(newer)

    # The newer solution is not rejected by the older one, also if this one was removed
    assert not traj_db.isTrajectoryRejected(newer)
    assert traj_db.isBlockedByLiveClaim(newer, orig_traj_id='meteor') == (status == 2)
    assert traj_db.addTrajectory(newer) == 1
    assert getRow(traj_db) == (3, 1, len(obs_ids), None, None)
    traj_db.closeTrajDatabase()



def testClaimsOfAnotherVersion(tmp_path):
    """ Check that a solution can neither claim, release nor remove another version of the trajectory. """

    traj_db = TrajectoryDatabase(str(tmp_path))
    traj_db.addTrajectory(makeVersionedTraj(2))

    for version in (1, 3):

        # An active row
        assert not traj_db.markBeingProcessed('meteor', traj_version=version)
        assert traj_db.getTrajStatus('meteor', traj_version=version) is None
        assert not traj_db.removeTrajectoryById('meteor', traj_version=version)
        assert getRow(traj_db) == (2, 1, 2, None, None)

        # A claimed row
        assert traj_db.markBeingProcessed('meteor', owner='node', token='t', traj_version=2)
        assert not traj_db.unmarkBeingProcessed('meteor', traj_version=version)
        assert not traj_db.isBeingProcessed('meteor', traj_version=version)
        assert traj_db.getClaimToken('meteor', traj_version=version) == (None, None)
        assert traj_db.deleteTrajectoryById('meteor', traj_version=version)
        assert getRow(traj_db) == (2, 2, 2, 'node', 't')
        assert traj_db.getClaimToken('meteor', traj_version=2) == ('node', 't')
        assert traj_db.unmarkBeingProcessed('meteor', traj_version=2)

        # A pending import
        assert traj_db.markBeingProcessed('meteor', owner='importing')
        assert not traj_db.retireImportedTrajectory('meteor', traj_version=version)
        assert not traj_db.retireImportedTrajectory('meteor', obs_ids=["A", "B"], traj_version=version)
        assert not traj_db.activateImportedTrajectory('meteor', traj_version=version)
        assert traj_db.activateImportedTrajectory('meteor', traj_version=2)

    # The functions work with every version if none is given
    assert traj_db.getTrajStatus('meteor') == traj_db.getTrajStatus('meteor', traj_version=2) == 1
    assert traj_db.markBeingProcessed('meteor') and traj_db.isBeingProcessed('meteor')
    assert traj_db.unmarkBeingProcessed('meteor') and traj_db.removeTrajectoryById('meteor')
    assert getRow(traj_db)[:2] == (2, 0)
    assert traj_db.deleteTrajectoryById('meteor') and (getRow(traj_db) is None)
    traj_db.closeTrajDatabase()



def testRejectedObservationsOfAnotherVersion(tmp_path):
    """ Check that an observation which was rejected for a solution can be tried again with the next one. """

    traj_db = TrajectoryDatabase(str(tmp_path))
    traj_db.addTrajectory(makeVersionedTraj(2))
    traj_db.addRejectedObs('meteor', ["C"])
    traj_db.addRejectedObs('meteor', ["D", "E"], traj_version=2)
    traj_db.addRejectedObs('other', ["F"], traj_version=2)

    assert traj_db.getRejectedObs('meteor') == set(["C"])
    assert traj_db.getRejectedObs('meteor', traj_version=2) == set(["D", "E"])
    assert traj_db.getRejectedObs('meteor', traj_version=3) == set()

    # Only the ones of trajectories in the database are kept
    traj_db.deleteUnusedRejectedObs()
    assert traj_db.getRejectedObs('other', traj_version=2) == set()
    assert traj_db.getRejectedObs('meteor', traj_version=2) == set(["D", "E"])

    # They are deleted together with their solution
    assert not traj_db.removeTrajectoryById('meteor', traj_version=1)
    assert traj_db.getRejectedObs('meteor') == set(["C"])
    assert traj_db.removeTrajectoryById('meteor', traj_version=2)
    assert traj_db.getRejectedObs('meteor', traj_version=2) == set()
    assert traj_db.removeTrajectoryById('meteor')
    assert traj_db.getRejectedObs('meteor') == set()
    traj_db.closeTrajDatabase()


@pytest.mark.parametrize('pending_import', [False, True])
@pytest.mark.parametrize('obs_ids', [("A",), ("A", "B"), ("A", "B", "C"), ("C", "D")])
@pytest.mark.parametrize('status, claim_owner', [(0, None), (1, None), (2, 'local'), (2, 'importing')])
@pytest.mark.parametrize('version', [1, 2, 3])
def testMergeOfAnotherVersion(tmp_path, version, status, claim_owner, obs_ids, pending_import):
    """ Check what happens to the solution of a child if the parent has the second version of the same
        trajectory, in every state of the row of the parent.
    """

    traj_db = TrajectoryDatabase(str(tmp_path))
    traj_db.addTrajectory(makeVersionedTraj(2))
    traj_db.dbhandle.execute('update trajectories set status=?, claim_owner=?', (status, claim_owner))
    traj_db.dbhandle.commit()
    parent_row = getRow(traj_db)

    child_db = TrajectoryDatabase(str(tmp_path), 'child.db')
    child_db.addTrajectory(makeVersionedTraj(version, obs_ids, jdt_ref=2461200.6))
    child_db.closeTrajDatabase()

    assert traj_db.mergeTrajDatabase(str(tmp_path / 'child.db'), pending_import=pending_import)

    # A newer version is accepted, or waits until the claim on the older one ends
    claimed = claim_owner == 'local'
    accepted, deferred = (version == 3) and (not claimed), (version == 3) and claimed

    # The rules for the observations are only used for the same version
    if version == 2:
        accepted = (status > 0) and (not claimed) and (len(obs_ids) > 1)
        deferred = claimed and ("C" in obs_ids)

    # The active row of the parent counts as the accepted one if the version is the same
    merged_obs = obs_ids if accepted else ()
    is_active = (status == 1) or (pending_import and (claim_owner == 'importing'))
    if (version == 2) and (not accepted) and is_active:
        merged_obs = ("A", "B")

    assert traj_db.deferred_traj_ids == (set(['meteor']) if deferred else set())
    assert traj_db.rejected_traj_ids == (set() if deferred or merged_obs else set(['meteor']))
    assert sorted(obs_id for obs_id, _ in traj_db.merged_obs) == sorted(merged_obs)

    if accepted:
        assert getRow(traj_db)[:4] == (version, 2 if pending_import else 1, len(obs_ids), \
            'importing' if pending_import else None)
    else:
        assert getRow(traj_db) == parent_row

    traj_db.closeTrajDatabase()


###################################################
# Test for locking strategies



def worker(db_file):
    """ Hold an exclusive SQLite lock on a trajectory database briefly to test lock retries.

    Arguments:
        db_file: [str] Path to the SQLite database file to lock.
    """

    with sqlite3.connect(db_file) as conn:
        conn.execute("BEGIN EXCLUSIVE")
        time.sleep(2)  # Simulate long operation
        conn.execute("drop TABLE IF EXISTS tasks")
        conn.execute("CREATE TABLE tasks (id INTEGER)")
        conn.execute("drop TABLE IF EXISTS tasks")
        conn.commit()



def testLockedTrajDb():
    """ Test that TrajectoryDatabase retries cleanly while another connection holds a lock. """

    # Launch a thread that locks the database for two seconds
    thread = threading.Thread(target=worker, args=(os.path.join(dbloc, 'test_traj.db'),))
    thread.start()

    trajdb = TrajectoryDatabase(dbloc, 'test_traj.db')

    # Test a real successful trajectory
    trajdb.removeTrajectoryById('{}'.format(test_traj_id))
    cur = trajdb.dbhandle.execute("select count(*) from trajectories where traj_id = '{}' and status=0".format(test_traj_id))
    dta = cur.fetchall()
    numrows = dta[0][0]
    assert numrows == 1
    resetTrajDb(trajdb)




def testDiskSyncTimesFollowThePurgeAndTheMerge(tmp_path):
    """ The times when the day folders were matched to the disk are deleted with the purged days and with
        purge_records, and a merged database does not bring its own.
    """

    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db')
    for day in ['20260701', '20260720']:
        trajdb.setDiskSyncTime(day, exact=True)
    assert set(trajdb.getDiskSyncTimes(['20260701', '20260720'])) == {'20260701', '20260720'}

    # The purged days are matched again later
    assert trajdb.purgeTrajDatabase(archdate_jd=date2JD(2026, 7, 10, 0, 0, 0))
    assert set(trajdb.getDiskSyncTimes(['20260701', '20260720'])) == {'20260720'}

    # A merged database does not bring its own times
    other_dir = os.path.join(str(tmp_path), 'other')
    os.makedirs(other_dir)
    otherdb = TrajectoryDatabase(other_dir, 'trajectories.db')
    otherdb.setDiskSyncTime('20260705')
    otherdb.closeTrajDatabase()
    assert trajdb.mergeTrajDatabase(os.path.join(other_dir, 'trajectories.db'))
    assert set(trajdb.getDiskSyncTimes(['20260705', '20260720'])) == {'20260720'}
    trajdb.closeTrajDatabase()

    # Purging the records forgets the times
    trajdb = TrajectoryDatabase(str(tmp_path), 'trajectories.db', purge_records=True)
    assert trajdb.getDiskSyncTimes(['20260720']) == {}
    trajdb.closeTrajDatabase()



def testDiskScanAddsTheTrajectoriesOfTheWholeDay(tmp_path, monkeypatch):
    """ A day matched to the disk in a time bin which does not cover all of it gets all its trajectories
        added, as it is not matched again in the later bins of that day.
    """

    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), os.path.join(str(tmp_path), loaded_traj_path))
    monkeypatch.chdir(tmp_path)

    # A trajectory at 22:25 which is not in the database
    traj_dir = os.path.join('data', 'trajectories', '2026', '202607', '20260712', '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    os.makedirs(os.path.join('data', 'phase1', 'processed'))
    shutil.copyfile(loaded_traj_path, os.path.join(traj_dir, loaded_traj_path))
    trajdb = TrajectoryDatabase('data', 'trajectories.db')

    # Only the attributes updateTrajectoryDatabase reads
    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.output_dir = 'data'
    dh.db_dir = 'data'
    dh.phase1_dir = os.path.join('data', 'phase1')
    dh.trajectory_db = trajdb
    dh.observations_db = None
    dh.mc_mode = 4
    dh.dt_range = (datetime.datetime(2026, 7, 12, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 7, 13, tzinfo=datetime.timezone.utc))

    # A bin in the morning of the day adds the trajectory of the evening
    dh.updateTrajectoryDatabase(dt_range=(datetime.datetime(2026, 7, 12, 0, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 7, 12, 6, tzinfo=datetime.timezone.utc)))
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()[0][0] == 1

    trajdb.closeTrajDatabase()



def testUncheckedTrajectoryIsKeptByTheDiskMatch(tmp_path, monkeypatch):
    """ A trajectory pickle which cannot be checked during an exact match to the disk, e.g. after an I/O
        error on a network disk, keeps its folder and database row, and its day is matched again in the next
        pass. A pickle which is really missing has only its database row removed.
    """

    shutil.copyfile(os.path.join(dbloc, loaded_traj_path), os.path.join(str(tmp_path), loaded_traj_path))
    monkeypatch.chdir(tmp_path)

    traj_dir = os.path.join('data', 'trajectories', '2026', '202607', '20260712', '20260712_222508.099_UK')
    os.makedirs(traj_dir)
    os.makedirs(os.path.join('data', 'phase1', 'processed'))
    traj_file = os.path.join(traj_dir, loaded_traj_path)
    shutil.copyfile(loaded_traj_path, traj_file)

    trajdb = TrajectoryDatabase('data', 'trajectories.db')
    assert trajdb.addTrajectory(TrajectoryReduced(traj_file_path=traj_file)) == 1

    # Only the attributes updateTrajectoryDatabase reads
    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.output_dir = 'data'
    dh.db_dir = 'data'
    dh.phase1_dir = os.path.join('data', 'phase1')
    dh.trajectory_db = trajdb
    dh.observations_db = None
    dh.mc_mode = 1
    dh.dt_range = (datetime.datetime(2026, 7, 12, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 7, 13, tzinfo=datetime.timezone.utc))

    # The first check of the pickle fails with an I/O error, the later ones succeed
    stat_orig = os.stat
    n_failed = []

    def failingStat(path, *args, **kwargs):
        if (not n_failed) and (os.path.normpath(str(path)) == os.path.normpath(traj_file)):
            n_failed.append(path)
            raise OSError(5, 'Input/output error', path)
        return stat_orig(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', failingStat)
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    monkeypatch.setattr(os, 'stat', stat_orig)

    assert n_failed
    assert os.path.isfile(traj_file), 'the trajectory folder was deleted'
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()[0][0] == 1
    assert '20260712' not in trajdb.getDiskSyncTimes(['20260712'])

    # A pickle which is missing has its row removed while the rest of its folder is kept
    os.remove(traj_file)
    open(os.path.join(traj_dir, 'report.txt'), 'w').close()
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)

    assert os.path.isdir(traj_dir)
    assert trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()[0][0] == 0
    assert '20260712' in trajdb.getDiskSyncTimes(['20260712'])

    trajdb.closeTrajDatabase()
