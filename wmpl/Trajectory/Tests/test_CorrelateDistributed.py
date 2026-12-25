""" Tests of the distributed correlator: remote data transfer, upload imports, claims and redistribution
    between nodes.
"""

from __future__ import print_function, division, absolute_import

import datetime
import glob
import json
import logging
import os
import posixpath
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

import wmpl.Utils.remoteDataHandling as rdh_mod
from wmpl.Trajectory.CorrelateDB import TrajectoryDatabase, ObservationsDatabase, CandidateDatabase
from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, \
    MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.CorrelateRMS import RMSDataHandle, TrajectoryReduced, DEFERRED_RETIRE_FILE
from wmpl.Trajectory.Orbit import Orbit
from wmpl.Utils.OSTools import storedPath, localPath
from wmpl.Utils.Pickling import savePickle, loadPickle
from wmpl.Utils.TrajConversions import datetime2JD
from wmpl.Utils.remoteDataHandling import RemoteDataHandler, UPLOAD_COMPLETE_MARKER, HEARTBEAT_FILE, \
    makeDispatchedPhase1Name, extractPhase1TrajId, extractPhase1Token, stripDispatchedPhase1Name, \
    makeDispatchedCandName, stripDispatchToken, SOLVER_VERSION_FILE, MIN_SOLVER_VERSION_FILE, \
    VERSION_NOTICE_FILE, OfficialCommitChecker, noticeKey
from wmpl.Trajectory.SolverVersion import SOLVER_VERSION, MIN_REMOTE_SOLVER_VERSION


class FakeSFTP(object):
    """ Local filesystem stand-in for paramiko.SFTPClient rooted at a node home directory. """

    def __init__(self, root, fail_get_after=None, fail_put_substr=None, fail_all_gets=False):
        self.root = root
        self.fail_get_after = fail_get_after
        self.fail_put_substr = fail_put_substr
        self.fail_all_gets = fail_all_gets
        self.n_get = 0
        self.put_log = []



    def _p(self, p):
        return localPath(self.root, p)



    def mkdir(self, p):
        os.mkdir(self._p(p))



    def chmod(self, p, m):
        pass



    def listdir(self, p):
        return os.listdir(self._p(p))



    def stat(self, p):
        return os.stat(self._p(p))



    def get(self, rem, local):
        # Mirror paramiko: open/truncate local target first, then transfer
        with open(local, 'wb') as fl:
            self.n_get += 1
            if self.fail_all_gets \
                or ((self.fail_get_after is not None) and (self.n_get > self.fail_get_after)):
                raise EOFError("connection dropped")
            with open(self._p(rem), 'rb') as fr:
                fl.write(fr.read())



    def put(self, local, rem):
        self.put_log.append(rem)
        if self.fail_put_substr and (self.fail_put_substr in rem):
            raise IOError("simulated upload failure on {}".format(rem))
        os.makedirs(os.path.dirname(self._p(rem)), exist_ok=True)
        with open(local, 'rb') as fr, open(self._p(rem), 'wb') as fw:
            fw.write(fr.read())



    def open(self, p, mode='r'):
        return open(self._p(p), 'rb' if 'r' in mode else 'wb')



    def remove(self, p):
        os.remove(self._p(p))



    def rename(self, a, b):
        os.makedirs(os.path.dirname(self._p(b)), exist_ok=True)
        os.rename(self._p(a), self._p(b))



    def close(self):
        pass



# Commit which the test parents take as being on the official branch
OFFICIAL_TEST_COMMIT = 'a'*40



@pytest.fixture(autouse=True)
def officialChildCode(monkeypatch):
    """ Let the test children report the official test commit without local modifications.

    Arguments:
        monkeypatch: [MonkeyPatch] Pytest fixture.
    """

    monkeypatch.setattr(rdh_mod, 'wmplGitInfo', lambda: {'commit': OFFICIAL_TEST_COMMIT, 'branch': 'master', \
        'origin': 'https://example.org/wmpl.git', 'dirty': False})
    monkeypatch.setattr(rdh_mod, 'SOLVER_VERSION', SOLVER_VERSION)



def _reportVersion(home, version, commit=OFFICIAL_TEST_COMMIT, dirty=False):
    """ Write the solver version and git information a child reports into its folder on the parent.

    Arguments:
        home: [str] Home folder of the child on the parent.
        version: [int] Solver version to report, or None to remove the report.

    Keyword arguments:
        commit: [str] Commit of the child. OFFICIAL_TEST_COMMIT by default.
        dirty: [bool] Whether the child has local modifications. False by default.
    """

    version_path = os.path.join(home, 'files', SOLVER_VERSION_FILE)
    if version is None:
        if os.path.isfile(version_path):
            os.remove(version_path)
        return

    os.makedirs(os.path.dirname(version_path), exist_ok=True)
    report = {'solver_version': version, 'commit': commit, 'branch': 'master', \
        'origin': 'https://example.org/wmpl.git', 'dirty': dirty}
    with open(version_path, 'w') as f:
        json.dump(report, f)



def _makeNodeHome(base, name):
    """ Create a fake child home directory structure on the parent. """

    home = os.path.join(base, name)
    for sub in [('candidates', 'processed'), ('candidates', 'inprogress'), ('phase1', 'processed'), \
            ('phase1', 'inprogress'), ('trajectories',)]:
        os.makedirs(os.path.join(home, 'files', *sub), exist_ok=True)

    # The node has reported the current solver version and official code, as a running child does
    _reportVersion(home, SOLVER_VERSION)

    return home



def _makeParent(base, nodes, mcmode=MCMODE_CANDS | MCMODE_PHASE1):
    """ Build an RMSDataHandle in parent mode with real SQLite databases. """

    db_dir = os.path.join(base, 'parent_db')
    out_dir = os.path.join(base, 'parent_out')
    os.makedirs(db_dir, exist_ok=True)
    cfg = os.path.join(db_dir, 'wmpl_remote.cfg')
    with open(cfg, 'w') as f:
        f.write('[mode]\nmode = parent\n[children]\n')
        for name, home, cap, mode in nodes:
            f.write('{} = {},{},{}\n'.format(name, home, cap, mode))

    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.mc_mode = mcmode
    dh.db_dir = db_dir
    dh.output_dir = out_dir
    dh.candidate_dir = os.path.join(out_dir, 'candidates')
    dh.phase1_dir = os.path.join(out_dir, 'phase1')
    os.makedirs(os.path.join(dh.candidate_dir, 'processed'), exist_ok=True)
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'), exist_ok=True)
    dh.trajectory_db = TrajectoryDatabase(db_dir)
    dh.observations_db = ObservationsDatabase(db_dir)
    dh.candidate_db = CandidateDatabase(db_dir, keep=0)
    dh.remote_data_handler = RemoteDataHandler(cfg)
    dh.verbose = False
    dh.auto_mode = True
    dh.max_trajs = 1000
    dh.clear_flags = False
    dh.last_dispatch_node = None
    dh.dt_range = None
    dh.outdated_nodes_warned = set()

    # Accept the commit of the test children as official without a git repository
    dh.remote_data_handler.commit_checker = types.SimpleNamespace(isOfficial=lambda commit: \
        commit == OFFICIAL_TEST_COMMIT)

    return dh



def _makeChild(base, name, home, fail_get_after=None, fail_put_substr=None, fail_all_gets=False):
    """ Build a RemoteDataHandler in child mode backed by FakeSFTP. """

    cdir = os.path.join(base, 'child_' + name)
    os.makedirs(cdir, exist_ok=True)
    key = os.path.join(cdir, 'key')
    open(key, 'w').close()
    cfg = os.path.join(cdir, 'wmpl_remote.cfg')
    with open(cfg, 'w') as f:
        f.write('[mode]\nmode = child\n[sftp]\nhost = parent\nuser = {}\nkey = {}\n'.format(name, key))

    rh = RemoteDataHandler(cfg)
    rh.fake_fail_get_after = fail_get_after
    rh.fake_fail_put_substr = fail_put_substr
    rh.fake_fail_all_gets = fail_all_gets
    rh.all_put_logs = []

    def conn(self, verbose=False):
        if self.sftp_client is None:
            client = FakeSFTP(home, fail_get_after=self.fake_fail_get_after, \
                fail_put_substr=self.fake_fail_put_substr, fail_all_gets=self.fake_fail_all_gets)
            self.all_put_logs.append(client.put_log)
            self.sftp_client = client
        return True

    rh.getSFTPConnection = types.MethodType(conn, rh)
    out = os.path.join(cdir, 'out')
    for sub in [('candidates', 'processed'), ('phase1', 'processed')]:
        os.makedirs(os.path.join(out, *sub), exist_ok=True)
    return rh, out



def _addTrajRow(dh, traj_id, jdt_ref, status=1, phase_1_only=1, rel_path="", obs_ids=None, \
        ign_obs_ids=None, claim_owner=None, claim_token=None):
    """ Insert a trajectory row directly into the parent SQLite database, with the path in forward slashes as
        the database keeps it.
    """

    dh.trajectory_db.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status, claim_owner, claim_token) values (?,?,?,?,?,?,?,?,?)', \
        (jdt_ref, traj_id, storedPath(rel_path), phase_1_only, json.dumps(obs_ids or ['a', 'b']), \
        json.dumps(ign_obs_ids or []), status, claim_owner, claim_token))
    dh.trajectory_db.dbhandle.commit()



def _fakeTraj(traj_id, longname, jdt_ref=2461000.5, obs_ids=None, phase_1_only=True):
    """ Build a lightweight pickleable trajectory-like object for protocol tests. """

    t = types.SimpleNamespace()
    t.traj_id = traj_id
    t.longname = longname
    t.pre_mc_longname = longname
    t.jdt_ref = jdt_ref
    t.file_name = longname[:15]
    t.phase_1_only = phase_1_only
    t.rbeg_ele, t.rend_ele = 100000.0, 90000.0
    t.obs_ids = list(obs_ids) if obs_ids is not None else ['a', 'b']
    t.ign_obs_ids = []
    t.observations = [types.SimpleNamespace(station_id='CA0001', ignore_station=False)]

    # Computed by the current official code without local changes
    t.solver_version = SOLVER_VERSION
    t.wmpl_commit = OFFICIAL_TEST_COMMIT
    t.wmpl_modified = False

    return t



def testCandidateIdDistinguishesSameFrameMeteors(tmp_path):
    """ Distinct meteors starting on the same frame in the same country get distinct cand_ids. """

    base = str(tmp_path)
    dh = _makeParent(base, [])
    jdt = datetime2JD(datetime.datetime(2026, 12, 1, 0, 0, 0, tzinfo=datetime.timezone.utc))

    def _cand(obs_pairs):
        entries = []
        for st, oid in obs_pairs:
            obs = types.SimpleNamespace(jdt_ref=jdt, id=oid, obs_id=oid)
            met = types.SimpleNamespace(station_code=st, id=oid)
            inter = types.SimpleNamespace(conv_angle=np.radians(25.0))
            entries.append((obs, met, inter))
        return entries

    cand1 = _cand([('CA0001', 'CA0001_20261201-000000.000000_0001'), \
        ('CA0002', 'CA0002_20261201-000000.000000_0002')])
    cand2 = _cand([('CA0003', 'CA0003_20261201-000000.000000_0003'), \
        ('CA0004', 'CA0004_20261201-000000.000000_0004')])

    cid1 = dh.getCandidateId(cand1)
    cid2 = dh.getCandidateId(cand2)
    assert cid1 != cid2

    # Candidate ID must be invariant to pairing order even when obs.jdt_ref reflects the second station
    dt_a = datetime.datetime(2026, 12, 1, 0, 0, 0, 100000, tzinfo=datetime.timezone.utc)
    dt_b = datetime.datetime(2026, 12, 1, 0, 0, 0, 200000, tzinfo=datetime.timezone.utc)
    c_ab = [ \
        (types.SimpleNamespace(jdt_ref=datetime2JD(dt_b), id='CA0001_a'), \
            types.SimpleNamespace(station_code='CA0001', id='CA0001_a', reference_dt=dt_a), None), \
        (types.SimpleNamespace(jdt_ref=datetime2JD(dt_b), id='CA0002_b'), \
            types.SimpleNamespace(station_code='CA0002', id='CA0002_b', reference_dt=dt_b), None)]
    c_ba = [ \
        (types.SimpleNamespace(jdt_ref=datetime2JD(dt_a), id='CA0002_b'), \
            types.SimpleNamespace(station_code='CA0002', id='CA0002_b', reference_dt=dt_b), None), \
        (types.SimpleNamespace(jdt_ref=datetime2JD(dt_a), id='CA0001_a'), \
            types.SimpleNamespace(station_code='CA0001', id='CA0001_a', reference_dt=dt_a), None)]
    assert dh.getCandidateId(c_ab) == dh.getCandidateId(c_ba)

    dh.saveCandidates([cand1, cand2])
    saved = sorted(f for f in os.listdir(dh.candidate_dir) if f.endswith('.pickle'))
    assert len(saved) == 2
    assert '{}.pickle'.format(cid1) in saved
    assert '{}.pickle'.format(cid2) in saved
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testOverlapCleanupProtectsClaimedTrajObservations(tmp_path):
    """ Overlap removal checks status=2 claimed trajectories so shared obs are not unpaired. """

    base = str(tmp_path)
    dh = _makeParent(base, [])
    jdt = datetime2JD(datetime.datetime(2026, 12, 1, 0, 0, 0, tzinfo=datetime.timezone.utc))

    # A/B (status=1), A/C/D (status=1), and B/E (status=2, MC-claimed)
    obs_a = 'CA0001_20261201-000000.000000_0001'
    obs_b = 'CA0002_20261201-000000.000000_0002'
    obs_c = 'CA0003_20261201-000000.000000_0003'
    obs_d = 'CA0004_20261201-000000.000000_0004'
    obs_e = 'CA0005_20261201-000000.000000_0005'

    for idx, (tid, jdt_i, st, obs_list) in enumerate([ \
            ('AB', jdt, 1, [obs_a, obs_b]), \
            ('ACD', jdt + 1e-6, 1, [obs_a, obs_c, obs_d]), \
            ('BE', jdt + 2e-6, 2, [obs_b, obs_e])]):
        longname = '20261201_000000.00{:d}_CA'.format(idx + 1)
        rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
            '20261201_000000_trajectory.pickle')
        savePickle(_fakeTraj(tid, longname, jdt_i, obs_ids=obs_list, phase_1_only=False), \
            os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel))
        _addTrajRow(dh, tid, jdt_i, status=st, phase_1_only=0, rel_path=rel, obs_ids=obs_list)

    dh.observations_db.addPairedObservations([obs_a, obs_b, obs_c, obs_d, obs_e], [jdt]*5)
    dt0 = datetime.datetime(2026, 11, 30, tzinfo=datetime.timezone.utc)
    dt1 = datetime.datetime(2026, 12, 2, tzinfo=datetime.timezone.utc)
    dh.updateTrajectoryDatabase(dt_range=(dt0, dt1))

    # A/B is removed, A/C/D stays active, B/E stays claimed, and obs_b stays paired
    assert dh.trajectory_db.getTrajStatus('AB') == 0
    assert dh.trajectory_db.getTrajStatus('ACD') == 1
    assert dh.trajectory_db.getTrajStatus('BE') == 2
    assert dh.observations_db.checkObsPaired(obs_b) is True
    assert dh.observations_db.checkObsPaired(obs_a) is True
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testOverlapCleanupFindsTrajectoriesWithOthersBetweenThem(tmp_path):
    """ Two trajectories sharing observations are found also when another trajectory lies between them in
        time.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [])
    jdt = datetime2JD(datetime.datetime(2026, 12, 1, 0, 0, 0, tzinfo=datetime.timezone.utc))

    obs_a = 'CA0001_20261201-000000.000000_0001'
    obs_b = 'CA0002_20261201-000000.000000_0002'
    obs_c = 'CA0003_20261201-000000.000000_0003'
    obs_x = 'CA0004_20261201-000000.000000_0004'
    obs_y = 'CA0005_20261201-000000.000000_0005'

    # A/B and A/B/C are the same meteor, X/Y is another meteor between them in time
    for idx, (tid, jdt_i, obs_list) in enumerate([ \
            ('AB', jdt, [obs_a, obs_b]), \
            ('XY', jdt + 1e-6, [obs_x, obs_y]), \
            ('ABC', jdt + 2e-6, [obs_a, obs_b, obs_c])]):
        longname = '20261201_000000.00{:d}_CA'.format(idx + 1)
        rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
            '20261201_000000_trajectory.pickle')
        savePickle(_fakeTraj(tid, longname, jdt_i, obs_ids=obs_list, phase_1_only=False), \
            os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel))
        _addTrajRow(dh, tid, jdt_i, status=1, phase_1_only=0, rel_path=rel, obs_ids=obs_list)

    dh.observations_db.addPairedObservations([obs_a, obs_b, obs_c, obs_x, obs_y], [jdt]*5)
    dt0 = datetime.datetime(2026, 11, 30, tzinfo=datetime.timezone.utc)
    dt1 = datetime.datetime(2026, 12, 2, tzinfo=datetime.timezone.utc)
    dh.updateTrajectoryDatabase(dt_range=(dt0, dt1))

    # The smaller solution of the meteor is removed, the other two stay
    assert dh.trajectory_db.getTrajStatus('AB') == 0
    assert dh.trajectory_db.getTrajStatus('XY') == 1
    assert dh.trajectory_db.getTrajStatus('ABC') == 1
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRemoveTrajectoryAlsoRemovesFolderMovedByMonteCarlo(tmp_path):
    """ Removing a trajectory through an object read before a Monte Carlo run moved its folder also
        removes the folder the database points to, so the disk scan does not restore it.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [])
    jdt = datetime2JD(datetime.datetime(2026, 12, 1, 0, 0, 0, tzinfo=datetime.timezone.utc))

    # The folder before and after the Monte Carlo run
    old_name, new_name = '20261201_000000.001_CA', '20261201_000000.002_CA'
    old_rel, new_rel = [os.path.join('trajectories', '2026', '202612', '20261201', name, \
        '20261201_000000_trajectory.pickle') for name in (old_name, new_name)]
    savePickle(_fakeTraj('TMC', new_name, jdt, phase_1_only=False), \
        os.path.join(dh.output_dir, os.path.dirname(new_rel)), os.path.basename(new_rel))
    _addTrajRow(dh, 'TMC', jdt, status=1, phase_1_only=0, rel_path=new_rel)

    # Remove through the object which still points at the old folder
    stale = TrajectoryReduced(None, json_dict={'jdt_ref': jdt, 'traj_id': 'TMC', \
        'traj_file_path': os.path.join(dh.output_dir, old_rel)})
    dh.removeTrajectory(stale)

    assert dh.trajectory_db.getTrajStatus('TMC') == 0
    assert not os.path.isdir(os.path.dirname(os.path.join(dh.output_dir, new_rel)))
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testSplitStageRebuildRetainsOldSolutionOnFailureAndReplacesOnSuccess(tmp_path):
    """ With mcmode=4 the old trajectory is preserved across handoff, mcmode=1 deletes it only on success. """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_CANDS)
    dt0 = datetime.datetime(2026, 12, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
    jdt = datetime2JD(dt0)

    longname = '20261201_000000.000_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_000000_trajectory.pickle')
    old_obs = ['CA0001_20261201-000000.000000_0001', 'CA0002_20261201-000000.000000_0002']
    new_obs = 'CA0003_20261201-000000.000000_0003'
    savePickle(_fakeTraj('OLD1', longname, jdt, obs_ids=old_obs, phase_1_only=True), \
        os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel))
    _addTrajRow(dh, 'OLD1', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=old_obs)
    dh.observations_db.addPairedObservations(old_obs, [jdt, jdt])

    # Build a synthetic rebuild candidate handoff as mcmode=4 does
    old_tr = TrajectoryReduced(None, json_dict={ \
        'jdt_ref': jdt, 'traj_id': 'OLD1', 'traj_file_path': os.path.join(dh.output_dir, rel), \
        'participating_stations': ['CA0001', 'CA0002'], 'ignored_stations': [], \
        'radiant_eci_mini': [0, 0, 1], 'state_vect_mini': [0, 0, 6470000], \
        'phase_1_only': 1, 'v_init': 20000, 'gravity_factor': 0.0, 'v0z': 0, 'v_avg': 20000, \
        'rbeg_jd': jdt, 'rend_jd': jdt, 'rbeg_lat': 0, 'rbeg_lon': 0, 'rbeg_ele': 100000, \
        'rend_lat': 0, 'rend_lon': 0, 'rend_ele': 80000, 'obs_ids': old_obs, \
        'ign_obs_ids': [], 'cand_id': 'old_cand'})

    def _entry(st, oid):
        obs = types.SimpleNamespace(jdt_ref=jdt, id=oid, obs_id=oid, time_data=np.array([0.0, 0.1]), \
            ignore_station=False, ignore_list=np.array([False, False]))
        met = types.SimpleNamespace(station_code=st, id=oid, data=[1, 2, 3], reference_dt=dt0)
        inter = types.SimpleNamespace(conv_angle=np.radians(30.0))
        return (obs, met, inter)

    cand = [_entry('CA0001', old_obs[0]), _entry('CA0002', old_obs[1]), _entry('CA0003', new_obs)]
    rb = {'traj_reduced': old_tr, 'unpair_ids': old_obs, 'new_obs_ids': [new_obs]}
    dh.saveCandidates([cand], cand_rebuilds={0: rb})

    # mcmode=4 kept OLD1 active and wrote rebuild metadata into the candidate pickle
    assert dh.trajectory_db.getTrajStatus('OLD1') == 1
    dh.mc_mode = MCMODE_PHASE1
    dh.dt_range = [dt0 - datetime.timedelta(hours=1), dt0 + datetime.timedelta(hours=1)]
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4)
    def _initTraj(jdt_r, mc_r, verbose=False):
        obs_list = []
        return types.SimpleNamespace(observations=obs_list, jdt_ref=jdt_r, \
            infillWithObs=obs_list.append, cand_id=None, obs_ids=[], ign_obs_ids=[])

    tc.initTrajectory = _initTraj
    dh.checkTrajIfFailed = lambda t: False

    # Case 1: replacement fit fails in mcmode=1 -> OLD1 remains intact and new_obs is recorded rejected
    tc.solveTrajectory = lambda *a, **kw: False
    tc.run(event_time_range=[dt0, dt0 + datetime.timedelta(hours=1)], mcmode=MCMODE_PHASE1, \
        bin_time_range=[dt0, dt0 + datetime.timedelta(hours=1)])
    assert dh.trajectory_db.getTrajStatus('OLD1') == 1
    assert os.path.isfile(os.path.join(dh.output_dir, rel))
    assert new_obs in dh.trajectory_db.getRejectedObs('OLD1')

    # Case 2: replacement fit succeeds in mcmode=1 -> OLD1 is removed cleanly
    cid = dh.getCandidateId(cand)
    dh.candidate_db.removeCandidate(cid)
    dh.saveCandidates([cand], cand_rebuilds={0: rb})

    def _succeed(traj, mc_runs, mcmode=0, matched_obs=None, orig_traj=None, verbose=False):
        assert orig_traj is not None and orig_traj.traj_id == 'OLD1'
        dh.removeTrajectory(orig_traj, remove_phase1=True)
        return True

    tc.solveTrajectory = _succeed
    tc.run(event_time_range=[dt0, dt0 + datetime.timedelta(hours=1)], mcmode=MCMODE_PHASE1, \
        bin_time_range=[dt0, dt0 + datetime.timedelta(hours=1)])
    assert dh.trajectory_db.getTrajStatus('OLD1') == 0
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testPartialDownloadAndMode2NoPhase1Upload(tmp_path, monkeypatch):
    """ Dropped downloads leave no empty files and reconnect; mode-2 child never uploads phase1/. """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])

    names = ['20261201_0{}0000.000_CA_trajectory.pickle'.format(i) for i in range(3)]
    for i, name in enumerate(names):
        tid = 'T{}'.format(i)
        _addTrajRow(dh, tid, 2461000.5 + i)
        dh.saveCandOrTraj(_fakeTraj(tid, name[:-len('_trajectory.pickle')]), name, 'phase1')

    # Permanent download failure must leave zero 0-byte or .part files locally
    rh_fail, cout_fail = _makeChild(base, 'node2_fail', home, fail_all_gets=True)
    rh_fail.collectRemoteData('phase1', cout_fail)
    assert os.listdir(os.path.join(cout_fail, 'phase1')) == ['processed']

    # Transient drop after 1 file reconnects cleanly and downloads all 3 intact files
    rh, cout = _makeChild(base, 'node2', home, fail_get_after=1)
    assert rh.collectRemoteData('phase1', cout) is True
    local_files = sorted(f for f in os.listdir(os.path.join(cout, 'phase1')) if f.endswith('.pickle'))
    assert len(local_files) == 3
    for f in local_files:
        assert os.path.getsize(os.path.join(cout, 'phase1', f)) > 0

    # Mode-2 child uploadToRemote with db_names=() must NOT upload phase1/ inputs back to parent
    rh.fake_fail_get_after = None
    rh.uploadToRemote(cout, db_names=())
    assert [f for f in os.listdir(os.path.join(home, 'files', 'phase1')) if f.endswith('.pickle')] == []

    # Stop flag recalls intact files from inprogress/ and releases all claims
    open(os.path.join(home, 'files', 'stop'), 'w').close()
    dh.checkAndRedistribCands()
    assert [dh.trajectory_db.getTrajStatus('T{}'.format(i)) for i in range(3)] == [1, 1, 1]
    recalled = sorted(f for f in os.listdir(dh.phase1_dir) if f.endswith('.pickle'))
    assert len(recalled) == 3
    for f in recalled:
        assert loadPickle(dh.phase1_dir, f).traj_id in ('T0', 'T1', 'T2')
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testCorruptPicklesQuarantinedWithoutCrash(tmp_path):
    """ Corrupt trajectory, mode-1 phase1, receipt, and local phase1 pickles never crash parent. """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node1', home1, 200, 1), ('node2', home2, 200, 2)])
    bad_bytes = b'\x80\x02cwmpl.NoSuchModule\nNoSuchClass\nq\x00)\x81q\x01.'

    # 1) Corrupt trajectory upload marked complete
    tdir = os.path.join(home2, 'files', 'trajectories', '20261201_000000.000_CA')
    os.makedirs(tdir)
    with open(os.path.join(tdir, '20261201_000000_trajectory.pickle'), 'wb') as f:
        f.write(bad_bytes)
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()

    # 2) Corrupt phase1 upload from mode-1 node
    with open(os.path.join(home1, 'files', 'phase1', '20261201_010000.000_CA_trajectory.pickle'), 'wb') as f:
        f.write(bad_bytes)

    # 3) Corrupt receipt on mode-2 node with embedded traj_id -> claim must still be released
    _addTrajRow(dh, 'BADREC', 2461000.5, status=2, claim_owner='node2')
    rec_name = makeDispatchedPhase1Name('20261201_020000.000_CA_trajectory.pickle', 'BADREC')
    with open(os.path.join(home2, 'files', 'phase1', 'processed', rec_name), 'wb') as f:
        f.write(bad_bytes)

    # 4) Corrupt local phase1 file during idle redistribution
    with open(os.path.join(dh.phase1_dir, '20261201_030000.000_CA_trajectory.pickle'), 'wb') as f:
        f.write(bad_bytes)
    savePickle(_fakeTraj('GOOD1', '20261201_040000.000_CA', 2461000.6), dh.phase1_dir, \
        '20261201_040000.000_CA_trajectory.pickle')
    _addTrajRow(dh, 'GOOD1', 2461000.6, status=1)

    dh.moveUploadedData()
    assert not os.path.isdir(tdir)
    assert os.path.isdir(os.path.join(home2, 'files', 'rejected', 'trajectories', '20261201_000000.000_CA'))
    assert not os.path.isfile(os.path.join(dh.phase1_dir, '20261201_010000.000_CA_trajectory.pickle'))
    assert dh.trajectory_db.getTrajStatus('BADREC') == 1

    # Redistribution must quarantine the bad local pickle and still proceed without raising
    dh.checkAndRedistribCands()
    assert not os.path.isfile(os.path.join(dh.phase1_dir, '20261201_030000.000_CA_trajectory.pickle'))
    assert os.path.isfile(os.path.join(dh.phase1_dir, 'rejected', '20261201_030000.000_CA_trajectory.pickle'))
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testStaleReceiptDoesNotDeleteNewerVersionOrBlockRequeue(tmp_path, monkeypatch):
    """ Unique dispatched phase1 names isolate A's stale receipt from rebuilt B under same longname. """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    name = '20261201_000000.000_CA_trajectory.pickle'
    longname = name[:-len('_trajectory.pickle')]
    node_q = os.path.join(home, 'files', 'phase1')
    node_inprog = os.path.join(node_q, 'inprogress')

    # Dispatch A to node2 and let child download A (moves to inprogress/)
    _addTrajRow(dh, 'A', 2461000.5)
    dh.saveCandOrTraj(_fakeTraj('A', longname), name, 'phase1')
    _, tok_a = dh.trajectory_db.getClaimToken('A')
    disp_a = makeDispatchedPhase1Name(name, 'A', token=tok_a)
    assert os.path.isfile(os.path.join(node_q, disp_a))

    rh, cout = _makeChild(base, 'node2', home)
    rh.collectRemoteData('phase1', cout)
    assert os.path.isfile(os.path.join(node_inprog, disp_a))

    # Reclaim A after timeout (both heartbeat and inprogress file stale)
    old = time.time() - 7*3600
    os.utime(os.path.join(node_inprog, disp_a), (old, old))
    os.utime(os.path.join(home, 'files', HEARTBEAT_FILE), (old, old))
    dh.checkAndRedistribCands()
    assert dh.trajectory_db.getTrajStatus('A') == 1

    # Rebuild: remove A, dispatch B with same longname -> gets distinct disp_b name
    os.remove(os.path.join(dh.phase1_dir, name))
    dh.trajectory_db.dbhandle.execute("update trajectories set status=0, jdt_ref=jdt_ref-1 where traj_id='A'")
    _addTrajRow(dh, 'B', 2461000.5)
    dh.saveCandOrTraj(_fakeTraj('B', longname), name, 'phase1')
    _, tok_b = dh.trajectory_db.getClaimToken('B')
    disp_b = makeDispatchedPhase1Name(name, 'B', token=tok_b)
    assert os.path.isfile(os.path.join(node_q, disp_b))
    assert dh.trajectory_db.getTrajStatus('B') == 2

    # Child finishes A and uploads A's receipt -> must NOT delete B's input or release B's claim!
    inp_a = loadPickle(os.path.join(cout, 'phase1'), disp_a)
    os.remove(os.path.join(cout, 'phase1', disp_a))
    savePickle(inp_a, os.path.join(cout, 'phase1', 'processed'), disp_a)
    rh.uploadToRemote(cout, db_names=())
    assert os.path.isfile(os.path.join(node_q, disp_b))

    dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('B') == 2

    # Even if B's file is lost and claim cleared, A's receipt must NOT block requeueMissingPhase1Inputs for B
    os.remove(os.path.join(node_q, disp_b))
    dh.trajectory_db.clearProcessingFlag(owner=None)
    out_dir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261201', longname)
    savePickle(_fakeTraj('B', longname), out_dir, '20261201_000000_trajectory.pickle')
    os.utime(os.path.join(out_dir, '20261201_000000_trajectory.pickle'), (old, old))
    dh.trajectory_db.dbhandle.execute("update trajectories set traj_file_path=? where traj_id='B'", \
        (os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_000000_trajectory.pickle'),))
    dh.trajectory_db.dbhandle.commit()
    dh.requeueMissingPhase1Inputs([2461000.0, 2461001.0])
    _, tok_b2 = dh.trajectory_db.getClaimToken('B')
    disp_b2 = makeDispatchedPhase1Name(name, 'B', token=tok_b2)
    assert os.path.isfile(os.path.join(node_q, disp_b2)) or os.path.isfile(os.path.join(dh.phase1_dir, name))
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testDisabledAndRemovedNodesAreStillDrained(tmp_path):
    """ Setting capacity=0 or removing a child from cfg drains its work, claims, and uploads. """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    name = '20261201_000000.000_CA_trajectory.pickle'
    _addTrajRow(dh, 'A', 2461000.5)
    dh.saveCandOrTraj(_fakeTraj('A', name[:-18]), name, 'phase1')
    assert dh.trajectory_db.getTrajStatus('A') == 2

    # Disable node2 via capacity=0
    cfg = os.path.join(dh.db_dir, 'wmpl_remote.cfg')
    with open(cfg, 'w') as f:
        f.write('[mode]\nmode = parent\n[children]\nnode2 = {},0,2\n'.format(home))
    dh.remote_data_handler = RemoteDataHandler(cfg)
    assert [n.nodename for n in dh.remote_data_handler.nodes] == ['localhost']
    assert [n.nodename for n in dh.remote_data_handler.drain_nodes] == ['node2']

    dh.moveUploadedData()
    dh.checkAndRedistribCands()
    assert dh.trajectory_db.getTrajStatus('A') == 1
    assert os.path.isfile(os.path.join(dh.phase1_dir, name))

    # Also test completely removing node2 from [children] while it still holds a file
    _addTrajRow(dh, 'B', 2461000.6, status=2, claim_owner='node2')
    disp_b = makeDispatchedPhase1Name('20261201_010000.000_CA_trajectory.pickle', 'B')
    savePickle(_fakeTraj('B', '20261201_010000.000_CA', 2461000.6), os.path.join(home, 'files', 'phase1'), \
        disp_b)
    with open(cfg, 'w') as f:
        f.write('[mode]\nmode = parent\n[children]\n')
    dh.remote_data_handler = RemoteDataHandler(cfg)
    assert [n.nodename for n in dh.remote_data_handler.drain_nodes] == ['node2']
    dh.checkAndRedistribCands()
    assert dh.trajectory_db.getTrajStatus('B') == 1
    assert os.path.isfile(os.path.join(dh.phase1_dir, '20261201_010000.000_CA_trajectory.pickle'))
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testReceiptsClaimsHeartbeatAndUploadOrder(tmp_path, monkeypatch):
    """ Failed receipts preserved, child claims survive local restart, heartbeat guards
        inprogress, and failed outputs hold back receipts.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    name_a = '20261201_000000.000_CA_trajectory.pickle'
    long_a = name_a[:-18]
    _addTrajRow(dh, 'A', 2461000.5)
    dh.saveCandOrTraj(_fakeTraj('A', long_a), name_a, 'phase1')
    _, tok_a = dh.trajectory_db.getClaimToken('A')
    disp_a = makeDispatchedPhase1Name(name_a, 'A', token=tok_a)

    # Local mode-2 restart clears local claims only, NOT node2's claim
    _addTrajRow(dh, 'LOC', 2461000.4, status=2, claim_owner='local')
    dh.trajectory_db.clearProcessingFlag()
    assert dh.trajectory_db.getTrajStatus('LOC') == 1
    assert dh.trajectory_db.getTrajStatus('A') == 2

    # Child downloads A, solves A, fails trajectory upload -> receipt MUST be held back
    rh, cout = _makeChild(base, 'node2', home, fail_put_substr=posixpath.join('files', 'trajectories', ''))
    rh.collectRemoteData('phase1', cout)
    os.rename(os.path.join(cout, 'phase1', disp_a), os.path.join(cout, 'phase1', 'processed', disp_a))
    traj_out = os.path.join(cout, 'trajectories', '2026', '202612', '20261201', long_a)
    savePickle(_fakeTraj('A', long_a, phase_1_only=False), traj_out, '20261201_000000_trajectory.pickle')
    assert rh.uploadToRemote(cout, db_names=()) is False
    assert os.listdir(os.path.join(home, 'files', 'phase1', 'processed')) == []

    # Fresh heartbeat protects inprogress/ file even if file mtime is old
    old = time.time() - 7*3600
    os.utime(os.path.join(home, 'files', 'phase1', 'inprogress', disp_a), (old, old))
    dh.checkAndRedistribCands(wait_time=6)
    assert os.path.isfile(os.path.join(home, 'files', 'phase1', 'inprogress', disp_a))

    # Now fail only receipt upload, then receive C -> A must NOT be re-downloaded or dropped
    rh.fake_fail_put_substr = posixpath.join('', 'processed', '')
    assert rh.uploadToRemote(cout, db_names=()) is False
    assert os.path.isfile(os.path.join(home, 'files', 'trajectories', long_a, UPLOAD_COMPLETE_MARKER))
    assert os.path.isfile(os.path.join(cout, 'phase1', 'processed', disp_a))

    _addTrajRow(dh, 'C', 2461000.7)
    dh.saveCandOrTraj(_fakeTraj('C', '20261201_010000.000_CA', 2461000.7), \
        '20261201_010000.000_CA_trajectory.pickle', 'phase1')
    _, tok_c = dh.trajectory_db.getClaimToken('C')
    rh.collectRemoteData('phase1', cout)
    receipts = open(os.path.join(cout, 'processed_phase1.txt')).read().split()
    assert disp_a in receipts
    assert makeDispatchedPhase1Name('20261201_010000.000_CA_trajectory.pickle', 'C', token=tok_c) in receipts
    assert disp_a not in os.listdir(os.path.join(cout, 'phase1'))
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testUnreadableTrajectoryFolderIsKeptAndItsReceiptHeld(tmp_path, monkeypatch):
    """ A trajectory folder which cannot be read when the results are uploaded is neither deleted nor
        receipted, and is uploaded with its receipt in the next loop once it can be read.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    name_a = '20261201_000000.000_CA_trajectory.pickle'
    long_a = name_a[:-18]
    _addTrajRow(dh, 'A', 2461000.5)
    dh.saveCandOrTraj(_fakeTraj('A', long_a), name_a, 'phase1')

    # The child downloads and solves A
    rh, cout = _makeChild(base, 'node2', home)
    rh.collectRemoteData('phase1', cout)
    disp_a = [fil for fil in os.listdir(os.path.join(cout, 'phase1')) if fil.endswith('.pickle')][0]
    os.rename(os.path.join(cout, 'phase1', disp_a), os.path.join(cout, 'phase1', 'processed', disp_a))
    traj_out = os.path.join(cout, 'trajectories', '2026', '202612', '20261201', long_a)
    savePickle(_fakeTraj('A', long_a, phase_1_only=False), traj_out, '20261201_000000_trajectory.pickle')

    # The folder of A cannot be read once
    scandir_orig = os.scandir
    n_failed = []

    def failingScandir(path='.'):
        if (not n_failed) and (str(path) == traj_out):
            n_failed.append(path)
            raise PermissionError(13, 'Permission denied', path)
        return scandir_orig(path)

    monkeypatch.setattr(os, 'scandir', failingScandir)
    assert rh.uploadToRemote(cout, db_names=()) is False
    monkeypatch.setattr(os, 'scandir', scandir_orig)

    assert n_failed
    assert os.path.isfile(os.path.join(traj_out, '20261201_000000_trajectory.pickle'))
    assert not os.path.isdir(os.path.join(home, 'files', 'trajectories', long_a))
    assert os.listdir(os.path.join(home, 'files', 'phase1', 'processed')) == []
    assert disp_a in open(os.path.join(cout, 'processed_phase1.txt')).read().split()

    # Once the folder can be read, A is uploaded with its receipt
    assert rh.uploadToRemote(cout, db_names=()) is True
    assert os.path.isfile(os.path.join(home, 'files', 'trajectories', long_a, UPLOAD_COMPLETE_MARKER))
    assert os.listdir(os.path.join(home, 'files', 'phase1', 'processed')) == [disp_a]
    assert not os.path.isdir(os.path.join(cout, 'trajectories'))
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testReceiptIsSavedBeforeTheRemoteInputIsMoved(tmp_path, monkeypatch):
    """ A child which stops after moving a downloaded input into the remote inprogress/ folder has already
        saved its receipt, so the input is acknowledged after a restart.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    name_a = '20261201_000000.000_CA_trajectory.pickle'
    _addTrajRow(dh, 'A', 2461000.5)
    dh.saveCandOrTraj(_fakeTraj('A', name_a[:-18]), name_a, 'phase1')
    _, tok_a = dh.trajectory_db.getClaimToken('A')
    disp_a = makeDispatchedPhase1Name(name_a, 'A', token=tok_a)

    # The child stops right after the remote input is moved
    rename = FakeSFTP.rename

    def _renameAndStop(self, a, b):
        rename(self, a, b)
        if 'inprogress' in b:
            raise KeyboardInterrupt

    monkeypatch.setattr(FakeSFTP, 'rename', _renameAndStop)
    rh, cout = _makeChild(base, 'node2', home)
    try:
        rh.collectRemoteData('phase1', cout)
    except KeyboardInterrupt:
        pass

    assert os.path.isfile(os.path.join(home, 'files', 'phase1', 'inprogress', disp_a))
    assert disp_a in open(os.path.join(cout, 'processed_phase1.txt')).read().split()

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def _uploadSimpleSolution(base, home, traj_id, longname, jdt_ref, obs_ids):
    """ Put a simple solution of a child into its folder on the parent as the child uploads it: the database
        snapshot with the trajectory row, the observations snapshot, the trajectory folder and the phase1
        input.

    Arguments:
        base: [str] Base folder of the test.
        home: [str] Home folder of the child on the parent.
        traj_id: [str] Trajectory ID.
        longname: [str] Name of the trajectory folder.
        jdt_ref: [float] Reference Julian date.
        obs_ids: [list] Observation IDs of the trajectory.

    Return:
        [str] Path of the uploaded trajectory database snapshot.
    """

    rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_000000_trajectory.pickle')
    traj = _fakeTraj(traj_id, longname, jdt_ref, obs_ids=obs_ids)

    # The snapshots of the child databases
    cdb_dir = os.path.join(base, 'cdb_' + traj_id)
    os.makedirs(cdb_dir)
    cdb = TrajectoryDatabase(cdb_dir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', (jdt_ref, traj_id, storedPath(rel), 1, \
        json.dumps(obs_ids), '[]', 1))
    cdb.closeTrajDatabase()
    snapshot_path = os.path.join(home, 'files', 'trajectories-x.db')
    os.rename(os.path.join(cdb_dir, 'trajectories.db'), snapshot_path)
    odb = ObservationsDatabase(cdb_dir)
    odb.addPairedObservations(obs_ids, [jdt_ref]*len(obs_ids))
    odb.closeObsDatabase()
    os.rename(os.path.join(cdb_dir, 'observations.db'), os.path.join(home, 'files', 'observations-x.db'))

    # The trajectory folder and the phase1 input
    tdir = os.path.join(home, 'files', 'trajectories', longname)
    savePickle(traj, tdir, '20261201_000000_trajectory.pickle')
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(traj, os.path.join(home, 'files', 'phase1'), longname + '_trajectory.pickle')

    return snapshot_path



def testSnapshotIsKeptWhenItsObservationsCannotBeMarkedPaired(tmp_path, monkeypatch):
    """ If the observations of an imported simple solution cannot be marked paired, the snapshot is kept
        and the next pass marks them, so they are not paired again into another trajectory.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home, 200, 1)])
    snapshot_path = _uploadSimpleSolution(base, home, 'C', '20261201_000000.000_CA', 2461000.5, \
        ['a', 'b', 'c'])

    # Writing the paired observations fails once after all its retries
    real_add = dh.observations_db.addPairedObservations
    failures = {'n': 1}

    def addPairedOnce(*args, **kwargs):
        if failures['n'] > 0:
            failures['n'] -= 1
            return False
        return real_add(*args, **kwargs)

    monkeypatch.setattr(dh.observations_db, 'addPairedObservations', addPairedOnce)

    dh.moveUploadedData()
    assert os.path.isfile(snapshot_path)
    assert dh.observations_db.checkObsPaired('c') is False

    # The next pass marks them and uses up the snapshot
    dh.moveUploadedData()
    assert dh.observations_db.checkObsPaired('c') is True
    assert not os.path.isfile(snapshot_path)
    assert dh.trajectory_db.getTrajStatus('C') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testSnapshotInAFolderWithAnApostropheIsImported(tmp_path):
    """ A database snapshot whose path contains an apostrophe is attached and imported. """

    base = str(tmp_path)
    home = _makeNodeHome(base, "o'brien")
    dh = _makeParent(base, [("o'brien", home, 200, 1)])
    snapshot_path = _uploadSimpleSolution(base, home, 'C', '20261201_000000.000_CA', 2461000.5, \
        ['a', 'b', 'c'])

    dh.moveUploadedData()
    assert not os.path.isfile(snapshot_path)
    assert dh.trajectory_db.getTrajStatus('C') == 1
    assert dh.observations_db.checkObsPaired('c') is True

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRejectedUploadsAndConcurrentImportClaim(tmp_path):
    """ Rejected child rows never install folders/phase1/obs, a child extension held back by a live claim
        on the older solution is imported once the claim ends, and concurrent parent importers claim
        completed uploads atomically without FileNotFoundError.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home, 200, 1)])
    longname = '20261201_000000.000_CA'
    J = 2461000.5
    rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_000000_trajectory.pickle')

    # Parent P is status=2 at J; child uploads C at J with obs a, b, c
    _addTrajRow(dh, 'P', J, status=2, rel_path=rel, obs_ids=['a', 'b'], claim_owner='local')
    savePickle(_fakeTraj('P', longname, J, obs_ids=['a', 'b']), \
        os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel))

    c = _fakeTraj('C', longname, J, obs_ids=['a', 'b', 'c'])
    cdb_dir = os.path.join(base, 'cdb')
    os.makedirs(cdb_dir)
    cdb = TrajectoryDatabase(cdb_dir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', (J, 'C', rel, 1, json.dumps(['a', 'b', 'c']), \
        '[]', 1))
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdb_dir, 'trajectories.db'), os.path.join(home, 'files', 'trajectories-x.db'))
    odb = ObservationsDatabase(cdb_dir)
    odb.addPairedObservations(['a', 'b', 'c'], [J]*3)
    odb.closeObsDatabase()
    os.rename(os.path.join(cdb_dir, 'observations.db'), os.path.join(home, 'files', 'observations-x.db'))
    tdir = os.path.join(home, 'files', 'trajectories', longname)
    savePickle(c, tdir, '20261201_000000_trajectory.pickle')
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(c, os.path.join(home, 'files', 'phase1'), longname + '_trajectory.pickle')

    dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('C') is None
    assert dh.trajectory_db.getTrajStatus('P') == 2
    assert loadPickle(os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel)).traj_id == 'P'
    assert [f for f in os.listdir(dh.phase1_dir) if f.endswith('.pickle')] == []
    assert dh.observations_db.checkObsPaired('c') is False

    # The upload of C waits while P is claimed, and is imported once the claim ends
    assert os.path.isdir(tdir)
    dh.trajectory_db.unmarkBeingProcessed('P')
    dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('C') == 1
    assert loadPickle(os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel)).traj_id == 'C'
    assert (longname + '_trajectory.pickle') in os.listdir(dh.phase1_dir)
    assert dh.observations_db.checkObsPaired('c') is True

    # Removed A/B/C tombstone blocks delayed A/B folder AND phase1 file upload
    J2 = 2461001.5
    long2 = '20261202_000000.000_CA'
    _addTrajRow(dh, 'TOMB', J2, status=0, phase_1_only=1, obs_ids=['x', 'y', 'z'])
    ab = _fakeTraj('AB_LATE', long2, J2, obs_ids=['x', 'y'], phase_1_only=True)
    tdir2 = os.path.join(home, 'files', 'trajectories', long2)
    savePickle(ab, tdir2, '20261202_000000_trajectory.pickle')
    open(os.path.join(tdir2, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(ab, os.path.join(home, 'files', 'phase1'), long2 + '_trajectory.pickle')

    dh.moveUploadedData()
    assert not os.path.isdir(tdir2)
    assert not os.path.isdir(os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261202', long2))
    assert (long2 + '_trajectory.pickle') not in os.listdir(dh.phase1_dir)

    # Two importers seeing the same completed folder do not raise FileNotFoundError
    J3 = 2461002.5
    long3 = '20261203_000000.000_CA'
    _addTrajRow(dh, 'CONC', J3, status=1, phase_1_only=1, obs_ids=['m', 'n'])
    tdir3 = os.path.join(home, 'files', 'trajectories', long3)
    savePickle(_fakeTraj('CONC', long3, J3, obs_ids=['m', 'n'], phase_1_only=True), tdir3, \
        '20261203_000000_trajectory.pickle')
    open(os.path.join(tdir3, UPLOAD_COMPLETE_MARKER), 'w').close()

    # Simulate another importer renaming/consuming tdir3 right after listdir
    orig_rename = os.rename
    raced = {'done': False}

    def racingRename(src, dst):
        if (not raced['done']) and (src == tdir3):
            raced['done'] = True
            orig_rename(src, src + '.importing_other_1234')
        return orig_rename(src, dst)

    os.rename = racingRename
    try:
        assert dh.moveUploadedData() is True
    finally:
        os.rename = orig_rename

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testVerboseUploadBadConfigStopFileAndRecall(tmp_path, caplog, monkeypatch):
    """ Verbose upload, bad cfg guard, stop file hold, clean DB merge logging, and stage-gated recall. """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')

    # Missing [children] or invalid mode leaves initialised=False and mode='none'
    bad_cfg = os.path.join(base, 'bad.cfg')
    with open(bad_cfg, 'w') as f:
        f.write('[mode]\nmode = parent\n')
    bad_rh = RemoteDataHandler(bad_cfg)
    assert bad_rh.initialised is False
    assert bad_rh.mode == 'none'
    assert bad_rh.nodes == []

    dh_bad = RMSDataHandle.__new__(RMSDataHandle)
    dh_bad.db_dir = base
    os.rename(bad_cfg, os.path.join(base, 'wmpl_remote.cfg'))
    dh_bad.initialiseRemoteDataHandling()
    assert dh_bad.remote_data_handler is None

    # Verbose mode-1 uploadToRemote must not raise UnboundLocalError
    rh, cout = _makeChild(base, 'node1', home1)
    savePickle(_fakeTraj('V1', '20261201_000000.000_CA'), os.path.join(cout, 'phase1'), \
        '20261201_000000.000_CA_trajectory.pickle')
    assert rh.uploadToRemote(cout, db_names=(), verbose=True, upload_phase1=True) is True
    assert os.path.isfile(os.path.join(home1, 'files', 'phase1', '20261201_000000.000_CA_trajectory.pickle'))

    # Hand-made stop file holds a running child and is not deleted when clear_flags=False
    open(os.path.join(home1, 'files', 'stop'), 'w').close()
    savePickle([('dummy',)], os.path.join(home1, 'files', 'candidates'), 'cand_hold.pickle')
    assert rh.collectRemoteData('candidates', cout) is False
    assert os.path.isfile(os.path.join(home1, 'files', 'stop'))

    # Stop recall on mode-1 node must NOT touch files/phase1 outputs
    dh = _makeParent(base, [('node1', home1, 200, 1)])
    dh.checkAndRedistribCands()
    assert os.path.isfile(os.path.join(home1, 'files', 'phase1', '20261201_000000.000_CA_trajectory.pickle'))
    assert os.path.isfile(os.path.join(dh.candidate_dir, 'cand_hold.pickle'))

    # Successful DB merge without -wal/-shm logs no 'unable to fully merge' warning
    cdb_dir = os.path.join(base, 'cdb_clean')
    os.makedirs(cdb_dir)
    cdb = TrajectoryDatabase(cdb_dir)
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdb_dir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-z.db'))
    with caplog.at_level(logging.WARNING, logger='wmpl_logger'):
        dh.moveUploadedData()
    assert 'unable to fully merge' not in caplog.text

    # Naming helper round-trips
    d_ph1 = makeDispatchedPhase1Name('20261201_000000.000_CA_trajectory.pickle', '20261201000000_ab12c')
    assert extractPhase1TrajId(d_ph1) == '20261201000000_ab12c'
    assert extractPhase1TrajId(d_ph1 + '-node2') == '20261201000000_ab12c'
    assert stripDispatchedPhase1Name(d_ph1) == '20261201_000000.000_CA_trajectory.pickle'
    d_ph1_tok = makeDispatchedPhase1Name('20261201_000000.000_CA_trajectory.pickle', \
        '20261201000000_ab12c', token='cafebabe1234')
    assert extractPhase1TrajId(d_ph1_tok) == '20261201000000_ab12c'
    assert extractPhase1TrajId(d_ph1_tok + '-node2') == '20261201000000_ab12c'
    assert extractPhase1Token(d_ph1_tok) == 'cafebabe1234'
    assert extractPhase1Token(d_ph1_tok + '-node2') == 'cafebabe1234'
    assert extractPhase1Token(d_ph1) is None
    assert stripDispatchedPhase1Name(d_ph1_tok) == '20261201_000000.000_CA_trajectory.pickle'
    d_cand = makeDispatchedCandName('20261201_000000_000000_CA_12345678_c.pickle', token='deadbeef')
    assert stripDispatchToken(d_cand) == '20261201_000000_000000_CA_12345678_c.pickle'
    assert stripDispatchToken(d_cand + '-node1') == '20261201_000000_000000_CA_12345678_c.pickle'

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testLocalStaleCandidateCannotOverwriteSuperset(tmp_path):
    """ A stale local A/B candidate solved after A/B/C must not overwrite A/B/C's pickle,
        database row, or phase1 Monte Carlo queue entry, and is checked while holding the lock which keeps
        an import of another process from installing a solution in between.
    """

    from types import SimpleNamespace
    from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_PHASE1
    from wmpl.Trajectory.CorrelateRMS import TrajectoryReduced

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461000.5
    longname = '20261201_000000.000_CA'
    tdir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261201', longname)
    os.makedirs(tdir, exist_ok=True)
    pfile = os.path.join(tdir, '20261201_000000_trajectory.pickle')

    # Install active A/B/C solution on disk, in DB, and in phase1 queue
    abc = _fakeTraj('ABC', longname, jdt_ref=jdt, obs_ids=['a', 'b', 'c'], phase_1_only=True)
    abc.traj_file_path = pfile
    savePickle(abc, tdir, '20261201_000000_trajectory.pickle')
    savePickle(abc, dh.phase1_dir, longname + '_trajectory.pickle')
    rel_pfile = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_000000_trajectory.pickle')
    _addTrajRow(dh, 'ABC', jdt, status=1, phase_1_only=1, rel_path=rel_pfile, obs_ids=['a', 'b', 'c'])

    # Build a stale A/B trajectory that solves cleanly in MCMODE_PHASE1 with the same jdt_ref and output path
    obs_a = SimpleNamespace(obs_id='a', station_id='CA0001', ignore_station=False, ignore_list=[0, 0], \
        ang_res_std=1e-4, rbeg_ele=100000.0, rend_ele=90000.0, length=[0.0, 10000.0], \
        time_data=[0.0, 0.2], jdt_ref=jdt)
    obs_b = SimpleNamespace(obs_id='b', station_id='CA0002', ignore_station=False, ignore_list=[0, 0], \
        ang_res_std=1e-4, rbeg_ele=100000.0, rend_ele=90000.0, length=[0.0, 10000.0], \
        time_data=[0.0, 0.2], jdt_ref=jdt)

    ab = _fakeTraj('AB', longname, jdt_ref=jdt, obs_ids=['a', 'b'], phase_1_only=True)
    ab.cand_id = 'cand_ab'
    ab.monte_carlo = False
    ab.mc_runs = 10
    obs_a.lat, obs_a.lon = 0.7, 0.0
    obs_b.lat, obs_b.lon = 0.7, 0.01
    ab.observations = [obs_a, obs_b]
    ab.orbit = SimpleNamespace(v_avg=30000.0, ra_g=1.0, dec_g=0.5, v_g=28000.0, v_init=31000.0, \
        la_sun=4.0, L_g=1.0, B_g=0.1, q=0.8, e=0.6, i=0.2, peri=1.0, node=1.0, a=2.0)
    ab.jacchia_fit = [1.0, 1.0]
    ab.timing_res = 0.0
    ab.rbeg_ele = 100000.0
    ab.rend_ele = 90000.0
    ab.v_init = 31000.0
    ab.v_avg = 30000.0
    ab.radiant_eci_mini = [0.0, 0.0, 1.0]
    ab.state_vect_mini = [0.0, 0.0, 6471000.0]
    ab.gravity_factor = 1.0
    ab.intersection_list = [SimpleNamespace(conv_angle=0.5)]
    ab.run = lambda: ab
    ab.generateFileName = lambda: None

    # Record whether another process could take the import lock during the checks
    from wmpl.Utils.OSTools import lockFile, unlockFile
    lock_free = []
    is_rejected = dh.trajectory_db.isTrajectoryRejected

    def _isRejected(traj):
        locked, lock_file = lockFile(os.path.join(dh.db_dir, '.import.lock'))
        lock_free.append(locked)
        unlockFile(lock_file)
        return is_rejected(traj)

    dh.trajectory_db.isTrajectoryRejected = _isRejected

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4)
    res = tc.solveTrajectory(ab, 10, mcmode=MCMODE_PHASE1, verbose=False)
    dh.trajectory_db.isTrajectoryRejected = is_rejected

    assert res is False
    assert lock_free and (not any(lock_free))
    assert dh.trajectory_db.getTrajStatus('ABC') == 1
    assert dh.trajectory_db.getTrajStatus('AB') is None
    assert loadPickle(tdir, '20261201_000000_trajectory.pickle').traj_id == 'ABC'
    assert loadPickle(dh.phase1_dir, longname + '_trajectory.pickle').traj_id == 'ABC'

    # Nearby jdt_ref superset check: A/B at jdt+0.05s is also rejected, while A/B/C/D is allowed
    ab_shifted = _fakeTraj('AB2', longname, jdt_ref=jdt + 0.05/86400.0, obs_ids=['a', 'b'], \
        phase_1_only=True)
    abcd = _fakeTraj('ABCD', longname, jdt_ref=jdt, obs_ids=['a', 'b', 'c', 'd'], phase_1_only=True)
    assert dh.trajectory_db.isTrajectoryRejected(ab_shifted) is True
    assert dh.trajectory_db.isTrajectoryRejected(abcd) is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testTwoBatchUploadNotDiscardedByOlderSnapshot(tmp_path):
    """ Merging an older trajectories-*.db snapshot must not discard a newer batch's
        pending mode-1 trajectory folder or phase1 input whose own database snapshot has not arrived yet.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    # Parent already has superset SUP so REJ in batch 1 will be rejected on merge
    sup_long = '20261201_000000.000_CA'
    sup = _fakeTraj('SUP', sup_long, jdt_ref=2461000.5, obs_ids=['r1', 'r2', 'r3'], phase_1_only=True)
    sup_dir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261201', sup_long)
    os.makedirs(sup_dir, exist_ok=True)
    sup_rel = os.path.join('trajectories', '2026', '202612', '20261201', sup_long, \
        '20261201_000000_trajectory.pickle')
    savePickle(sup, sup_dir, '20261201_000000_trajectory.pickle')
    _addTrajRow(dh, 'SUP', 2461000.5, status=1, phase_1_only=1, rel_path=sup_rel, \
        obs_ids=['r1', 'r2', 'r3'])

    # Batch 1 snapshot (trajectories-b1.db) contains accepted T1 and rejected REJ
    b1_dir = os.path.join(base, 'b1_db')
    os.makedirs(b1_dir)
    b1_db = TrajectoryDatabase(b1_dir)
    t1_long = '20261201_010000.000_CA'
    t1_rel = os.path.join('trajectories', '2026', '202612', '20261201', t1_long, \
        '20261201_010000_trajectory.pickle')
    b1_db.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (2461000.54, 'T1', t1_rel, 1, json.dumps(['a1', 'a2']), '[]', 1))
    b1_db.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (2461000.5, 'REJ', sup_rel, 1, json.dumps(['r1', 'r2']), '[]', 1))
    b1_db.dbhandle.commit()
    b1_db.closeTrajDatabase()
    os.rename(os.path.join(b1_dir, 'trajectories.db'), \
        os.path.join(home1, 'files', 'trajectories-b1.db'))

    # Upload T1 folder + REJ folder/phase1 AND Batch 2's T2 folder + phase1 (no DB yet!)
    t1 = _fakeTraj('T1', t1_long, jdt_ref=2461000.54, obs_ids=['a1', 'a2'], phase_1_only=True)
    t1_tdir = os.path.join(home1, 'files', 'trajectories', t1_long)
    savePickle(t1, t1_tdir, '20261201_010000_trajectory.pickle')
    open(os.path.join(t1_tdir, UPLOAD_COMPLETE_MARKER), 'w').close()

    rej = _fakeTraj('REJ', sup_long, jdt_ref=2461000.5, obs_ids=['r1', 'r2'], phase_1_only=True)
    rej_tdir = os.path.join(home1, 'files', 'trajectories', sup_long)
    savePickle(rej, rej_tdir, '20261201_000000_trajectory.pickle')
    open(os.path.join(rej_tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(rej, os.path.join(home1, 'files', 'phase1'), sup_long + '_trajectory.pickle')

    t2_long = '20261201_020000.000_CA'
    t2 = _fakeTraj('T2', t2_long, jdt_ref=2461000.58, obs_ids=['b1', 'b2'], phase_1_only=True)
    t2_tdir = os.path.join(home1, 'files', 'trajectories', t2_long)
    savePickle(t2, t2_tdir, '20261201_020000_trajectory.pickle')
    open(os.path.join(t2_tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    t2_ph1_src = os.path.join(home1, 'files', 'phase1', t2_long + '_trajectory.pickle')
    savePickle(t2, os.path.join(home1, 'files', 'phase1'), t2_long + '_trajectory.pickle')

    # Pass 1: b1 merges -> T1 accepted, REJ discarded, T2 MUST stay pending in files/
    dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('T1') == 1
    assert dh.trajectory_db.getTrajStatus('REJ') is None
    assert not os.path.isdir(rej_tdir)
    assert not os.path.isfile(os.path.join(home1, 'files', 'phase1', sup_long + '_trajectory.pickle'))
    assert os.path.isdir(t2_tdir)
    assert os.path.isfile(t2_ph1_src)

    # Pass 2: Batch 2's trajectories-b2.db arrives -> T2 merges and both folder + phase1 are installed
    b2_dir = os.path.join(base, 'b2_db')
    os.makedirs(b2_dir)
    b2_db = TrajectoryDatabase(b2_dir)
    t2_rel = os.path.join('trajectories', '2026', '202612', '20261201', t2_long, \
        '20261201_020000_trajectory.pickle')
    t2_installed = os.path.join(dh.output_dir, t2_rel)
    b2_db.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (2461000.58, 'T2', t2_rel, 1, json.dumps(['b1', 'b2']), '[]', 1))
    b2_db.dbhandle.commit()
    b2_db.closeTrajDatabase()
    os.rename(os.path.join(b2_dir, 'trajectories.db'), \
        os.path.join(home1, 'files', 'trajectories-b2.db'))

    dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('T2') == 1
    assert not os.path.isdir(t2_tdir)
    assert not os.path.isfile(t2_ph1_src)
    assert os.path.isfile(t2_installed)
    assert os.path.isfile(os.path.join(dh.phase1_dir, t2_long + '_trajectory.pickle'))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testConcurrentUpdateTrajDbDoesNotTombstonePendingImport(tmp_path):
    """ Remotely merged rows remain pending (status=2, claim_owner='importing') until
        their uploaded files are installed, so an interleaved updateTrajectoryDatabase() cannot tombstone
        them and cause moveUploadedData() to discard the completed uploads.
    """

    import datetime

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461010.5
    longname = '20261201_030000.000_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_030000_trajectory.pickle')

    # Stage child DB snapshot with pending_import=True before files are installed
    cdb_dir = os.path.join(base, 'cdb_r20')
    os.makedirs(cdb_dir)
    cdb = TrajectoryDatabase(cdb_dir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (jdt, 'IMP1', rel, 1, json.dumps(['i1', 'i2']), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()

    assert dh.trajectory_db.mergeTrajDatabase(os.path.join(cdb_dir, 'trajectories.db'), \
        pending_import=True) is True
    assert dh.trajectory_db.getTrajStatus('IMP1') == 2

    # Interleave updateTrajectoryDatabase() in the window before uploaded files are installed
    dt_beg = datetime.datetime(2026, 11, 20, 0, 0, 0)
    dt_end = datetime.datetime(2026, 12, 31, 0, 0, 0)
    dh.dt_range = (dt_beg, dt_end)
    dh.updateTrajectoryDatabase(dt_range=(dt_beg, dt_end))
    assert dh.trajectory_db.getTrajStatus('IMP1') == 2

    # Now upload folder + phase1 and run moveUploadedData(): both install and row activates to status=1
    imp = _fakeTraj('IMP1', longname, jdt_ref=jdt, obs_ids=['i1', 'i2'], phase_1_only=True)
    tdir = os.path.join(home1, 'files', 'trajectories', longname)
    savePickle(imp, tdir, '20261201_030000_trajectory.pickle')
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(imp, os.path.join(home1, 'files', 'phase1'), longname + '_trajectory.pickle')

    dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('IMP1') == 1
    assert os.path.isfile(os.path.join(dh.output_dir, rel))
    assert os.path.isfile(os.path.join(dh.phase1_dir, longname + '_trajectory.pickle'))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testFailedRemotePublishReleasesClaimAndRequeueRecoversOrphan(tmp_path, monkeypatch):
    """ If savePickle raises during remote phase1 publication, the remote claim is
        released; and an interrupted remote status=2 claim with no queued input is recovered by
        requeueMissingPhase1Inputs(), also when the dispatch stopped before the input left the local queue.
    """

    import wmpl.Trajectory.CorrelateRMS as crms_mod

    base = str(tmp_path)
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home2, 200, 2)])
    # Pin localhost capacity to 0 so saveCandOrTraj deterministically targets node2
    dh.remote_data_handler.nodes[-1].capacity = 0

    jdt = 2461000.5
    longname = '20261201_040000.000_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_040000_trajectory.pickle')
    tdir = os.path.dirname(os.path.join(dh.output_dir, rel))
    os.makedirs(tdir, exist_ok=True)
    tr = _fakeTraj('REM1', longname, jdt_ref=jdt, obs_ids=['x1', 'x2'], phase_1_only=True)
    savePickle(tr, tdir, '20261201_040000_trajectory.pickle')
    _addTrajRow(dh, 'REM1', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=['x1', 'x2'])

    # Part A: savePickle raises ENOSPC -> saveCandOrTraj returns False and rolls back the remote claim
    orig_save = crms_mod.savePickle

    def failSave(*args, **kwargs):
        raise OSError('No space left on device')

    monkeypatch.setattr(crms_mod, 'savePickle', failSave)
    ok = dh.saveCandOrTraj(tr, longname + '_trajectory.pickle', savetype='phase1', verbose=False)
    assert ok is False
    assert dh.trajectory_db.getTrajStatus('REM1') == 1
    monkeypatch.setattr(crms_mod, 'savePickle', orig_save)

    # Part B: orphaned remote claim (status=2, claim_owner='node2', no file in node2/files/phase1/*)
    assert dh.trajectory_db.markBeingProcessed('REM1', owner='node2') is True
    assert dh.trajectory_db.getTrajStatus('REM1') == 2
    dh.requeueMissingPhase1Inputs((jdt - 0.1, jdt + 0.1), min_age_s=0)

    # Claim was released and re-published cleanly to node2
    queued_node2 = os.listdir(os.path.join(home2, 'files', 'phase1'))
    assert any('REM1' in f for f in queued_node2)

    # Part C: the dispatch claimed REM2 for node2 and stopped before it moved the input from the local queue
    longname2 = '20261201_050000.000_CA'
    rel2 = rel.replace(longname, longname2).replace('20261201_040000_', '20261201_050000_')
    tr2 = _fakeTraj('REM2', longname2, jdt_ref=jdt + 0.01, obs_ids=['y1', 'y2'], phase_1_only=True)
    savePickle(tr2, os.path.dirname(os.path.join(dh.output_dir, rel2)), os.path.basename(rel2))
    _addTrajRow(dh, 'REM2', jdt + 0.01, status=1, phase_1_only=1, rel_path=rel2, obs_ids=['y1', 'y2'])
    savePickle(tr2, dh.phase1_dir, longname2 + '_trajectory.pickle')
    assert dh.trajectory_db.markBeingProcessed('REM2', owner='node2') is True
    dh.requeueMissingPhase1Inputs((jdt - 0.1, jdt + 0.1), min_age_s=0)

    # The claim is released and the local input is kept for the next dispatch
    assert dh.trajectory_db.getTrajStatus('REM2') == 1
    assert os.path.isfile(os.path.join(dh.phase1_dir, longname2 + '_trajectory.pickle'))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testReturnedInputIsBackBeforeTheClaimIsReleased(tmp_path, monkeypatch):
    """ A Monte Carlo input taken back from a child is in the local queue before its claim is released, so
        the trajectory never looks active without its input, and the work is moved while holding the import
        lock.
    """

    import wmpl.Trajectory.CorrelateRMS as crms_mod
    from wmpl.Utils.OSTools import lockFile, unlockFile

    base = str(tmp_path)
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home2, 200, 2)])

    jdt = 2461000.5
    longname = '20261201_040000.000_CA'
    _addTrajRow(dh, 'REM1', jdt, status=2, claim_owner='node2')
    src_path = os.path.join(home2, 'files', 'phase1', 'inprogress')
    src_name = makeDispatchedPhase1Name(longname + '_trajectory.pickle', 'REM1')
    savePickle(_fakeTraj('REM1', longname, jdt_ref=jdt), src_path, src_name)

    # Record the status of the row while the input is copied back
    copy_status = []
    copy_ok = crms_mod.safeCopyOrMove

    def _copy(*args, **kwargs):
        copy_status.append(dh.trajectory_db.getTrajStatus('REM1'))
        return copy_ok(*args, **kwargs)

    monkeypatch.setattr(crms_mod, 'safeCopyOrMove', _copy)
    dh.returnPhase1Input(src_path, src_name)

    assert copy_status == [2]
    assert dh.trajectory_db.getTrajStatus('REM1') == 1
    assert os.path.isfile(os.path.join(dh.phase1_dir, longname + '_trajectory.pickle'))

    # Record whether another process could take the import lock while the work of the nodes is moved
    lock_free = []

    def _redistrib(wait_time=6, verbose=False):
        locked, lock_file = lockFile(os.path.join(dh.db_dir, '.import.lock'))
        lock_free.append(locked)
        unlockFile(lock_file)

    dh._redistribCands = _redistrib
    dh.checkAndRedistribCands()
    assert lock_free == [False]

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testDeferredUploadWithoutUsablePayloadIsDropped(tmp_path):
    """ A child extension deferred behind a live claim whose trajectory and phase1 pickles both cannot be
        loaded is dropped from the kept snapshot, so it is not merged without files once the claim ends.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home, 200, 1)])
    longname = '20261201_000000.000_CA'
    J = 2461000.5
    rel = os.path.join('trajectories', '2026', '202612', '20261201', longname, \
        '20261201_000000_trajectory.pickle')

    # P (a, b) is claimed by the local Monte Carlo run when the child sends C (a, b, c) at the same time
    _addTrajRow(dh, 'P', J, status=2, rel_path=rel, obs_ids=['a', 'b'], claim_owner='local')
    savePickle(_fakeTraj('P', longname, J, obs_ids=['a', 'b']), \
        os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel))
    cdb_dir = os.path.join(base, 'cdb')
    os.makedirs(cdb_dir)
    cdb = TrajectoryDatabase(cdb_dir)
    cdb.dbhandle.execute('insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, ' \
        'obs_ids, ign_obs_ids, status) values (?,?,?,?,?,?,?)', (J, 'C', rel, 1, \
        json.dumps(['a', 'b', 'c']), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdb_dir, 'trajectories.db'), os.path.join(home, 'files', 'trajectories-x.db'))

    # Both payloads of C are unreadable
    tdir = os.path.join(home, 'files', 'trajectories', longname)
    os.makedirs(tdir)
    with open(os.path.join(tdir, os.path.basename(rel)), 'wb') as f:
        f.write(b'not a pickle')
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    with open(os.path.join(home, 'files', 'phase1', longname + '_trajectory.pickle'), 'wb') as f:
        f.write(b'not a pickle')

    dh.moveUploadedData()

    # Once the claim ends, nothing of C is merged
    dh.trajectory_db.unmarkBeingProcessed('P')
    dh.moveUploadedData()

    assert dh.trajectory_db.getTrajStatus('C') is None
    assert dh.trajectory_db.getTrajStatus('P') == 1
    assert not dh.observations_db.checkObsPaired('c')
    assert not glob.glob(os.path.join(home, 'files', 'trajectories*.db'))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testUndispatchedCandidateClaimIsReleased(tmp_path):
    """ A candidate claimed for a node by a dispatch which stopped before it moved the candidate is
        released, so it can be processed again.
    """

    base = str(tmp_path)
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home2, 200, 2)])

    # The candidate is still in the local queue but claimed for node2, which never received it
    savePickle(_fakeTraj('CAND1', '20261201_040000.000_CA'), dh.candidate_dir, 'CAND1.pickle')
    dh.candidate_db.checkAndAddCand('CAND1', datetime.datetime(2026, 12, 1, 4, 0, 0), ['p1', 'p2'])
    assert dh.candidate_db.markBeingProcessed('CAND1', owner='node2')
    assert dh.candidate_db.isBeingProcessed('CAND1')

    dh.checkAndRedistribCands()

    assert not dh.candidate_db.isBeingProcessed('CAND1')
    assert os.path.isfile(os.path.join(dh.candidate_dir, 'CAND1.pickle'))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRebuiltBinOwnershipIgnoresUnrelatedDetectionsInReloadWindow(monkeypatch):
    """ An unrelated unpaired detection from an original station just before the bin edge
        must not lower rebuilt_beg and block rebuilding a trajectory that starts inside the bin.
    """

    import datetime
    from wmpl.Trajectory.CorrelateEngine import MCMODE_SIMPLE
    from wmpl.Trajectory.Tests.test_CorrelateLocalPipeline import REF_DT, _MetObs, _TrajReduced, _FakeDH, \
        _PI, _makeCorrelator
    import wmpl.Trajectory.CorrelateEngine as ce_mod

    # Bin starts at REF_DT; trajectory A/B starts at +1s; unrelated CA0001 detection sits at -20s; C at +1.5s
    a = _MetObs('CA0001', 1.0)
    b = _MetObs('CA0002', 1.2)
    c = _MetObs('CA0003', 1.5)
    unrelated_before = _MetObs('CA0001', -20.0)
    old_tr = _TrajReduced('TR_EDGE', [a, b])

    pair_table = {
        frozenset(['CA0001', 'CA0002']): _PI(30.0, 20.0, 12.0),
        frozenset(['CA0001', 'CA0003']): _PI(30.0, 20.0, 12.0),
        frozenset(['CA0002', 'CA0003']): _PI(30.0, 20.0, 12.0),
    }

    dh = _FakeDH([a, b, c, unrelated_before], {old_tr.traj_id: old_tr}, [a.id, b.id])
    # Mirror real loadUnpairedObservations returning the unrelated detection in the +/-1 min window too
    orig_load = dh.loadUnpairedObservations
    dh.loadUnpairedObservations = lambda plist, dt_range=None, verbose=False: orig_load(plist, \
        dt_range=dt_range, verbose=verbose) + [unrelated_before]
    dh.unpaired_observations = [c]

    monkeypatch.setattr(ce_mod, 'PlaneIntersection', lambda o1, o2: _PI(30.0, 20.0, 12.0))
    tc = _makeCorrelator(dh, pair_table)

    own_beg = REF_DT
    own_end = REF_DT + datetime.timedelta(hours=1)
    tc.run(event_time_range=[own_beg, own_end], bin_time_range=[own_beg, own_end], mcmode=MCMODE_SIMPLE)

    # Unrelated detection at -20s must not hold back C; A/B/C rebuild must succeed in this bin
    assert ('solved', ['CA0001', 'CA0002', 'CA0003']) in dh.log
    assert 'TR_EDGE' not in dh.trajs



def testRicherSnapshotSupersedesPendingImport(tmp_path):
    """ A richer snapshot (A/B/C) at the same jdt_ref must supersede an earlier
        pending-import row (A/B, status=2, claim_owner='importing') instead of being dropped.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])
    files_dir = os.path.join(home1, 'files')

    jdt = 2461001.5
    ln_ab = '20261202_000000.000_CA'
    ln_abc = '20261202_000000.000_CA_US'
    rel_ab = os.path.join('trajectories', '2026', '202612', '20261202', ln_ab, \
        '20261202_000000_trajectory.pickle')
    rel_abc = os.path.join('trajectories', '2026', '202612', '20261202', ln_abc, \
        '20261202_000000_trajectory.pickle')

    # Snapshot 1 merges A/B as pending_import (status=2, claim_owner='importing')
    cdb1 = TrajectoryDatabase(files_dir, db_name='trajectories-1.db')
    cdb1.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, obs_ids, ign_obs_ids, ' \
        'phase_1_only, status) values (?, ?, ?, ?, ?, ?, ?)', \
        (jdt, 'TR_AB', rel_ab, json.dumps(['o1', 'o2']), json.dumps([]), 1, 1))
    cdb1.dbhandle.commit()
    cdb1.closeTrajDatabase()

    # Snapshot 2 merges A/B/C at the same jdt_ref
    cdb2 = TrajectoryDatabase(files_dir, db_name='trajectories-2.db')
    cdb2.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, obs_ids, ign_obs_ids, ' \
        'phase_1_only, status) values (?, ?, ?, ?, ?, ?, ?)', \
        (jdt, 'TR_ABC', rel_abc, json.dumps(['o1', 'o2', 'o3']), json.dumps([]), 1, 1))
    cdb2.dbhandle.commit()
    cdb2.closeTrajDatabase()

    # Upload both completed folders so moveUploadedData processes snapshots and folders together
    for ln, tid, obs in ((ln_ab, 'TR_AB', ['o1', 'o2']), (ln_abc, 'TR_ABC', ['o1', 'o2', 'o3'])):
        tdir = os.path.join(files_dir, 'trajectories', ln)
        os.makedirs(tdir, exist_ok=True)
        savePickle(_fakeTraj(tid, ln, jdt_ref=jdt, obs_ids=obs, phase_1_only=True), tdir, \
            '20261202_000000_trajectory.pickle')
        open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()

    dh.moveUploadedData(verbose=False)

    # A/B/C must replace pending A/B at the same jdt_ref, install, and activate (status=1); A/B is discarded
    assert dh.trajectory_db.getTrajStatus('TR_ABC') == 1
    assert dh.trajectory_db.getTrajStatus('TR_AB') is None
    assert os.path.isfile(os.path.join(dh.output_dir, rel_abc))
    assert not os.path.isfile(os.path.join(dh.output_dir, rel_ab))
    assert not os.path.exists(os.path.join(files_dir, 'trajectories', ln_ab))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testStaleImportRecoveryUsesClaimTimestampNotPayloadMtime(tmp_path):
    """ The _recoverStaleImports function must judge staleness from the embedded claim timestamp
        rather than the payload mtime, and must never reclaim the entries of an import of this process still
        running.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])
    scan_dir = os.path.join(base, 'scan_claims')
    os.makedirs(scan_dir, exist_ok=True)

    now = int(time.time())
    old_ts = now - 7200
    other_pid = os.getpid() + 100000

    # 1. Old upload (mtime 2h ago) freshly claimed by another PID -> must NOT be stolen
    fresh_claim = os.path.join(scan_dir, 'old_upload.db.importing_{}_{}_aaaaaaaa'.format(other_pid, now))
    open(fresh_claim, 'w').close()
    os.utime(fresh_claim, (old_ts, old_ts))

    # 2. Expired claim (claim timestamp 2h ago) with fresh mtime -> MUST be recovered
    stale_claim = os.path.join(scan_dir, 'stale_upload.db.importing_{}_{}_bbbbbbbb'.format(other_pid, old_ts))
    open(stale_claim, 'w').close()
    os.utime(stale_claim, (now, now))

    # 3. Expired claim of an import of this process still running -> must NOT be recovered by self
    own_claim = os.path.join(scan_dir, 'own_upload.db.importing_{}_{}_cccccccc'.format(os.getpid(), old_ts))
    open(own_claim, 'w').close()
    dh.import_claims_in_flight = {os.path.basename(own_claim)}

    dh._recoverStaleImports(scan_dir, max_age_s=3600)

    assert os.path.exists(fresh_claim)
    assert not os.path.exists(os.path.join(scan_dir, 'old_upload.db'))
    assert not os.path.exists(stale_claim)
    assert os.path.exists(os.path.join(scan_dir, 'stale_upload.db'))
    assert os.path.exists(own_claim)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testLegacySameIdAugmentationAllowedWhileReplayRejected(tmp_path):
    """ Same-traj_id phase_1_only=1 over a completed phase_1_only=0 solution is rejected
        as a replay when observations are not a strict superset, but accepted when it is a strict
        observation superset (legacy augmentation keeping traj_id).
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461002.5
    ln = '20261203_010000.000_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261203', ln, \
        '20261203_010000_trajectory.pickle')
    inst_dir = os.path.dirname(os.path.join(dh.output_dir, rel))
    os.makedirs(inst_dir, exist_ok=True)
    inst_file = os.path.join(inst_dir, '20261203_010000_trajectory.pickle')
    savePickle(_fakeTraj('TR_AUG', ln, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=False), \
        inst_dir, '20261203_010000_trajectory.pickle')
    _addTrajRow(dh, 'TR_AUG', jdt, status=1, phase_1_only=0, rel_path=rel, obs_ids=['o1', 'o2'])

    # Case A: same observations (phase-1 replay) -> rejected everywhere
    replay_traj = _fakeTraj('TR_AUG', ln, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    assert dh.trajectory_db.isTrajectoryRejected(replay_traj) is True
    assert dh.isSupersededUpload(replay_traj, inst_file) is True

    replay_db = os.path.join(base, 'replay.db')
    rdb = TrajectoryDatabase(base, db_name='replay.db')
    rdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, obs_ids, ign_obs_ids, ' \
        'phase_1_only, status) values (?, ?, ?, ?, ?, ?, ?)', \
        (jdt, 'TR_AUG', rel, json.dumps(['o1', 'o2']), json.dumps([]), 1, 1))
    rdb.dbhandle.commit()
    rdb.closeTrajDatabase()
    assert dh.trajectory_db.mergeTrajDatabase(replay_db) is True
    row = dh.trajectory_db.dbhandle.execute( \
        "select phase_1_only from trajectories where traj_id='TR_AUG'").fetchone()
    assert row[0] == 0

    # Case B: strict observation superset (legacy augmentation) -> accepted everywhere
    aug_traj = _fakeTraj('TR_AUG', ln, jdt_ref=jdt, obs_ids=['o1', 'o2', 'o3'], phase_1_only=True)
    assert dh.trajectory_db.isTrajectoryRejected(aug_traj) is False
    assert dh.isSupersededUpload(aug_traj, inst_file) is False

    aug_db = os.path.join(base, 'aug.db')
    adb = TrajectoryDatabase(base, db_name='aug.db')
    adb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, obs_ids, ign_obs_ids, ' \
        'phase_1_only, status) values (?, ?, ?, ?, ?, ?, ?)', \
        (jdt, 'TR_AUG', rel, json.dumps(['o1', 'o2', 'o3']), json.dumps([]), 1, 1))
    adb.dbhandle.commit()
    adb.closeTrajDatabase()
    assert dh.trajectory_db.mergeTrajDatabase(aug_db) is True
    row = dh.trajectory_db.dbhandle.execute( \
        "select phase_1_only, obs_ids from trajectories where traj_id='TR_AUG'").fetchone()
    assert row[0] == 1
    assert set(json.loads(row[1])) == {'o1', 'o2', 'o3'}

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testObsoleteSameIdMCUploadRejectedAfterAugmentation(tmp_path):
    """ A delayed MC upload (and its receipt) for A/B must be rejected when the parent
        already holds an augmented A/B/C solution sharing the same traj_id.
    """

    base = str(tmp_path)
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home2, 200, 2)])
    files_dir = os.path.join(home2, 'files')

    jdt = 2461003.5
    ln = '20261203_020000.000_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261203', ln, \
        '20261203_020000_trajectory.pickle')
    inst_dir = os.path.dirname(os.path.join(dh.output_dir, rel))
    os.makedirs(inst_dir, exist_ok=True)
    inst_file = os.path.join(inst_dir, '20261203_020000_trajectory.pickle')

    # Parent already holds augmented A/B/C with same traj_id='TR_SAME', claimed by node2 for MC
    savePickle(_fakeTraj('TR_SAME', ln, jdt_ref=jdt, obs_ids=['o1', 'o2', 'o3'], phase_1_only=True), \
        inst_dir, '20261203_020000_trajectory.pickle')
    _addTrajRow(dh, 'TR_SAME', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=['o1', 'o2', 'o3'])
    assert dh.trajectory_db.markBeingProcessed('TR_SAME', owner='node2') is True

    # Delayed MC upload + receipt for obsolete A/B arrives with matching traj_id='TR_SAME'
    stale_mc = _fakeTraj('TR_SAME', ln, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=False)
    stale_mc_red = TrajectoryReduced(None, json_dict={
        'traj_id': 'TR_SAME', 'jdt_ref': jdt, 'traj_file_path': rel,
        'participating_stations': ['CA0001'], 'ignored_stations': [],
        'radiant_eci_mini': [0.0, 0.0, 1.0], 'state_vect_mini': [0.0, 0.0, 6471000.0],
        'phase_1_only': False, 'v_init': 30000.0, 'gravity_factor': 0.0, 'v0z': -20000.0,
        'v_avg': 29000.0, 'rbeg_jd': jdt, 'rend_jd': jdt, 'rbeg_lat': 0.7, 'rbeg_lon': -1.4,
        'rbeg_ele': 100000.0, 'rend_lat': 0.7, 'rend_lon': -1.4, 'rend_ele': 80000.0,
        'obs_ids': ['o1', 'o2'], 'ign_obs_ids': [], 'cand_id': None,
    })
    assert dh.isSupersededUpload(stale_mc, inst_file) is True
    assert dh.trajectory_db.isTrajectoryRejected(stale_mc) is True
    assert dh.isSupersededTrajectory('TR_SAME', obs_ids=['o1', 'o2']) is True
    assert dh.trajectory_db.updateTrajectoryAfterMC(stale_mc_red) is False

    # Upload folder + receipt and run moveUploadedData()
    up_dir = os.path.join(files_dir, 'trajectories', ln)
    os.makedirs(up_dir, exist_ok=True)
    savePickle(stale_mc, up_dir, '20261203_020000_trajectory.pickle')
    open(os.path.join(up_dir, UPLOAD_COMPLETE_MARKER), 'w').close()

    rec_dir = os.path.join(files_dir, 'phase1', 'processed')
    os.makedirs(rec_dir, exist_ok=True)
    savePickle(_fakeTraj('TR_SAME', ln, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True), \
        rec_dir, ln + '__tid_TR_SAME_trajectory.pickle')

    dh.moveUploadedData(verbose=False)

    # Augmented pickle, DB observation set, and live MC claim on A/B/C must all be preserved intact
    installed = loadPickle(inst_dir, '20261203_020000_trajectory.pickle')
    assert set(installed.obs_ids) == {'o1', 'o2', 'o3'}
    assert installed.phase_1_only is True
    row = dh.trajectory_db.dbhandle.execute( \
        "select status, phase_1_only, obs_ids, claim_owner from trajectories where traj_id='TR_SAME'" \
        ).fetchone()
    assert row[0] == 2
    assert row[1] == 1
    assert set(json.loads(row[2])) == {'o1', 'o2', 'o3'}
    assert row[3] == 'node2'
    assert not os.path.exists(up_dir)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testLegacyJsonMigrationWithDefaultNoneDtRange(tmp_path):
    """ Constructing RMSDataHandle(path) with the default dt_range=None on a legacy JSON
        installation must migrate paired observations and failed trajectories without raising TypeError.
    """

    from wmpl.Trajectory.CorrelateRMS import JSON_DB_NAME

    base = str(tmp_path)
    json_path = os.path.join(base, JSON_DB_NAME)

    # Create a legacy JSON database with paired obs and one failed trajectory
    legacy_payload = {
        'processed_dirs': {},
        'paired_obs': {
            'CA0001': ['CA0001_20261201-030000.000000'],
            'CA0002': ['CA0002_20261201-030000.000000'],
        },
        'trajectories': {},
        'failed_trajectories': {
            '2461000.625': {
                'traj_id': 'FAIL1', 'jdt_ref': 2461000.625, 'traj_file_path': '',
                'participating_stations': ['CA0001', 'CA0002'], 'ignored_stations': [],
                'radiant_eci_mini': [0.0, 0.0, 1.0], 'state_vect_mini': [0.0, 0.0, 6471000.0],
                'phase_1_only': True, 'v_init': 30000.0, 'gravity_factor': 0.0,
                'obs_ids': ['CA0001_20261201-030000.000000', 'CA0002_20261201-030000.000000'],
                'ign_obs_ids': [], 'cand_id': None,
            },
        },
    }
    with open(json_path, 'w') as f:
        json.dump(legacy_payload, f)

    # Default dt_range=None must migrate all records cleanly
    dh = RMSDataHandle(base, mcmode=1)
    assert dh.checkIfObsPaired('CA0001_20261201-030000.000000') is True
    assert dh.checkIfObsPaired('CA0002_20261201-030000.000000') is True
    fail_cnt = dh.trajectory_db.dbhandle.execute( \
        'select count(*) from failed_trajectories').fetchone()[0]
    assert fail_cnt == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testClaimBlockedRebuildDeferredWithoutRetiringOrBlacklisting(tmp_path):
    """ A local split-stage rebuild A/B -> A/B/C blocked by a live MC claim on A/B must
        be deferred without retiring its candidate or permanently recording C in rejected_obs.
    """

    from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_PHASE1

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    jdt = 2461004.5
    ln_ab = '20261203_040000.000_CA'
    rel_ab = os.path.join('trajectories', '2026', '202612', '20261203', ln_ab, \
        '20261203_040000_trajectory.pickle')
    _addTrajRow(dh, 'TR_AB', jdt, status=1, phase_1_only=1, rel_path=rel_ab, obs_ids=['o1', 'o2'])
    assert dh.trajectory_db.markBeingProcessed('TR_AB') is True

    # Candidate C_ABC queued for split-stage mode 1 rebuild of TR_AB
    cand_id = '20261203_040000_CA_deadbeef'
    cand_pickle = cand_id + '.pickle'
    open(os.path.join(dh.candidate_dir, cand_pickle), 'w').close()
    dh.candidate_db.checkAndAddCand(cand_id, jdt, ['o1', 'o2', 'o3'])
    assert dh.candidate_db.markBeingProcessed(cand_id) is True

    # Part A: isBlockedByLiveClaim distinguishes richer A/B/C (defer) from stale A/B (reject)
    traj_abc = _fakeTraj('TR_ABC', '20261203_040000.000_CA_US', jdt_ref=jdt, \
        obs_ids=['o1', 'o2', 'o3'], phase_1_only=True)
    traj_abc.observations = [ \
        types.SimpleNamespace(station_id=st, ignore_station=False, obs_id=oid, ignore_list=[0, 0], \
            ang_res_std=1e-4, rbeg_ele=100000.0, rend_ele=90000.0, length=[0.0, 10000.0], \
            time_data=[0.0, 0.2], jdt_ref=jdt, lat=0.7, lon=0.01*int(oid[-1])) \
        for st, oid in (('CA0001', 'o1'), ('CA0002', 'o2'), ('US0001', 'o3'))]
    traj_abc.orbit = types.SimpleNamespace(v_avg=30000.0, ra_g=1.0, dec_g=0.5, v_g=28000.0, \
        v_init=31000.0, la_sun=4.0, L_g=1.0, B_g=0.1, q=0.8, e=0.6, i=0.2, peri=1.0, node=1.0, a=2.0)
    traj_abc.jacchia_fit = [1.0, 1.0]
    traj_abc.timing_res = 0.0
    traj_abc.rbeg_ele = 100000.0
    traj_abc.rend_ele = 90000.0
    traj_abc.v_init = 31000.0
    traj_abc.v_avg = 30000.0
    traj_abc.radiant_eci_mini = [0.0, 0.0, 1.0]
    traj_abc.state_vect_mini = [0.0, 0.0, 6471000.0]
    traj_abc.gravity_factor = 1.0
    traj_abc.intersection_list = [types.SimpleNamespace(conv_angle=0.5)]
    traj_abc.run = lambda: traj_abc
    traj_abc.generateFileName = lambda: None
    traj_abc.cand_id = cand_id
    traj_ab_stale = _fakeTraj('TR_AB2', ln_ab, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)

    assert dh.trajectory_db.isBlockedByLiveClaim(traj_abc, orig_traj_id='TR_AB') is True
    assert dh.trajectory_db.isBlockedByLiveClaim(traj_ab_stale, orig_traj_id='TR_AB') is False

    # Part B: solveTrajectory mid-solve race defers without removing TR_AB, retiring candidate, or
    #   blacklisting o3
    orig_tr = TrajectoryReduced(None, json_dict={
        'traj_id': 'TR_AB', 'jdt_ref': jdt, 'traj_file_path': rel_ab, 'cand_id': None,
        'obs_ids': ['o1', 'o2'], 'ign_obs_ids': [],
    })
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.last_solve_deferred = False
    ok = tc.solveTrajectory(traj_abc, 10, mcmode=MCMODE_PHASE1, orig_traj=orig_tr, verbose=False)
    assert ok is False
    assert tc.last_solve_deferred is True
    assert dh.trajectory_db.getTrajStatus('TR_AB') == 2

    # Unmarking candidate claim leaves candidate pickle in candidates/ and o3 un-blacklisted
    dh.candidate_db.unmarkBeingProcessed(cand_id)
    assert os.path.isfile(os.path.join(dh.candidate_dir, cand_pickle))
    assert dh.candidate_db.isBeingProcessed(cand_id) is False
    assert dh.trajectory_db.getRejectedObs('TR_AB') == set()

    # Once MC releases TR_AB, A/B/C is no longer claim-blocked
    dh.trajectory_db.unmarkBeingProcessed('TR_AB')
    assert dh.trajectory_db.isBlockedByLiveClaim(traj_abc, orig_traj_id='TR_AB') is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testFailedPairingWithdrawsTheSolutionAndKeepsTheCandidate(tmp_path):
    """ If the observations of a new local solution cannot be recorded as paired, the solution is withdrawn
        from the disk, the phase1 queue and the database, and the candidate is kept for the next pass, so the
        observations are not left unpaired behind an active trajectory.
    """

    from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_PHASE1

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    jdt = 2461004.5
    longname = '20261203_050000.000_CA_US'
    rel = os.path.join('trajectories', '2026', '202612', '20261203', longname, \
        '20261203_050000_trajectory.pickle')
    obs_ids = ['p1', 'p2', 'p3']

    # The candidate being solved
    cand_id = '20261203_050000_CA_feedbeef'
    cand_pickle = cand_id + '.pickle'
    open(os.path.join(dh.candidate_dir, cand_pickle), 'w').close()
    dh.candidate_db.checkAndAddCand(cand_id, jdt, obs_ids)
    assert dh.candidate_db.markBeingProcessed(cand_id) is True

    # A solution which passes the checks of the correlator
    traj = _fakeTraj('TR_P', longname, jdt_ref=jdt, obs_ids=obs_ids, phase_1_only=True)
    traj.observations = [ \
        types.SimpleNamespace(station_id=st, ignore_station=False, obs_id=oid, ignore_list=[0, 0], \
            ang_res_std=1e-4, rbeg_ele=100000.0, rend_ele=90000.0, length=[0.0, 10000.0], \
            time_data=[0.0, 0.2], jdt_ref=jdt, lat=0.7, lon=0.01*int(oid[-1])) \
        for st, oid in (('CA0001', 'p1'), ('CA0002', 'p2'), ('US0001', 'p3'))]
    traj.orbit = types.SimpleNamespace(v_avg=30000.0, ra_g=1.0, dec_g=0.5, v_g=28000.0, \
        v_init=31000.0, la_sun=4.0, L_g=1.0, B_g=0.1, q=0.8, e=0.6, i=0.2, peri=1.0, node=1.0, a=2.0)
    traj.jacchia_fit = [1.0, 1.0]
    traj.timing_res = 0.0
    traj.rbeg_ele = 100000.0
    traj.rend_ele = 90000.0
    traj.v_init = 31000.0
    traj.v_avg = 30000.0
    traj.radiant_eci_mini = [0.0, 0.0, 1.0]
    traj.state_vect_mini = [0.0, 0.0, 6471000.0]
    traj.gravity_factor = 1.0
    traj.intersection_list = [types.SimpleNamespace(conv_angle=0.5)]
    traj.run = lambda: traj
    traj.generateFileName = lambda: None
    traj.cand_id = cand_id
    traj.file_name = '20261203_050000'

    # Saving writes the trajectory folder and the phase1 input, and recording adds the row
    traj_dir = os.path.dirname(os.path.join(dh.output_dir, rel))
    phase1_name = longname + '_trajectory.pickle'

    def saveTrajectoryResults(traj_obj, save_plots, save_phase1=False, publish_phase1=True, verbose=False):
        os.makedirs(traj_dir, exist_ok=True)
        saved = _fakeTraj('TR_P', longname, jdt_ref=jdt, obs_ids=obs_ids, phase_1_only=True)
        savePickle(saved, traj_dir, os.path.basename(rel))
        if save_phase1:
            savePickle(saved, dh.phase1_dir, phase1_name)
        traj_obj.output_dir = traj_dir

    published = []
    dh.saveTrajectoryResults = saveTrajectoryResults
    dh.addTrajectory = lambda traj_obj, verbose=False: _addTrajRow(dh, 'TR_P', jdt, status=1, \
        phase_1_only=1, rel_path=rel, obs_ids=obs_ids)
    dh.publishPhase1Input = lambda *args, **kwargs: published.append(args)

    # Recording the paired observations fails after its retries
    dh.observations_db.addPairedObservations = lambda *args, **kwargs: False

    matched = [(types.SimpleNamespace(obs_id=oid), types.SimpleNamespace(id=oid, station_code=st), \
        types.SimpleNamespace(conv_angle=0.5)) for st, oid in (('CA0001', 'p1'), ('CA0002', 'p2'), \
        ('US0001', 'p3'))]
    cand_job = {'traj': traj, 'mc_runs': 10, 'matched_observations': matched, 'orig_traj': None, \
        'matched_rebuild': None, 'cand_id': cand_id, 'cand_pickle_name': cand_pickle}

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    assert tc.publishCandidate(cand_job, MCMODE_PHASE1) == 0
    assert tc.last_solve_deferred is True

    # The solution is withdrawn and never queued for the Monte Carlo stage
    assert dh.trajectory_db.getTrajStatus('TR_P') is None
    assert not os.path.isdir(traj_dir)
    assert not os.path.isfile(os.path.join(dh.phase1_dir, phase1_name))
    assert published == []

    # The candidate is kept for the next pass
    assert os.path.isfile(os.path.join(dh.candidate_dir, cand_pickle))
    assert dh.candidate_db.isBeingProcessed(cand_id) is False

    # Once the pairing works again, the next pass publishes the same solution
    del dh.observations_db.addPairedObservations
    assert dh.candidate_db.markBeingProcessed(cand_id) is True
    assert tc.publishCandidate(cand_job, MCMODE_PHASE1) == 1
    assert dh.trajectory_db.getTrajStatus('TR_P') == 1
    assert len(published) == 1
    assert all(dh.observations_db.checkObsPaired(oid) for oid in obs_ids)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testFailedPairingOfAnExtensionKeepsTheOldSolution(tmp_path):
    """ If the new observations of an extended solution cannot be recorded as paired, the old solution is
        kept on the disk and in the database and nothing new is saved, so the extension is tried again in
        the next pass. Once the pairing works, the old solution is replaced by the new one.
    """

    from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_PHASE1

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    jdt = 2461004.5

    # The old solution with two observations, on the disk and in the database
    old_longname = '20261203_050000.000_CA'
    rel_old = os.path.join('trajectories', '2026', '202612', '20261203', old_longname, \
        '20261203_050000_trajectory.pickle')
    old_dir = os.path.dirname(os.path.join(dh.output_dir, rel_old))
    os.makedirs(old_dir)
    savePickle(_fakeTraj('TR_OLD', old_longname, jdt_ref=jdt, obs_ids=['p1', 'p2']), old_dir, \
        os.path.basename(rel_old))
    _addTrajRow(dh, 'TR_OLD', jdt, status=1, phase_1_only=1, rel_path=rel_old, obs_ids=['p1', 'p2'])
    orig_tr = TrajectoryReduced(None, json_dict={'traj_id': 'TR_OLD', 'jdt_ref': jdt, \
        'traj_file_path': rel_old, 'cand_id': None, 'obs_ids': ['p1', 'p2'], 'ign_obs_ids': [], \
        'participating_stations': ['CA0001', 'CA0002']})

    # The extended solution with a third observation
    new_longname = '20261203_050000.000_CA_US'
    rel_new = os.path.join('trajectories', '2026', '202612', '20261203', new_longname, \
        '20261203_050000_trajectory.pickle')
    new_dir = os.path.dirname(os.path.join(dh.output_dir, rel_new))
    obs_ids = ['p1', 'p2', 'p3']
    traj = _fakeTraj('TR_NEW', new_longname, jdt_ref=jdt, obs_ids=obs_ids, phase_1_only=True)
    traj.observations = [ \
        types.SimpleNamespace(station_id=st, ignore_station=False, obs_id=oid, ignore_list=[0, 0], \
            ang_res_std=1e-4, rbeg_ele=100000.0, rend_ele=90000.0, length=[0.0, 10000.0], \
            time_data=[0.0, 0.2], jdt_ref=jdt, lat=0.7, lon=0.01*int(oid[-1])) \
        for st, oid in (('CA0001', 'p1'), ('CA0002', 'p2'), ('US0001', 'p3'))]
    traj.orbit = types.SimpleNamespace(v_avg=30000.0, ra_g=1.0, dec_g=0.5, v_g=28000.0, \
        v_init=31000.0, la_sun=4.0, L_g=1.0, B_g=0.1, q=0.8, e=0.6, i=0.2, peri=1.0, node=1.0, a=2.0)
    traj.jacchia_fit = [1.0, 1.0]
    traj.timing_res = 0.0
    traj.rbeg_ele = 100000.0
    traj.rend_ele = 90000.0
    traj.v_init = 31000.0
    traj.v_avg = 30000.0
    traj.radiant_eci_mini = [0.0, 0.0, 1.0]
    traj.state_vect_mini = [0.0, 0.0, 6471000.0]
    traj.gravity_factor = 1.0
    traj.intersection_list = [types.SimpleNamespace(conv_angle=0.5)]
    traj.run = lambda: traj
    traj.generateFileName = lambda: None
    traj.cand_id = None
    traj.file_name = '20261203_050000'

    def saveTrajectoryResults(traj_obj, save_plots, save_phase1=False, publish_phase1=True, verbose=False):
        os.makedirs(new_dir, exist_ok=True)
        savePickle(_fakeTraj('TR_NEW', new_longname, jdt_ref=jdt, obs_ids=obs_ids), new_dir, \
            os.path.basename(rel_new))
        traj_obj.output_dir = new_dir

    dh.saveTrajectoryResults = saveTrajectoryResults
    dh.addTrajectory = lambda traj_obj, verbose=False: _addTrajRow(dh, 'TR_NEW', jdt + 1e-6, status=1, \
        phase_1_only=1, rel_path=rel_new, obs_ids=obs_ids)
    dh.publishPhase1Input = lambda *args, **kwargs: None

    # Only the new observation is matched, as when a legacy solution is extended
    matched = [(types.SimpleNamespace(obs_id='p3'), types.SimpleNamespace(id='p3', station_code='US0001'))]

    # Recording the paired observations fails after its retries
    dh.observations_db.addPairedObservations = lambda *args, **kwargs: False

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.last_solve_deferred = False
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE1, matched_obs=matched, orig_traj=orig_tr) \
        is False
    assert tc.last_solve_deferred is True

    # The old solution is kept and nothing new is saved
    assert dh.trajectory_db.getTrajStatus('TR_OLD') == 1
    assert os.path.isfile(os.path.join(dh.output_dir, rel_old))
    assert dh.trajectory_db.getTrajStatus('TR_NEW') is None
    assert not os.path.isdir(new_dir)

    # Once the pairing works again, the extension replaces the old solution
    del dh.observations_db.addPairedObservations
    tc.last_solve_deferred = False
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE1, matched_obs=matched, orig_traj=orig_tr) \
        is True
    assert dh.trajectory_db.getTrajStatus('TR_NEW') == 1
    assert dh.trajectory_db.getTrajStatus('TR_OLD') != 1
    assert not os.path.isfile(os.path.join(dh.output_dir, rel_old))
    assert dh.observations_db.checkObsPaired('p3')

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testUnreadableRemovedNodeIsKeptUnavailable(tmp_path, monkeypatch):
    """ A node removed from the configuration whose folder cannot be listed does not stop the parent from
        starting. It is kept as unavailable and remembered, and drained once its folder can be read again.
    """

    from wmpl.Utils.remoteDataHandling import KNOWN_NODES_FILE

    base = str(tmp_path)
    db_dir = os.path.join(base, 'parent_db')
    os.makedirs(db_dir)
    cfg = os.path.join(db_dir, 'wmpl_remote.cfg')
    with open(cfg, 'w') as f:
        f.write('[mode]\nmode = parent\n[children]\n')

    # The removed node still has an uploaded database waiting in its folder
    gone_dir = os.path.join(base, 'gone')
    os.makedirs(os.path.join(gone_dir, 'files'))
    open(os.path.join(gone_dir, 'files', 'upload.db'), 'w').close()
    with open(os.path.join(db_dir, KNOWN_NODES_FILE), 'w') as f:
        json.dump({'gone': {'dirpath': gone_dir, 'mode': 1}}, f)

    # Listing the folder of the removed node fails
    real_listdir = os.listdir

    def listdir(path):
        if str(path).startswith(gone_dir):
            raise PermissionError(13, 'Permission denied', path)
        return real_listdir(path)

    monkeypatch.setattr(rdh_mod.os, 'listdir', listdir)
    rh = RemoteDataHandler(cfg)
    assert rh.unavailable_nodes == {'gone': gone_dir}
    assert 'gone' not in [node.nodename for node in rh.drain_nodes]
    with open(os.path.join(db_dir, KNOWN_NODES_FILE)) as f:
        assert 'gone' in json.load(f)

    # Checking the folder of the removed node fails too, which os.path.isdir would report as no folder
    monkeypatch.setattr(rdh_mod.os, 'listdir', real_listdir)
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if str(path).startswith(gone_dir):
            raise PermissionError(13, 'Permission denied', path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', stat)
    rh = RemoteDataHandler(cfg)
    assert rh.unavailable_nodes == {'gone': gone_dir}
    with open(os.path.join(db_dir, KNOWN_NODES_FILE)) as f:
        assert 'gone' in json.load(f)

    # Once the folder can be read, the node is drained
    monkeypatch.setattr(os, 'stat', real_stat)
    rh = RemoteDataHandler(cfg)
    assert 'gone' in [node.nodename for node in rh.drain_nodes]



def testUncheckableMonteCarloUploadIsStillPending(tmp_path, monkeypatch):
    """ A Monte Carlo upload folder which cannot be checked counts as still waiting to be installed, so its
        receipt is not installed before the result is imported.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [])
    remote_trajdir = os.path.join(base, 'node', 'files', 'trajectories')
    upload_dir = os.path.join(remote_trajdir, '20261203_050000.000_CA_US')
    os.makedirs(upload_dir)

    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if str(path).startswith(upload_dir):
            raise PermissionError(13, 'Permission denied', path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', stat)
    assert dh._hasPendingTrajUpload(remote_trajdir, 'TR_MC') is True

    # A folder which can be checked and holds no upload of the trajectory is not pending
    monkeypatch.setattr(os, 'stat', real_stat)
    assert dh._hasPendingTrajUpload(remote_trajdir, 'TR_MC') is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testConcurrentFirstUseSchemaInitialization(tmp_path):
    """ Multiple concurrent stages opening fresh SQLite databases simultaneously must
        all initialize cleanly without raising OperationalError.
    """

    import threading

    base = str(tmp_path)
    n_threads = 6
    barrier = threading.Barrier(n_threads)
    errors = []

    def _openAll():
        try:
            barrier.wait()
            tdb = TrajectoryDatabase(base)
            odb = ObservationsDatabase(base)
            cdb = CandidateDatabase(base, keep=0)
            tdb.closeTrajDatabase()
            odb.closeObsDatabase()
            cdb.closeCandDatabase()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_openAll) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []



def testResolveRemoteCfgPathAndOverride(tmp_path):
    """ Verify wmpl_remote.cfg lookup order: explicit --remotecfg (file or dir), data dir, then db_dir. """

    from wmpl.Trajectory.CorrelateRMS import resolveRemoteCfgPath

    data_dir = os.path.join(str(tmp_path), 'data')
    db_dir = os.path.join(str(tmp_path), 'db')
    custom_dir = os.path.join(str(tmp_path), 'custom')
    os.makedirs(data_dir)
    os.makedirs(db_dir)
    os.makedirs(custom_dir)

    db_cfg = os.path.join(db_dir, 'wmpl_remote.cfg')
    data_cfg = os.path.join(data_dir, 'wmpl_remote.cfg')
    custom_file = os.path.join(custom_dir, 'my_remote.cfg')
    custom_dir_cfg = os.path.join(custom_dir, 'wmpl_remote.cfg')

    # Fallback to db_dir when data_dir has no config
    open(db_cfg, 'w').close()
    assert resolveRemoteCfgPath(data_dir, db_dir=db_dir) == db_cfg

    # Data source directory takes precedence over db_dir
    open(data_cfg, 'w').close()
    assert resolveRemoteCfgPath(data_dir, db_dir=db_dir) == data_cfg

    # Explicit --remotecfg file or directory overrides both
    open(custom_file, 'w').close()
    assert resolveRemoteCfgPath(data_dir, db_dir=db_dir, remote_cfg=custom_file) == custom_file
    assert resolveRemoteCfgPath(data_dir, db_dir=db_dir, remote_cfg=custom_dir) == custom_dir_cfg



def testChildRemovedRowsDoNotRemoveParentRows(tmp_path):
    """ Rows a child marked removed after a partial upload do not remove or block the parent's rows. """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461004.5
    rel = os.path.join('trajectories', '2026', '202612', '20261204', '20261204_000000.000_CA', \
        '20261204_000000_trajectory.pickle')

    def _childDb(name, traj_id, status, jdt_ref=jdt, obs_ids=('o1', 'o2')):
        cdb = TrajectoryDatabase(base, db_name=name)
        cdb.dbhandle.execute( \
            'insert into trajectories (jdt_ref, traj_id, traj_file_path, obs_ids, ign_obs_ids, ' \
            'phase_1_only, status) values (?, ?, ?, ?, ?, ?, ?)', \
            (jdt_ref, traj_id, rel, json.dumps(list(obs_ids)), json.dumps([]), 1, status))
        cdb.dbhandle.commit()
        cdb.closeTrajDatabase()
        return os.path.join(base, name)

    # A removed row from a later snapshot leaves the imported active row in place
    _addTrajRow(dh, 'TR_KEEP', jdt, status=1, rel_path=rel, obs_ids=['o1', 'o2'])
    assert dh.trajectory_db.mergeTrajDatabase(_childDb('removed1.db', 'TR_KEEP', 0)) is True
    assert dh.trajectory_db.getTrajStatus('TR_KEEP') == 1
    assert 'TR_KEEP' not in dh.trajectory_db.rejected_traj_ids

    # A removed row merged before the active snapshot of the same trajectory does not block it
    jdt_late = jdt + 0.1
    obs_late = ('o3', 'o4')
    assert dh.trajectory_db.mergeTrajDatabase(_childDb('removed2.db', 'TR_LATE', 0, jdt_ref=jdt_late, \
        obs_ids=obs_late)) is True
    row = dh.trajectory_db.dbhandle.execute( \
        "select status from trajectories where traj_id='TR_LATE'").fetchone()
    assert row is None
    assert dh.trajectory_db.mergeTrajDatabase(_childDb('active2.db', 'TR_LATE', 1, jdt_ref=jdt_late, \
        obs_ids=obs_late)) is True
    assert dh.trajectory_db.getTrajStatus('TR_LATE') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testIdleChildReceivesLastQueuedItem(tmp_path):
    """ An idle Monte Carlo child receives the input when only one is queued on the parent. """

    base = str(tmp_path)
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home2, 200, 2)])

    name = '20261205_000000.000_CA_trajectory.pickle'
    _addTrajRow(dh, 'TR_LAST', 2461005.5)
    savePickle(_fakeTraj('TR_LAST', name[:-len('_trajectory.pickle')]), dh.phase1_dir, name)

    dh.checkAndRedistribCands()

    node_q = os.path.join(home2, 'files', 'phase1')
    _, tok_last = dh.trajectory_db.getClaimToken('TR_LAST')
    assert os.path.isfile(os.path.join(node_q, makeDispatchedPhase1Name(name, 'TR_LAST', token=tok_last)))
    assert not os.path.isfile(os.path.join(dh.phase1_dir, name))
    assert dh.trajectory_db.getTrajStatus('TR_LAST') == 2

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testChildModeRefusedForLocalStages(tmp_path, monkeypatch):
    """ A child configuration is ignored by the candidate and combined stages, which keep their results. """

    base = str(tmp_path)
    data_dir = os.path.join(base, 'data')
    db_dir = os.path.join(base, 'db')
    os.makedirs(data_dir)
    os.makedirs(db_dir)
    key = os.path.join(base, 'key')
    open(key, 'w').close()
    with open(os.path.join(data_dir, 'wmpl_remote.cfg'), 'w') as f:
        f.write('[mode]\nmode = child\n[sftp]\nhost = parent\nuser = node1\nkey = {}\n'.format(key))

    monkeypatch.setattr(RMSDataHandle, 'getRemoteData', lambda self, verbose=False: False)

    def _initialise(mcmode):
        dh = RMSDataHandle.__new__(RMSDataHandle)
        dh.dir_path = data_dir
        dh.db_dir = db_dir
        dh.remote_cfg_path = None
        dh.mc_mode = mcmode
        dh.clear_flags = False
        dh.initialiseRemoteDataHandling()
        return dh.remote_data_handler

    # The local stages refuse the child configuration
    for mcmode in [MCMODE_CANDS, MCMODE_CANDS | MCMODE_PHASE1, MCMODE_CANDS | MCMODE_PHASE1 | MCMODE_PHASE2]:
        assert _initialise(mcmode) is None

    # The simple and Monte Carlo stages run as children
    for mcmode in [MCMODE_PHASE1, MCMODE_PHASE2]:
        rh = _initialise(mcmode)
        assert (rh is not None) and (rh.mode == 'child')



def testDiscardedLateSubsetUploadRetiresPendingRow(tmp_path):
    """ A late child upload of a subset solution, discarded because a superset is installed, does not leave
        its pending row holding the observations.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt1, jdt2 = 2461385.5400555558, 2461385.5400455558
    ln1, ln2 = '20261211_005740.800_CA', '20261211_005739.936_CA'
    rel1 = os.path.join('trajectories', '2026', '202612', '20261211', ln1, \
        '20261211_005740_trajectory.pickle')
    rel2 = os.path.join('trajectories', '2026', '202612', '20261211', ln2, \
        '20261211_005739_trajectory.pickle')
    obs1 = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    obs2 = obs1 + ['CA0003_20261211-005740.800000_0001']

    # Superset solution already installed on the parent
    savePickle(_fakeTraj('T2', ln2, jdt_ref=jdt2, obs_ids=obs2), \
        os.path.join(dh.output_dir, os.path.dirname(rel2)), os.path.basename(rel2))
    _addTrajRow(dh, 'T2', jdt2, status=1, rel_path=rel2, obs_ids=obs2)

    # Late child upload of the subset solution, with its database, folder and phase1 input
    cdir = os.path.join(base, 'c')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', (jdt1, 'T1', rel1, 1, json.dumps(obs1), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-x.db'))
    t1 = _fakeTraj('T1', ln1, jdt_ref=jdt1, obs_ids=obs1)
    tdir = os.path.join(home1, 'files', 'trajectories', ln1)
    savePickle(t1, tdir, os.path.basename(rel1))
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(t1, os.path.join(home1, 'files', 'phase1'), ln1 + '_trajectory.pickle')

    dh.moveUploadedData()

    # The subset is discarded and its row retired, so only the superset holds the observations
    assert dh.trajectory_db.getTrajStatus('T1') == 0
    assert not os.path.isfile(os.path.join(dh.output_dir, rel1))
    assert os.listdir(os.path.join(home1, 'files', 'trajectories')) == []
    dh.trajectory_db.removeTrajectoryById('T2')
    assert len(dh.trajectory_db.obsUsedByActive(obs1)) == 0

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testQuarantinedUploadRetiresPendingRow(tmp_path):
    """ A child upload whose trajectory and phase1 pickles both cannot be loaded does not leave its pending
        row holding the observations, while a row with a usable payload left or a phase1 input already queued
        by another importer is kept.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt1, jdt2, jdt3 = 2461385.5400555558, 2461385.5410555558, 2461385.5420555558
    ln1, ln2, ln3 = '20261211_005740.800_CA', '20261211_005907.200_CA', '20261211_010033.600_CA'
    rel1 = os.path.join('trajectories', '2026', '202612', '20261211', ln1, \
        '20261211_005740_trajectory.pickle')
    rel2 = os.path.join('trajectories', '2026', '202612', '20261211', ln2, \
        '20261211_005907_trajectory.pickle')
    rel3 = os.path.join('trajectories', '2026', '202612', '20261211', ln3, \
        '20261211_010033_trajectory.pickle')
    obs1 = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    obs2 = ['CA0001_20261211-005907.200000_0001', 'CA0002_20261211-005907.200000_0001']
    obs3 = ['CA0001_20261211-010033.600000_0001', 'CA0002_20261211-010033.600000_0001']

    # Child database snapshot with all solutions
    cdir = os.path.join(base, 'c')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    for jdt, tid, rel, obs in [(jdt1, 'T1', rel1, obs1), (jdt2, 'T2', rel2, obs2), (jdt3, 'T3', rel3, obs3)]:
        cdb.dbhandle.execute( \
            'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
            'ign_obs_ids, status) values (?,?,?,?,?,?,?)', (jdt, tid, rel, 1, json.dumps(obs), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-x.db'))

    # Both payloads of T1 are unreadable, T2 and T3 have an unreadable folder but a usable phase1 input
    for ln, rel in [(ln1, rel1), (ln2, rel2), (ln3, rel3)]:
        tdir = os.path.join(home1, 'files', 'trajectories', ln)
        os.makedirs(tdir)
        with open(os.path.join(tdir, os.path.basename(rel)), 'wb') as f:
            f.write(b'not a pickle')
        open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    with open(os.path.join(home1, 'files', 'phase1', ln1 + '_trajectory.pickle'), 'wb') as f:
        f.write(b'not a pickle')
    savePickle(_fakeTraj('T2', ln2, jdt_ref=jdt2, obs_ids=obs2), os.path.join(home1, 'files', 'phase1'), \
        ln2 + '_trajectory.pickle')

    # Another importer queues the phase1 input of T3 after the database is merged and before the
    #   trajectory folders are imported
    recover_stale = dh._recoverStaleImports

    def _recoverAndQueue(parent_dir, *args, **kwargs):
        if os.path.basename(parent_dir) == 'trajectories':
            savePickle(_fakeTraj('T3', ln3, jdt_ref=jdt3, obs_ids=obs3), dh.phase1_dir, \
                ln3 + '_trajectory.pickle')
        return recover_stale(parent_dir, *args, **kwargs)

    dh._recoverStaleImports = _recoverAndQueue

    # The observations of all solutions were paired by the child
    dh.observations_db.addPairedObservations(obs1 + obs2 + obs3, [jdt1]*2 + [jdt2]*2 + [jdt3]*2)

    dh.moveUploadedData()

    # T1 is retired and its observations are free to pair again
    assert dh.trajectory_db.getTrajStatus('T1') == 0
    assert not any(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs1)

    # T2 is kept, as its Monte Carlo input was queued
    assert dh.trajectory_db.getTrajStatus('T2') == 1
    assert os.listdir(dh.phase1_dir) != ['processed']
    assert all(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs2)

    # T3 is activated, as its phase1 input is queued
    assert dh.trajectory_db.getTrajStatus('T3') == 1
    assert all(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs3)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testReplacementInOldFolderIsNotActivatedByTheOldFile(tmp_path):
    """ A child replacement A/B/C which reuses the folder of the installed solution A/B is not activated or
        kept by the old file and the old queued phase1 input when both of its uploads are unreadable, so it
        is retired and C is free to pair again.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    obs_ab = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    obs_abc = obs_ab + ['CA0003_20261211-005740.800000_0001']

    # The older solution A/B is installed in the folder and its phase1 input is queued
    savePickle(_fakeTraj('T_AB', ln, jdt_ref=jdt, obs_ids=obs_ab), \
        os.path.join(dh.output_dir, os.path.dirname(rel)), os.path.basename(rel))
    savePickle(_fakeTraj('T_AB', ln, jdt_ref=jdt, obs_ids=obs_ab), dh.phase1_dir, ln + '_trajectory.pickle')

    # Child snapshot with the replacement A/B/C in the same folder
    cdir = os.path.join(base, 'c')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute('insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, ' \
        'obs_ids, ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (jdt, 'T_ABC', rel, 1, json.dumps(obs_abc), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-x.db'))

    # Both uploads of A/B/C are unreadable
    tdir = os.path.join(home1, 'files', 'trajectories', ln)
    os.makedirs(tdir)
    with open(os.path.join(tdir, os.path.basename(rel)), 'wb') as f:
        f.write(b'not a pickle')
    open(os.path.join(tdir, UPLOAD_COMPLETE_MARKER), 'w').close()
    with open(os.path.join(home1, 'files', 'phase1', ln + '_trajectory.pickle'), 'wb') as f:
        f.write(b'not a pickle')
    dh.observations_db.addPairedObservations(obs_abc, [jdt]*3)

    dh.moveUploadedData()

    assert dh.trajectory_db.getTrajStatus('T_ABC') == 0
    assert not dh.observations_db.checkObsPaired(obs_abc[2])

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testUploadsAreImportedByOneProcessAtATime(tmp_path):
    """ An import pass is skipped while another process holds the import lock, and the uploads are imported
        by the next pass once the lock is released.
    """

    from wmpl.Utils.OSTools import lockFile, unlockFile

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    _addTrajRow(dh, 'T1', 2461385.5400555558, status=2, rel_path=rel, claim_owner='importing')
    savePickle(_fakeTraj('T1', ln), dh.phase1_dir, ln + '_trajectory.pickle')

    # Another process holds the lock
    locked, lock_file = lockFile(os.path.join(dh.db_dir, '.import.lock'))
    assert locked
    assert dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('T1') == 2

    # The next pass imports once the lock is released
    unlockFile(lock_file)
    assert dh.moveUploadedData()
    assert dh.trajectory_db.getTrajStatus('T1') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testPendingImportIsKeptWhileAnUploadIsInFlight(tmp_path):
    """ A pending imported row is not retired while another node is still uploading a payload of the same
        trajectory under its temporary transfer name.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node1', home1, 200, 1), ('node2', home2, 200, 1)])

    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    _addTrajRow(dh, 'T1', 2461385.5400555558, status=2, rel_path=rel, claim_owner='importing')

    # The second node is uploading a copy of the payload, which is not yet renamed to its final name
    phase1_dir = os.path.join(home2, 'files', 'phase1')
    os.makedirs(phase1_dir, exist_ok=True)
    open(os.path.join(phase1_dir, ln + '_trajectory.pickle.filepart'), 'w').close()

    assert dh._scanAndRetireImport(os.path.join(home1, 'files'), ln) is True
    assert dh.trajectory_db.getTrajStatus('T1') == 2

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testDiskScanHoldsTheImportLock(tmp_path):
    """ The database is matched to the disk while holding the lock which keeps an import of another process
        from installing a solution in between.
    """

    from wmpl.Utils.OSTools import lockFile, unlockFile

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    # Record whether another process could take the import lock during the scan
    lock_free = []

    def _scan(dt_range=None, verbose=False):
        locked, lock_file = lockFile(os.path.join(dh.db_dir, '.import.lock'))
        lock_free.append(locked)
        unlockFile(lock_file)

    dh._updateTrajectoryDatabase = _scan
    dh.updateTrajectoryDatabase(dt_range=(datetime.datetime(2026, 12, 1), datetime.datetime(2026, 12, 2)))

    assert lock_free == [False]

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testDiskScanDoesNotRetireAClaimedRow(tmp_path):
    """ A row without files on disk which the Monte Carlo dispatch claims while the disk scan runs is not
        retired by the scan, and its observations stay paired.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    obs = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    _addTrajRow(dh, 'T1', jdt, status=1, rel_path=rel, obs_ids=obs)
    dh.observations_db.addPairedObservations(obs, [jdt]*2)

    # The dispatch claims the row and moves its input to a node after the scan read it
    get_basics = dh.trajectory_db.getTrajBasics

    def _getAndClaim(*args, **kwargs):
        rows = get_basics(*args, **kwargs)
        dh.trajectory_db.markBeingProcessed('T1')
        return rows

    dh.trajectory_db.getTrajBasics = _getAndClaim
    dh.updateTrajectoryDatabase(dt_range=(datetime.datetime(2026, 12, 10, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc)))

    assert dh.trajectory_db.getTrajStatus('T1') == 2
    assert all(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testPhase1UploadIsRetriedAfterCopyFailure(tmp_path, monkeypatch):
    """ An uploaded phase1 input which cannot be copied into the queue is kept under its upload name and is
        imported on the next pass.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    obs = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']

    # Child database snapshot and the phase1 input of the solution
    cdir = os.path.join(base, 'c')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute('insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, ' \
        'obs_ids, ign_obs_ids, status) values (?,?,?,?,?,?,?)', (jdt, 'T1', rel, 1, json.dumps(obs), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-x.db'))
    node_ph1_dir = os.path.join(home1, 'files', 'phase1')
    savePickle(_fakeTraj('T1', ln, jdt_ref=jdt, obs_ids=obs), node_ph1_dir, ln + '_trajectory.pickle')

    # The copy into the queue fails on the first pass
    copy_ok = crms.safeCopyOrMove
    monkeypatch.setattr(crms, 'safeCopyOrMove', lambda *args, **kwargs: False)
    dh.moveUploadedData()

    assert os.path.isfile(os.path.join(node_ph1_dir, ln + '_trajectory.pickle'))
    assert dh.trajectory_db.getTrajStatus('T1') == 2

    # The upload is imported once the copy works again
    monkeypatch.setattr(crms, 'safeCopyOrMove', copy_ok)
    dh.moveUploadedData()

    assert os.path.isfile(os.path.join(dh.phase1_dir, ln + '_trajectory.pickle'))
    assert dh.trajectory_db.getTrajStatus('T1') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testAbandonedImportClaimOfThisProcessIsRecovered(tmp_path, monkeypatch):
    """ An upload whose import claim this process could not give back after a failed copy is imported by a
        later pass of the same process once the claim is stale.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    obs = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']

    # Child database snapshot and the phase1 input of the solution
    cdir = os.path.join(base, 'c')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute('insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, ' \
        'obs_ids, ign_obs_ids, status) values (?,?,?,?,?,?,?)', (jdt, 'T1', rel, 1, json.dumps(obs), '[]', 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-x.db'))
    node_ph1_dir = os.path.join(home1, 'files', 'phase1')
    upload_path = os.path.join(node_ph1_dir, ln + '_trajectory.pickle')
    savePickle(_fakeTraj('T1', ln, jdt_ref=jdt, obs_ids=obs), node_ph1_dir, ln + '_trajectory.pickle')

    # Both the copy into the queue and giving the claimed upload back fail on the first pass
    copy_ok = crms.safeCopyOrMove
    rename_ok = os.rename

    def _failedGiveBack(src, dst):
        if (os.path.normpath(dst) == os.path.normpath(upload_path)) and ('.importing_' in src):
            raise OSError("rename failed")
        return rename_ok(src, dst)

    monkeypatch.setattr(crms, 'safeCopyOrMove', lambda *args, **kwargs: False)
    monkeypatch.setattr(crms.os, 'rename', _failedGiveBack)
    dh.moveUploadedData()
    monkeypatch.setattr(crms.os, 'rename', rename_ok)
    monkeypatch.setattr(crms, 'safeCopyOrMove', copy_ok)

    claims = [x for x in os.listdir(node_ph1_dir) if '.importing_' in x]
    assert len(claims) == 1
    assert not os.path.exists(upload_path)
    assert dh.trajectory_db.getTrajStatus('T1') == 2

    # A pass soon after leaves the claim alone, as it might still be in use
    dh.moveUploadedData()

    assert os.listdir(node_ph1_dir).count(claims[0]) == 1

    # Two hours later the abandoned claim of this process is recovered and the upload imported
    old_claim = '{:s}.importing_{:d}_{:d}_abcdef01'.format(ln + '_trajectory.pickle', os.getpid(), \
        int(time.time()) - 7200)
    os.rename(os.path.join(node_ph1_dir, claims[0]), os.path.join(node_ph1_dir, old_claim))
    dh.moveUploadedData()

    assert [x for x in os.listdir(node_ph1_dir) if '.importing_' in x] == []
    assert os.path.isfile(os.path.join(dh.phase1_dir, ln + '_trajectory.pickle'))
    assert dh.trajectory_db.getTrajStatus('T1') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testInstalledImportIsActivated(tmp_path):
    """ A pending imported row whose phase1 input was queued by an importer which stopped before activating
        it is activated by the next import pass, while a row whose folder holds another solution is not.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    _addTrajRow(dh, 'T1', 2461385.5400555558, status=2, rel_path=rel, claim_owner='importing')
    _addTrajRow(dh, 'T2', 2461385.5410555558, status=2, rel_path=rel.replace(ln, ln + '_2'), \
        claim_owner='importing')

    _addTrajRow(dh, 'T3', 2461385.5420555558, status=2, rel_path=rel.replace(ln, ln + '_3'), \
        claim_owner='importing')

    # The phase1 input of T1 is queued, and the folder of T3 holds an older solution of another trajectory
    savePickle(_fakeTraj('T1', ln), dh.phase1_dir, ln + '_trajectory.pickle')
    savePickle(_fakeTraj('T0', ln + '_3'), os.path.join(dh.output_dir, os.path.dirname(rel.replace(ln, \
        ln + '_3'))), os.path.basename(rel))

    dh.moveUploadedData()

    assert dh.trajectory_db.getTrajStatus('T1') == 1
    assert dh.trajectory_db.getTrajStatus('T2') == 2
    assert dh.trajectory_db.getTrajStatus('T3') == 2

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testMonteCarloLoaderDoesNotRetireAReplacedInput(tmp_path, monkeypatch):
    """ When the simple stage publishes a superset under the same phase1 name while the Monte Carlo stage
        loads the old input, the loader must not move the new input to processed/.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    # Let the lightweight test trajectories pass the type check of the loader
    monkeypatch.setattr(crms, 'Trajectory', types.SimpleNamespace)

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE2)

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    pick = ln + '_trajectory.pickle'
    obs_old = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    obs_new = obs_old + ['CA0003_20261211-005740.800000_0001']

    # The queued A/B solution and its active row
    _addTrajRow(dh, 'T_AB', jdt, obs_ids=obs_old)
    savePickle(_fakeTraj('T_AB', ln, jdt_ref=jdt, obs_ids=obs_old), dh.phase1_dir, pick)

    # The simple stage replaces A/B with A/B/C under the same name after the loader read the input
    claim = dh.trajectory_db.markBeingProcessed

    def publishBeforeClaim(traj_id, **kwargs):
        if traj_id == 'T_AB':
            dh.trajectory_db.dbhandle.execute('update trajectories set traj_id=?, obs_ids=? where traj_id=?', \
                ('T_ABC', json.dumps(obs_new), 'T_AB'))
            dh.trajectory_db.dbhandle.commit()
            savePickle(_fakeTraj('T_ABC', ln, jdt_ref=jdt, obs_ids=obs_new), dh.phase1_dir, pick)
        return claim(traj_id, **kwargs)

    monkeypatch.setattr(dh.trajectory_db, 'markBeingProcessed', publishBeforeClaim)
    monkeypatch.setattr(dh, 'generateTrajOutputDirectoryPath', \
        lambda traj, make_dirs=False: os.path.join(dh.output_dir, 'trajectories', ln))
    dh.loadPhase1Trajectories()

    # The A/B/C input stays queued and is loaded on the next pass
    assert os.path.isfile(os.path.join(dh.phase1_dir, pick))
    assert not os.path.isfile(os.path.join(dh.phase1_dir, 'processed', pick))
    monkeypatch.setattr(dh.trajectory_db, 'markBeingProcessed', claim)
    dh.loadPhase1Trajectories()
    assert [traj.traj_id for traj in dh.phase1Trajectories] == ['T_ABC']

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testMonteCarloCompletionDoesNotRetireAReplacedInput(tmp_path, monkeypatch):
    """ A superset published under the same phase1 name while a finished Monte Carlo run retires its input
        waits for the retirement, so the new input stays queued.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE2)

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    pick = ln + '_trajectory.pickle'
    obs_old = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    obs_new = obs_old + ['CA0003_20261211-005740.800000_0001']

    # The A/B solution finished its Monte Carlo run
    _addTrajRow(dh, 'T_AB', jdt, status=2, obs_ids=obs_old)
    traj_ab = _fakeTraj('T_AB', ln, jdt_ref=jdt, obs_ids=obs_old)
    traj_ab.phase1_input_name = pick
    savePickle(traj_ab, dh.phase1_dir, pick)

    # The simple stage publishes A/B/C under the same name, taking the publication lock as it does
    def publish():
        _, lock_file = dh.lockPublication()
        try:
            savePickle(_fakeTraj('T_ABC', ln, jdt_ref=jdt, obs_ids=obs_new), dh.phase1_dir, pick)
        finally:
            dh.unlockPublication(lock_file)

    # Start the publication right after the completion checked the input
    publisher = threading.Thread(target=publish)
    load_orig = crms.loadPickle

    def loadThenPublish(*args, **kwargs):
        obj = load_orig(*args, **kwargs)
        if not publisher.is_alive() and (publisher.ident is None):
            publisher.start()
            publisher.join(timeout=1.0)
        return obj

    monkeypatch.setattr(crms, 'loadPickle', loadThenPublish)
    dh.markTrajAsProcessed(traj_ab)
    publisher.join()

    # The A/B input is retired and the A/B/C input stays queued
    assert load_orig(dh.phase1_dir, pick).traj_id == 'T_ABC'
    assert load_orig(os.path.join(dh.phase1_dir, 'processed'), pick).traj_id == 'T_AB'

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testMissingRowRecoveryDoesNotEvictAPublishedSuperset(tmp_path, monkeypatch):
    """ A queued input whose row is missing is re-inserted by the Monte Carlo loader. A superset published
        at the same reference time during the recovery must not be replaced by the re-inserted row.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    # Let the lightweight test trajectories pass the type check of the loader
    monkeypatch.setattr(crms, 'Trajectory', types.SimpleNamespace)

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE2)

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    pick = ln + '_trajectory.pickle'
    obs_old = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    obs_new = obs_old + ['CA0003_20261211-005740.800000_0001']

    # The queued A/B input has no database row
    savePickle(_fakeTraj('T_AB', ln, jdt_ref=jdt, obs_ids=obs_old), dh.phase1_dir, pick)

    # The simple stage publishes A/B/C at the same reference time, taking the publication lock as it does
    def publish():
        _, lock_file = dh.lockPublication()
        try:
            con = sqlite3.connect(os.path.join(dh.db_dir, 'trajectories.db'))
            con.execute('insert or replace into trajectories (jdt_ref, traj_id, traj_file_path, ' \
                'phase_1_only, obs_ids, ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
                (jdt, 'T_ABC', "", 1, json.dumps(obs_new), '[]', 1))
            con.commit()
            con.close()
        finally:
            dh.unlockPublication(lock_file)

    # Start the publication when the loader re-inserts the A/B row, which replaces a row at the same
    #   reference time
    publisher = threading.Thread(target=publish)

    def publishThenInsert(traj, failed_jdt_ref=None, verbose=False):
        publisher.start()
        publisher.join(timeout=1.0)
        dh.trajectory_db.dbhandle.execute('insert or replace into trajectories (jdt_ref, traj_id, ' \
            'traj_file_path, phase_1_only, obs_ids, ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
            (traj.jdt_ref, traj.traj_id, "", 1, json.dumps(traj.obs_ids), '[]', 1))
        dh.trajectory_db.dbhandle.commit()

    monkeypatch.setattr(dh, 'addTrajectory', publishThenInsert)
    monkeypatch.setattr(dh, 'generateTrajOutputDirectoryPath', \
        lambda traj, make_dirs=False: os.path.join(dh.output_dir, 'trajectories', ln))
    dh.loadPhase1Trajectories()
    publisher.join()

    # The published A/B/C row is kept
    assert dh.trajectory_db.getTrajStatus('T_ABC') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testProcessedDataIsPurgedOnceADay(tmp_path, monkeypatch):
    """ The processed data written before the cutoff are purged once a day. The file time is read only for
        files whose name is older than the cutoff, and a recently written file of an old meteor is kept.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    monkeypatch.setattr(crms, 'last_purge_times', {})

    dh = RMSDataHandle.__new__(RMSDataHandle)
    proc_dir = str(tmp_path)

    # Old and recent files named by their time, a recently written receipt of an old meteor, and an old
    #   file with another name
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    old_name = (now_dt - datetime.timedelta(days=20)).strftime('%Y%m%d_%H%M%S') + '.123_CA_trajectory.pickle'
    receipt_name = (now_dt - datetime.timedelta(days=19)).strftime('%Y%m%d_%H%M%S') \
        + '.456_CA_trajectory.pickle'
    new_name = (now_dt - datetime.timedelta(days=2)).strftime('%Y%m%d_%H%M%S') + '.123_CA_trajectory.pickle'
    other_name = 'other_trajectory.pickle'
    for name in [old_name, receipt_name, new_name, other_name]:
        open(os.path.join(proc_dir, name), 'w').close()
    old_time = time.time() - 20*86400
    for name in [old_name, other_name]:
        os.utime(os.path.join(proc_dir, name), (old_time, old_time))

    # The file time of the recent file is not read
    stat_orig = os.stat
    stat_names = []

    def recordStat(path, *args, **kwargs):
        stat_names.append(os.path.basename(str(path)))
        return stat_orig(path, *args, **kwargs)

    monkeypatch.setattr(crms.os, 'stat', recordStat)
    assert dh.purgeProcessedData(proc_dir, days_back=14) == 2
    monkeypatch.setattr(crms.os, 'stat', stat_orig)

    assert sorted(stat_names) == sorted([old_name, receipt_name, other_name])
    assert sorted(os.listdir(proc_dir)) == sorted([new_name, receipt_name])

    # The folder is not purged again within the purge interval
    os.utime(os.path.join(proc_dir, receipt_name), (old_time, old_time))
    assert dh.purgeProcessedData(proc_dir, days_back=14) == 0
    assert os.path.isfile(os.path.join(proc_dir, receipt_name))

    # It is purged again after the interval
    crms.last_purge_times[proc_dir] -= crms.PURGE_INTERVAL
    assert dh.purgeProcessedData(proc_dir, days_back=14) == 1
    assert os.listdir(proc_dir) == [new_name]



def testPhase1ReceiptIsRetriedAfterCopyFailure(tmp_path, monkeypatch):
    """ A Monte Carlo receipt of a child which cannot be copied keeps its upload name and the claim, and is
        installed on the next pass.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, MCMODE_PHASE2)])

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    fil = ln + '_trajectory.pickle'
    obs = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']

    # The trajectory is claimed by the child, which uploaded its receipt
    _addTrajRow(dh, 'T1', jdt, status=2, obs_ids=obs, claim_owner='node1', claim_token='tok1')
    node_proc_dir = os.path.join(home1, 'files', 'phase1', 'processed')
    receipt = _fakeTraj('T1', ln, jdt_ref=jdt, obs_ids=obs)
    receipt.assignment_token = 'tok1'
    savePickle(receipt, node_proc_dir, fil)

    # The copy of the receipt fails on the first pass
    copy_ok = crms.safeCopyOrMove
    monkeypatch.setattr(crms, 'safeCopyOrMove', lambda *args, **kwargs: False)
    dh.moveUploadedData()

    assert os.listdir(node_proc_dir) == [fil]
    assert dh.trajectory_db.getTrajStatus('T1') == 2

    # The receipt is installed and the claim released once the copy works again
    monkeypatch.setattr(crms, 'safeCopyOrMove', copy_ok)
    dh.moveUploadedData()

    assert os.listdir(node_proc_dir) == []
    assert os.path.isfile(os.path.join(dh.phase1_dir, 'processed', fil + '-node1'))
    assert dh.trajectory_db.getTrajStatus('T1') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testInstalledReceiptReleasesAStrandedClaim(tmp_path):
    """ A claim left by an import which stopped after installing a child's receipt, before releasing the
        claim, is released in every parent mode, also when the trajectory folder is gone, unless the receipt
        is for an obsolete subset.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, MCMODE_PHASE2)], mcmode=MCMODE_CANDS)

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    obs = ['CA0001_20261211-005740.800000_0001', 'CA0002_20261211-005740.800000_0001']
    proc_dir = os.path.join(dh.phase1_dir, 'processed')

    # The trajectory is still claimed by the child, whose receipt is installed, and its folder is gone
    _addTrajRow(dh, 'T1', jdt, status=2, rel_path=rel, obs_ids=obs, claim_owner='node1')
    savePickle(_fakeTraj('T1', ln, jdt_ref=jdt, obs_ids=obs), proc_dir, \
        makeDispatchedPhase1Name(ln + '_trajectory.pickle', 'T1') + '-node1')

    # A receipt for a subset of the claimed observations does not release the claim
    _addTrajRow(dh, 'T2', jdt + 0.01, status=2, rel_path=rel, \
        obs_ids=obs + ['CA0003_20261211-005740.800000_0001'], claim_owner='node1')
    savePickle(_fakeTraj('T2', ln, jdt_ref=jdt + 0.01, obs_ids=obs), proc_dir, \
        makeDispatchedPhase1Name(ln + '_trajectory.pickle', 'T2') + '-node1')

    # The claims are released under the publication lock
    lock_orig = dh.lockPublication
    lock_calls = []

    def recordLock(wait=True):
        lock_calls.append(wait)
        return lock_orig(wait=wait)

    dh.lockPublication = recordLock
    dh.releaseClaimsOfInstalledReceipts()
    assert lock_calls == [True]

    assert dh.trajectory_db.getTrajStatus('T1') == 1
    assert dh.trajectory_db.getTrajStatus('T2') == 2

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def _makeSyncParent(base):
    """ Build a parent data handle with one trajectory row whose folder is on the disk, for the tests of
        matching the trajectory folders to the database.
    """

    dh = _makeParent(base, [])
    dh.mc_mode = MCMODE_CANDS
    dh.dt_range = (datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc))

    jdt = 2461385.5400555558
    ln = '20261211_005740.800_CA'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', ln, '20261211_005740_trajectory.pickle')
    _addTrajRow(dh, 'T1', jdt, rel_path=rel)
    savePickle(_fakeTraj('T1', ln, jdt_ref=jdt), os.path.join(dh.output_dir, os.path.dirname(rel)), \
        os.path.basename(rel))

    return dh, os.path.join(dh.output_dir, os.path.dirname(rel))



def testTrajectoryDaysAreMatchedToTheDiskOnceADay(tmp_path):
    """ A day folder of trajectories is matched to the database once and then skipped until
        DISK_SYNC_INTERVAL passes, after which its listing finds a folder deleted outside the correlator.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    dh, traj_dir = _makeSyncParent(str(tmp_path))
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)

    sync_times = dh.trajectory_db.getDiskSyncTimes(['20261211'])
    assert sync_times['20261211'][1] > 0

    # A folder deleted outside the correlator is not noticed within the interval
    shutil.rmtree(traj_dir)
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    assert dh.trajectory_db.getTrajStatus('T1') == 1

    # It is noticed by the listing once the interval passed
    dh.trajectory_db.dbhandle.execute('update disk_sync set listed_at=listed_at-?', (crms.DISK_SYNC_INTERVAL,))
    dh.trajectory_db.dbhandle.commit()
    assert dh.diskSyncModes(['20261211'])['20261211'] == 'listing'
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    assert dh.trajectory_db.getTrajStatus('T1') == 0

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testListedTrajectoryFoldersAreNotRead(tmp_path, monkeypatch):
    """ Matching a day by its listing does not read the files of the trajectory folders it lists, while
        the exact matching after DISK_SYNC_EXACT_INTERVAL does.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    dh, traj_dir = _makeSyncParent(str(tmp_path))
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)

    stat_orig = os.stat
    checked = []

    def recordStat(path, *args, **kwargs):
        checked.append(str(path))
        return stat_orig(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', recordStat)

    # By the listing
    dh.trajectory_db.dbhandle.execute('update disk_sync set listed_at=listed_at-?', (crms.DISK_SYNC_INTERVAL,))
    dh.trajectory_db.dbhandle.commit()
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    assert not any(os.path.normpath(traj_dir) in os.path.normpath(path) for path in checked)

    # Every file
    dh.trajectory_db.dbhandle.execute('update disk_sync set listed_at=0, exact_at=0')
    dh.trajectory_db.dbhandle.commit()
    assert dh.diskSyncModes(['20261211'])['20261211'] == 'exact'
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    assert any(os.path.normpath(traj_dir) in os.path.normpath(path) for path in checked)
    assert dh.trajectory_db.getTrajStatus('T1') == 1

    monkeypatch.setattr(os, 'stat', stat_orig)
    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testUnreachableTrajectoryFolderIsNotMatched(tmp_path):
    """ If the trajectory folder cannot be reached, e.g. on an unmounted network disk, no trajectory is
        removed and no day is recorded as matched.
    """

    dh, traj_dir = _makeSyncParent(str(tmp_path))
    shutil.rmtree(os.path.join(dh.output_dir, 'trajectories'))

    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)

    assert dh.trajectory_db.getTrajStatus('T1') == 1
    assert dh.trajectory_db.getDiskSyncTimes(['20261211']) == {}

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testMissingMonteCarloInputsAreSearchedAtMostEveryInterval(tmp_path, monkeypatch):
    """ The search for solutions missing from the Monte Carlo queue runs once per REQUEUE_INTERVAL, not on
        every database update.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    monkeypatch.setattr(crms, 'last_requeue_times', {})

    dh, _ = _makeSyncParent(str(tmp_path))
    dh.mc_mode = MCMODE_CANDS | MCMODE_PHASE1

    requeue_ranges = []
    monkeypatch.setattr(dh, 'requeueMissingPhase1Inputs', \
        lambda jdt_range, min_age_s=600: requeue_ranges.append(jdt_range))

    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    assert len(requeue_ranges) == 1

    crms.last_requeue_times[dh.phase1_dir] -= crms.REQUEUE_INTERVAL
    dh.updateTrajectoryDatabase(dt_range=dh.dt_range)
    assert len(requeue_ranges) == 2

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



@pytest.mark.skipif(os.name == 'nt', reason="On Windows a station is listed on every pass")
def testStationIsListedAgainOnlyWhenItChanges(tmp_path, monkeypatch):
    """ The night folders of a station are listed again only when the station directory changed, and a
        listing reaching less far back than requested is not reused.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    monkeypatch.setattr(crms, 'station_listings', {})

    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.dir_path = str(tmp_path)
    station_dir = os.path.join(dh.dir_path, 'CA0001')
    for night_name in ['CA0001_20261210_010000_000000_detected', 'CA0001_20261211_010000_000000_detected']:
        os.makedirs(os.path.join(station_dir, night_name))
    os.utime(station_dir, ns=(1000000000, 1000000000))

    listdir_orig = os.listdir
    listed = []

    def recordListdir(path):
        listed.append(path)
        return listdir_orig(path)

    monkeypatch.setattr(crms.os, 'listdir', recordListdir)
    min_dt = datetime.datetime(2026, 12, 10, 12, tzinfo=datetime.timezone.utc)

    # The second listing is reused
    nights = dh.listStationNights('CA0001', min_dt=min_dt)
    assert [night[0] for night in nights] == ['CA0001_20261211_010000_000000_detected']
    assert dh.listStationNights('CA0001', min_dt=min_dt) == nights
    assert len(listed) == 1

    # A new night changes the directory and is found
    os.makedirs(os.path.join(station_dir, 'CA0001_20261212_010000_000000_detected'))
    os.utime(station_dir, ns=(2000000000, 2000000000))
    assert len(dh.listStationNights('CA0001', min_dt=min_dt)) == 2
    assert len(listed) == 2

    # An earlier start lists the station again
    assert len(dh.listStationNights('CA0001', min_dt=min_dt - datetime.timedelta(days=1))) == 3
    assert len(listed) == 3

    monkeypatch.setattr(crms.os, 'listdir', listdir_orig)



def testANightCopiedWithTheOldDirectoryTimeIsFound(tmp_path, monkeypatch):
    """ A night copied into a station directory by a tool which sets the directory time back to the old
        one, as rsync does, is still found.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    monkeypatch.setattr(crms, 'station_listings', {})

    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.dir_path = str(tmp_path)
    station_dir = os.path.join(dh.dir_path, 'UK0006')
    os.makedirs(os.path.join(station_dir, 'UK0006_20261209_163452_027258_detected'))
    os.utime(station_dir, ns=(1000000000, 1000000000))
    min_dt = datetime.datetime(2026, 12, 9, tzinfo=datetime.timezone.utc)
    assert len(dh.listStationNights('UK0006', min_dt=min_dt)) == 1

    # Copy a new night and set the directory time back, as rsync does
    os.makedirs(os.path.join(station_dir, 'UK0006_20261210_163400_257994_detected'))
    os.utime(station_dir, ns=(1000000000, 1000000000))
    assert len(dh.listStationNights('UK0006', min_dt=min_dt)) == 2



def testRecalibratedPlateparsAreReadOncePerFolder(tmp_path, monkeypatch):
    """ The recalibrated platepars of a night folder are read once when its observations are loaded. """

    import wmpl.Trajectory.CorrelateRMS as crms

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'correlator')
    night_name = 'UK002F_20260712_210544_527636'

    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.dir_path = data_dir
    dh.observations_db = ObservationsDatabase(str(tmp_path))
    dh.verbose = False
    processing_list = [['UK002F', os.path.join('UK002F', night_name), \
        os.path.join(data_dir, 'UK002F', night_name), \
        datetime.datetime(2026, 7, 12, 21, 5, 44, tzinfo=datetime.timezone.utc)]]

    load_orig = json.load
    loads = []

    def recordLoad(f, *args, **kwargs):
        loads.append(getattr(f, 'name', None))
        return load_orig(f, *args, **kwargs)

    monkeypatch.setattr(crms.json, 'load', recordLoad)
    observations = dh.loadUnpairedObservations(processing_list, dt_range=( \
        datetime.datetime(2026, 7, 12, 12, tzinfo=datetime.timezone.utc), \
        datetime.datetime(2026, 7, 13, 12, tzinfo=datetime.timezone.utc)), verbose=False)
    monkeypatch.setattr(crms.json, 'load', load_orig)

    assert len(observations) > 0
    assert len([name for name in loads if 'platepars_all_recalibrated' in str(name)]) == 1

    dh.observations_db.closeObsDatabase()



def testSolutionAndReportGiveTheSolverVersion():
    """ A solved trajectory records the solver version and the WMPL commit, and the report gives both. """

    from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor

    traj, _, _ = observeStraightMeteor(noise=1e-6, calc_orbit=False)
    traj.run()

    assert traj.solver_version == SOLVER_VERSION
    assert traj.wmpl_commit

    report = traj.saveReport(None, None, verbose=False, save_results=False)
    assert "Solver version: {:d}".format(SOLVER_VERSION) in report
    assert "WMPL version commit: {:s}".format(traj.wmpl_commit) in report



def testParentSendsNoWorkToAChildWithAnOldVersion(tmp_path, monkeypatch):
    """ A child which reported an old solver version, or none, gets no work, and the work stays local. """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])

    for i, version in enumerate([None, MIN_REMOTE_SOLVER_VERSION - 1]):
        _reportVersion(home, version)
        name = '20261201_0{:d}0000.000_CA_trajectory.pickle'.format(i)
        _addTrajRow(dh, 'A{:d}'.format(i), 2461000.5 + i)
        dh.saveCandOrTraj(_fakeTraj('A{:d}'.format(i), name[:-18]), name, 'phase1')

        assert glob.glob(os.path.join(home, 'files', 'phase1', '*.pickle')) == []
        assert os.path.isfile(os.path.join(dh.phase1_dir, name))
        os.remove(os.path.join(dh.phase1_dir, name))

    # With the current version, the child gets the work
    _reportVersion(home, SOLVER_VERSION)
    name = '20261202_000000.000_CA_trajectory.pickle'
    _addTrajRow(dh, 'B', 2461002.5)
    dh.saveCandOrTraj(_fakeTraj('B', name[:-18]), name, 'phase1')
    assert len(glob.glob(os.path.join(home, 'files', 'phase1', '*.pickle'))) == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testParentRejectsTheResultsOfAnOutdatedChild(tmp_path, monkeypatch):
    """ The parent quarantines the solutions of a child whose version is too old, takes back its finished
        and pending inputs with their claims released, and leaves a notice for its operator.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])

    # Give the child two inputs, one of which it finished and one which it is still solving, with their
    #   solutions in the archive
    names = ['20261201_0{}0000.000_CA_trajectory.pickle'.format(i) for i in range(2)]
    for i, name in enumerate(names):
        rel = os.path.join('trajectories', '2026', '202612', '20261201', name[:-18], \
            '20261201_0{}0000_trajectory.pickle'.format(i))
        tdir = os.path.dirname(os.path.join(dh.output_dir, rel))
        os.makedirs(tdir, exist_ok=True)
        savePickle(_fakeTraj('T{}'.format(i), name[:-18], jdt_ref=2461000.5 + i), tdir, \
            os.path.basename(rel))
        _addTrajRow(dh, 'T{}'.format(i), 2461000.5 + i, rel_path=rel)
        dh.saveCandOrTraj(_fakeTraj('T{}'.format(i), name[:-18], jdt_ref=2461000.5 + i), name, 'phase1')
        assert dh.trajectory_db.getTrajStatus('T{}'.format(i)) == 2

    queued = sorted(glob.glob(os.path.join(home, 'files', 'phase1', '*.pickle')))
    assert len(queued) == 2
    shutil.move(queued[0], os.path.join(home, 'files', 'phase1', 'processed'))
    shutil.move(queued[1], os.path.join(home, 'files', 'phase1', 'inprogress'))

    # The child uploaded a solution
    upload_dir = os.path.join(home, 'files', 'trajectories', names[0][:-18])
    os.makedirs(upload_dir)
    savePickle(_fakeTraj('T0', names[0][:-18], jdt_ref=2461000.5, phase_1_only=False), upload_dir, names[0])
    open(os.path.join(upload_dir, UPLOAD_COMPLETE_MARKER), 'w').close()

    # The version of the child is too old
    _reportVersion(home, MIN_REMOTE_SOLVER_VERSION - 1)
    dh.moveUploadedData()
    dh.checkAndRedistribCands()

    # The solution is quarantined, not installed
    assert os.listdir(os.path.join(home, 'files', 'trajectories')) == []
    assert os.path.isdir(os.path.join(home, 'files', 'rejected', 'version', 'trajectories', names[0][:-18]))

    # The input in progress is back in the local queue with its claim released, and the Monte Carlo
    #   solution given as the receipt of the finished input is quarantined with its claim kept
    assert os.path.isfile(os.path.join(dh.phase1_dir, names[1]))
    assert dh.trajectory_db.getTrajStatus('T1') == 1
    assert glob.glob(os.path.join(home, 'files', 'phase1', '**', '*.pickle'), recursive=True) == []
    assert len(glob.glob(os.path.join(home, 'files', 'rejected', 'version', 'phase1', 'processed', \
        '*.pickle'))) == 1
    assert dh.trajectory_db.getTrajStatus('T0') == 2

    # The claim is recovered and the input queued again from the archive by the usual requeue
    dh.requeueMissingPhase1Inputs([2461000.4, 2461001.6], min_age_s=0)
    assert os.path.isfile(os.path.join(dh.phase1_dir, names[0]))
    assert loadPickle(dh.phase1_dir, names[0]).phase_1_only is True
    assert dh.trajectory_db.getTrajStatus('T0') == 1

    # The operator is told why, and the parent publishes the oldest accepted version
    notice = open(os.path.join(home, 'files', VERSION_NOTICE_FILE)).read()
    assert "Rejected due to version mismatch" in notice
    assert "older than the minimum" in notice
    assert "Please run the official WMPL code" in notice
    assert int(open(os.path.join(home, 'files', MIN_SOLVER_VERSION_FILE)).read().split()[0]) \
        == MIN_REMOTE_SOLVER_VERSION

    # Once the child is updated, the notice goes away
    _reportVersion(home, SOLVER_VERSION)
    dh.moveUploadedData()
    assert not os.path.isfile(os.path.join(home, 'files', VERSION_NOTICE_FILE))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testVersionReportIsReadWhileItIsBeingReplaced(tmp_path):
    """ The parent waits for a moment for the version report of a child whose new report is uploaded but not
        yet in place, as on servers which cannot replace a file in one step, and does not wait for a child
        which did not report.
    """

    files_dir = str(tmp_path)
    report_path = os.path.join(files_dir, SOLVER_VERSION_FILE)

    # No report and none being uploaded
    t_start = time.time()
    assert rdh_mod.readNodeReport(files_dir) is None
    assert time.time() - t_start < 0.5

    # The new report waits under its temporary name and is put in place after the parent starts reading
    with open(report_path + '.filepart', 'w') as f:
        json.dump({'solver_version': SOLVER_VERSION}, f)
    timer = threading.Timer(0.3, os.replace, args=[report_path + '.filepart', report_path])
    timer.start()

    report = rdh_mod.readNodeReport(files_dir)
    timer.join()

    assert report is not None
    assert report['solver_version'] == SOLVER_VERSION



def testVersionReportPutInPlaceJustAfterAFailedReadIsFound(tmp_path, monkeypatch):
    """ A report which the child puts in place right after the parent failed to open it, so that the
        temporary file is already gone, is read on the next try instead of treating the child as not
        reported.
    """

    files_dir = str(tmp_path)
    report_path = os.path.join(files_dir, SOLVER_VERSION_FILE)
    with open(report_path + '.filepart', 'w') as f:
        json.dump({'solver_version': SOLVER_VERSION}, f)

    real_open = open
    calls = []

    def openAfterReplace(path, *args, **kwargs):

        # The first open fails, and the child completes the rename right after it
        calls.append(path)
        if len(calls) == 1:
            os.replace(report_path + '.filepart', report_path)
            raise FileNotFoundError(path)

        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(rdh_mod, 'open', openAfterReplace, raising=False)

    report = rdh_mod.readNodeReport(files_dir)
    assert report is not None
    assert report['solver_version'] == SOLVER_VERSION



def testVersionReportIsNeverMissingWhileRewritten(tmp_path):
    """ The parent reading the version report of a child in a loop, while the child rewrites it in a loop,
        always finds a complete report.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node1')
    rh, _ = _makeChild(base, 'node1', home)
    rh.sftp_client = PosixRenameSFTP(home)
    files_dir = os.path.join(home, 'files')

    stop = threading.Event()
    bad_reads = []
    n_reads = [0]

    def readLoop():
        while not stop.is_set():
            report = rdh_mod.readNodeReport(files_dir)
            n_reads[0] += 1
            if (report is None) or (report.get('solver_version') != SOLVER_VERSION):
                bad_reads.append(report)

    reader = threading.Thread(target=readLoop)
    reader.start()
    try:
        for i in range(300):
            rh._reportSolverVersionOpen()
    finally:
        stop.set()
        reader.join()

    assert n_reads[0] > 0
    assert bad_reads == []



def _addPendingImport(dh, home, traj_id, folder_name, obs_ids, jdt):
    """ Record a simple solution of a node whose database snapshot has merged but whose payload still waits in
        the phase1 folder of the node.

    Arguments:
        dh: [RMSDataHandle] Parent data handle.
        home: [str] Home folder of the node on the parent.
        traj_id: [str] Trajectory ID.
        folder_name: [str] Name of the trajectory folder.
        obs_ids: [list] Observation IDs of the trajectory.
        jdt: [float] Reference Julian date of the trajectory.
    """

    rel = os.path.join('trajectories', '2026', '202612', '20261201', folder_name, \
        '20261201_000000_trajectory.pickle')
    _addTrajRow(dh, traj_id, jdt, status=2, phase_1_only=1, rel_path=rel, obs_ids=obs_ids, \
        claim_owner='importing')
    dh.observations_db.addPairedObservations(obs_ids, [jdt]*len(obs_ids))
    savePickle(_fakeTraj(traj_id, folder_name, jdt_ref=jdt, obs_ids=obs_ids), \
        os.path.join(home, 'files', 'phase1'), folder_name + '_trajectory.pickle')



def testRejectedSimpleSolutionNodeFreesItsPendingImports(tmp_path, monkeypatch):
    """ When the parent quarantines the last payload of a simple solution of a rejected node, the pending
        imported row is retired and its observations are freed, unless another node holds a payload of the
        same trajectory.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node1', home1, 200, MCMODE_PHASE1), ('node2', home2, 200, MCMODE_PHASE1)])

    # A trajectory whose only payload is on the rejected node, and one which the other node also holds
    _addPendingImport(dh, home1, 'T_ONLY', '20261201_000000.000_CA', ['oA', 'oB'], 2461000.5)
    _addPendingImport(dh, home1, 'T_BOTH', '20261201_000100.000_CA', ['oC', 'oD'], 2461000.6)
    savePickle(_fakeTraj('T_BOTH', '20261201_000100.000_CA', jdt_ref=2461000.6, obs_ids=['oC', 'oD']), \
        os.path.join(home2, 'files', 'phase1'), '20261201_000100.000_CA_trajectory.pickle')

    # Reject the node directly, as an import pass would, without installing the payloads of the other one
    _reportVersion(home1, MIN_REMOTE_SOLVER_VERSION - 1)
    reason, report = dh.remote_data_handler.updateNodeNotices(os.path.join(home1, 'files'))
    assert reason is not None
    node1 = [node for node in dh.remote_data_handler.getAllRemoteNodes() if node.nodename == 'node1'][0]
    dh._rejectOutdatedNode(node1, os.path.join(home1, 'files'), reason, report)

    # Both payloads of the rejected node are quarantined
    assert glob.glob(os.path.join(home1, 'files', 'phase1', '*.pickle')) == []

    # The trajectory with no payload left is retired and its observations freed
    assert dh.trajectory_db.getTrajStatus('T_ONLY') == 0
    assert dh.checkIfObsPaired('oA') is False
    assert dh.checkIfObsPaired('oB') is False

    # The one still held by the other node is kept for its import
    assert dh.trajectory_db.getTrajStatus('T_BOTH') == 2
    assert dh.checkIfObsPaired('oC') is True

    # A row is also kept while the folder of another node cannot be read
    _addPendingImport(dh, home1, 'T_UNREAD', '20261201_000200.000_CA', ['oE', 'oF'], 2461000.7)
    real_listdir = os.listdir
    node2_phase1 = os.path.join(home2, 'files', 'phase1')

    def failingListdir(path):
        if os.path.normpath(path) == os.path.normpath(node2_phase1):
            raise OSError("simulated read failure")
        return real_listdir(path)

    monkeypatch.setattr(os, 'listdir', failingListdir)
    dh._rejectOutdatedNode(node1, os.path.join(home1, 'files'), reason, report)
    monkeypatch.setattr(os, 'listdir', real_listdir)

    assert glob.glob(os.path.join(home1, 'files', 'phase1', '*.pickle')) == []
    assert dh.trajectory_db.getTrajStatus('T_UNREAD') == 2
    assert dh.checkIfObsPaired('oE') is True

    # The next import pass, with the folder readable again, retires it
    with open(os.path.join(dh.db_dir, DEFERRED_RETIRE_FILE)) as f:
        assert [os.path.join(home1, 'files'), '20261201_000200.000_CA'] in json.load(f)
    dh._importUploadedData()
    assert dh.trajectory_db.getTrajStatus('T_UNREAD') == 0
    assert dh.checkIfObsPaired('oE') is False
    with open(os.path.join(dh.db_dir, DEFERRED_RETIRE_FILE)) as f:
        assert json.load(f) == []

    # The payload of the other node is installed
    assert dh.trajectory_db.getTrajStatus('T_BOTH') == 1
    assert dh.checkIfObsPaired('oC') is True

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRejectedNodeKeepsImportsWhileAnotherNodeCannotBeSearched(tmp_path, monkeypatch):
    """ A pending import is kept while the folder of another node which may hold its payload cannot be
        searched, and is installed from that node once it can.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    home2 = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node1', home1, 200, MCMODE_PHASE1), ('node2', home2, 200, MCMODE_PHASE1)])

    folder_name = '20261201_000100.000_CA'
    _addPendingImport(dh, home1, 'T_BOTH', folder_name, ['oC', 'oD'], 2461000.6)
    savePickle(_fakeTraj('T_BOTH', folder_name, jdt_ref=2461000.6, obs_ids=['oC', 'oD']), \
        os.path.join(home2, 'files', 'phase1'), folder_name + '_trajectory.pickle')

    _reportVersion(home1, MIN_REMOTE_SOLVER_VERSION - 1)
    files1 = os.path.join(home1, 'files')
    reason, report = dh.remote_data_handler.updateNodeNotices(files1)
    node1 = [node for node in dh.remote_data_handler.getAllRemoteNodes() if node.nodename == 'node1'][0]

    # The files folder of the other node cannot be searched
    files2 = os.path.join(home2, 'files')
    os.chmod(files2, 0)
    try:
        dh._rejectOutdatedNode(node1, files1, reason, report)
    finally:
        os.chmod(files2, 0o755)

    assert dh.trajectory_db.getTrajStatus('T_BOTH') == 2
    assert dh.checkIfObsPaired('oC') is True

    # Once it can, the payload of the other node is installed
    dh._importUploadedData()
    assert dh.trajectory_db.getTrajStatus('T_BOTH') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRejectedNodeKeepsImportsWhileANodeIsUnavailable(tmp_path, monkeypatch):
    """ A pending import is kept while a configured node, which may hold its payload, was unavailable when the
        configuration was read.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, MCMODE_PHASE1)])
    _addPendingImport(dh, home1, 'T_ONLY', '20261201_000000.000_CA', ['oA', 'oB'], 2461000.5)

    _reportVersion(home1, MIN_REMOTE_SOLVER_VERSION - 1)
    files1 = os.path.join(home1, 'files')
    reason, report = dh.remote_data_handler.updateNodeNotices(files1)
    node1 = dh.remote_data_handler.getAllRemoteNodes()[0]
    dh.remote_data_handler.unavailable_nodes = {'node2': os.path.join(base, 'node2')}
    dh._rejectOutdatedNode(node1, files1, reason, report)

    assert dh.trajectory_db.getTrajStatus('T_ONLY') == 2
    assert dh.checkIfObsPaired('oA') is True

    # Retired once every node can be inspected
    dh.remote_data_handler.unavailable_nodes = {}
    dh._retryDeferredRetirements()
    assert dh.trajectory_db.getTrajStatus('T_ONLY') == 0
    assert dh.checkIfObsPaired('oA') is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testDiscardedUploadDoesNotRetireANewerPendingSolution(tmp_path):
    """ Discarding an older upload of a meteor does not retire a pending imported row of a newer solution with
        the same trajectory ID and other observations.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    _addTrajRow(dh, 'T_ABC', 2461000.5, status=2, obs_ids=['oA', 'oB', 'oC'], claim_owner='importing')

    assert dh.trajectory_db.retireImportedTrajectory('T_ABC', obs_ids=['oA', 'oB']) is False
    assert dh.trajectory_db.getTrajStatus('T_ABC') == 2
    assert dh.trajectory_db.retireImportedTrajectory('T_ABC', obs_ids=['oC', 'oB', 'oA']) is True
    assert dh.trajectory_db.getTrajStatus('T_ABC') == 0

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRejectedNodeRetiresAnInterruptedImport(tmp_path, monkeypatch):
    """ The last payload of a pending import which a stopped parent had claimed (renamed with an import
        claim) is quarantined with its node, and the pending row is retired.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, MCMODE_PHASE1)])

    folder_name = '20261201_000000.000_CA'
    _addPendingImport(dh, home1, 'T_ONLY', folder_name, ['oA', 'oB'], 2461000.5)

    # The payload was claimed by a parent which stopped
    os.remove(os.path.join(home1, 'files', 'phase1', folder_name + '_trajectory.pickle'))
    claimed_dir = os.path.join(home1, 'files', 'trajectories', \
        folder_name + '.importing_123_1797000000_abcd1234')
    os.makedirs(claimed_dir)
    savePickle(_fakeTraj('T_ONLY', folder_name, jdt_ref=2461000.5, obs_ids=['oA', 'oB']), claimed_dir, \
        '20261201_000000_trajectory.pickle')

    _reportVersion(home1, MIN_REMOTE_SOLVER_VERSION - 1)
    files1 = os.path.join(home1, 'files')
    reason, report = dh.remote_data_handler.updateNodeNotices(files1)
    node1 = dh.remote_data_handler.getAllRemoteNodes()[0]
    dh._rejectOutdatedNode(node1, files1, reason, report)

    assert not os.path.isdir(claimed_dir)
    assert dh.trajectory_db.getTrajStatus('T_ONLY') == 0
    assert dh.checkIfObsPaired('oA') is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testChildWithAnOldVersionTakesNoWork(tmp_path, monkeypatch):
    """ A child older than the version the parent publishes reports its version, downloads and uploads
        nothing, and takes work again once it is updated.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    _reportVersion(home, None)
    name = '20261201_000000.000_CA_trajectory.pickle'
    savePickle(_fakeTraj('T0', name[:-18]), os.path.join(home, 'files', 'phase1'), name)
    rh, cout = _makeChild(base, 'node2', home)

    # The parent accepts only versions newer than the one of this child
    with open(os.path.join(home, 'files', MIN_SOLVER_VERSION_FILE), 'w') as f:
        f.write("{:d}\n".format(SOLVER_VERSION + 1))

    assert rh.collectRemoteData('phase1', cout) is False
    assert "older than the minimum" in rh.version_rejected
    assert "Please run the official WMPL code" in rh.version_rejected
    assert os.listdir(os.path.join(cout, 'phase1')) == ['processed']
    assert rh.uploadToRemote(cout, db_names=()) is False

    # The child reported its version to the parent
    info = json.load(open(os.path.join(home, 'files', SOLVER_VERSION_FILE)))
    assert info['solver_version'] == SOLVER_VERSION

    # Accepted again once the parent's minimum is no newer than this version
    with open(os.path.join(home, 'files', MIN_SOLVER_VERSION_FILE), 'w') as f:
        f.write("{:d}\n".format(SOLVER_VERSION))
    assert rh.collectRemoteData('phase1', cout) is True
    assert rh.version_rejected is None
    assert sorted(os.listdir(os.path.join(cout, 'phase1'))) == sorted(['processed', name])



def testRejectedChildSetsItsWorkAside(tmp_path):
    """ A rejected child moves its local work aside and clears its databases, so nothing solved by the old
        version is uploaded after an update.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [])
    for sub in [('phase1',), ('trajectories', '2026', '202612', '20261201', 'X')]:
        os.makedirs(os.path.join(dh.output_dir, *sub), exist_ok=True)
    open(os.path.join(dh.output_dir, 'processed_phase1.txt'), 'w').close()
    _addTrajRow(dh, 'OLD', 2461000.5)

    reject_dir = dh.discardRejectedWork()

    for name in ['phase1', 'trajectories', 'processed_phase1.txt']:
        assert not os.path.exists(os.path.join(dh.output_dir, name))
        assert os.path.exists(os.path.join(reject_dir, name))
    assert TrajectoryDatabase(dh.db_dir).getTrajStatus('OLD') is None

    dh.candidate_db.closeCandDatabase()



def _git(repo_dir, *args):
    """ Run a git command for a test, failing the test if it fails.

    Arguments:
        repo_dir: [str] Repository folder.
        args: [str] Arguments of the git command.

    Return:
        [str] Output of the command.
    """

    return subprocess.run(['git', '-C', repo_dir] + list(args), check=True, stdout=subprocess.PIPE, \
        stderr=subprocess.PIPE).stdout.decode().strip()



def _commit(repo_dir, name):
    """ Make a commit with one new file in a test repository.

    Arguments:
        repo_dir: [str] Repository folder.
        name: [str] Name of the file and the commit message.

    Return:
        [str] Hash of the commit.
    """

    with open(os.path.join(repo_dir, name), 'w') as f:
        f.write(name)
    _git(repo_dir, 'add', name)
    _git(repo_dir, '-c', 'user.name=test', '-c', 'user.email=test@example.org', 'commit', '-q', '-m', name)
    return _git(repo_dir, 'rev-parse', 'HEAD')



def _makeRepos(base):
    """ Make an official repository with a master branch and another branch, a fork with its own commit,
        and a clone of the official repository for the parent.

    Arguments:
        base: [str] Folder for the repositories.

    Return:
        (official, parent_repo, commits):
            - official: [str] Path of the official repository.
            - parent_repo: [str] Path of the clone of the parent.
            - commits: [dict] Hashes of the commits 'master', 'branch' and 'fork'.
    """

    official = os.path.join(base, 'official')
    os.makedirs(official)
    _git(official, 'init', '-q', '-b', 'master')
    commits = {'master_old': _commit(official, 'a.txt')}
    _git(official, 'checkout', '-q', '-b', 'other')
    commits['branch'] = _commit(official, 'b.txt')
    _git(official, 'checkout', '-q', 'master')
    commits['master'] = _commit(official, 'c.txt')

    fork = os.path.join(base, 'fork')
    _git(base, 'clone', '-q', official, fork)
    commits['fork'] = _commit(fork, 'd.txt')

    parent_repo = os.path.join(base, 'parent_repo')
    _git(base, 'clone', '-q', official, parent_repo)

    return official, parent_repo, commits



def testOnlyCommitsOfTheOfficialBranchAreAccepted(tmp_path):
    """ Commits on the official branch, also older ones, are accepted, and commits of a fork or of another
        branch of the official repository are not, whatever the child reports about its repository.
    """

    official, parent_repo, commits = _makeRepos(str(tmp_path))
    checker = OfficialCommitChecker(official, 'master', repo_dir=parent_repo)

    assert checker.isOfficial(commits['master']) is True
    assert checker.isOfficial(commits['master_old']) is True
    assert checker.isOfficial(commits['branch']) is False
    assert checker.isOfficial(commits['fork']) is False
    assert checker.isOfficial('not a commit') is False

    # A commit added to the official branch later is accepted by a new checker, as in the next pass
    new_commit = _commit(official, 'e.txt')
    assert OfficialCommitChecker(official, 'master', repo_dir=parent_repo).isOfficial(new_commit) is True



def testUnverifiableCommitsAreNotAccepted(tmp_path):
    """ If the official branch cannot be fetched, the branch fetched last from the same source is used, a
        commit which it does not contain cannot be verified and is not accepted, and a branch fetched from
        another source is never used.
    """

    official, parent_repo, commits = _makeRepos(str(tmp_path))
    OfficialCommitChecker(official, 'master', repo_dir=parent_repo).fetch()
    new_commit = _commit(official, 'e.txt')

    # The official repository cannot be reached
    unreachable = official + '_unreachable'
    os.rename(official, unreachable)
    checker = OfficialCommitChecker(official, 'master', repo_dir=parent_repo)
    assert checker.isOfficial(commits['master']) is True
    assert checker.isOfficial(new_commit) is None

    # Another official branch, which was never fetched, is not replaced by the branch fetched before
    checker = OfficialCommitChecker(official, 'other', repo_dir=parent_repo)
    assert checker.isOfficial(commits['master']) is None
    os.rename(unreachable, official)



def testParentGivesTheReasonForEachRejection(tmp_path):
    """ The parent rejects a child with missing information, an old version, local modifications or an
        unofficial commit, says why in the notice, and accepts an official commit without modifications.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    rh = dh.remote_data_handler
    files_dir = os.path.join(home, 'files')

    cases = [
        (lambda: _reportVersion(home, None), "version information missing"),
        (lambda: _reportVersion(home, MIN_REMOTE_SOLVER_VERSION - 1), "older than the minimum"),
        (lambda: _reportVersion(home, SOLVER_VERSION, dirty=True), "local modifications"),
        (lambda: _reportVersion(home, SOLVER_VERSION, commit='b'*40), "not on the official branch"),
        ]

    for report, reason in cases:
        report()
        assert rh.updateNodeNotices(files_dir)[0] is not None
        notice = open(os.path.join(files_dir, VERSION_NOTICE_FILE)).read()
        assert reason in notice
        assert notice.splitlines()[0] == noticeKey(rdh_mod.readNodeReport(files_dir))

    _reportVersion(home, SOLVER_VERSION)
    assert rh.updateNodeNotices(files_dir)[0] is None
    assert not os.path.isfile(os.path.join(files_dir, VERSION_NOTICE_FILE))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testChildStopsOnANoticeAboutItsCode(tmp_path, monkeypatch):
    """ A child stops on a notice of the parent about the code it runs, and ignores an old notice once its
        code has changed.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    rh, cout = _makeChild(base, 'node2', home)
    report = dict(rdh_mod.wmplGitInfo(), solver_version=SOLVER_VERSION)

    # A notice about the code of this child
    with open(os.path.join(home, 'files', VERSION_NOTICE_FILE), 'w') as f:
        f.write(noticeKey(report) + "\nRejected due to version mismatch: this node runs WMPL with local " \
            "modifications. Please run the official WMPL code.\n")
    assert rh.collectRemoteData('phase1', cout) is False
    assert "local modifications" in rh.version_rejected

    # A notice about other code, e.g. from before the child was updated
    report['commit'] = 'c'*40
    with open(os.path.join(home, 'files', VERSION_NOTICE_FILE), 'w') as f:
        f.write(noticeKey(report) + "\nRejected due to version mismatch: old notice.\n")
    rh.collectRemoteData('phase1', cout)
    assert rh.version_rejected is None




def testResultOfATakenBackAssignmentIsNotUsed(tmp_path, monkeypatch):
    """ A Monte Carlo solution and receipt of an assignment which was taken back and given again are
        quarantined without changing the current claim, the current assignment is accepted, and installing
        its receipt clears the token.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    dh.remote_data_handler.nodes[-1].capacity = 0
    files_dir = os.path.join(home, 'files')

    longname = '20261201_040000.000_CA'
    name = longname + '_trajectory.pickle'
    _addTrajRow(dh, 'T0', 2461000.5)

    # The input is given to the child, taken back, and given again, each time with a new token
    traj = _fakeTraj('T0', longname, jdt_ref=2461000.5)
    dh.saveCandOrTraj(traj, name, 'phase1')
    first_token = dh.trajectory_db.getClaimToken('T0')[1]
    disp_name = [x for x in os.listdir(os.path.join(files_dir, 'phase1')) if x.endswith('.pickle')][0]
    assert loadPickle(os.path.join(files_dir, 'phase1'), disp_name).assignment_token == first_token
    dh.returnPhase1Input(os.path.join(files_dir, 'phase1'), disp_name)
    assert dh.trajectory_db.getClaimToken('T0') == (None, None)
    dh.saveCandOrTraj(loadPickle(dh.phase1_dir, name), name, 'phase1')
    owner, second_token = dh.trajectory_db.getClaimToken('T0')
    assert (owner == 'node2') and second_token and (second_token != first_token)

    # The child uploads the receipt of the first assignment late
    late = _fakeTraj('T0', longname, jdt_ref=2461000.5, phase_1_only=False)
    late.assignment_token = first_token
    savePickle(late, os.path.join(files_dir, 'phase1', 'processed'), disp_name)
    dh.moveUploadedData()

    assert os.listdir(os.path.join(files_dir, 'rejected', 'stale')) == [disp_name]
    assert os.listdir(os.path.join(dh.phase1_dir, 'processed')) == []
    assert dh.trajectory_db.getClaimToken('T0') == ('node2', second_token)
    assert dh.trajectory_db.getTrajStatus('T0') == 2

    # The receipt of the current assignment is accepted, and the claim and the token are released
    current = _fakeTraj('T0', longname, jdt_ref=2461000.5)
    current.assignment_token = second_token
    savePickle(current, os.path.join(files_dir, 'phase1', 'processed'), disp_name)
    dh.moveUploadedData()

    assert len(os.listdir(os.path.join(dh.phase1_dir, 'processed'))) == 1
    assert dh.trajectory_db.getClaimToken('T0') == (None, None)
    assert dh.trajectory_db.getTrajStatus('T0') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def _squareWorker(x):
    """ Top-level pickleable worker used by testParallelComputeGeneratorStopsBetweenBatchesOnCancel. """

    return x*x



def testPreTokenChildVersionRejected(tmp_path):
    """ Codex P1 on c6fad291: a child running pre-token code (202612091400) must be rejected by
        nodeVerdict() so assignments are only dispatched to token-capable children.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    files_dir = os.path.join(home, 'files')

    _reportVersion(home, 202612091400)
    reason, _ = dh.remote_data_handler.nodeVerdict(files_dir)
    assert reason is not None
    assert "older than the minimum" in reason

    _reportVersion(home, SOLVER_VERSION)
    reason_ok, _ = dh.remote_data_handler.nodeVerdict(files_dir)
    assert reason_ok is None

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



@pytest.mark.parametrize('failure', ['copy', 'check'])
def testFailedMCFolderCopyDefersReceiptAndRecoversOnRetry(tmp_path, monkeypatch, failure):
    """ Codex P2 on c6fad291: if copying a current MC result folder fails, or its pickle cannot be checked
        when it is copied, its receipt must be deferred so claim_token stays intact and the restored folder
        installs cleanly on the next pass.
    """

    import wmpl.Trajectory.CorrelateRMS as crms_mod

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    dh.remote_data_handler.nodes[-1].capacity = 0
    files_dir = os.path.join(home, 'files')

    jdt = 2461005.5
    longname = '20261205_010000.000_CA'
    name = longname + '_trajectory.pickle'
    rel = os.path.join('trajectories', '2026', '202612', '20261205', longname, \
        '20261205_010000_trajectory.pickle')
    _addTrajRow(dh, 'T_RETRY', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=['o1', 'o2'])

    # Dispatch phase1 input to node2 so it receives a live claim and token
    ph1_traj = _fakeTraj('T_RETRY', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    dh.saveCandOrTraj(ph1_traj, name, 'phase1')
    owner, tok = dh.trajectory_db.getClaimToken('T_RETRY')
    assert (owner == 'node2') and tok
    disp_name = [x for x in os.listdir(os.path.join(files_dir, 'phase1')) if x.endswith('.pickle')][0]

    # Child uploads both the completed MC trajectory folder and its receipt with the current token
    mc_traj = _fakeTraj('T_RETRY', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=False)
    mc_traj.assignment_token = tok
    mc_traj.state_vect_mini = np.array([0.0, 0.0, 6471000.0])
    mc_traj.radiant_eci_mini = np.array([0.0, 0.0, 1.0])
    mc_traj.v_init = 30000.0
    mc_traj.v_avg = 29000.0
    mc_traj.rbeg_lat = 0.7
    mc_traj.rbeg_lon = -1.4
    mc_traj.rbeg_ele = 100000.0
    mc_traj.rbeg_jd = jdt
    mc_traj.rend_lat = 0.7
    mc_traj.rend_lon = -1.4
    mc_traj.rend_ele = 85000.0
    mc_traj.rend_jd = jdt + 0.5/86400.0
    mc_traj.gravity_factor = 0.0
    mc_traj.v0z = -20000.0

    up_dir = os.path.join(files_dir, 'trajectories', longname)
    os.makedirs(up_dir, exist_ok=True)
    savePickle(mc_traj, up_dir, '20261205_010000_trajectory.pickle')
    open(os.path.join(up_dir, UPLOAD_COMPLETE_MARKER), 'w').close()

    rec_traj = _fakeTraj('T_RETRY', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    rec_traj.assignment_token = tok
    savePickle(rec_traj, os.path.join(files_dir, 'phase1', 'processed'), disp_name)

    # Pass 1: inject a copy failure on the trajectory pickle
    orig_copy = crms_mod.safeCopyOrMove
    fail_once = {'active': True}

    def _flakyCopy(fname, src_dir, dst_dir, **kwargs):
        if fail_once['active'] and fname == '20261205_010000_trajectory.pickle':
            return False
        return orig_copy(fname, src_dir, dst_dir, **kwargs)

    # The check of the pickle fails when it is copied, after the pickle was read
    orig_isfile = crms_mod.os.path.isfile

    def _flakyIsfile(path):
        caller = sys._getframe(1)
        if fail_once['active'] and (caller.f_code.co_name == '_importUploadedData') \
            and (path == caller.f_locals.get('full_src_name')) \
            and str(path).endswith('20261205_010000_trajectory.pickle'):
            return False
        return orig_isfile(path)

    if failure == 'copy':
        monkeypatch.setattr(crms_mod, 'safeCopyOrMove', _flakyCopy)
    else:
        monkeypatch.setattr(crms_mod.os.path, 'isfile', _flakyIsfile)
    dh.moveUploadedData(verbose=False)

    # Folder and receipt must both remain pending, with claim and token preserved
    assert os.path.isdir(up_dir)
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'processed', disp_name))
    assert dh.trajectory_db.getClaimToken('T_RETRY') == ('node2', tok)
    assert dh.trajectory_db.getTrajStatus('T_RETRY') == 2
    assert not os.path.isdir(os.path.join(files_dir, 'rejected', 'stale'))

    # Pass 2: copy succeeds -> MC trajectory installs, DB updates to phase_1_only=0, receipt finalizes
    fail_once['active'] = False
    dh.moveUploadedData(verbose=False)

    assert not os.path.exists(up_dir)
    assert os.path.isfile(os.path.join(dh.output_dir, rel))
    assert len(os.listdir(os.path.join(dh.phase1_dir, 'processed'))) == 1
    assert dh.trajectory_db.getClaimToken('T_RETRY') == (None, None)
    row = dh.trajectory_db.dbhandle.execute( \
        "select status, phase_1_only from trajectories where traj_id='T_RETRY'").fetchone()
    assert row == (1, 0)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testParallelComputeGeneratorStopsBetweenBatchesOnCancel():
    """ parallelComputeGenerator must raise ComputationCancelled between batches when cancel_check flips. """

    from wmpl.Utils.PyDomainParallelizer import parallelComputeGenerator, ComputationCancelled

    generated = {'count': 0}

    def _gen():
        i = 0
        while True:
            generated['count'] += 1
            yield i
            i += 1

    checks = {'n': 0}

    def _cancel():
        checks['n'] += 1
        # Allow batch 1 (2 items), cancel before batch 2
        return checks['n'] >= 2

    with pytest.raises(ComputationCancelled):
        parallelComputeGenerator(_gen(), _squareWorker, lambda res: res, 20, n_proc=2, cancel_check=_cancel)

    assert generated['count'] == 2
    assert checks['n'] == 2



def testChildCancellationBeforeInputAndDuringMC(tmp_path, monkeypatch):
    """ Child nodes must check remote inprogress/ before starting an item and during MC batches, dropping
        reclaimed inputs cleanly without uploading results or receipts, while tolerating SFTP errors.
    """

    from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_PHASE1, \
        MCMODE_PHASE2
    from wmpl.Utils.PyDomainParallelizer import ComputationCancelled

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    rh, cout = _makeChild(base, 'node2', home)
    files_dir = os.path.join(home, 'files')

    # Place one dispatched phase1 input in remote inprogress/ and verify stat + fail-open behaviour
    in_name = '20261205_020000.000_CA__tid_TCAN_trajectory.pickle'
    rem_inprog = os.path.join(files_dir, 'phase1', 'inprogress', in_name)
    open(rem_inprog, 'w').close()
    assert rh.isInputStillInProgress('phase1', in_name) is True

    # Transient SFTP connection failure must fail-open (return True)
    orig_conn = rh.getSFTPConnection
    monkeypatch.setattr(rh, 'getSFTPConnection', lambda verbose=False: False)
    assert rh.isInputStillInProgress('phase1', in_name) is True
    monkeypatch.setattr(rh, 'getSFTPConnection', orig_conn)

    # Once parent removes the file from inprogress/, fallback to top-level queue still reports active
    rem_queued = os.path.join(files_dir, 'phase1', in_name)
    os.rename(rem_inprog, rem_queued)
    assert rh.isInputStillInProgress('phase1', in_name) is True

    # Once parent removes the file from both inprogress/ and the queue folder, it reports cancelled
    os.remove(rem_queued)
    assert rh.isInputStillInProgress('phase1', in_name) is False

    # Build a minimal child RMSDataHandle wired to rh
    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.mc_mode = MCMODE_PHASE2
    dh.output_dir = cout
    dh.db_dir = cout
    dh.candidate_dir = os.path.join(cout, 'candidates')
    dh.phase1_dir = os.path.join(cout, 'phase1')
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'), exist_ok=True)
    dh.trajectory_db = None
    dh.observations_db = None
    dh.candidate_db = None
    dh.remote_data_handler = rh
    dh.verbose = False
    dh.auto_mode = False
    dh.max_trajs = 100

    # Part A: mid-MC cancellation when parent removes file from inprogress/ between batches
    open(rem_inprog, 'w').close()
    local_in = os.path.join(dh.phase1_dir, in_name)
    open(local_in, 'w').close()

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.mc_cancel_check_interval = 0.0

    # Fake MC trajectory whose run() triggers cancel_check after the parent removes the remote file
    tr = _fakeTraj('TCAN', '20261205_020000.000_CA', jdt_ref=2461005.6, obs_ids=['o1', 'o2'], \
        phase_1_only=True)
    tr.phase1_input_name = in_name
    tr.cand_id = None
    tr.orbit = types.SimpleNamespace(ra_g=1.0, dec_g=0.5, v_g=25000.0, v_avg=26000.0)
    tr.observations = [types.SimpleNamespace(station_id=st, ignore_station=False, obs_id=oid, \
        lat=0.7, lon=0.01*i) for i, (st, oid) in enumerate([('CA0001', 'o1'), ('CA0002', 'o2')])]

    class _FakeRunTraj(object):
        def __init__(self):
            self.monte_carlo = True

        def infillWithObs(self, obs):
            pass

        def run(self, mc_cancel_check=None):
            assert mc_cancel_check is not None
            assert mc_cancel_check() is False
            os.remove(rem_inprog)
            if mc_cancel_check():
                raise ComputationCancelled()
            return self

    tc.initTrajectory = lambda jdt_ref, mc_runs, verbose=False: _FakeRunTraj()
    cancel_cb = tc._makeRemoteCancelCheck('phase1', in_name)
    ok = tc.solveTrajectory(tr, 10, mcmode=MCMODE_PHASE2, orig_traj=tr, verbose=False, \
        mc_cancel_check=cancel_cb)
    assert ok is False
    assert tc.last_solve_cancelled is True

    # Discarding the cancelled input removes the local file, prunes processed_phase1.txt, and leaves
    #   processed/ empty
    receipt_txt = os.path.join(dh.output_dir, 'processed_phase1.txt')
    with open(receipt_txt, 'w') as f:
        f.write(in_name + '\n')
    dh.discardCancelledInput('phase1', in_name)
    assert not os.path.exists(local_in)
    assert not os.path.exists(receipt_txt)
    assert os.listdir(os.path.join(dh.phase1_dir, 'processed')) == []

    # Post-MC forced check drops the solution if the parent takes it back right before saving
    open(rem_inprog, 'w').close()

    class _FakeLateCancelTraj(object):
        def __init__(self):
            self.monte_carlo = True

        def infillWithObs(self, obs):
            pass

        def run(self, mc_cancel_check=None):
            os.remove(rem_inprog)
            return tr

    tc.mc_cancel_check_interval = 300.0
    tc.initTrajectory = lambda jdt_ref, mc_runs, verbose=False: _FakeLateCancelTraj()
    cancel_late = tc._makeRemoteCancelCheck('phase1', in_name)
    assert tc.solveTrajectory(tr, 10, mcmode=MCMODE_PHASE2, orig_traj=tr, verbose=False, \
        mc_cancel_check=cancel_late) is False
    assert tc.last_solve_cancelled is True

    # Part B: pre-input cancellation via CorrelateEngine.run() for both a phase1 input and a candidate
    os.makedirs(os.path.join(dh.candidate_dir, 'processed'), exist_ok=True)
    dt0 = datetime.datetime(2026, 12, 5, 2, 0, 0, tzinfo=datetime.timezone.utc)
    dh.dt_range = (dt0, dt0 + datetime.timedelta(hours=1))
    dh.uploadChildProgress = lambda *args, **kwargs: (_ for _ in ()).throw( \
        AssertionError("uploadChildProgress must not run for a cancelled input"))
    dh.markTrajAsProcessed = lambda *args, **kwargs: (_ for _ in ()).throw( \
        AssertionError("markTrajAsProcessed must not run for a cancelled input"))
    dh.markCandAsProcessed = lambda *args, **kwargs: (_ for _ in ()).throw( \
        AssertionError("markCandAsProcessed must not run for a cancelled input"))

    # Phase1 input already missing from remote inprogress/ before run() starts solving it
    open(local_in, 'w').close()
    tr.intersection_list = [types.SimpleNamespace(conv_angle=np.radians(25.0))]
    dh.phase1Trajectories = [tr]
    tc_run = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc_run.solveTrajectory = lambda *args, **kwargs: (_ for _ in ()).throw( \
        AssertionError("solveTrajectory must not run for a cancelled input"))
    assert tc_run.run(mcmode=MCMODE_PHASE2) == 0
    assert not os.path.exists(local_in)
    assert os.listdir(os.path.join(dh.phase1_dir, 'processed')) == []

    # Candidate already missing from remote inprogress/ before run() starts solving it
    cand_name = '20261205_020000.000_CA__d_tok1_cand.pickle'
    local_cand = os.path.join(dh.candidate_dir, cand_name)
    open(local_cand, 'w').close()
    dh.loaded_cand_files = {0: cand_name}
    dh.loaded_cand_rebuilds = {}
    dh.loadCandidates = lambda verbose=False: [[]]
    dh.getCandidateId = lambda cand: 'CAND_CANCEL'
    dh.mc_mode = MCMODE_PHASE1
    assert tc_run.run(mcmode=MCMODE_PHASE1) == 0
    assert not os.path.exists(local_cand)
    assert os.listdir(os.path.join(dh.candidate_dir, 'processed')) == []



def testRedispatchedPhase1GetsUniqueFilenameOnSameChild(tmp_path, monkeypatch):
    """ Codex P2 on 0e1775f0: recalling a phase1 input and re-dispatching the same traj_id to the same child
        while the old local copy remains must use an assignment-unique filename so download, cancellation,
        and stale upload cleanup never collide.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    rh, cout = _makeChild(base, 'node2', home)
    files_dir = os.path.join(home, 'files')

    jdt = 2461006.5
    longname = '20261206_010000.000_CA'
    name = longname + '_trajectory.pickle'
    _addTrajRow(dh, 'T_REASSIGN', jdt, status=1, phase_1_only=1, obs_ids=['o1', 'o2'])

    # First dispatch and download onto node2
    dh.saveCandOrTraj(_fakeTraj('T_REASSIGN', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), name, 'phase1')
    _, tok1 = dh.trajectory_db.getClaimToken('T_REASSIGN')
    disp1 = makeDispatchedPhase1Name(name, 'T_REASSIGN', token=tok1)
    assert rh.collectRemoteData('phase1', cout) is True
    assert os.path.isfile(os.path.join(cout, 'phase1', disp1))
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'inprogress', disp1))

    # Recall via stale timeout while old local copy remains on node2, then re-dispatch to node2
    old = time.time() - 7*3600
    os.utime(os.path.join(files_dir, 'phase1', 'inprogress', disp1), (old, old))
    os.utime(os.path.join(files_dir, HEARTBEAT_FILE), (old, old))
    dh.checkAndRedistribCands(wait_time=6)
    dh.checkAndRedistribCands(wait_time=6)

    _, tok2 = dh.trajectory_db.getClaimToken('T_REASSIGN')
    assert tok2 and (tok2 != tok1)
    disp2 = makeDispatchedPhase1Name(name, 'T_REASSIGN', token=tok2)
    assert disp2 != disp1
    assert os.path.isfile(os.path.join(files_dir, 'phase1', disp2))

    # Cancellation check distinguishes the old assignment from the new one
    assert rh.isInputStillInProgress('phase1', disp1) is False
    assert rh.isInputStillInProgress('phase1', disp2) is True

    # Child downloads the replacement without skipping it as already_local
    assert rh.collectRemoteData('phase1', cout) is True
    assert os.path.isfile(os.path.join(cout, 'phase1', disp2))
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'inprogress', disp2))

    # Even if the old copy finishes and uploads its stale receipt, the new remote input survives intact
    old_local = os.path.join(cout, 'phase1', disp1)
    os.rename(old_local, os.path.join(cout, 'phase1', 'processed', disp1))
    rh.uploadToRemote(cout, db_names=())
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'inprogress', disp2))

    dh.moveUploadedData()
    assert dh.trajectory_db.getClaimToken('T_REASSIGN') == ('node2', tok2)
    assert os.path.isfile(os.path.join(files_dir, 'rejected', 'stale', disp1))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testDatabaseErrorDuringMCUpdateRetainsUploadAndRecovers(tmp_path, monkeypatch):
    """ Codex P2 on 0e1775f0: a transient SQLite failure in updateTrajectoryAfterMC() must retain the
        installed trajectory, uploaded folder, claim/token, and pending receipt so the next pass recovers.
    """

    import wmpl.Trajectory.CorrelateDB as cdb_mod

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    monkeypatch.setattr(cdb_mod, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    dh.remote_data_handler.nodes[-1].capacity = 0
    files_dir = os.path.join(home, 'files')

    jdt = 2461007.5
    longname = '20261207_010000.000_CA'
    name = longname + '_trajectory.pickle'
    rel = os.path.join('trajectories', '2026', '202612', '20261207', longname, \
        '20261207_010000_trajectory.pickle')
    _addTrajRow(dh, 'T_DBERR', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=['o1', 'o2'])

    dh.saveCandOrTraj(_fakeTraj('T_DBERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), name, 'phase1')
    _, tok = dh.trajectory_db.getClaimToken('T_DBERR')
    disp_name = makeDispatchedPhase1Name(name, 'T_DBERR', token=tok)

    mc_traj = _fakeTraj('T_DBERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=False)
    mc_traj.assignment_token = tok
    mc_traj.state_vect_mini = np.array([0.0, 0.0, 6471000.0])
    mc_traj.radiant_eci_mini = np.array([0.0, 0.0, 1.0])
    mc_traj.v_init = 30000.0
    mc_traj.v_avg = 29000.0
    mc_traj.rbeg_lat = 0.7
    mc_traj.rbeg_lon = -1.4
    mc_traj.rbeg_ele = 100000.0
    mc_traj.rbeg_jd = jdt
    mc_traj.rend_lat = 0.7
    mc_traj.rend_lon = -1.4
    mc_traj.rend_ele = 85000.0
    mc_traj.rend_jd = jdt + 0.5/86400.0
    mc_traj.gravity_factor = 0.0
    mc_traj.v0z = -20000.0

    up_dir = os.path.join(files_dir, 'trajectories', longname)
    os.makedirs(up_dir, exist_ok=True)
    savePickle(mc_traj, up_dir, '20261207_010000_trajectory.pickle')
    open(os.path.join(up_dir, UPLOAD_COMPLETE_MARKER), 'w').close()

    rec_traj = _fakeTraj('T_DBERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    rec_traj.assignment_token = tok
    savePickle(rec_traj, os.path.join(files_dir, 'phase1', 'processed'), disp_name)

    # Pass 1: simulate a transient SQLite lock error exhausting retries during updateTrajectoryAfterMC
    orig_con = dh.trajectory_db.dbhandle

    class _LockedDB(object):
        def execute(self, sql, *args, **kwargs):
            if sql.strip().lower().startswith('update trajectories set jdt_ref='):
                raise sqlite3.OperationalError('database is locked')
            return orig_con.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(orig_con, name)

    dh.trajectory_db.dbhandle = _LockedDB()
    dh.moveUploadedData(verbose=False)
    dh.trajectory_db.dbhandle = orig_con

    assert dh.trajectory_db.last_mc_update_error is True
    assert os.path.isdir(up_dir)
    assert os.path.isfile(os.path.join(dh.output_dir, rel))
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'processed', disp_name))
    assert dh.trajectory_db.getClaimToken('T_DBERR') == ('node2', tok)
    assert dh.trajectory_db.getTrajStatus('T_DBERR') == 2

    # Pass 2: database healthy again -> commits cleanly and finalizes the receipt
    dh.moveUploadedData(verbose=False)

    assert not os.path.exists(up_dir)
    assert os.path.isfile(os.path.join(dh.output_dir, rel))
    assert len(os.listdir(os.path.join(dh.phase1_dir, 'processed'))) == 1
    assert dh.trajectory_db.getClaimToken('T_DBERR') == (None, None)
    row = dh.trajectory_db.dbhandle.execute( \
        "select status, phase_1_only from trajectories where traj_id='T_DBERR'").fetchone()
    assert row == (1, 0)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testActivePollingRefreshesHeartbeatAndPreventsReclamation(tmp_path, monkeypatch):
    """ Codex P2 on 0e1775f0: successful active-input polling over SFTP refreshes the child heartbeat so a
        long Monte Carlo run exceeding wait_time is not reclaimed while actively polling.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    rh, cout = _makeChild(base, 'node2', home)
    files_dir = os.path.join(home, 'files')

    jdt = 2461008.5
    longname = '20261208_010000.000_CA'
    name = longname + '_trajectory.pickle'
    _addTrajRow(dh, 'T_LONGMC', jdt, status=1, phase_1_only=1, obs_ids=['o1', 'o2'])
    dh.saveCandOrTraj(_fakeTraj('T_LONGMC', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), name, 'phase1')
    _, tok = dh.trajectory_db.getClaimToken('T_LONGMC')
    disp_name = makeDispatchedPhase1Name(name, 'T_LONGMC', token=tok)

    assert rh.collectRemoteData('phase1', cout) is True
    inprog_file = os.path.join(files_dir, 'phase1', 'inprogress', disp_name)
    hb_file = os.path.join(files_dir, HEARTBEAT_FILE)

    # Backdate both the inprogress file and heartbeat past the 6-hour reclamation timeout
    old = time.time() - 7*3600
    os.utime(inprog_file, (old, old))
    os.utime(hb_file, (old, old))

    # Active poll confirms the file and refreshes the heartbeat so reclamation leaves the job untouched
    assert rh.isInputStillInProgress('phase1', disp_name) is True
    assert os.stat(hb_file).st_mtime > (time.time() - 60)
    dh.checkAndRedistribCands(wait_time=6)
    assert os.path.isfile(inprog_file)
    assert dh.trajectory_db.getClaimToken('T_LONGMC') == ('node2', tok)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testStaleReturnedPhase1InputDoesNotClearNewerClaimOrOverwriteSuperset(tmp_path):
    """ Codex P2 on ae731d5a: stopping an older node holding a leftover phase1 input must not clear a newer
        claim/token on another node or overwrite a richer local same-ID payload.
    """

    base = str(tmp_path)
    home_a = _makeNodeHome(base, 'nodeA')
    home_b = _makeNodeHome(base, 'nodeB')
    dh = _makeParent(base, [('nodeA', home_a, 200, 2), ('nodeB', home_b, 200, 2)])

    jdt = 2461009.5
    longname = '20261209_010000.000_CA'
    name = longname + '_trajectory.pickle'
    obs_ab = ['o1', 'o2']
    obs_abc = ['o1', 'o2', 'o3']

    # Trajectory is now augmented (A/B/C) and claimed by nodeB with token tok_b
    _addTrajRow(dh, 'T_STALE_RET', jdt, status=2, phase_1_only=1, obs_ids=obs_abc, \
        claim_owner='nodeB', claim_token='tok_b')

    # Leftover A/B input with old token tok_a still sits in nodeA's inprogress folder
    old_traj = _fakeTraj('T_STALE_RET', longname, jdt_ref=jdt, obs_ids=obs_ab)
    old_traj.assignment_token = 'tok_a'
    old_disp = makeDispatchedPhase1Name(name, 'T_STALE_RET', token='tok_a')
    inprog_a = os.path.join(home_a, 'files', 'phase1', 'inprogress')
    savePickle(old_traj, inprog_a, old_disp)

    # Stop nodeA and run redistribution: old input is discarded and nodeB's claim/token stay intact
    open(os.path.join(home_a, 'files', 'stop'), 'w').close()
    dh.checkAndRedistribCands()
    assert not os.path.exists(os.path.join(inprog_a, old_disp))
    assert not os.path.exists(os.path.join(dh.phase1_dir, name))
    assert dh.trajectory_db.getClaimToken('T_STALE_RET') == ('nodeB', 'tok_b')
    assert dh.trajectory_db.getTrajStatus('T_STALE_RET') == 2

    # Even if an older subset input returns while a richer same-ID payload sits locally, keep the richer one
    dh.trajectory_db.dbhandle.execute( \
        "update trajectories set status=1, claim_owner=NULL, claim_token=NULL where traj_id='T_STALE_RET'")
    dh.trajectory_db.dbhandle.commit()
    new_traj = _fakeTraj('T_STALE_RET', longname, jdt_ref=jdt, obs_ids=obs_abc)
    savePickle(new_traj, dh.phase1_dir, name)
    savePickle(old_traj, inprog_a, old_disp)
    dh.returnPhase1Input(inprog_a, old_disp, node_name='nodeA')
    assert not os.path.exists(os.path.join(inprog_a, old_disp))
    assert set(loadPickle(dh.phase1_dir, name).obs_ids) == set(obs_abc)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testUnreadableReceiptMustMatchOwnerAndTokenBeforeReleasingClaim(tmp_path):
    """ Codex P2 on ae731d5a: an unreadable receipt from an older node or token must be quarantined without
        clearing the current owner's claim/token, while one matching owner and token still releases it.
    """

    base = str(tmp_path)
    home_old = _makeNodeHome(base, 'oldnode')
    home_new = _makeNodeHome(base, 'newnode')
    dh = _makeParent(base, [('oldnode', home_old, 200, 2), ('newnode', home_new, 200, 2)])

    jdt = 2461010.5
    name = '20261210_010000.000_CA_trajectory.pickle'
    _addTrajRow(dh, 'T_BADREC', jdt, status=2, phase_1_only=1, obs_ids=['o1', 'o2'], \
        claim_owner='newnode', claim_token='current')

    # Corrupt receipt on oldnode (wrong owner & old token) must NOT touch newnode's live claim
    old_rec = makeDispatchedPhase1Name(name, 'T_BADREC', token='oldtok')
    old_rec_path = os.path.join(home_old, 'files', 'phase1', 'processed', old_rec)
    with open(old_rec_path, 'wb') as f:
        f.write(b'not a pickle')

    # Corrupt receipt on newnode with wrong token also must NOT touch newnode's live claim
    wrong_tok_rec = makeDispatchedPhase1Name(name, 'T_BADREC', token='wrongtok')
    wrong_tok_path = os.path.join(home_new, 'files', 'phase1', 'processed', wrong_tok_rec)
    with open(wrong_tok_path, 'wb') as f:
        f.write(b'not a pickle')

    dh.moveUploadedData()
    assert not os.path.exists(old_rec_path)
    assert not os.path.exists(wrong_tok_path)
    assert dh.trajectory_db.getClaimToken('T_BADREC') == ('newnode', 'current')
    assert dh.trajectory_db.getTrajStatus('T_BADREC') == 2

    # Corrupt receipt on newnode matching the current token releases the claim and is quarantined
    cur_rec = makeDispatchedPhase1Name(name, 'T_BADREC', token='current')
    cur_rec_path = os.path.join(home_new, 'files', 'phase1', 'processed', cur_rec)
    with open(cur_rec_path, 'wb') as f:
        f.write(b'not a pickle')

    dh.moveUploadedData()
    assert not os.path.exists(cur_rec_path)
    assert dh.trajectory_db.getTrajStatus('T_BADREC') == 1
    assert dh.trajectory_db.getClaimToken('T_BADREC') == (None, None)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testAugmentedSameIdRequeuesDespiteOlderSubsetReceipt(tmp_path):
    """ Codex P2 on ae731d5a: an older A/B completion receipt sharing the same traj_id must not suppress
        requeueMissingPhase1Inputs() for an augmented A/B/C trajectory whose phase1 input was never queued.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [])

    jdt = 2461011.5
    longname = '20261211_010000.000_CA'
    name = longname + '_trajectory.pickle'
    rel = os.path.join('trajectories', '2026', '202612', '20261211', longname, \
        '20261211_010000_trajectory.pickle')
    obs_ab = ['o1', 'o2']
    obs_abc = ['o1', 'o2', 'o3']

    # Install an old A/B receipt in phase1/processed/ for T_AUG
    proc_dir = os.path.join(dh.phase1_dir, 'processed')
    os.makedirs(proc_dir, exist_ok=True)
    old_rec_name = makeDispatchedPhase1Name(name, 'T_AUG', token='tok1') + '-node2'
    savePickle(_fakeTraj('T_AUG', longname, jdt_ref=jdt, obs_ids=obs_ab), proc_dir, old_rec_name)

    # Save augmented A/B/C trajectory on disk and record status=1, phase_1_only=1 with no queued input
    out_dir = os.path.join(dh.output_dir, os.path.dirname(rel))
    savePickle(_fakeTraj('T_AUG', longname, jdt_ref=jdt, obs_ids=obs_abc), out_dir, os.path.basename(rel))
    old_mtime = time.time() - 3600
    os.utime(os.path.join(out_dir, os.path.basename(rel)), (old_mtime, old_mtime))
    _addTrajRow(dh, 'T_AUG', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=obs_abc)

    # Requeue must recognize that the installed receipt only covers A/B and queue A/B/C
    dh.requeueMissingPhase1Inputs([jdt - 0.5, jdt + 0.5], min_age_s=60)
    assert os.path.isfile(os.path.join(dh.phase1_dir, name))
    assert set(loadPickle(dh.phase1_dir, name).obs_ids) == set(obs_abc)

    # Once a receipt covering A/B/C is installed, requeue must NOT queue T_AUG again
    os.remove(os.path.join(dh.phase1_dir, name))
    new_rec_name = makeDispatchedPhase1Name(name, 'T_AUG', token='tok2') + '-node2'
    savePickle(_fakeTraj('T_AUG', longname, jdt_ref=jdt, obs_ids=obs_abc), proc_dir, new_rec_name)
    dh.requeueMissingPhase1Inputs([jdt - 0.5, jdt + 0.5], min_age_s=60)
    assert not os.path.exists(os.path.join(dh.phase1_dir, name))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testClaimedTrajFolderRestoredAfterListdirError(tmp_path, monkeypatch):
    """ Codex P2 on 54a16b8d: a transient OSError while listing a claimed trajectory upload folder must
        restore its original upload name so a long-running parent retries and installs it on the next pass.
    """

    import wmpl.Trajectory.CorrelateRMS as crms_mod

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    dh.remote_data_handler.nodes[-1].capacity = 0
    files_dir = os.path.join(home, 'files')

    jdt = 2461012.5
    longname = '20261212_010000.000_CA'
    name = longname + '_trajectory.pickle'
    rel = os.path.join('trajectories', '2026', '202612', '20261212', longname, \
        '20261212_010000_trajectory.pickle')
    _addTrajRow(dh, 'T_LISTERR', jdt, status=1, phase_1_only=1, rel_path=rel, obs_ids=['o1', 'o2'])

    dh.saveCandOrTraj(_fakeTraj('T_LISTERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), name, 'phase1')
    _, tok = dh.trajectory_db.getClaimToken('T_LISTERR')
    disp_name = makeDispatchedPhase1Name(name, 'T_LISTERR', token=tok)

    mc_traj = _fakeTraj('T_LISTERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=False)
    mc_traj.assignment_token = tok
    mc_traj.state_vect_mini = np.array([0.0, 0.0, 6471000.0])
    mc_traj.radiant_eci_mini = np.array([0.0, 0.0, 1.0])
    mc_traj.v_init = 30000.0
    mc_traj.v_avg = 29000.0
    mc_traj.rbeg_lat = 0.7
    mc_traj.rbeg_lon = -1.4
    mc_traj.rbeg_ele = 100000.0
    mc_traj.rbeg_jd = jdt
    mc_traj.rend_lat = 0.7
    mc_traj.rend_lon = -1.4
    mc_traj.rend_ele = 85000.0
    mc_traj.rend_jd = jdt + 0.5/86400.0
    mc_traj.gravity_factor = 0.0
    mc_traj.v0z = -20000.0

    up_dir = os.path.join(files_dir, 'trajectories', longname)
    os.makedirs(up_dir, exist_ok=True)
    savePickle(mc_traj, up_dir, '20261212_010000_trajectory.pickle')
    open(os.path.join(up_dir, UPLOAD_COMPLETE_MARKER), 'w').close()

    rec_traj = _fakeTraj('T_LISTERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    rec_traj.assignment_token = tok
    savePickle(rec_traj, os.path.join(files_dir, 'phase1', 'processed'), disp_name)

    # Pass 1: fail os.listdir on the claimed upload folder once
    orig_listdir = crms_mod.os.listdir
    fail_once = {'active': True}

    def _flakyListdir(path):
        if fail_once['active'] and ('.importing_' in str(path)) and (longname in str(path)):
            fail_once['active'] = False
            raise OSError('transient NFS error')
        return orig_listdir(path)

    monkeypatch.setattr(crms_mod.os, 'listdir', _flakyListdir)
    dh.moveUploadedData(verbose=False)

    # Folder must be restored to its original name with claim and receipt preserved
    assert os.path.isdir(up_dir)
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'processed', disp_name))
    assert dh.trajectory_db.getClaimToken('T_LISTERR') == ('node2', tok)

    # Pass 2: healthy pass installs the trajectory and finalizes the receipt
    dh.moveUploadedData(verbose=False)
    assert not os.path.exists(up_dir)
    assert os.path.isfile(os.path.join(dh.output_dir, rel))
    assert dh.trajectory_db.getClaimToken('T_LISTERR') == (None, None)
    row = dh.trajectory_db.dbhandle.execute( \
        "select status, phase_1_only from trajectories where traj_id='T_LISTERR'").fetchone()
    assert row == (1, 0)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testExactDuplicateRemovalReleasesUnusedIgnoredObservations(tmp_path):
    """ Codex P2 on 54a16b8d: removing an exact-obs_ids duplicate must unpair ignored observations that
        are no longer referenced by any remaining active or claimed trajectory.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [])

    dt_ref = datetime.datetime(2026, 12, 12, 2, 0, 0, tzinfo=datetime.timezone.utc)
    jdt1 = datetime2JD(dt_ref)
    jdt2 = jdt1 + 1.0/86400.0
    ln1 = '20261212_020000.000_CA'
    ln2 = '20261212_020001.000_CA'
    rel1 = os.path.join('trajectories', '2026', '202612', '20261212', ln1, \
        '20261212_020000_trajectory.pickle')
    rel2 = os.path.join('trajectories', '2026', '202612', '20261212', ln2, \
        '20261212_020001_trajectory.pickle')

    savePickle(_fakeTraj('T_DUP1', ln1, jdt_ref=jdt1, obs_ids=['oA', 'oB']), \
        os.path.join(dh.output_dir, os.path.dirname(rel1)), os.path.basename(rel1))
    savePickle(_fakeTraj('T_DUP2', ln2, jdt_ref=jdt2, obs_ids=['oA', 'oB']), \
        os.path.join(dh.output_dir, os.path.dirname(rel2)), os.path.basename(rel2))

    _addTrajRow(dh, 'T_DUP1', jdt1, status=1, phase_1_only=0, rel_path=rel1, obs_ids=['oA', 'oB'], \
        ign_obs_ids=['oC'])
    _addTrajRow(dh, 'T_DUP2', jdt2, status=1, phase_1_only=0, rel_path=rel2, obs_ids=['oA', 'oB'], \
        ign_obs_ids=['oD'])
    dh.observations_db.addPairedObservations(['oA', 'oB', 'oC', 'oD'], [jdt1, jdt1, jdt1, jdt2])

    dh.updateTrajectoryDatabase(dt_range=[dt_ref - datetime.timedelta(hours=1), \
        dt_ref + datetime.timedelta(hours=1)])

    assert dh.trajectory_db.getTrajStatus('T_DUP1') == 0
    assert dh.trajectory_db.getTrajStatus('T_DUP2') == 1
    assert dh.checkIfObsPaired('oA') is True
    assert dh.checkIfObsPaired('oB') is True
    assert dh.checkIfObsPaired('oD') is True
    assert dh.checkIfObsPaired('oC') is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testAgedQueuedCandidateSurvivesPurgeAndLoads(tmp_path):
    """ Codex P2 on cd980959: a queued candidate older than the candidate generator's retention window must
        be preserved when keep_ids is passed and still load cleanly even if an external purge deleted its row.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    old_dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=10)
    old_jdt = datetime2JD(old_dt)
    cand_id = '20261201_000000_000000_CA_12345678'
    cand_file = cand_id + '.pickle'
    obs_list = [ \
        (types.SimpleNamespace(jdt_ref=old_jdt, id='CA0001_old_1'), \
            types.SimpleNamespace(station_code='CA0001', id='CA0001_old_1'), None), \
        (types.SimpleNamespace(jdt_ref=old_jdt, id='CA0002_old_2'), \
            types.SimpleNamespace(station_code='CA0002', id='CA0002_old_2'), None)]

    savePickle(obs_list, dh.candidate_dir, cand_file)
    assert dh.candidate_db.checkAndAddCand(cand_id, old_dt.timestamp(), ['CA0001_old_1', 'CA0002_old_2'])

    # Retention purge with keep_ids protects the queued candidate row
    keep_jd = datetime2JD(datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=6))
    assert dh.candidate_db.purgeCandDatabase(archdate_jd=keep_jd, keep_ids=[cand_id]) is True
    assert dh.candidate_db.hasCandidate(cand_id) is True

    # Even if an external purge removed the row, loadCandidates reconstructs and claims it
    assert dh.candidate_db.purgeCandDatabase(archdate_jd=keep_jd) is True
    assert dh.candidate_db.hasCandidate(cand_id) is False

    loaded = dh.loadCandidates()
    assert len(loaded) == 1
    assert dh.candidate_db.isBeingProcessed(cand_id) is True

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def _writeFreshCandidate(dh, cand_id, event_dt, station_codes):
    """ Write a candidate pickle into the candidates folder without adding its database row, as a candidate
        copied from another process or node.

    Arguments:
        dh: [RMSDataHandle] Data handle whose candidates folder is written to.
        cand_id: [str] Candidate ID.
        event_dt: [datetime] Time of the meteor.
        station_codes: [list] Station codes of the observations.

    Return:
        obs_ids: [list] Observation IDs of the candidate.
    """

    jdt = datetime2JD(event_dt)
    obs_ids = ['{:s}_{:s}'.format(code, cand_id) for code in station_codes]
    obs_list = [(types.SimpleNamespace(jdt_ref=jdt, id=obs_id), \
        types.SimpleNamespace(station_code=code, id=obs_id), None) \
        for code, obs_id in zip(station_codes, obs_ids)]
    savePickle(obs_list, dh.candidate_dir, cand_id + '.pickle')

    return obs_ids



def testFreshCandidatesAreClaimedWithAnEmptyCandidateDatabase(tmp_path):
    """ A simple-solution process with its own empty candidate database, given candidate files written a moment
        ago for meteors of the last minutes (as a UKMON container), loads and claims all of them.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    now = datetime.datetime.now(datetime.timezone.utc)
    cand_ids = ['20261212_02000{:d}_000000_CA_1234567{:d}'.format(i, i) for i in range(3)]
    for i, cand_id in enumerate(cand_ids):
        _writeFreshCandidate(dh, cand_id, now - datetime.timedelta(seconds=i), ['CA0001', 'CA0002'])

    # The files are younger than a second when they are loaded
    for cand_id in cand_ids:
        assert time.time() - os.path.getmtime(os.path.join(dh.candidate_dir, cand_id + '.pickle')) < 1.0

    loaded = dh.loadCandidates()

    assert len(loaded) == 3
    for cand_id in cand_ids:
        assert dh.candidate_db.hasCandidate(cand_id) is True
        assert dh.candidate_db.isBeingProcessed(cand_id) is True

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testCandidateClaimedByAnotherProcessIsNotLoaded(tmp_path):
    """ A candidate whose row is claimed by another process is skipped, and its claim is left alone. """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    now = datetime.datetime.now(datetime.timezone.utc)
    cand_id = '20261212_020000_000000_CA_12345678'
    obs_ids = _writeFreshCandidate(dh, cand_id, now, ['CA0001', 'CA0002'])
    assert dh.candidate_db.checkAndAddCand(cand_id, now.timestamp(), obs_ids)
    assert dh.candidate_db.markBeingProcessed(cand_id, owner='other') is True

    assert dh.loadCandidates() == []
    row = dh.candidate_db.dbhandle.execute('select status, claim_owner from candidates where cand_id=?', \
        (cand_id,)).fetchone()
    assert tuple(row) == (2, 'other')

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testExplicitTimeRangeLimitsTheLoadedCandidates(tmp_path):
    """ A simple-solution process given a time range loads only the queued candidates inside it, while a
        process in the auto mode also loads the older ones.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)

    # Queue one candidate before, one inside and one after the time range
    dt_beg = datetime.datetime(2026, 12, 10, 0, 0, 0, tzinfo=datetime.timezone.utc)
    dt_end = datetime.datetime(2026, 12, 11, 0, 0, 0, tzinfo=datetime.timezone.utc)
    old_id = '20261209_120000_000000_CA_12345670'
    in_id = '20261210_120000_000000_CA_12345671'
    future_id = '20261211_120000_000000_CA_12345672'
    _writeFreshCandidate(dh, old_id, dt_beg - datetime.timedelta(hours=12), ['CA0001', 'CA0002'])
    _writeFreshCandidate(dh, in_id, dt_beg + datetime.timedelta(hours=12), ['CA0001', 'CA0002'])
    _writeFreshCandidate(dh, future_id, dt_end + datetime.timedelta(hours=12), ['CA0001', 'CA0002'])

    # Only the candidate inside the given time range is loaded and claimed
    dh.auto_mode = None
    dh.dt_range = [dt_beg, dt_end]
    loaded = dh.loadCandidates()

    assert len(loaded) == 1
    assert dh.loaded_cand_files == {0: in_id + '.pickle'}
    assert dh.candidate_db.isBeingProcessed(in_id) is True
    assert dh.candidate_db.isBeingProcessed(old_id) is False
    assert dh.candidate_db.isBeingProcessed(future_id) is False

    # The auto mode also solves the older candidates left in the queue
    dh.auto_mode = 5.0
    loaded = dh.loadCandidates()

    assert len(loaded) == 1
    assert dh.loaded_cand_files == {0: old_id + '.pickle'}
    assert dh.candidate_db.isBeingProcessed(old_id) is True
    assert dh.candidate_db.isBeingProcessed(future_id) is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testTimeRangeUsesTheEarliestRetainedDetection(tmp_path):
    """ A candidate whose shared reference time belongs to an observation removed from it, before the
        beginning of the time range, is loaded when its retained detections are inside the range, and one
        whose reference time is inside the range but whose retained detections are after its end is not.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)

    # The reference time is before midnight, the retained detections are after it
    dt_beg = datetime.datetime(2026, 12, 10, 0, 0, 0, tzinfo=datetime.timezone.utc)
    dt_end = datetime.datetime(2026, 12, 11, 0, 0, 0, tzinfo=datetime.timezone.utc)
    cand_id = '20261210_000000_100000_CA_12345673'
    jdt = datetime2JD(dt_beg - datetime.timedelta(seconds=0.2))
    obs_list = []
    for i, code in enumerate(['CA0001', 'CA0002']):
        obs_id = '{:s}_{:s}'.format(code, cand_id)
        ref_dt = dt_beg + datetime.timedelta(seconds=0.1*(i + 1))
        obs_list.append((types.SimpleNamespace(jdt_ref=jdt, id=obs_id), \
            types.SimpleNamespace(station_code=code, id=obs_id, reference_dt=ref_dt), None))
    savePickle(obs_list, dh.candidate_dir, cand_id + '.pickle')

    # The reference time is before the end of the range, the retained detections are after it
    late_id = '20261211_000000_100000_CA_12345674'
    jdt_late = datetime2JD(dt_end - datetime.timedelta(seconds=0.2))
    obs_list = []
    for i, code in enumerate(['CA0001', 'CA0002']):
        obs_id = '{:s}_{:s}'.format(code, late_id)
        ref_dt = dt_end + datetime.timedelta(seconds=0.1*(i + 1))
        obs_list.append((types.SimpleNamespace(jdt_ref=jdt_late, id=obs_id), \
            types.SimpleNamespace(station_code=code, id=obs_id, reference_dt=ref_dt), None))
    savePickle(obs_list, dh.candidate_dir, late_id + '.pickle')

    # Only the first candidate is loaded for a time range beginning at midnight
    dh.auto_mode = None
    dh.dt_range = [dt_beg, dt_end]
    loaded = dh.loadCandidates()

    assert len(loaded) == 1
    assert dh.loaded_cand_files == {0: cand_id + '.pickle'}

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testSolverAndCandidateFinderDoNotSolveACandidateTwice(tmp_path):
    """ When a solver takes a candidate file before the candidate finder has written its row, the finder's
        later row does not release the claim, and the candidate is not loaded a second time.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    # The finder has written the pickle, but not yet its row
    now = datetime.datetime.now(datetime.timezone.utc)
    cand_id = '20261212_020000_000000_CA_12345678'
    obs_ids = _writeFreshCandidate(dh, cand_id, now, ['CA0001', 'CA0002'])

    assert len(dh.loadCandidates()) == 1

    # The finder then records the candidate, which must not undo the solver's claim
    assert dh.candidate_db.checkAndAddCand(cand_id, now.timestamp(), obs_ids) is False
    assert dh.candidate_db.isBeingProcessed(cand_id) is True

    # Another pass of a solver does not take it again
    assert dh.loadCandidates() == []

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testSecondPassSkipsSolvedCandidates(tmp_path):
    """ A second pass on the same database loads nothing: claimed candidates are skipped, and solved ones have
        been moved to the processed folder.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    now = datetime.datetime.now(datetime.timezone.utc)
    cand_ids = ['20261212_02000{:d}_000000_CA_1234567{:d}'.format(i, i) for i in range(2)]
    for cand_id in cand_ids:
        _writeFreshCandidate(dh, cand_id, now, ['CA0001', 'CA0002'])

    assert len(dh.loadCandidates()) == 2

    # While the first pass still holds the claims
    assert dh.loadCandidates() == []

    # After the first pass has solved them
    for cand_id in cand_ids:
        dh.markCandAsProcessed(cand_id)
    assert glob.glob(os.path.join(dh.candidate_dir, '*.pickle')) == []
    assert len(glob.glob(os.path.join(dh.candidate_dir, 'processed', '*.pickle'))) == 2
    assert dh.loadCandidates() == []

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testCandidateBeingWrittenIsNotLoaded(tmp_path):
    """ A candidate file still being written by the candidate finder has a temporary name, so it is not
        loaded or claimed until it is complete.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    # A partly written temporary file, as savePickle leaves while writing
    with open(os.path.join(dh.candidate_dir, '_tmp_' + 'a'*32), 'wb') as f:
        f.write(b'\x80\x02]q\x00')

    assert dh.loadCandidates() == []
    assert dh.candidate_db.dbhandle.execute('select count(*) from candidates').fetchone()[0] == 0

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testStaleLocalClaimIsReleasedOnlyAtStartup(tmp_path):
    """ A candidate claimed by a process which died is skipped until a simple-solution process starts and
        clears the local claims, while a claim of a remote node is kept.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    now = datetime.datetime.now(datetime.timezone.utc)
    local_id = '20261212_020000_000000_CA_12345678'
    remote_id = '20261212_020001_000000_CA_12345679'
    for cand_id, owner in [(local_id, 'local'), (remote_id, 'node1')]:
        obs_ids = _writeFreshCandidate(dh, cand_id, now, ['CA0001', 'CA0002'])
        assert dh.candidate_db.checkAndAddCand(cand_id, now.timestamp(), obs_ids)
        assert dh.candidate_db.markBeingProcessed(cand_id, owner=owner) is True

    assert dh.loadCandidates() == []

    # The startup of a simple-solution process releases the local claim only
    dh.candidate_db.clearProcessingFlag()
    loaded = dh.loadCandidates()
    assert len(loaded) == 1
    assert dh.loaded_cand_files[0] == local_id + '.pickle'
    assert dh.candidate_db.getClaimOwner(remote_id) == 'node1'

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testCorruptCandidateIsSkipped(tmp_path, caplog):
    """ A truncated candidate pickle is logged and skipped, no row is added for it, and the other candidates
        are loaded.
    """

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE1)
    dh.dt_range = None

    now = datetime.datetime.now(datetime.timezone.utc)
    good_id = '20261212_020001_000000_CA_12345679'
    _writeFreshCandidate(dh, good_id, now, ['CA0001', 'CA0002'])

    # Truncate a copy of a valid candidate
    bad_id = '20261212_020000_000000_CA_12345678'
    with open(os.path.join(dh.candidate_dir, good_id + '.pickle'), 'rb') as f:
        data = f.read()
    with open(os.path.join(dh.candidate_dir, bad_id + '.pickle'), 'wb') as f:
        f.write(data[:len(data)//2])

    with caplog.at_level(logging.INFO):
        loaded = dh.loadCandidates()

    assert len(loaded) == 1
    assert dh.loaded_cand_files[0] == good_id + '.pickle'
    assert dh.candidate_db.hasCandidate(bad_id) is False
    assert 'Candidate {}.pickle unable to be loaded'.format(bad_id) in caplog.text

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testStageLockRefusesASecondCorrelatorOfTheSameStage(tmp_path):
    """ A correlator does not lock a stage which another correlator still runs on the same database, as it
        would clear the claims of the other at startup and solve the same candidates again, and it releases
        the stages it had already locked. The other stages can still be locked.
    """

    from wmpl.Trajectory.CorrelateRMS import lockStages
    from wmpl.Utils.OSTools import lockFileProcess, unlockFileProcess
    from wmpl.Utils.Tests.LockTestHelpers import holdLock

    db_dir = str(tmp_path)

    # Another simple-solution process runs on the database
    holder = holdLock(os.path.join(db_dir, '.stage_simple.lock'), 60.0)
    try:
        assert lockStages(db_dir, 5, wait=1.0) is None
        assert lockStages(db_dir, 1, wait=1.0) is None

        # The candidate stage locked before the refused simple stage was released, so another process can
        #   take it
        probe = holdLock(os.path.join(db_dir, '.stage_cands.lock'), 0.1)
        probe.wait()

        # The candidate and Monte Carlo stages alone can be locked
        stage_locks = lockStages(db_dir, 4 + 2, wait=1.0)
        assert stage_locks is not None
        assert len(stage_locks) == 2
        for lock_file in stage_locks:
            unlockFileProcess(lock_file)

    finally:
        holder.kill()
        holder.wait()



def testStageLockWaitsForThePreviousCorrelatorToExit(tmp_path):
    """ A correlator restarted while the previous one is still exiting waits for it instead of failing, also
        when the previous one left a forked worker running.
    """

    from wmpl.Trajectory.CorrelateRMS import lockStages
    from wmpl.Utils.OSTools import unlockFileProcess
    from wmpl.Utils.Tests.LockTestHelpers import holdLock

    db_dir = str(tmp_path)

    # The previous process exits after 2 s, leaving a forked worker running
    holder = holdLock(os.path.join(db_dir, '.stage_simple.lock'), 2.0, fork_worker=hasattr(os, 'fork'))

    t_start = time.time()
    stage_locks = lockStages(db_dir, 5, wait=30.0)
    assert stage_locks is not None
    assert time.time() - t_start < 25.0
    for lock_file in stage_locks:
        unlockFileProcess(lock_file)

    holder.wait()



def testCorrelatorWaitsForThePreviousCorrelatorOfTheSameStage(tmp_path):
    """ The correlator started while another one runs the same stage on the database says it waits, and runs
        once the other exits.
    """

    from wmpl.Utils.Tests.LockTestHelpers import holdLock, wmplEnv

    data_dir = str(tmp_path/'data')
    db_dir = str(tmp_path/'db')
    os.makedirs(data_dir)
    os.makedirs(db_dir)

    # The previous simple-solution process exits after 20 s, longer than the correlator takes to start
    holder = holdLock(os.path.join(db_dir, '.stage_simple.lock'), 20.0)

    res = subprocess.run([sys.executable, '-m', 'wmpl.Trajectory.CorrelateRMS', data_dir, '--dbdir', db_dir, \
        '--outdir', str(tmp_path/'out'), '--logdir', str(tmp_path/'log'), '--mcmode', '1'], env=wmplEnv(), \
        capture_output=True, text=True, timeout=300)
    holder.wait()

    assert "Another correlator is running the simple stage" in res.stdout
    assert "waiting up to" in res.stdout
    assert "Another correlator is already running" not in res.stdout



class PosixRenameSFTP(FakeSFTP):
    """ FakeSFTP whose server supports the atomic posix-rename extension, recording every removed file. """

    def __init__(self, root):
        FakeSFTP.__init__(self, root)
        self.removed = []



    def posix_rename(self, a, b):
        os.replace(self._p(a), self._p(b))



    def remove(self, p):
        self.removed.append(p)
        FakeSFTP.remove(self, p)



def testVersionReportIsReplacedWithoutBeingRemoved(tmp_path):
    """ A child refreshing its solver version report replaces the file in one step, so the parent never finds
        it missing in between.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node1')
    rh, _ = _makeChild(base, 'node1', home)
    rh.sftp_client = PosixRenameSFTP(home)

    report_path = os.path.join(home, 'files', SOLVER_VERSION_FILE)
    assert os.path.isfile(report_path)

    rh._reportSolverVersionOpen()

    assert os.path.isfile(report_path)
    assert posixpath.join('files', SOLVER_VERSION_FILE) not in rh.sftp_client.removed
    with open(report_path) as f:
        assert json.load(f)['solver_version'] == SOLVER_VERSION



def testSnapshotReplaceUnpairsDroppedIgnoredObservations(tmp_path):
    """ Codex P2 on cd980959: when an accepted mode-1 snapshot replaces a parent row at the same reference
        time and drops an old ignored observation ID, that dropped observation must be unpaired.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    dh = _makeParent(base, [('node1', home1, 200, 1)])

    jdt = 2461390.5
    ln_old = '20261216_000000.000_CA'
    ln_new = '20261216_000000.000_CA_new'
    rel_old = os.path.join('trajectories', '2026', '202612', '20261216', ln_old, \
        '20261216_000000_trajectory.pickle')
    rel_new = os.path.join('trajectories', '2026', '202612', '20261216', ln_new, \
        '20261216_000000_trajectory.pickle')

    # Parent holds A/B ignoring C, all marked paired
    _addTrajRow(dh, 'T_OLD', jdt, status=1, phase_1_only=1, rel_path=rel_old, obs_ids=['oA', 'oB'], \
        ign_obs_ids=['oC'])
    dh.observations_db.addPairedObservations(['oA', 'oB', 'oC'], [jdt, jdt, jdt])

    # Child uploads snapshot at the same jdt_ref using A/B and ignoring D (dropping C)
    cdir = os.path.join(base, 'child_db')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (jdt, 'T_NEW', rel_new, 1, json.dumps(['oA', 'oB']), json.dumps(['oD']), 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(home1, 'files', 'trajectories-r.db'))

    dh.moveUploadedData()

    assert dh.trajectory_db.getTrajStatus('T_NEW') == 2
    assert dh.checkIfObsPaired('oA') is True
    assert dh.checkIfObsPaired('oB') is True
    assert dh.checkIfObsPaired('oD') is True
    assert dh.checkIfObsPaired('oC') is False

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testPhase1LoaderLocksAndSkipsSupersededSameIdInput(tmp_path, monkeypatch):
    """ Codex P2 on 5450504b: loadPhase1Trajectories() must hold lockPublication() across loading,
        observation validation, and claiming so an obsolete same-ID A/B pickle is retired without claiming an
        augmented A/B/C database row.
    """

    import wmpl.Trajectory.CorrelateRMS as crms

    monkeypatch.setattr(crms, 'Trajectory', types.SimpleNamespace)

    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE2)
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'), exist_ok=True)

    jdt = 2461015.5
    longname = '20261215_010000.000_CA'
    pick_name = longname + '_trajectory.pickle'
    obs_ab = ['o1', 'o2']
    obs_abc = ['o1', 'o2', 'o3']

    monkeypatch.setattr(dh, 'generateTrajOutputDirectoryPath', \
        lambda traj, make_dirs=False: os.path.join(dh.output_dir, 'trajectories', longname))

    # Parent DB already holds augmented A/B/C row, while phase1_dir has an obsolete A/B pickle for the same ID
    _addTrajRow(dh, 'T_SAMEID', jdt, status=1, phase_1_only=1, obs_ids=obs_abc)
    savePickle(_fakeTraj('T_SAMEID', longname, jdt_ref=jdt, obs_ids=obs_ab), dh.phase1_dir, pick_name)

    lock_events = []
    orig_lock = dh.lockPublication
    orig_unlock = dh.unlockPublication

    def _trackLock():
        res = orig_lock()
        lock_events.append('lock')
        return res

    def _trackUnlock(lf):
        lock_events.append('unlock')
        return orig_unlock(lf)

    dh.lockPublication = _trackLock
    dh.unlockPublication = _trackUnlock

    dh.loadPhase1Trajectories()
    assert lock_events == ['lock', 'unlock']
    assert dh.phase1Trajectories == []
    assert dh.trajectory_db.getTrajStatus('T_SAMEID') == 1
    assert not os.path.exists(os.path.join(dh.phase1_dir, pick_name))
    assert os.path.isfile(os.path.join(dh.phase1_dir, 'processed', pick_name))

    # A current A/B/C pickle for the same ID loads and claims the row cleanly under the publication lock
    savePickle(_fakeTraj('T_SAMEID', longname, jdt_ref=jdt, obs_ids=obs_abc), dh.phase1_dir, pick_name)
    dh.loadPhase1Trajectories()
    assert lock_events == ['lock', 'unlock', 'lock', 'unlock']
    assert len(dh.phase1Trajectories) == 1
    assert dh.phase1Trajectories[0].traj_id == 'T_SAMEID'
    assert dh.trajectory_db.getTrajStatus('T_SAMEID') == 2

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testInstalledReceiptRecoveryChecksAssignmentToken(tmp_path):
    """ Codex P2 on 5450504b: releaseClaimsOfInstalledReceipts() must require a matching assignment_token
        before releasing a live claim on the same node, so an older receipt cannot clear a newer assignment.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    proc_dir = os.path.join(dh.phase1_dir, 'processed')
    os.makedirs(proc_dir, exist_ok=True)

    jdt = 2461016.5
    longname = '20261216_010000.000_CA'
    name = longname + '_trajectory.pickle'
    _addTrajRow(dh, 'T_RECTOK', jdt, status=2, phase_1_only=1, obs_ids=['o1', 'o2'], \
        claim_owner='node2', claim_token='tok_new')

    # Older receipt on the same node with a stale token must leave the newer claim intact
    old_rec = _fakeTraj('T_RECTOK', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'])
    old_rec.assignment_token = 'tok_old'
    old_name = makeDispatchedPhase1Name(name, 'T_RECTOK', token='tok_old') + '-node2'
    savePickle(old_rec, proc_dir, old_name)

    dh.releaseClaimsOfInstalledReceipts()
    assert dh.trajectory_db.getTrajStatus('T_RECTOK') == 2
    assert dh.trajectory_db.getClaimToken('T_RECTOK') == ('node2', 'tok_new')

    # Receipt matching the live token releases the claim
    new_rec = _fakeTraj('T_RECTOK', longname, jdt_ref=jdt, obs_ids=['o1', 'o2'])
    new_rec.assignment_token = 'tok_new'
    new_name = makeDispatchedPhase1Name(name, 'T_RECTOK', token='tok_new') + '-node2'
    savePickle(new_rec, proc_dir, new_name)

    dh.releaseClaimsOfInstalledReceipts()
    assert dh.trajectory_db.getTrajStatus('T_RECTOK') == 1
    assert dh.trajectory_db.getClaimToken('T_RECTOK') == (None, None)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testFailedInprogressRenameRetriedOnCollectAndPoll(tmp_path, monkeypatch):
    """ Codex P2 on 5450504b: transient SFTP rename failures moving a downloaded input into inprogress/ must
        be retried during collectRemoteData() and during isInputStillInProgress() polling so active jobs gain
        inprogress/ heartbeat protection.
    """

    monkeypatch.setattr(rdh_mod.time, 'sleep', lambda s: None)
    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    rh, cout = _makeChild(base, 'node2', home)
    files_dir = os.path.join(home, 'files')

    # Part A: one transient rename failure during collectRemoteData() is retried and succeeds
    jdt1 = 2461017.5
    ln1 = '20261217_010000.000_CA'
    name1 = ln1 + '_trajectory.pickle'
    _addTrajRow(dh, 'T_REN1', jdt1, status=1, phase_1_only=1, obs_ids=['o1', 'o2'])
    dh.saveCandOrTraj(_fakeTraj('T_REN1', ln1, jdt_ref=jdt1, obs_ids=['o1', 'o2']), name1, 'phase1')
    _, tok1 = dh.trajectory_db.getClaimToken('T_REN1')
    disp1 = makeDispatchedPhase1Name(name1, 'T_REN1', token=tok1)

    orig_rename = FakeSFTP.rename
    fail_budget = {'n': 1}

    def _flakyRename(self, src, dst):
        if (posixpath.join('', 'inprogress', '') in dst) and (fail_budget['n'] > 0):
            fail_budget['n'] -= 1
            raise OSError('transient SFTP rename error')
        return orig_rename(self, src, dst)

    monkeypatch.setattr(FakeSFTP, 'rename', _flakyRename)
    assert rh.collectRemoteData('phase1', cout) is True
    assert fail_budget['n'] == 0
    assert os.path.isfile(os.path.join(files_dir, 'phase1', 'inprogress', disp1))
    assert not os.path.exists(os.path.join(files_dir, 'phase1', disp1))

    # Part B: all collect retries fail, leaving the file in top-level queue; active polling promotes it and
    #   protects it against reclamation
    jdt2 = 2461017.6
    ln2 = '20261217_020000.000_CA'
    name2 = ln2 + '_trajectory.pickle'
    _addTrajRow(dh, 'T_REN2', jdt2, status=1, phase_1_only=1, obs_ids=['o3', 'o4'])
    dh.saveCandOrTraj(_fakeTraj('T_REN2', ln2, jdt_ref=jdt2, obs_ids=['o3', 'o4']), name2, 'phase1')
    _, tok2 = dh.trajectory_db.getClaimToken('T_REN2')
    disp2 = makeDispatchedPhase1Name(name2, 'T_REN2', token=tok2)

    fail_budget['n'] = 5
    assert rh.collectRemoteData('phase1', cout) is True
    top_file = os.path.join(files_dir, 'phase1', disp2)
    inprog_file = os.path.join(files_dir, 'phase1', 'inprogress', disp2)
    assert os.path.isfile(top_file)
    assert not os.path.exists(inprog_file)

    # Clear fault and backdate file + heartbeat; active child polling promotes it and refreshes heartbeat
    fail_budget['n'] = 0
    old = time.time() - 7*3600
    os.utime(top_file, (old, old))
    os.utime(os.path.join(files_dir, HEARTBEAT_FILE), (old, old))

    dh_child = RMSDataHandle.__new__(RMSDataHandle)
    dh_child.remote_data_handler = rh
    assert dh_child.isRemoteInputActive('phase1', disp2) is True
    assert os.path.isfile(inprog_file)
    assert not os.path.exists(top_file)
    dh.checkAndRedistribCands(wait_time=6)
    assert os.path.isfile(inprog_file)
    assert dh.trajectory_db.getClaimToken('T_REN2') == ('node2', tok2)

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRemoteDispatchSkipsAndRetiresSupersededSameIdInput(tmp_path):
    """ Codex P2 on f0d90b64: remote MC dispatch must check observation identity before claiming, retiring an
        earlier-named obsolete same-ID A/B pickle and dispatching the augmented A/B/C pickle instead.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'), exist_ok=True)
    node_ph1 = os.path.join(home, 'files', 'phase1')

    jdt = 2461018.5
    ln_ab = '20261218_010000.000_CA'
    ln_abc = '20261218_010000.500_CA'
    pick_ab = ln_ab + '_trajectory.pickle'
    pick_abc = ln_abc + '_trajectory.pickle'
    obs_ab = ['o1', 'o2']
    obs_abc = ['o1', 'o2', 'o3']

    # Parent DB holds augmented A/B/C while local phase1/ has both obsolete A/B and newer A/B/C
    _addTrajRow(dh, 'T_REM_AUG', jdt, status=1, phase_1_only=1, obs_ids=obs_abc)
    savePickle(_fakeTraj('T_REM_AUG', ln_ab, jdt_ref=jdt, obs_ids=obs_ab), dh.phase1_dir, pick_ab)
    savePickle(_fakeTraj('T_REM_AUG', ln_abc, jdt_ref=jdt, obs_ids=obs_abc), dh.phase1_dir, pick_abc)

    dh.checkAndRedistribCands()

    # Obsolete A/B input must be retired locally; augmented A/B/C must be dispatched and claimed
    assert not os.path.exists(os.path.join(dh.phase1_dir, pick_ab))
    assert os.path.isfile(os.path.join(dh.phase1_dir, 'processed', pick_ab))
    assert not os.path.exists(os.path.join(dh.phase1_dir, pick_abc))
    dispatched = [f for f in os.listdir(node_ph1) if f.endswith('.pickle')]
    assert len(dispatched) == 1
    sent_traj = loadPickle(node_ph1, dispatched[0])
    assert set(sent_traj.obs_ids) == set(obs_abc)
    owner, tok = dh.trajectory_db.getClaimToken('T_REM_AUG')
    assert owner == 'node2'
    assert tok and (sent_traj.assignment_token == tok)

    # Direct saveCandOrTraj() must also refuse to claim or dispatch a superseded same-ID subset
    dh.trajectory_db.unmarkBeingProcessed('T_REM_AUG')
    os.remove(os.path.join(node_ph1, dispatched[0]))
    assert dh.saveCandOrTraj(_fakeTraj('T_REM_AUG', ln_ab, jdt_ref=jdt, obs_ids=obs_ab), pick_ab, \
        'phase1') is False
    assert dh.trajectory_db.getTrajStatus('T_REM_AUG') == 1
    assert [f for f in os.listdir(node_ph1) if f.endswith('.pickle')] == []

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRemoteDispatchKeepsBoundSolutionsForTheParent(tmp_path):
    """ A simple solution bound to the Earth is not given to a Monte Carlo child, which would drop it, but is
        kept for the Monte Carlo stage of the parent, which routes it to the geocentric pipeline.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')
    node_ph1 = os.path.join(home, 'files', 'phase1')

    # One solution bound to the Earth and one heliocentric meteor, both queued for the Monte Carlo stage
    jdt = 2461018.5
    for traj_id, longname, v_inf in [('T_BOUND', '20261218_010000.000_CA', 8000.0), \
            ('T_HELIO', '20261218_020000.000_CA', 30000.0)]:

        traj = _fakeTraj(traj_id, longname, jdt_ref=jdt, obs_ids=[traj_id + '_1', traj_id + '_2'])
        traj.orbit = Orbit()
        traj.orbit.v_inf = v_inf
        traj.orbit.ra_g = None if v_inf < 11000.0 else 1.0
        _addTrajRow(dh, traj_id, jdt, status=1, phase_1_only=1, obs_ids=traj.obs_ids)
        savePickle(traj, dh.phase1_dir, longname + '_trajectory.pickle')
        jdt += 0.01

    dh.checkAndRedistribCands()

    # Only the heliocentric meteor goes to the child, the bound object stays unclaimed in the local queue
    dispatched = [f for f in os.listdir(node_ph1) if f.endswith('.pickle')]
    assert len(dispatched) == 1
    assert loadPickle(node_ph1, dispatched[0]).traj_id == 'T_HELIO'
    assert os.path.isfile(os.path.join(dh.phase1_dir, '20261218_010000.000_CA_trajectory.pickle'))
    assert dh.trajectory_db.getTrajStatus('T_BOUND') == 1

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testRequeuePreservesRemoteClaimOnInprogressListdirError(tmp_path, monkeypatch):
    """ Codex P2 on f0d90b64: an OSError listing a remote node's phase1/inprogress directory during
        requeueMissingPhase1Inputs() must defer orphan reclamation and keep the live claim and token intact.
    """

    import wmpl.Trajectory.CorrelateRMS as crms_mod

    base = str(tmp_path)
    home = _makeNodeHome(base, 'node2')
    dh = _makeParent(base, [('node2', home, 200, 2)])

    jdt = 2461019.5
    longname = '20261219_010000.000_CA'
    name = longname + '_trajectory.pickle'
    rel = os.path.join('trajectories', '2026', '202612', '20261219', longname, \
        '20261219_010000_trajectory.pickle')
    out_dir = os.path.join(dh.output_dir, os.path.dirname(rel))
    savePickle(_fakeTraj('T_IOERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), out_dir, \
        os.path.basename(rel))
    old_mtime = time.time() - 3600
    os.utime(os.path.join(out_dir, os.path.basename(rel)), (old_mtime, old_mtime))

    _addTrajRow(dh, 'T_IOERR', jdt, status=2, phase_1_only=1, rel_path=rel, obs_ids=['o1', 'o2'], \
        claim_owner='node2', claim_token='tok_live')
    inprog_dir = os.path.join(home, 'files', 'phase1', 'inprogress')
    disp_name = makeDispatchedPhase1Name(name, 'T_IOERR', token='tok_live')
    savePickle(_fakeTraj('T_IOERR', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), inprog_dir, disp_name)

    orig_listdir = crms_mod.os.listdir

    def _failInprogListdir(path):
        if os.path.normpath(str(path)) == os.path.normpath(inprog_dir):
            raise PermissionError('transient NFS permission/IO error')
        return orig_listdir(path)

    monkeypatch.setattr(crms_mod.os, 'listdir', _failInprogListdir)
    dh.requeueMissingPhase1Inputs([jdt - 0.5, jdt + 0.5], min_age_s=60)

    # Live claim and token must stay untouched when directory inspection failed
    assert dh.trajectory_db.getTrajStatus('T_IOERR') == 2
    assert dh.trajectory_db.getClaimToken('T_IOERR') == ('node2', 'tok_live')
    assert not os.path.exists(os.path.join(dh.phase1_dir, name))

    # Once inspection succeeds and the remote file is gone, the orphan claim is released and re-dispatched
    monkeypatch.setattr(crms_mod.os, 'listdir', orig_listdir)
    os.remove(os.path.join(inprog_dir, disp_name))
    dh.requeueMissingPhase1Inputs([jdt - 0.5, jdt + 0.5], min_age_s=60)
    new_owner, new_tok = dh.trajectory_db.getClaimToken('T_IOERR')
    assert new_owner == 'node2'
    assert new_tok and (new_tok != 'tok_live')
    requeued = [f for f in os.listdir(os.path.join(home, 'files', 'phase1')) if f.endswith('.pickle')]
    assert len(requeued) == 1
    assert new_tok in requeued[0]

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testShiftedTrajectoryRebuildOwnedAcrossBinEdge(monkeypatch):
    """ Codex P2 on f0d90b64: when timing estimation shifts an existing trajectory's jdt_ref across a bin
        edge from its raw detections, both the lookup window and rebuild ownership checks must agree so the
        owning bin rebuilds A/B/C instead of both bins rejecting it.
    """

    from wmpl.Trajectory.CorrelateEngine import MCMODE_SIMPLE
    from wmpl.Trajectory.Tests.test_CorrelateLocalPipeline import REF_DT, _MetObs, _TrajReduced, _FakeDH, \
        _PI, _makeCorrelator
    import wmpl.Trajectory.CorrelateEngine as ce_mod

    monkeypatch.setattr(ce_mod, 'PlaneIntersection', lambda o1, o2: _PI(30.0, 20.0, 12.0))
    pair_table = {
        frozenset(['CA0001', 'CA0002']): _PI(30.0, 20.0, 12.0),
        frozenset(['CA0001', 'CA0003']): _PI(30.0, 20.0, 12.0),
        frozenset(['CA0002', 'CA0003']): _PI(30.0, 20.0, 12.0),
    }

    bin1 = [REF_DT - datetime.timedelta(hours=1), REF_DT]
    bin2 = [REF_DT, REF_DT + datetime.timedelta(hours=1)]

    # Case A: raw A/B (+0.2s, +0.25s) and new C (+0.3s) are in bin2, while timing shifted jdt_ref to -0.3s
    a = _MetObs('CA0001', 0.2)
    b = _MetObs('CA0002', 0.25)
    c = _MetObs('CA0003', 0.3)
    tr_pre = _TrajReduced('TR_PRE', [a, b])
    tr_pre.jdt_ref = datetime2JD(REF_DT - datetime.timedelta(seconds=0.3))
    tr_pre.rbeg_jd = tr_pre.jdt_ref
    tr_pre.rend_jd = tr_pre.jdt_ref + 0.5/86400.0

    dh = _FakeDH([a, b, c], {tr_pre.traj_id: tr_pre}, [a.id, b.id])
    dh.getComputedTrajectories = lambda jd_beg, jd_end, inc_processing=False: [ \
        tr for tr in dh.trajs.values() if jd_beg <= tr.jdt_ref <= jd_end]
    dh.unpaired_observations = [c]
    tc = _makeCorrelator(dh, pair_table)

    # Bin 1 must leave TR_PRE intact and keep A/B paired
    tc.run(event_time_range=bin1, bin_time_range=bin1, mcmode=MCMODE_SIMPLE)
    assert 'TR_PRE' in dh.trajs
    assert dh.checkIfObsPaired(a.id) is True
    assert dh.checkIfObsPaired(b.id) is True
    assert dh.checkIfObsPaired(c.id) is False

    # Bin 2 must retrieve TR_PRE via the edge margin and rebuild A/B/C
    c.held_back = False
    c.processed = False
    tc.run(event_time_range=bin2, bin_time_range=bin2, mcmode=MCMODE_SIMPLE)
    assert ('solved', ['CA0001', 'CA0002', 'CA0003']) in dh.log
    assert 'TR_PRE' not in dh.trajs

    # Case B: raw A/B (-0.3s, -0.25s) in bin1 while timing shifted jdt_ref to +0.3s in bin2; bin1 owns it
    a2 = _MetObs('CA0001', -0.3)
    b2 = _MetObs('CA0002', -0.25)
    c2 = _MetObs('CA0003', 0.4)
    tr_post = _TrajReduced('TR_POST', [a2, b2])
    tr_post.jdt_ref = datetime2JD(REF_DT + datetime.timedelta(seconds=0.3))
    tr_post.rbeg_jd = tr_post.jdt_ref
    tr_post.rend_jd = tr_post.jdt_ref + 0.5/86400.0

    dh2 = _FakeDH([a2, b2, c2], {tr_post.traj_id: tr_post}, [a2.id, b2.id])
    dh2.getComputedTrajectories = lambda jd_beg, jd_end, inc_processing=False: [ \
        tr for tr in dh2.trajs.values() if jd_beg <= tr.jdt_ref <= jd_end]
    dh2.unpaired_observations = [c2]
    tc2 = _makeCorrelator(dh2, pair_table)

    tc2.run(event_time_range=bin1, bin_time_range=bin1, mcmode=MCMODE_SIMPLE)
    assert ('solved', ['CA0001', 'CA0002', 'CA0003']) in dh2.log
    assert 'TR_POST' not in dh2.trajs



def testDrainModeNodeImportsCompletedPhase1AndPreservesDispatchedInputs(tmp_path):
    """ Codex P2 on 8bc5a6c5: a drain-mode (stage 0) node must still have its completed mode-1 phase1
        outputs imported and queued while leaving any dispatched mode-2 inputs untouched for return.
    """

    base = str(tmp_path)
    home = _makeNodeHome(base, 'drain1')
    dh = _makeParent(base, [('drain1', home, 200, 0)])
    files_dir = os.path.join(home, 'files')

    # Completed mode-1 upload: snapshot + trajectory folder + phase1 pickle (no dispatch tag)
    jdt = 2461020.5
    ln1 = '20261220_010000.000_CA'
    ph1_name = ln1 + '_trajectory.pickle'
    rel1 = os.path.join('trajectories', '2026', '202612', '20261220', ln1, \
        '20261220_010000_trajectory.pickle')

    cdir = os.path.join(base, 'child_db_drain')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (jdt, 'T_DRAIN_PH1', rel1, 1, json.dumps(['o1', 'o2']), json.dumps([]), 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    os.rename(os.path.join(cdir, 'trajectories.db'), os.path.join(files_dir, 'trajectories-r.db'))

    tr1 = _fakeTraj('T_DRAIN_PH1', ln1, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    up_dir = os.path.join(files_dir, 'trajectories', ln1)
    os.makedirs(up_dir, exist_ok=True)
    savePickle(tr1, up_dir, '20261220_010000_trajectory.pickle')
    open(os.path.join(up_dir, UPLOAD_COMPLETE_MARKER), 'w').close()
    savePickle(tr1, os.path.join(files_dir, 'phase1'), ph1_name)

    # Dispatched mode-2 input sitting in the same drain node's phase1/ must NOT be imported as a mode-1 output
    jdt2 = 2461020.6
    ln2 = '20261220_020000.000_CA'
    disp2 = makeDispatchedPhase1Name(ln2 + '_trajectory.pickle', 'T_DRAIN_MC', token='tok_mc')
    _addTrajRow(dh, 'T_DRAIN_MC', jdt2, status=2, phase_1_only=1, obs_ids=['o3', 'o4'], \
        claim_owner='drain1', claim_token='tok_mc')
    savePickle(_fakeTraj('T_DRAIN_MC', ln2, jdt_ref=jdt2, obs_ids=['o3', 'o4']), \
        os.path.join(files_dir, 'phase1'), disp2)

    dh.moveUploadedData()

    assert os.path.isfile(os.path.join(dh.phase1_dir, ph1_name))
    assert not os.path.exists(os.path.join(files_dir, 'phase1', ph1_name))
    assert dh.trajectory_db.getTrajStatus('T_DRAIN_PH1') == 1
    assert os.path.isfile(os.path.join(files_dir, 'phase1', disp2))
    assert dh.trajectory_db.getClaimToken('T_DRAIN_MC') == ('drain1', 'tok_mc')

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testSameIdSupersetUploadDeferredDuringLiveClaimAndReplayedAfterRelease(tmp_path):
    """ Codex P2 on 8bc5a6c5: when a mode-1 A/B/C upload retains the traj_id of an A/B row under a live MC
        claim, mergeTrajDatabase() and _importUploadedData() must defer the snapshot, files, and phase1 input
        until the live claim ends, then replay the merge and pair C.
    """

    base = str(tmp_path)
    home1 = _makeNodeHome(base, 'node1')
    home2 = _makeNodeHome(base, 'mcnode')
    dh = _makeParent(base, [('node1', home1, 200, 1), ('mcnode', home2, 200, 2)])
    files1 = os.path.join(home1, 'files')

    jdt = 2461021.5
    ln_ab = '20261221_010000.000_CA'
    ln_abc = '20261221_010000.200_CA_US'
    rel_ab = os.path.join('trajectories', '2026', '202612', '20261221', ln_ab, \
        '20261221_010000_trajectory.pickle')
    rel_abc = os.path.join('trajectories', '2026', '202612', '20261221', ln_abc, \
        '20261221_010000_trajectory.pickle')

    # Parent holds A/B under a live MC claim on mcnode
    _addTrajRow(dh, 'T_SAME_DEF', jdt, status=2, phase_1_only=1, rel_path=rel_ab, obs_ids=['oA', 'oB'], \
        claim_owner='mcnode', claim_token='tok_ab')
    dh.observations_db.addPairedObservations(['oA', 'oB'], [jdt, jdt])

    # Mode-1 child uploads A/B/C with the SAME traj_id
    cdir = os.path.join(base, 'child_db_sameid')
    os.makedirs(cdir)
    cdb = TrajectoryDatabase(cdir)
    cdb.dbhandle.execute( \
        'insert into trajectories (jdt_ref, traj_id, traj_file_path, phase_1_only, obs_ids, ' \
        'ign_obs_ids, status) values (?,?,?,?,?,?,?)', \
        (jdt, 'T_SAME_DEF', rel_abc, 1, json.dumps(['oA', 'oB', 'oC']), json.dumps([]), 1))
    cdb.dbhandle.commit()
    cdb.closeTrajDatabase()
    snap_path = os.path.join(files1, 'trajectories-r.db')
    os.rename(os.path.join(cdir, 'trajectories.db'), snap_path)

    tr_abc = _fakeTraj('T_SAME_DEF', ln_abc, jdt_ref=jdt, obs_ids=['oA', 'oB', 'oC'], phase_1_only=True)
    up_dir = os.path.join(files1, 'trajectories', ln_abc)
    os.makedirs(up_dir, exist_ok=True)
    savePickle(tr_abc, up_dir, '20261221_010000_trajectory.pickle')
    open(os.path.join(up_dir, UPLOAD_COMPLETE_MARKER), 'w').close()
    ph1_name = ln_abc + '_trajectory.pickle'
    savePickle(tr_abc, os.path.join(files1, 'phase1'), ph1_name)

    # Pass 1 while live claim is active: snapshot, folder, and phase1 input stay deferred
    dh.moveUploadedData()
    assert os.path.isfile(snap_path)
    assert os.path.isdir(up_dir)
    assert os.path.isfile(os.path.join(files1, 'phase1', ph1_name))
    assert dh.trajectory_db.getClaimToken('T_SAME_DEF') == ('mcnode', 'tok_ab')
    assert dh.checkIfObsPaired('oC') is False

    # Live MC claim finishes on A/B (even completing MC with phase_1_only=0)
    dh.trajectory_db.dbhandle.execute( \
        "update trajectories set status=1, phase_1_only=0, claim_owner=NULL, claim_token=NULL " \
        "where traj_id='T_SAME_DEF'")
    dh.trajectory_db.dbhandle.commit()

    # Pass 2 replays the kept snapshot, updates the row to A/B/C, pairs C, and queues phase1
    dh.moveUploadedData()
    assert not os.path.exists(snap_path)
    assert not os.path.exists(up_dir)
    assert os.path.isfile(os.path.join(dh.output_dir, rel_abc))
    assert os.path.isfile(os.path.join(dh.phase1_dir, ph1_name))
    row = dh.trajectory_db.dbhandle.execute( \
        "select status, phase_1_only, obs_ids from trajectories where traj_id='T_SAME_DEF'").fetchone()
    assert row[0] == 1
    assert row[1] == 1
    assert set(json.loads(row[2])) == set(['oA', 'oB', 'oC'])
    assert dh.checkIfObsPaired('oC') is True

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testLocalMCDatabaseErrorKeepsPhase1InputAndPairedObs(tmp_path, monkeypatch):
    """ Codex P2 on 948b945f: when local MC updateTrajectoryAfterMC() exhausts SQLite retries,
        CorrelateEngine must not retire the phase1 input, so disk sync never tombstones the row or unpairs
        its observations before retry.
    """

    import copy
    import wmpl.Trajectory.CorrelateDB as cdb_mod
    from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_PHASE2

    monkeypatch.setattr(cdb_mod, 'sleep', lambda s: None)
    base = str(tmp_path)
    dh = _makeParent(base, [], mcmode=MCMODE_PHASE2)
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'), exist_ok=True)

    dt_ref = datetime.datetime(2026, 12, 22, 1, 0, 0, tzinfo=datetime.timezone.utc)
    jdt = datetime2JD(dt_ref)
    ln_old = '20261222_010000.000_CA'
    ln_new = '20261222_010000.500_CA'
    pick_name = ln_old + '_trajectory.pickle'
    rel_old = os.path.join('trajectories', '2026', '202612', '20261222', ln_old, \
        '20261222_010000_trajectory.pickle')

    # Save initial phase1 folder, queued phase1 input, DB row (claimed), and paired observations
    tr_old = _fakeTraj('T_LOCDB', ln_old, jdt_ref=jdt, obs_ids=['o1', 'o2'], phase_1_only=True)
    tr_old.traj_file_path = os.path.join(dh.output_dir, rel_old)
    tr_old.phase1_input_name = pick_name
    tr_old.cand_id = None
    tr_old.orbit = types.SimpleNamespace(ra_g=1.0, dec_g=0.5, v_g=25000.0, v_avg=26000.0)
    tr_old.intersection_list = [types.SimpleNamespace(conv_angle=np.radians(25.0))]
    tr_old.observations = [types.SimpleNamespace(station_id=st, ignore_station=False, obs_id=oid, \
        lat=0.7, lon=0.01*i) for i, (st, oid) in enumerate([('CA0001', 'o1'), ('CA0002', 'o2')])]
    savePickle(tr_old, os.path.join(dh.output_dir, os.path.dirname(rel_old)), os.path.basename(rel_old))
    savePickle(tr_old, dh.phase1_dir, pick_name)

    _addTrajRow(dh, 'T_LOCDB', jdt, status=2, phase_1_only=1, rel_path=rel_old, obs_ids=['o1', 'o2'], \
        claim_owner='local')
    dh.observations_db.addPairedObservations(['o1', 'o2'], [jdt, jdt])

    # Build MC result whose jdt_ref shifts into a new folder name
    jdt_new = jdt + 0.5/86400.0
    tr_mc = _fakeTraj('T_LOCDB', ln_new, jdt_ref=jdt_new, obs_ids=['o1', 'o2'], phase_1_only=False)
    tr_mc.state_vect_mini = np.array([0.0, 0.0, 6471000.0])
    tr_mc.radiant_eci_mini = np.array([0.0, 0.0, 1.0])
    tr_mc.v_init = 30000.0
    tr_mc.v_avg = 29000.0
    tr_mc.rbeg_lat = 0.7
    tr_mc.rbeg_lon = -1.4
    tr_mc.rbeg_ele = 100000.0
    tr_mc.rbeg_jd = jdt_new
    tr_mc.rend_lat = 0.7
    tr_mc.rend_lon = -1.4
    tr_mc.rend_ele = 85000.0
    tr_mc.rend_jd = jdt_new + 0.5/86400.0
    tr_mc.gravity_factor = 0.0
    tr_mc.v0z = -20000.0
    tr_mc.orbit = types.SimpleNamespace(ra_g=1.0, dec_g=0.5, v_g=25000.0, v_avg=26000.0, e=0.5, \
        la_sun=1.0, L_g=1.0, B_g=0.2)
    tr_mc.observations = [types.SimpleNamespace(station_id=st, ignore_station=False, obs_id=oid, \
        ignore_list=[0, 0], ang_res_std=1e-4, rbeg_ele=100000.0, rend_ele=90000.0, \
        length=[0.0, 10000.0], time_data=np.array([0.0, 0.5]), lat=0.7, lon=0.01*int(oid[-1])) \
        for st, oid in [('CA0001', 'o1'), ('CA0002', 'o2')]]
    tr_mc.generateFileName = lambda: None
    tr_mc.uncertainties = None
    tr_mc.jacchia_fit = None
    tr_mc.best_conv_inter = types.SimpleNamespace(conv_angle=np.radians(25.0))
    tr_mc.max_qc = np.radians(25.0)
    tr_mc.v_init_ht = 100000.0
    tr_mc.rbeg_ele_err = 10.0

    class _FakeMCTraj(object):
        def __init__(self):
            self.monte_carlo = True

        def infillWithObs(self, obs):
            pass

        def run(self, mc_cancel_check=None):
            return tr_mc

    def _saveMC(traj, save_plots, save_phase1=False, publish_phase1=True, verbose=False):
        out_dir = dh.generateTrajOutputDirectoryPath(traj, make_dirs=True)
        # Strip unpickleable lambda before saving
        traj_copy = copy.copy(traj)
        del traj_copy.generateFileName
        savePickle(traj_copy, out_dir, traj.file_name + '_trajectory.pickle')

    dh.saveTrajectoryResults = _saveMC
    dh.dt_range = (dt_ref - datetime.timedelta(hours=1), dt_ref + datetime.timedelta(hours=1))
    dh.phase1Trajectories = [tr_old]

    orig_con = dh.trajectory_db.dbhandle

    class _LockedUpdateDB(object):
        def execute(self, sql, *args, **kwargs):
            if sql.strip().lower().startswith('update trajectories set jdt_ref='):
                raise sqlite3.OperationalError('database is locked')
            return orig_con.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(orig_con, name)

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.initTrajectory = lambda jdt_ref, mc_runs, verbose=False: _FakeMCTraj()

    dh.trajectory_db.dbhandle = _LockedUpdateDB()
    assert tc.run(mcmode=MCMODE_PHASE2) == 0
    dh.trajectory_db.dbhandle = orig_con

    # Phase1 input stays queued and claim is released for retry
    assert os.path.isfile(os.path.join(dh.phase1_dir, pick_name))
    assert os.listdir(os.path.join(dh.phase1_dir, 'processed')) == []
    assert dh.trajectory_db.getTrajStatus('T_LOCDB') == 1

    # Disk sync must not tombstone T_LOCDB or unpair its observations while phase1 input stays queued
    dh.updateTrajectoryDatabase(dt_range=[dt_ref - datetime.timedelta(hours=1), \
        dt_ref + datetime.timedelta(hours=1)])
    assert dh.trajectory_db.getTrajStatus('T_LOCDB') == 1
    assert dh.checkIfObsPaired('o1') is True
    assert dh.checkIfObsPaired('o2') is True

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testInaccessibleConfiguredNodePreservesLiveClaimDuringRequeue(tmp_path):
    """ Codex P2 on 948b945f: when a configured node's files directory is inaccessible at startup,
        RemoteDataHandler must record it in unavailable_nodes so requeueMissingPhase1Inputs() defers orphan
        reclamation instead of clearing live claims on that node.
    """

    base = str(tmp_path)
    missing_home = os.path.join(base, 'unmounted_node2')
    dh = _makeParent(base, [('node2', missing_home, 200, 2)])

    assert 'node2' in dh.remote_data_handler.unavailable_nodes
    assert all(n.nodename != 'node2' for n in dh.remote_data_handler.nodes)
    assert all(n.nodename != 'node2' for n in dh.remote_data_handler.drain_nodes)

    jdt = 2461023.5
    longname = '20261223_010000.000_CA'
    name = longname + '_trajectory.pickle'
    rel = os.path.join('trajectories', '2026', '202612', '20261223', longname, \
        '20261223_010000_trajectory.pickle')
    out_dir = os.path.join(dh.output_dir, os.path.dirname(rel))
    savePickle(_fakeTraj('T_UNAVAIL', longname, jdt_ref=jdt, obs_ids=['o1', 'o2']), out_dir, \
        os.path.basename(rel))
    old_mtime = time.time() - 3600
    os.utime(os.path.join(out_dir, os.path.basename(rel)), (old_mtime, old_mtime))

    _addTrajRow(dh, 'T_UNAVAIL', jdt, status=2, phase_1_only=1, rel_path=rel, obs_ids=['o1', 'o2'], \
        claim_owner='node2', claim_token='tok_live')

    dh.requeueMissingPhase1Inputs([jdt - 0.5, jdt + 0.5], min_age_s=60)
    assert dh.trajectory_db.getTrajStatus('T_UNAVAIL') == 2
    assert dh.trajectory_db.getClaimToken('T_UNAVAIL') == ('node2', 'tok_live')
    assert not os.path.exists(os.path.join(dh.phase1_dir, name))

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()
