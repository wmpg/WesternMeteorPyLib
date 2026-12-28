""" Tests of the local correlator pipeline: trajectory rebuilds, Monte Carlo supersession, database claims
    and migration, and joining broken meteors.
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import itertools
import os
import pickle
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from wmpl.Formats.CAMS import loadFTPDetectInfo
import wmpl.Trajectory.CorrelateEngine as CE
from wmpl.Trajectory.CorrelateDB import ObservationsDatabase, TrajectoryDatabase, CandidateDatabase, \
    DummyTrajReduced
from wmpl.Trajectory.CorrelateEngine import TrajectoryConstraints, TrajectoryCorrelator, MCMODE_SIMPLE, \
    MCMODE_PHASE2, createFitPool, fitTrajectoryInWorker
from wmpl.Trajectory.CorrelateRMS import RMSDataHandle, DatabaseJSON
from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor
from wmpl.Utils.TrajConversions import datetime2JD


REF_DT = datetime.datetime(2026, 11, 28, 21, 32, 15, tzinfo=datetime.timezone.utc)



class _Point(object):
    """ Lightweight observation point stub with a single timestamp. """

    def __init__(self, t):
        self.time_rel = t



class _MetObs(object):
    """ Lightweight meteor observation stub for step 1b rebuild tests. """

    def __init__(self, station_code, dt_off):
        self.station_code = station_code
        self.reference_dt = REF_DT + datetime.timedelta(seconds=dt_off)
        self.mean_dt = self.reference_dt + datetime.timedelta(seconds=0.3)
        self.id = '{}_{}'.format(station_code, self.reference_dt.strftime('%Y%m%d-%H%M%S.%f'))
        self.data = [_Point(0.04*i) for i in range(10)]
        self.processed = False
        self.platepar = None



class _Obs(object):
    """ Lightweight Trajectory observation wrapper for step 1b rebuild tests. """

    def __init__(self, met_obs):
        self.station_code = met_obs.station_code
        self.id = met_obs.id
        self.obs_id = met_obs.id
        self.jdt_ref = datetime2JD(met_obs.reference_dt)
        self.time_data = np.arange(10)*0.04
        self.ignore_station = False
        self.ignore_list = np.zeros(10)



class _PI(object):
    """ Lightweight plane-intersection stub for step 1b rebuild tests. """

    def __init__(self, conv_deg, ra, dec):
        self.conv_angle = np.radians(conv_deg)
        self.radiant_eq = (np.radians(ra), np.radians(dec))



class _FakeTraj(object):
    """ Lightweight Trajectory stub used by step 1b rebuild tests. """

    def __init__(self, jdt_ref):
        self.jdt_ref = jdt_ref
        self.observations = []



    def infillWithObs(self, obs):
        self.observations.append(obs)



class _TrajReduced(object):
    """ Lightweight TrajectoryReduced stub for step 1b rebuild tests. """

    def __init__(self, traj_id, obs_list):
        self.traj_id = traj_id
        self.jdt_ref = min(datetime2JD(o.reference_dt) for o in obs_list)
        self.rbeg_jd = self.jdt_ref
        self.rend_jd = self.jdt_ref + 1.0/86400
        self.participating_stations = [o.station_code for o in obs_list]
        self.ignored_stations = []
        self.obs_ids = [o.id for o in obs_list]
        self.ign_obs_ids = []
        self.cand_id = 'cand_' + traj_id
        self.being_processed = False
        self.traj_file_path = os.path.join(os.sep, 'nonexistent', '{}.pickle'.format(traj_id))



class _FakeObsDB(object):
    """ Minimal in-memory ObservationsDatabase stub for step 1b rebuild tests. """

    def __init__(self, dh):
        self.dh = dh



    def unpairObs(self, ids):
        self.dh.paired -= set(ids)



    def addPairedObservations(self, ids, jdts):
        self.dh.paired |= set(ids)



class _FakeDH(object):
    """ Minimal in-memory RMSDataHandle stub for step 1b rebuild tests. """

    def __init__(self, all_obs, trajs, paired):
        self.all_obs = all_obs
        self.trajs = trajs
        self.paired = set(paired)
        self.observations_db = _FakeObsDB(self)
        self.mc_mode = MCMODE_SIMPLE
        self.dt_range = None
        self.log = []
        self.unpaired_observations = [o for o in all_obs if o.id not in self.paired]



    def getUnpairedObservations(self):
        return self.unpaired_observations



    def getComputedTrajectories(self, jd_beg, jd_end, inc_processing=False):
        return list(self.trajs.values())



    def getTrajTimePairs(self, traj_reduced, unpaired, max_toffset):
        return [m for m in unpaired if (m.station_code not in traj_reduced.participating_stations) \
            and abs((m.mean_dt - REF_DT).total_seconds()) <= max_toffset]



    def getPlatepar(self, met_obs):
        return None



    def loadFullTraj(self, traj_reduced):
        traj = _FakeTraj(traj_reduced.jdt_ref)
        traj.observations = [_Obs(m) for m in self.all_obs if m.id in traj_reduced.obs_ids]
        return traj



    def dummyProcessingList(self, ids):
        return ids, None



    def loadUnpairedObservations(self, ids, dt_range=None, verbose=False):
        return [_MetObs(m.station_code, (m.reference_dt - REF_DT).total_seconds()) for m in self.all_obs \
            if m.id in ids]



    def removeCandidate(self, traj_reduced):
        return True



    def removeTrajectory(self, traj_reduced, remove_phase1=False):
        self.log.append(('remove', traj_reduced.traj_id))
        if traj_reduced.traj_id in self.trajs:
            del self.trajs[traj_reduced.traj_id]



    def checkIfObsPaired(self, obs_id, verbose=False):
        return obs_id in self.paired



    def findTimePairs(self, met_obs, unpaired, max_toffset, verbose=False):
        return [m for m in unpaired if (m.id not in self.paired) \
            and (m.station_code != met_obs.station_code) \
            and abs((m.mean_dt - met_obs.mean_dt).total_seconds()) <= max_toffset]



    def getCandidateId(self, matched):
        return 'cand_' + '_'.join(sorted(e[1].station_code for e in matched))



    def addTrajectory(self, traj, failed_jdt_ref=None, verbose=False):
        self.log.append(('failed', sorted(o.station_code for o in traj.observations)))



    def markCandAsProcessed(self, cand_id):
        pass



    def checkTrajIfFailed(self, traj):
        return False



class _Phase1TrajStub(object):
    """ Minimal phase1 trajectory stub for markTrajAsProcessed tests. """

    def __init__(self, traj_id, longname):
        self.traj_id = traj_id
        self.longname = longname



def _makeTraj(root, jdt_ref, traj_id, folder, obs_ids, phase_1_only=1, write_file=True):
    """ Create a DummyTrajReduced for database unit tests. """

    tr = DummyTrajReduced()
    tr.jdt_ref = jdt_ref
    tr.traj_id = traj_id
    tr.traj_file_path = os.path.join(root, 'trajectories', '2026', '202611', '20261101', folder, \
        '20261101_000000_trajectory.pickle')
    if write_file:
        os.makedirs(os.path.dirname(tr.traj_file_path), exist_ok=True)
        with open(tr.traj_file_path, 'w'):
            pass
    tr.participating_stations = ['US0001', 'US0002']
    tr.ignored_stations = []
    tr.radiant_eci_mini = None
    tr.state_vect_mini = None
    tr.phase_1_only = phase_1_only
    tr.v_init = 1.0
    tr.gravity_factor = 1.0
    tr.obs_ids = obs_ids
    tr.ign_obs_ids = []
    return tr



def _makeCorrelator(dh, pair_table, solve_succeeds=True):
    """ Create a TrajectoryCorrelator with mocked geometry for step 1b rebuild tests. """

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4)
    tc.trajectoryRangeCheck = lambda *a: True
    tc.trajectoryInFOV = lambda *a: True
    tc.stationRangeCheck = lambda *a: True
    tc.checkFOVOverlap = lambda *a: True
    tc.initObservationsObject = lambda met_obs, pp, ref_dt = None: _Obs(met_obs)
    tc.initTrajectory = lambda jdt_ref, mc_runs, verbose = False: _FakeTraj(jdt_ref)
    tc.quickTrajectorySolution = lambda o1, o2: pair_table.get(frozenset([o1.station_code, o2.station_code]))

    def _solve(traj, mc_runs, mcmode=None, matched_obs=None, orig_traj=None, verbose=False):
        if not solve_succeeds:
            dh.log.append(('solve_failed', sorted(o.station_code for o in traj.observations)))
            return False
        if orig_traj is not None:
            dh.removeTrajectory(orig_traj, remove_phase1=True)
        stations = sorted(o.station_code for o in traj.observations)
        traj_id = 'T_' + '_'.join(stations)
        obs = [e[1] for e in matched_obs]
        dh.trajs[traj_id] = _TrajReduced(traj_id, obs)
        dh.paired |= set(o.id for o in obs)
        dh.log.append(('solved', stations))
        return True

    tc.solveTrajectory = _solve
    return tc



def _runPass(dh, tc):
    """ Run one correlation pass over the test time bin. """

    bin_range = [REF_DT - datetime.timedelta(hours=6), REF_DT + datetime.timedelta(hours=6)]
    dh.unpaired_observations = [_MetObs(m.station_code, (m.reference_dt - REF_DT).total_seconds()) \
        for m in dh.all_obs if m.id not in dh.paired]
    dh.log = []
    tc.run(event_time_range=bin_range, bin_time_range=bin_range, mcmode=MCMODE_SIMPLE)
    return dh.log



def testRunWithoutTimeRangeSolvesEveryBin(monkeypatch):
    """ Without a time range, run() splits the observations into bins of six hours and solves the meteors of
        every bin, not only of the first one.
    """

    monkeypatch.setattr(CE, 'PlaneIntersection', lambda o1, o2: _PI(10.0, 0.0, 0.0))

    # Two meteors, eight hours apart, each seen by two stations
    observations = [_MetObs('HR002E', 0.0), _MetObs('HR002W', 0.2), _MetObs('HR002K', 8*3600.0), \
        _MetObs('HR002Z', 8*3600.0 + 0.2)]
    pair_table = {frozenset(['HR002E', 'HR002W']): _PI(10.0, 20.0, 12.0), \
        frozenset(['HR002K', 'HR002Z']): _PI(10.0, 40.0, 12.0)}

    dh = _FakeDH(observations, {}, [])
    tc = _makeCorrelator(dh, pair_table)
    assert tc.run(mcmode=MCMODE_SIMPLE) == 2
    assert sorted(entry for entry in dh.log if entry[0] == 'solved') == [('solved', ['HR002E', 'HR002W']), \
        ('solved', ['HR002K', 'HR002Z'])]



def testStep1bDeferredRebuildKeepsGoodTrajectoryAndReplacesOnSuccess(monkeypatch):
    """ Step 1b keeps an existing trajectory when a rebuild fails or adds nothing, and replaces it when a
        valid superset solution succeeds.
    """

    monkeypatch.setattr(CE, 'PlaneIntersection', lambda o1, o2: _PI(10.0, 0.0, 0.0))

    # Scenario A: competing pair has smaller convergence angle and distant radiant
    k = _MetObs('HR002K', 0.27)
    e = _MetObs('HR002E', 0.49)
    w = _MetObs('HR002W', 0.67)
    pair_table = {frozenset(['HR002K', 'HR002E']): _PI(2.6, 98.0, 9.0), \
        frozenset(['HR002E', 'HR002W']): _PI(10.0, 20.0, 12.0)}

    traj_ew = _TrajReduced('T_HR002E_HR002W', [e, w])
    dh = _FakeDH([k, e, w], {traj_ew.traj_id: traj_ew}, [e.id, w.id])
    tc = _makeCorrelator(dh, pair_table)

    for _ in range(3):
        log_entries = _runPass(dh, tc)
        assert log_entries == []
        assert list(dh.trajs.keys()) == ['T_HR002E_HR002W']
        assert e.id in dh.paired and w.id in dh.paired
        assert k.id not in dh.paired

    # Scenario B: new observation passes 1b but does not pair in step 2
    a = _MetObs('NZ000T', 0.0)
    b = _MetObs('NZ001Z', 0.1)
    j = _MetObs('NZ005J', 0.3)
    pair_table_b = {frozenset(['NZ000T', 'NZ001Z']): _PI(20.0, 95.0, -50.0)}
    pair_table_1b = dict(pair_table_b)
    pair_table_1b[frozenset(['NZ000T', 'NZ005J'])] = _PI(20.0, 95.0, -50.0)

    traj_ab = _TrajReduced('T_NZ000T_NZ001Z', [a, b])
    dh_b = _FakeDH([a, b, j], {traj_ab.traj_id: traj_ab}, [a.id, b.id])
    tc_b = _makeCorrelator(dh_b, pair_table_b)
    orig_init = tc_b.initObservationsObject

    def _init(met_obs, pp, ref_dt=None):
        obs = orig_init(met_obs, pp, ref_dt=ref_dt)
        if ref_dt is None:
            obs.step2 = True
        return obs

    tc_b.initObservationsObject = _init
    tc_b.quickTrajectorySolution = lambda o1, o2: pair_table_1b.get(frozenset([o1.station_code, \
        o2.station_code])) if ('NZ005J' in (o1.station_code, o2.station_code) \
        and o2.station_code == 'NZ005J' and not hasattr(o1, 'step2')) \
        else pair_table_b.get(frozenset([o1.station_code, o2.station_code]))

    for _ in range(3):
        assert _runPass(dh_b, tc_b) == []
        assert list(dh_b.trajs.keys()) == ['T_NZ000T_NZ001Z']
        assert j.id not in dh_b.paired

    # Scenario C: 3-station superset fails to solve -> old 2-station trajectory stays intact
    pair_table_c = {frozenset(['HR002K', 'HR002E']): _PI(12.0, 20.0, 12.0), \
        frozenset(['HR002E', 'HR002W']): _PI(10.0, 20.0, 12.0), \
        frozenset(['HR002K', 'HR002W']): _PI(15.0, 20.0, 12.0)}
    traj_ew2 = _TrajReduced('T_HR002E_HR002W', [e, w])
    dh_c = _FakeDH([k, e, w], {traj_ew2.traj_id: traj_ew2}, [e.id, w.id])
    tc_c_fail = _makeCorrelator(dh_c, pair_table_c, solve_succeeds=False)

    log_fail = _runPass(dh_c, tc_c_fail)
    assert ('solve_failed', ['HR002E', 'HR002K', 'HR002W']) in log_fail
    assert list(dh_c.trajs.keys()) == ['T_HR002E_HR002W']
    assert e.id in dh_c.paired and w.id in dh_c.paired

    # Scenario D: 3-station superset succeeds -> old trajectory removed and replaced by 3-station solution
    traj_ew3 = _TrajReduced('T_HR002E_HR002W', [e, w])
    dh_d = _FakeDH([k, e, w], {traj_ew3.traj_id: traj_ew3}, [e.id, w.id])
    tc_d = _makeCorrelator(dh_d, pair_table_c, solve_succeeds=True)

    log_ok = _runPass(dh_d, tc_d)
    assert ('remove', 'T_HR002E_HR002W') in log_ok
    assert ('solved', ['HR002E', 'HR002K', 'HR002W']) in log_ok
    assert list(dh_d.trajs.keys()) == ['T_HR002E_HR002K_HR002W']



def testStep1bPartialRebuildCandidateKeepsExistingTrajectory(monkeypatch):
    """ A new observation which pairs better with one observation of an existing trajectory than the
        trajectory's own observations pair with each other does not form a second trajectory sharing that
        observation.
    """

    monkeypatch.setattr(CE, 'PlaneIntersection', lambda o1, o2: _PI(10.0, 0.0, 0.0))

    # Existing trajectory A/B, new observation D pairs with A at a larger angle and does not pair with B
    d = _MetObs('HR000D', 0.10)
    a = _MetObs('HR000A', 0.30)
    b = _MetObs('HR000B', 0.50)
    pair_table = {frozenset(['HR000D', 'HR000A']): _PI(25.0, 120.0, 40.0), \
        frozenset(['HR000A', 'HR000B']): _PI(10.0, 20.0, 12.0)}

    traj_ab = _TrajReduced('T_HR000A_HR000B', [a, b])
    dh = _FakeDH([d, a, b], {traj_ab.traj_id: traj_ab}, [a.id, b.id])
    tc = _makeCorrelator(dh, pair_table)

    for _ in range(2):
        _runPass(dh, tc)
        assert list(dh.trajs.keys()) == ['T_HR000A_HR000B']
        assert d.id not in dh.paired



def testStep1bDeferredLegacyAugmentationHoldsBackNewObservations(monkeypatch):
    """ The new observations of a legacy trajectory, whose augmentation is deferred because a Monte Carlo
        run claimed it during step 1b, are held back instead of forming a second trajectory.
    """

    monkeypatch.setattr(CE, 'PlaneIntersection', lambda o1, o2: _PI(10.0, 0.0, 0.0))

    a = _MetObs('HR000A', 0.10)
    b = _MetObs('HR000B', 0.20)
    d = _MetObs('HR000D', 0.30)
    e = _MetObs('HR000E', 0.40)
    pi = _PI(20.0, 20.0, 12.0)
    pair_table = {frozenset(p): pi for p in [('HR000A', 'HR000B'), ('HR000A', 'HR000D'), \
        ('HR000A', 'HR000E'), ('HR000B', 'HR000D'), ('HR000B', 'HR000E'), ('HR000D', 'HR000E')]}

    # Legacy trajectory without a candidate ID, not claimed when step 1b starts
    traj_ab = _TrajReduced('T_LEGACY', [a, b])
    traj_ab.cand_id = None
    dh = _FakeDH([a, b, d, e], {traj_ab.traj_id: traj_ab}, [a.id, b.id])
    tc = _makeCorrelator(dh, pair_table)
    solve_ok = tc.solveTrajectory

    # The Monte Carlo stage claims the legacy trajectory before its augmentation is saved
    def _solve(traj, mc_runs, mcmode=None, matched_obs=None, orig_traj=None, verbose=False):
        if (orig_traj is not None) and (orig_traj.traj_id == 'T_LEGACY'):
            tc.last_solve_deferred = True
            dh.log.append(('deferred', orig_traj.traj_id))
            return False
        return solve_ok(traj, mc_runs, mcmode=mcmode, matched_obs=matched_obs, orig_traj=orig_traj, \
            verbose=verbose)

    tc.solveTrajectory = _solve

    # The full trajectory of the legacy path needs the number of Monte Carlo runs
    orig_load = dh.loadFullTraj

    def _load(traj_reduced):
        traj = orig_load(traj_reduced)
        traj.mc_runs = 10
        return traj

    dh.loadFullTraj = _load

    assert _runPass(dh, tc) == [('deferred', 'T_LEGACY')]
    assert list(dh.trajs.keys()) == ['T_LEGACY']
    assert (d.id not in dh.paired) and (e.id not in dh.paired)



def testStep1bFailedLegacyAugmentationIsNotRetried(monkeypatch):
    """ The new observations which failed to extend a legacy trajectory are not tried again on the next
        pass, unless another observation joins them.
    """

    monkeypatch.setattr(CE, 'PlaneIntersection', lambda o1, o2: _PI(10.0, 0.0, 0.0))

    a = _MetObs('HR000A', 0.10)
    b = _MetObs('HR000B', 0.20)
    d = _MetObs('HR000D', 0.30)
    e = _MetObs('HR000E', 0.40)
    pi = _PI(20.0, 20.0, 12.0)
    pair_table = {frozenset(p): pi for p in [('HR000A', 'HR000B'), ('HR000A', 'HR000D'), \
        ('HR000A', 'HR000E'), ('HR000B', 'HR000D'), ('HR000B', 'HR000E'), ('HR000D', 'HR000E')]}

    # Legacy trajectory without a candidate ID and one new observation
    traj_ab = _TrajReduced('T_LEGACY', [a, b])
    traj_ab.cand_id = None
    dh = _FakeDH([a, b, d], {traj_ab.traj_id: traj_ab}, [a.id, b.id])
    tc = _makeCorrelator(dh, pair_table)

    # The augmentation of the legacy trajectory fails
    def _solve(traj, mc_runs, mcmode=None, matched_obs=None, orig_traj=None, verbose=False):
        dh.log.append(('solve', orig_traj.traj_id if orig_traj is not None else None))
        return False

    tc.solveTrajectory = _solve

    # The full trajectory of the legacy path needs the number of Monte Carlo runs
    orig_load = dh.loadFullTraj

    def _load(traj_reduced):
        traj = orig_load(traj_reduced)
        traj.mc_runs = 10
        return traj

    dh.loadFullTraj = _load

    assert ('solve', 'T_LEGACY') in _runPass(dh, tc)
    assert ('solve', 'T_LEGACY') not in _runPass(dh, tc)

    # Another observation is tried with the rejected one
    dh.all_obs.append(e)
    assert ('solve', 'T_LEGACY') in _runPass(dh, tc)



def testStep1bMissingStationDataKeepsTrajectoryPaired(monkeypatch):
    """ An existing trajectory whose raw station data were removed is extended with a new observation
        instead of being rebuilt, and its observations stay paired.
    """

    monkeypatch.setattr(CE, 'PlaneIntersection', lambda o1, o2: _PI(10.0, 0.0, 0.0))

    a = _MetObs('HR000A', 0.10)
    b = _MetObs('HR000B', 0.20)
    d = _MetObs('HR000D', 0.30)
    pi = _PI(20.0, 20.0, 12.0)
    pair_table = {frozenset(p): pi for p in [('HR000A', 'HR000B'), ('HR000A', 'HR000D'), \
        ('HR000B', 'HR000D')]}

    traj_ab = _TrajReduced('T_HR000A_HR000B', [a, b])
    dh = _FakeDH([a, b, d], {traj_ab.traj_id: traj_ab}, [a.id, b.id])
    tc = _makeCorrelator(dh, pair_table)

    # The station folders of the trajectory are gone
    def _missing(ids):
        raise FileNotFoundError('station folder removed')

    dh.dummyProcessingList = _missing

    # The full trajectory of the extension needs the number of Monte Carlo runs
    orig_load = dh.loadFullTraj

    def _load(traj_reduced):
        traj = orig_load(traj_reduced)
        traj.mc_runs = 10
        return traj

    dh.loadFullTraj = _load

    _runPass(dh, tc)

    # The trajectory is extended instead of rebuilt, and keeps its observations
    assert list(dh.trajs.keys()) == ['T_HR000A_HR000B_HR000D']
    assert (a.id in dh.paired) and (b.id in dh.paired)



def testMarkTrajAsProcessedChecksTrajIdAndPreMCSupersession(tmp_path):
    """ markTrajAsProcessed leaves a rebuilt trajectory's phase1 input intact when sharing a folder name,
        and solveTrajectory skips Monte Carlo before running if superseded.
    """

    class _StubDH(object):
        lockPublication = RMSDataHandle.lockPublication
        unlockPublication = RMSDataHandle.unlockPublication
        recoverPublications = RMSDataHandle.recoverPublications
        retirePhase1Input = RMSDataHandle.retirePhase1Input

    dh = _StubDH()
    dh.db_dir = str(tmp_path)
    dh.phase1_dir = str(tmp_path/'phase1')
    os.makedirs(os.path.join(dh.phase1_dir, 'processed'))
    dh.trajectory_db = None

    fname = '20261128_091950.537_NZ_trajectory.pickle'
    with open(os.path.join(dh.phase1_dir, 'processed', fname), 'wb') as f:
        pickle.dump(_Phase1TrajStub('20261128091950_OLD00', '20261128_091950.537_NZ'), f)
    with open(os.path.join(dh.phase1_dir, fname), 'wb') as f:
        pickle.dump(_Phase1TrajStub('20261128091950_NEW11', '20261128_091950.537_NZ'), f)

    RMSDataHandle.markTrajAsProcessed(dh, \
        _Phase1TrajStub('20261128091950_XXXXX', '20261128_091950.537_NZ'))

    assert os.path.isfile(os.path.join(dh.phase1_dir, fname))
    with open(os.path.join(dh.phase1_dir, 'processed', fname), 'rb') as f:
        assert pickle.load(f).traj_id == '20261128091950_OLD00'

    # Matching traj_id is retired normally
    RMSDataHandle.markTrajAsProcessed(dh, \
        _Phase1TrajStub('20261128091950_NEW11', '20261128_091950.537_NZ'))
    assert not os.path.isfile(os.path.join(dh.phase1_dir, fname))

    # Pre-MC supersession check prevents running MC at all
    class _MCDH(object):
        def isRemoteChild(self):
            return False

        def isSupersededTrajectory(self, traj_id, obs_ids=None):
            return True

    class _DummyOrbit(object):
        ra_g = 1.0

    class _DummyMCTraj(object):
        traj_id = 'SUP001'
        cand_id = None
        jdt_ref = 2461000.5
        observations = []
        orbit = _DummyOrbit()

    tc = TrajectoryCorrelator(_MCDH(), TrajectoryConstraints(), 0.4)
    tc.initTrajectory = lambda *a, **kw: (_ for _ in ()).throw(AssertionError('MC should not start'))
    assert tc.solveTrajectory(_DummyMCTraj(), 10, mcmode=MCMODE_PHASE2) is False



def testTrajectoryDatabaseClaimsPurgeAndScan(tmp_path):
    """ Verify purge protection, claim preservation on scan, isBeingProcessed status check,
        checkTrajIfFailed set comparison, legacy fallback traj_id, atomic MC update, rejected_obs,
        obsUsedByActive, and exception binding.
    """

    root = str(tmp_path)
    now_jd = datetime2JD(datetime.datetime.now(datetime.timezone.utc))
    db = TrajectoryDatabase(root)

    # Purge never deletes claimed (status=2) or active phase-1-only rows
    old_jd = now_jd - 25.0
    db.addTrajectory(_makeTraj(root, old_jd, 'CLAIMED', 'a', ['US0001_20261101-000000.000000']))
    db.addTrajectory(_makeTraj(root, old_jd + 0.1, 'QUEUED', 'b', ['US0001_20261101-022400.000000']))
    db.addTrajectory(_makeTraj(root, old_jd + 0.2, 'DONE', 'c', ['US0001_20261101-044800.000000'], \
        phase_1_only=0))
    assert db.markBeingProcessed('CLAIMED') is True
    assert db.archiveTrajDatabase(root, None, None) is True
    assert db.getTrajStatus('CLAIMED') == 2
    assert db.getTrajStatus('QUEUED') == 1
    assert db.getTrajStatus('DONE') is None
    assert db.markBeingProcessed('QUEUED') is True

    # Disk scan (force_add=False) must not clear an active status=2 claim
    db.addTrajectory(_makeTraj(root, now_jd - 1.0, 'MC_ROW', 'old_f', ['US0001_20261128-000000.000000']))
    assert db.markBeingProcessed('MC_ROW') is True
    os.remove(os.path.join(root, 'trajectories', '2026', '202611', '20261101', 'old_f', \
        '20261101_000000_trajectory.pickle'))
    moved_tr = _makeTraj(root, now_jd - 1.0 + 1e-6, 'MC_ROW', 'new_f', ['US0001_20261128-000000.000000'], \
        phase_1_only=0)
    assert db.addTrajectory(moved_tr, force_add=False) == 0
    assert db.getTrajStatus('MC_ROW') == 2

    # Removed row (status=0) is not reported as being processed
    db.addTrajectory(_makeTraj(root, now_jd - 2.0, 'REMOVED', 'rem_f', ['US0001_20261127-000000.000000']))
    db.removeTrajectoryById('REMOVED')
    assert db.isBeingProcessed('REMOVED') is False
    assert db.getTrajStatus('REMOVED') == 0

    # Atomic updateTrajectoryAfterMC never resurrects a removed row, and succeeds when a removed
    #   (status=0) row holds the shifted MC jdt_ref
    rem_tr = _makeTraj(root, now_jd - 2.0, 'REMOVED', 'rem_f', ['US0001_20261127-000000.000000'], \
        phase_1_only=0)
    assert db.updateTrajectoryAfterMC(rem_tr) is False
    assert db.getTrajStatus('REMOVED') == 0

    moved_tr.jdt_ref = now_jd - 2.0
    assert db.updateTrajectoryAfterMC(moved_tr) is True
    assert db.getTrajStatus('MC_ROW') == 1

    # Two legacy rows without traj_id get distinct deterministic IDs and do not overwrite each other
    t1 = _makeTraj(root, now_jd - 3.0, None, 'leg1', [])
    t2 = _makeTraj(root, now_jd - 3.5, None, 'leg2', [])
    assert db.addTrajectory(t1, force_add=False) == 1
    assert db.addTrajectory(t2, force_add=False) == 1
    assert db.addTrajectory(t1, force_add=False) == 0
    n_none = db.dbhandle.execute("select count(*) from trajectories where traj_id='None'").fetchone()[0]
    n_leg = db.dbhandle.execute( \
        "select count(*) from trajectories where traj_id like 'legacy_%'").fetchone()[0]
    assert n_none == 0
    assert n_leg == 2

    # Non-SQLite exception in markBeingProcessed does not raise UnboundLocalError
    assert db.markBeingProcessed(['not', 'a', 'string']) is False

    # The checkTrajIfFailed function compares station sets regardless of order
    stations = ['HR002E', 'HR002K', 'HR002W', 'HR001Q']
    for idx, (s1, s2, s3) in enumerate(itertools.permutations(stations, 3)):
        jd = 2461000.5 + idx*0.001
        tr_fail = _makeTraj(root, jd, None, 'f{}'.format(idx), [], write_file=False)
        tr_fail.participating_stations = [s1, s3]
        tr_fail.ignored_stations = [s2]
        db.addTrajectory(tr_fail, failed=True)

        tr_chk = _makeTraj(root, jd, None, 'f{}'.format(idx), [], write_file=False)
        tr_chk.participating_stations = [s1, s2, s3]
        tr_chk.ignored_stations = []
        assert db.checkTrajIfFailed(tr_chk) is True

    # The rejected_obs table stores and cleans up on trajectory removal
    db.addRejectedObs('MC_ROW', ['NZ005J_20261128-000001.000000'])
    assert 'NZ005J_20261128-000001.000000' in db.getRejectedObs('MC_ROW')
    db.removeTrajectoryById('MC_ROW')
    assert db.getRejectedObs('MC_ROW') == set()

    # The obsUsedByActive function returns active observations in the time window
    obs_id_act = 'US0001_20261129-120000.000000'
    act_jd = datetime2JD(datetime.datetime(2026, 11, 29, 12, 0, 0, tzinfo=datetime.timezone.utc))
    db.addTrajectory(_makeTraj(root, act_jd, 'ACT_WIN', 'win_f', [obs_id_act]))
    assert db.obsUsedByActive([obs_id_act, 'US0002_20261129-120000.000000']) == set([obs_id_act])

    db.closeTrajDatabase()



def testObservationsMigrationAndCorrelateDBCLI(tmp_path):
    """ Verify 2-day migration shift, batch insert, migration_meta resume, and CorrelateDB CLI guards
        and trajectory purge.
    """

    root = str(tmp_path)
    obsdb = ObservationsDatabase(root)
    dt_beg = datetime.datetime(2026, 11, 27, 10, 0, 0, tzinfo=datetime.timezone.utc)
    dt_end = datetime.datetime(2026, 12, 2, 10, 0, 0, tzinfo=datetime.timezone.utc)
    paired_json = {'US0001': ['US0001_20261126-230000.000000', 'US0001_20261128-010000.000000']}
    obsdb.setMigrationState('in_progress')
    obsdb.copyObsJsonRecords(paired_json, [dt_beg, dt_end])
    assert obsdb.checkObsPaired('US0001_20261126-230000.000000') is True
    assert obsdb.checkObsPaired('US0001_20261128-010000.000000') is True
    obsdb.closeObsDatabase()

    # An interrupted migration (in_progress) must still report as needing migration
    assert RMSDataHandle.sqliteDatabasesEmpty(None, root) is True

    obsdb = ObservationsDatabase(root)
    obsdb.setMigrationState('done')
    obsdb.closeObsDatabase()
    assert RMSDataHandle.sqliteDatabasesEmpty(None, root) is False

    # CandidateDatabase initializes cleanly with UTC retention
    canddb = CandidateDatabase(root, keep=21)
    canddb.closeCandDatabase()

    # CorrelateDB CLI handles missing --action cleanly and supports --database trajectories --action purge
    res_no_act = subprocess.run([sys.executable, '-m', 'wmpl.Trajectory.CorrelateDB', '--dir_path', root], \
        capture_output=True, text=True)
    assert res_no_act.returncode != 0

    trajdb = TrajectoryDatabase(root)
    jd_in = datetime2JD(datetime.datetime(2026, 11, 28, 12, 0, 0, tzinfo=datetime.timezone.utc))
    trajdb.addTrajectory(_makeTraj(root, jd_in, 'CLI_PURGE', 'p1', ['US0001_20261128-120000.000000']))
    trajdb.closeTrajDatabase()

    res_purge = subprocess.run([sys.executable, '-m', 'wmpl.Trajectory.CorrelateDB', '--dir_path', root, \
        '--database', 'trajectories', '--action', 'purge', '-r', '(20261128-000000,20261129-000000)'], \
        capture_output=True, text=True)
    assert res_purge.returncode == 0
    assert 'removed 1 trajectories' in res_purge.stdout



def testJsonMigrationDecidedByObservationsDatabase(tmp_path):
    """ The JSON migration still runs when the Monte Carlo stage created trajectory rows first, and a JSON
        database that cannot be read is reported without its backup overwriting it.
    """

    root = str(tmp_path)

    # Trajectory rows written by a Monte Carlo stage started first do not cancel the migration
    trajdb = TrajectoryDatabase(root)
    jd_in = datetime2JD(datetime.datetime(2026, 11, 28, 12, 0, 0, tzinfo=datetime.timezone.utc))
    trajdb.addTrajectory(_makeTraj(root, jd_in, 'MC_FIRST', 'm1', ['US0001_20261128-120000.000000']))
    trajdb.closeTrajDatabase()
    assert RMSDataHandle.sqliteDatabasesEmpty(None, root) is True

    # An empty observations database without a recorded state still needs the migration
    obsdb = ObservationsDatabase(root)
    obsdb.closeObsDatabase()
    assert RMSDataHandle.sqliteDatabasesEmpty(None, root) is True

    # A damaged JSON file is reported as not loaded, and its backup does not overwrite it
    json_path = os.path.join(root, 'processed_trajectories.json')
    with open(json_path, 'w') as f:
        f.write('{"paired_obs": {"US0001": [')
    with open(json_path + '.bak', 'w') as f:
        f.write('{"paired_obs": {"US0001": [')
    assert DatabaseJSON(json_path).load_ok is False
    with open(json_path) as f:
        assert f.read() == '{"paired_obs": {"US0001": ['



def testJoinBrokenMeteorsThreeFFFiles(tmp_path):
    """ Joining a meteor broken across three consecutive FF files retains all points. """

    ftp_path = os.path.join(str(tmp_path), 'FTPdetectinfo_XX0001_test.txt')
    lines = [ \
        'Meteor Count = 3', \
        '-----------------------------------------------------', \
        'Processed with RMS', \
        '-----------------------------------------------------', \
        'FF  folder = x', \
        'CAL folder = x', \
        '-----------------------------------------------------', \
        'FF  file processed', \
        'CAL file processed', \
        'Cam# Meteor# #Segments fps hnr mle bin Pix/fm Rho Phi', \
        'Per segment:  Frame# Col Row RA Dec Azim Elev Inten Mag', \
        '-------------------------------------------------------', \
        'FF_XX0001_20261128_120000_000_0000000.fits', \
        'Recalibrated with RMS on: x', \
        'XX0001 0001 16 25.00 000.0 000.0 00.0 000.0 0000.0 0000.0']

    def _addPoints(start_frame, count, start_step):
        for k in range(count):
            fr = start_frame + k
            step = start_step + k
            ra = 100.0 + 0.01*step
            dec = 20.0
            lines.append('{:08.4f} 100.0 100.0 {:10.6f} {:10.6f} {:10.6f} 40.000000 1000 2.00'.format( \
                float(fr), ra, dec, ra))

    _addPoints(240, 16, 0)
    lines.extend([ \
        '-------------------------------------------------------', \
        'FF_XX0001_20261128_120010_240_0000256.fits', \
        'Recalibrated with RMS on: x', \
        'XX0001 0001 18 25.00 000.0 000.0 00.0 000.0 0000.0 0000.0'])
    _addPoints(0, 9, 16)
    _addPoints(247, 9, 25)
    lines.extend([ \
        '-------------------------------------------------------', \
        'FF_XX0001_20261128_120020_480_0000512.fits', \
        'Recalibrated with RMS on: x', \
        'XX0001 0001 10 25.00 000.0 000.0 00.0 000.0 0000.0 0000.0'])
    _addPoints(0, 10, 34)

    with open(ftp_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    meteor_list = loadFTPDetectInfo(ftp_path, {'XX0001': [0.0, 0.0, 0.0]}, join_broken_meteors=True)
    assert len(meteor_list) == 1
    assert len(meteor_list[0].frames) == 44
    assert meteor_list[0].ff_name.count(',') == 2



def testObservationTimeIndexTakesTheObservationsNearATime():
    """ The time index returns every observation within the offset of a time, in the order of the list, so
        the pairs found among them are the same as among all observations.
    """

    # Observations in shuffled time order, some at the edges of the window
    offsets = [5.0, -30.0, 0.0, 10.0, 10.2, -10.0, -11.5, 2.5, 40.0, -9.99, 9.99, 3.0]
    observations = [_MetObs('HR{:04d}'.format(i), off) for i, off in enumerate(offsets)]
    time_index = CE.ObservationTimeIndex(observations)

    for met_obs in observations:
        near = time_index.near(met_obs.mean_dt, 10.0)

        # Every observation within the offset is taken, in the order of the list
        within = [obs for obs in observations \
            if abs((obs.mean_dt - met_obs.mean_dt).total_seconds()) <= 10.0]
        assert [obs for obs in near if obs in within] == within
        assert near == [obs for obs in observations if obs in near]

        # Those taken in addition are at most 1 s farther away
        assert all(abs((obs.mean_dt - met_obs.mean_dt).total_seconds()) <= 11.0 for obs in near)



def testFitInAWorkerProcessEqualsTheFitInTheMainProcess():
    """ A trajectory fitted in a worker process gives the same solution as in the main process, and the log
        records of the fit are returned for the main process.
    """

    traj, _, _ = observeStraightMeteor(calc_orbit=False)
    tc = TrajectoryCorrelator(None, TrajectoryConstraints(), 0.4)

    main_status, main_traj = tc.fitTrajectory(copy.deepcopy(traj), 10)

    fit_pool = createFitPool(2)
    try:
        (worker_status, worker_traj), log_records = fit_pool.apply(fitTrajectoryInWorker, \
            (tc.fitSettings(), traj, 10))
    finally:
        fit_pool.terminate()

    # The worker may take a slightly different numerical path than the main process (another BLAS thread
    #   count or build on some systems), so the solutions are compared at the precision of the fit, 1 mm in
    #   position, not to the last bit
    assert main_status == worker_status == 'ok'
    assert np.allclose(worker_traj.state_vect_mini, main_traj.state_vect_mini, rtol=0, atol=1e-3)
    assert np.allclose(worker_traj.radiant_eci_mini, main_traj.radiant_eci_mini, rtol=0, atol=1e-9)
    assert np.isclose(worker_traj.v_init, main_traj.v_init, rtol=0, atol=1e-3)
    assert any('max stations allowed to be rejected' in record['msg'] for record in log_records)



@pytest.mark.skipif(sys.platform == 'win32', reason="The signals cannot be sent this way on Windows")
@pytest.mark.parametrize('sig', [signal.SIGINT, signal.SIGTERM])
def testStoppedCorrelatorClosesTheDatabases(tmp_path, sig):
    """ A correlator stopped with CTRL-C while it waits for the next pass closes its databases, so no
        write-ahead log is left next to them. A termination signal is not caught, so the worker processes,
        which inherit the handlers, can be stopped by their pools at once, and the correlator ends without
        cleaning up.
    """

    data_dir = os.path.join(str(tmp_path), 'data')
    db_dir = os.path.join(str(tmp_path), 'db')
    log_dir = os.path.join(str(tmp_path), 'log')
    for dir_path in [data_dir, db_dir, log_dir]:
        os.makedirs(dir_path)

    # Run the correlator in the auto mode on an empty folder, so it waits for the next pass
    proc = subprocess.Popen([sys.executable, '-m', 'wmpl.Trajectory.CorrelateRMS', data_dir, '--dbdir', \
        db_dir, '--logdir', log_dir, '--auto', '1'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    try:

        # Wait until the candidate database is open, which leaves its write-ahead log on the disk
        wal_path = os.path.join(db_dir, 'candidates.db-wal')
        time_end = time.time() + 120
        while (not os.path.isfile(wal_path)) and (time.time() < time_end) and (proc.poll() is None):
            time.sleep(0.5)
        assert os.path.isfile(wal_path)

        # Stop the correlator
        time.sleep(2.0)
        proc.send_signal(sig)
        return_code = proc.wait(timeout=60)

    finally:
        if proc.poll() is None:
            proc.kill()

    # A termination signal ends the correlator with the default action
    if sig == signal.SIGTERM:
        assert return_code == -signal.SIGTERM
        return

    # The databases were closed, which writes the logs into the database files and removes them
    assert return_code == 0
    assert not [file_name for file_name in os.listdir(db_dir) if file_name.endswith(('-wal', '-shm'))]
