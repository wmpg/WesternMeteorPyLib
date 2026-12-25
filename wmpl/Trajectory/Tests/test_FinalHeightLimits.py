""" Tests of the limits on the heights and the speed of the final solutions in the correlator: a solution
    outside them fails like any other failed solution, and is neither saved, queued for the Monte Carlo stage,
    nor queued for the geocentric pipeline.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FinalHeightLimits.py -v
"""

from __future__ import print_function, division, absolute_import

import os

from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, MCMODE_CANDS, \
    MCMODE_PHASE1, MCMODE_PHASE2, finalHeightsError, finalSolutionError
from wmpl.Trajectory.GeocentricCorrelate import queueItems
from wmpl.Trajectory.Tests.test_CorrelateDistributed import _addTrajRow, _makeParent
from wmpl.Trajectory.Tests.test_CorrelateGeocentricRouting import JDT_REF, LONGNAME, _boundTraj, \
    _closeDatabases, _keepFileName, _matched
from wmpl.Utils.Pickling import savePickle



def _heightsTraj(traj_id, obs_ids, ht_beg, ht_end, bound=False):
    """ A solved trajectory with the given begin and end heights.

    Arguments:
        traj_id: [str] Trajectory ID.
        obs_ids: [list] Observation IDs.
        ht_beg: [float] Begin height (km).
        ht_end: [float] End height (km).

    Keyword arguments:
        bound: [bool] Slower than the escape velocity. False by default.

    Return:
        [SimpleNamespace] The trajectory.
    """

    traj = _boundTraj(traj_id, obs_ids, bound=bound)
    traj.rbeg_ele = 1000*ht_beg
    traj.rend_ele = 1000*ht_end
    traj.generateFileName = _keepFileName

    # The ecliptic radiant of a heliocentric orbit, for the shower association
    if not bound:
        traj.orbit.la_sun, traj.orbit.L_g, traj.orbit.B_g = 4.4, 1.0, 0.1

    return traj



def _simpleStageHandle(base_dir):
    """ A data handle of the simple stage with the routing to the geocentric pipeline, which records the
        saved and the failed trajectories instead of writing them.

    Arguments:
        base_dir: [str] Folder of the databases and the outputs.

    Return:
        (dh, saved, failed):
            - dh: [RMSDataHandle] The data handle.
            - saved: [list] IDs of the saved trajectories.
            - failed: [list] IDs of the trajectories added to the failed ones.
    """

    dh = _makeParent(base_dir, [], mcmode=MCMODE_CANDS | MCMODE_PHASE1)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')

    saved = []
    failed = []
    dh.saveTrajectoryResults = lambda traj, *args, **kwargs: saved.append(traj.traj_id)
    dh.publishPhase1Input = lambda traj, *args, **kwargs: saved.append(traj.traj_id + '_phase1')

    def _addTrajectory(traj, failed_jdt_ref=None, verbose=False):
        if failed_jdt_ref is not None:
            failed.append(traj.traj_id)

    dh.addTrajectory = _addTrajectory

    return dh, saved, failed



def testHeightLimitsOfTheFinalSolution():
    """ Only a solution which begins between 50 and 200 km and ends between 10 and 200 km is accepted. """

    for ht_beg, ht_end, accepted in [(100.0, 80.0, True), (50.0, 10.0, True), (200.0, 200.0, True), \
        (100.0, 9.9, False), (49.9, 30.0, False), (4.1, 3.3, False), (210.0, 150.0, False), \
        (190.0, 205.0, False), (float("nan"), 60.0, False)]:

        traj = _heightsTraj('T1', ['a', 'b'], ht_beg, ht_end)
        assert (finalHeightsError(traj, TrajectoryConstraints()) is None) == accepted

    # A final solution must have both heights
    traj = _heightsTraj('T1', ['a', 'b'], 100.0, 80.0)
    traj.rend_ele = None
    assert finalHeightsError(traj) is not None



def testFinalStationDistance(tmp_path):
    """ Only a pair of retained stations at least 5 km apart can support a final solution. """

    dh, saved, failed = _simpleStageHandle(str(tmp_path))
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    traj = _heightsTraj('T_NEAR', ['a', 'b', 'c'], 100.0, 80.0)
    first, second, distant = traj.observations
    first.lat = second.lat = 0.0
    second.lon = 4.99/6371.0
    distant.ignore_station = True

    assert not tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE1, fit_result=('ok', traj))
    assert failed == ['T_NEAR']
    assert not saved

    # The minimum distance is inclusive
    second.lon = 5.0/6371.0
    assert finalSolutionError(traj) is None

    # The distant station only counts if its measurements are used
    second.lon = 0.0
    distant.ignore_station = False
    distant.ignore_list = [1, 1]
    assert finalSolutionError(traj) is not None

    distant.ignore_list = [0, 0]
    traj.traj_id = 'T_FAR'
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE1, fit_result=('ok', traj))

    _closeDatabases(dh)



def testSimpleStageRejectsHeightsOutsideTheLimits(tmp_path):
    """ The simple stage (modes 1 and 5) adds a solution which ends below 10 km or begins below 50 km to the
        failed ones, without saving it, publishing it for the Monte Carlo stage, queueing it for the
        geocentric pipeline or pairing its observations, while a normal meteor is saved as before.
    """

    dh, saved, failed = _simpleStageHandle(str(tmp_path))
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    mcmode = MCMODE_CANDS | MCMODE_PHASE1

    cases = [('T_LOW_END', ['o1', 'o2'], 60.0, 5.0, False), ('T_LOW_BEG', ['o3', 'o4'], 40.0, 30.0, False), \
        ('T_BOUND_LOW', ['o5', 'o6'], 4.1, 3.3, True)]
    for traj_id, obs_ids, ht_beg, ht_end, bound in cases:

        traj = _heightsTraj(traj_id, obs_ids, ht_beg, ht_end, bound=bound)
        tc.last_solve_deferred = False
        assert tc.solveTrajectory(traj, 10, mcmode=mcmode, matched_obs=_matched(obs_ids), \
            fit_result=('ok', traj)) is False
        assert tc.last_solve_deferred is False

        assert not any(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs_ids)

    # A combined run must reject a bad simple fit before attempting Monte Carlo
    traj = _heightsTraj('T_COMBINED', ['o9', 'o10'], 30.0, 20.0)
    assert tc.solveTrajectory(traj, 10, mcmode=mcmode | MCMODE_PHASE2, fit_result=('ok', traj)) is False

    assert saved == []
    assert queueItems(dh.geocentric_dir) == []

    # A normal meteor is saved and published for the Monte Carlo stage
    traj = _heightsTraj('T_GOOD', ['o7', 'o8'], 100.0, 80.0)
    assert tc.solveTrajectory(traj, 10, mcmode=mcmode, matched_obs=_matched(['o7', 'o8']), \
        fit_result=('ok', traj)) is True
    assert saved == ['T_GOOD', 'T_GOOD_phase1']
    assert failed == [case[0] for case in cases] + ['T_COMBINED']
    assert all(dh.observations_db.checkObsPaired(obs_id) for obs_id in ['o7', 'o8'])

    _closeDatabases(dh)



def testSimpleStageRejectsSpeedsOutsideTheLimits(tmp_path):
    """ The simple stage adds a solution with an average speed outside 3-73 km/s to the failed ones, instead
        of publishing it and letting only the Monte Carlo stage reject it.
    """

    dh, saved, failed = _simpleStageHandle(str(tmp_path))
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    mcmode = MCMODE_CANDS | MCMODE_PHASE1

    cases = [('T_SLOW', ['o1', 'o2'], 2.9), ('T_FAST', ['o3', 'o4'], 73.1), ('T_NONE', ['o5', 'o6'], None)]
    for traj_id, obs_ids, v_avg in cases:

        traj = _heightsTraj(traj_id, obs_ids, 100.0, 80.0)
        traj.orbit.v_avg = v_avg if v_avg is None else 1000*v_avg
        assert tc.solveTrajectory(traj, 10, mcmode=mcmode, matched_obs=_matched(obs_ids), \
            fit_result=('ok', traj)) is False

        assert not any(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs_ids)

    assert saved == []
    assert failed == [case[0] for case in cases]

    # The limits are inclusive
    for traj_id, obs_ids, v_avg in [('T_MIN', ['o7', 'o8'], 3.0), ('T_MAX', ['o9', 'o10'], 73.0)]:

        traj = _heightsTraj(traj_id, obs_ids, 100.0, 80.0)
        traj.orbit.v_avg = 1000*v_avg
        assert finalSolutionError(traj) is None

    _closeDatabases(dh)



def testAugmentedSolutionOutsideTheLimitsKeepsTheOriginal(tmp_path):
    """ A trajectory extended with new observations (step 1b) whose new solution ends too low keeps the
        original solution, and the new observations stay unpaired.
    """

    dh, saved, failed = _simpleStageHandle(str(tmp_path))
    removed = []
    dh.removeTrajectory = lambda traj, *args, **kwargs: removed.append(traj.traj_id)

    orig_traj = _heightsTraj('T_ORIG', ['o1', 'o2'], 100.0, 80.0)
    traj = _heightsTraj('T_NEW', ['o1', 'o2', 'o3'], 100.0, 8.0)

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, matched_obs=_matched(['o3']), \
        orig_traj=orig_traj, fit_result=('ok', traj)) is False

    assert removed == []
    assert saved == []
    assert not dh.observations_db.checkObsPaired('o3')

    _closeDatabases(dh)



def testLongPassCandidateOutsideTheLimitsLeavesNoTrace(tmp_path):
    """ A candidate of the geocentric pipeline (a long pass, or an object queued there with new observations)
        outside the limits is not queued, and is not added to the failed ones.
    """

    dh, saved, failed = _simpleStageHandle(str(tmp_path))
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)

    traj = _heightsTraj('T_LONG', ['o1', 'o2'], 4.1, 3.3, bound=True)
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE1, matched_obs=_matched(['o1', 'o2']), \
        fit_result=('ok', traj), geocentric_only=True) is False

    assert queueItems(dh.geocentric_dir) == []
    assert (saved == []) and (failed == [])
    assert not dh.observations_db.checkObsPaired('o1')

    _closeDatabases(dh)



def _phase1Solution(dh, traj_id, obs_ids, ht_beg, ht_end, bound=False, jdt_ref=JDT_REF):
    """ Save a simple solution into the trajectories and the database, as the simple stage does, for the
        Monte Carlo stage.

    Arguments:
        dh: [RMSDataHandle] The data handle.
        traj_id: [str] Trajectory ID.
        obs_ids: [list] Observation IDs.
        ht_beg: [float] Begin height (km).
        ht_end: [float] End height (km).

    Keyword arguments:
        bound: [bool] Slower than the escape velocity. False by default.
        jdt_ref: [float] Reference Julian date. JDT_REF by default.

    Return:
        (traj, traj_dir):
            - traj: [SimpleNamespace] The simple solution.
            - traj_dir: [str] Its folder in the trajectories.
    """

    traj_dir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261203', LONGNAME)
    traj = _heightsTraj(traj_id, obs_ids, ht_beg, ht_end, bound=bound)
    traj.jdt_ref = jdt_ref
    traj.traj_file_path = os.path.join(traj_dir, LONGNAME[:15] + '_trajectory.pickle')
    savePickle(traj, traj_dir, os.path.basename(traj.traj_file_path))
    _addTrajRow(dh, traj_id, jdt_ref, status=2, phase_1_only=1, rel_path=os.path.relpath( \
        traj.traj_file_path, dh.output_dir), obs_ids=obs_ids)

    return traj, traj_dir



def testMonteCarloStageRejectsHeightsOutsideTheLimits(tmp_path):
    """ The Monte Carlo stage (mode 2) rejects a Monte Carlo solution which ends below 10 km like any other
        failed Monte Carlo run: nothing is saved or queued, and the simple solution and its database row are
        kept. A simple solution bound to the Earth outside the limits is not routed to the geocentric
        pipeline either.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_PHASE2)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')

    saved = []
    failed = []
    dh.saveTrajectoryResults = lambda traj, *args, **kwargs: saved.append(traj.traj_id)
    dh.updateTrajectoryAfterMC = lambda traj, *args, **kwargs: saved.append(traj.traj_id)
    dh.addTrajectory = lambda traj, *args, **kwargs: failed.append(traj.traj_id)

    # The Monte Carlo run of a simple solution in the limits gives a solution which ends too low
    traj, traj_dir = _phase1Solution(dh, 'T_MC_LOW', ['o1', 'o2'], 60.0, 12.0)
    mc_traj = _heightsTraj('T_MC_LOW', ['o1', 'o2'], 60.0, 9.0)

    class _FakeRunTraj(object):
        def __init__(self):
            self.monte_carlo = True



        def infillWithObs(self, obs):
            pass



        def run(self):
            return mc_traj

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.initTrajectory = lambda *args, **kwargs: _FakeRunTraj()
    tc.last_solve_deferred = False

    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE2, matched_obs=traj, orig_traj=traj) is False

    # Not deferred, so the input is retired as for any other failed Monte Carlo run
    assert tc.last_solve_deferred is False
    assert (saved == []) and (failed == [])
    assert os.path.isdir(traj_dir)
    assert dh.trajectory_db.getTrajStatus('T_MC_LOW') == 2

    # A simple solution bound to the Earth which ends at 3 km is not routed to the geocentric pipeline
    traj, traj_dir = _phase1Solution(dh, 'T_BOUND_LOW', ['o3', 'o4'], 4.1, 3.3, bound=True, \
        jdt_ref=JDT_REF + 0.01)
    tc.initTrajectory = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no Monte Carlo run"))
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE2, matched_obs=traj, orig_traj=traj) is False

    assert tc.last_solve_deferred is False
    assert queueItems(dh.geocentric_dir) == []
    assert os.path.isdir(traj_dir)
    assert dh.trajectory_db.getTrajStatus('T_BOUND_LOW') == 2
    assert (saved == []) and (failed == [])

    _closeDatabases(dh)
