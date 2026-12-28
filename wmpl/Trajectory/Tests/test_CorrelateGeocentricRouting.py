""" Tests of the routing of the objects bound to the Earth from the correlator into the queue of the
    geocentric pipeline, instead of the trajectories.
"""

from __future__ import print_function, division, absolute_import

import os
import pickle
import types

from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, BIN_EDGE_MARGIN, \
    MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2
from wmpl.Trajectory.GeocentricCorrelate import LONG_PASS_MARGIN, QUEUE_DIR, boundToEarth, queueItems, \
    queueName
from wmpl.Trajectory.Tests.test_CorrelateDistributed import _addTrajRow, _fakeTraj, _makeParent
from wmpl.Utils.Pickling import savePickle



# Reference time of the test object, 2026-12-03 05:00 UTC
JDT_REF = 2461377.7083333335

# Name of the folder of the test object in the trajectories
LONGNAME = '20261203_050000.000_CA'



def _boundTraj(traj_id, obs_ids, bound=True):
    """ A solved trajectory, bound to the Earth or with a heliocentric orbit.

    Arguments:
        traj_id: [str] Trajectory ID.
        obs_ids: [list] Observation IDs.

    Keyword arguments:
        bound: [bool] Slower than the escape velocity. True by default.

    Return:
        [SimpleNamespace] The trajectory.
    """

    traj = _fakeTraj(traj_id, LONGNAME, jdt_ref=JDT_REF, obs_ids=obs_ids)
    traj.observations = [types.SimpleNamespace(station_id='CA000{:d}'.format(i + 1), ignore_station=False, \
        obs_id=obs_id, ignore_list=[0, 0], lat=0.7, lon=0.01*i, ang_res_std=1e-4, rbeg_ele=100000.0, \
        rend_ele=90000.0) \
        for i, obs_id in enumerate(obs_ids)]
    traj.cand_id = None
    traj.file_name = LONGNAME[:15]
    traj.intersection_list = [types.SimpleNamespace(conv_angle=0.5)]

    if bound:
        traj.orbit = types.SimpleNamespace(ra_g=None, dec_g=None, v_g=None, v_inf=8000.0, v_avg=7900.0)
    else:
        traj.orbit = types.SimpleNamespace(ra_g=1.0, dec_g=0.5, v_g=25000.0, v_inf=27000.0, v_avg=26000.0)

    return traj



def _keepFileName():
    """ The file name of a test trajectory, which is set already. """

    return None



def _matched(obs_ids):
    """ Candidate entries of the observations, as the correlator passes them to the solver. """

    return [(types.SimpleNamespace(obs_id=obs_id), types.SimpleNamespace(id=obs_id, station_code='CA0001'), \
        types.SimpleNamespace(conv_angle=0.5)) for obs_id in obs_ids]



def _recordSaving(dh, saved):
    """ Record the saved trajectories, and write only the trajectory of a solution which is being published.

    Arguments:
        dh: [RMSDataHandle] The data handle.
        saved: [list] IDs of the saved trajectories, which are added to it.
    """

    def saveTrajectoryResults(traj, *args, **kwargs):
        """ Take the place of the method of the data handle. """

        saved.append(traj.traj_id)
        if getattr(dh, 'publication', None) is not None:
            savePickle(traj, dh.getStagedDir(dh.publication[1]), traj.file_name + '_trajectory.pickle')


    dh.saveTrajectoryResults = saveTrajectoryResults



def _closeDatabases(dh):
    """ Close the databases of a data handle. """

    dh.trajectory_db.closeTrajDatabase()
    dh.observations_db.closeObsDatabase()
    dh.candidate_db.closeCandDatabase()



def testBoundToEarthOnTheEscapeSpeed():
    """ Only a solved trajectory without a geocentric radiant is bound to the Earth. """

    assert boundToEarth(_boundTraj('T1', ['a', 'b']))
    assert not boundToEarth(_boundTraj('T1', ['a', 'b'], bound=False))

    # Not solved
    traj = _boundTraj('T1', ['a', 'b'])
    traj.orbit.v_inf = float('nan')
    assert not boundToEarth(traj)
    traj.orbit = None
    assert not boundToEarth(traj)



def testSimpleStageQueuesBoundObjectAndPairsItsObservations(tmp_path):
    """ The simple stage (modes 1 and 5) queues a solution bound to the Earth for the geocentric pipeline,
        pairs its observations and does not save it with the trajectories or in the database, while an
        unbound one is saved as before.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_CANDS | MCMODE_PHASE1)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')

    saved = []
    _recordSaving(dh, saved)
    dh.addTrajectory = lambda traj, *args, **kwargs: None
    dh.publishPhase1Input = lambda *args, **kwargs: None

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)

    obs_ids = ['o1', 'o2']
    traj = _boundTraj('T_BOUND', obs_ids)
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, matched_obs=_matched(obs_ids), \
        fit_result=('ok', traj)) is True

    # Queued with its observations, and not saved with the trajectories
    assert queueItems(dh.geocentric_dir) == [queueName(traj)]
    with open(os.path.join(dh.geocentric_dir, QUEUE_DIR, queueName(traj)), 'rb') as f:
        queued = pickle.load(f)
    assert (queued.traj_id == 'T_BOUND') and (queued.obs_ids == obs_ids)
    assert saved == []
    assert dh.trajectory_db.getTrajStatus('T_BOUND') is None
    assert all(dh.observations_db.checkObsPaired(obs_id) for obs_id in obs_ids)

    # A heliocentric meteor is saved as before
    obs_ids = ['o3', 'o4']
    traj = _boundTraj('T_HELIO', obs_ids, bound=False)
    traj.generateFileName = _keepFileName
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, matched_obs=_matched(obs_ids), \
        fit_result=('ok', traj)) is True
    assert saved == ['T_HELIO']
    assert len(queueItems(dh.geocentric_dir)) == 1

    _closeDatabases(dh)



def testRoutingOffKeepsTheOldHandling(tmp_path):
    """ Without the geocentric pipeline, or on a child node, a solution bound to the Earth is saved as before,
        and the child node uploads it to the parent, whose Monte Carlo stage routes it.
    """

    for child in [False, True]:

        dh = _makeParent(os.path.join(str(tmp_path), str(child)), [], mcmode=MCMODE_CANDS | MCMODE_PHASE1)
        if child:
            dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')
            dh.isRemoteChild = lambda: True
        else:
            dh.geocentric_dir = None

        saved = []
        _recordSaving(dh, saved)
        dh.addTrajectory = lambda traj, *args, **kwargs: None
        dh.publishPhase1Input = lambda *args, **kwargs: None

        tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
        traj = _boundTraj('T_BOUND', ['o1', 'o2'])
        assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, \
            matched_obs=_matched(['o1', 'o2']), fit_result=('ok', traj)) is True

        assert saved == ['T_BOUND']
        assert not os.path.isdir(os.path.join(dh.output_dir, 'geocentric'))

        _closeDatabases(dh)



def testMonteCarloStageRoutesQueuedBoundSolution(tmp_path):
    """ The Monte Carlo stage routes a simple solution bound to the Earth which was queued for it (before the
        routing, or by a child node): it is queued for the geocentric pipeline, its folder is removed from the
        trajectories and its database row is retired, without a Monte Carlo run.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_PHASE2)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')

    # The simple solution in the trajectories, claimed by the Monte Carlo stage
    obs_ids = ['o1', 'o2']
    traj_dir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261203', LONGNAME)
    traj = _boundTraj('T_BOUND', obs_ids)
    traj.traj_file_path = os.path.join(traj_dir, LONGNAME[:15] + '_trajectory.pickle')
    savePickle(traj, traj_dir, os.path.basename(traj.traj_file_path))
    _addTrajRow(dh, 'T_BOUND', JDT_REF, status=2, phase_1_only=1, rel_path=os.path.relpath( \
        traj.traj_file_path, dh.output_dir), obs_ids=obs_ids)

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.initTrajectory = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no Monte Carlo run"))

    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE2, matched_obs=traj, orig_traj=traj) is True

    assert queueItems(dh.geocentric_dir) == [queueName(traj)]
    assert not os.path.isdir(traj_dir)
    assert dh.trajectory_db.getTrajStatus('T_BOUND') == 0

    _closeDatabases(dh)



def testMonteCarloSolutionBoundToEarthIsRouted(tmp_path):
    """ A meteor whose simple solution is unbound but whose Monte Carlo solution is bound to the Earth goes to
        the geocentric pipeline with the Monte Carlo solution, instead of being dropped.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_PHASE2)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')

    obs_ids = ['o1', 'o2']
    traj_dir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261203', LONGNAME)
    traj = _boundTraj('T_EDGE', obs_ids, bound=False)
    traj.traj_file_path = os.path.join(traj_dir, LONGNAME[:15] + '_trajectory.pickle')
    savePickle(traj, traj_dir, os.path.basename(traj.traj_file_path))
    _addTrajRow(dh, 'T_EDGE', JDT_REF, status=2, phase_1_only=1, rel_path=os.path.relpath( \
        traj.traj_file_path, dh.output_dir), obs_ids=obs_ids)

    # The Monte Carlo run gives a solution below the escape velocity
    mc_traj = _boundTraj('T_EDGE_MC', obs_ids)
    mc_traj.generateFileName = _keepFileName

    class _FakeRunTraj(object):
        def __init__(self):
            self.monte_carlo = True



        def infillWithObs(self, obs):
            pass



        def run(self):
            return mc_traj

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.initTrajectory = lambda *args, **kwargs: _FakeRunTraj()

    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE2, matched_obs=traj, orig_traj=traj) is True

    # Queued under the ID of the simple solution
    assert queueItems(dh.geocentric_dir) == ['T_EDGE' + '_trajectory.pickle']
    assert not os.path.isdir(traj_dir)
    assert dh.trajectory_db.getTrajStatus('T_EDGE') == 0

    _closeDatabases(dh)



def testMonteCarloStageKeepsTheInputIfTheRowCannotBeRetired(tmp_path):
    """ If the database row of a routed simple solution cannot be retired, the Monte Carlo stage keeps its
        input for the next pass, which routes it again.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_PHASE2)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')

    obs_ids = ['o1', 'o2']
    traj_dir = os.path.join(dh.output_dir, 'trajectories', '2026', '202612', '20261203', LONGNAME)
    traj = _boundTraj('T_BOUND', obs_ids)
    traj.traj_file_path = os.path.join(traj_dir, LONGNAME[:15] + '_trajectory.pickle')
    savePickle(traj, traj_dir, os.path.basename(traj.traj_file_path))
    _addTrajRow(dh, 'T_BOUND', JDT_REF, status=2, phase_1_only=1, rel_path=os.path.relpath( \
        traj.traj_file_path, dh.output_dir), obs_ids=obs_ids)

    # The database stays busy
    dh.trajectory_db.removeTrajectoryById = lambda *args, **kwargs: False

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.last_solve_deferred = False
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_PHASE2, matched_obs=traj, orig_traj=traj) is False
    assert tc.last_solve_deferred is True
    assert queueItems(dh.geocentric_dir) == [queueName(traj)]
    assert dh.trajectory_db.getTrajStatus('T_BOUND') == 2

    _closeDatabases(dh)



def testFailedQueueKeepsTheCandidate(tmp_path):
    """ If the solution cannot be queued, nothing is paired and the candidate is kept for the next pass. """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_CANDS | MCMODE_PHASE1)

    # A file in place of the root folder of the geocentric pipeline
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')
    with open(dh.geocentric_dir, 'w') as f:
        f.write("not a folder")

    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)
    tc.last_solve_deferred = False
    traj = _boundTraj('T_BOUND', ['o1', 'o2'])
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, \
        matched_obs=_matched(['o1', 'o2']), fit_result=('ok', traj)) is False

    assert tc.last_solve_deferred is True
    assert not dh.observations_db.checkObsPaired('o1')

    _closeDatabases(dh)



def testLongPassCandidatePairsOnlyTheObservationsItUses(tmp_path):
    """ A candidate of a long pass (geocentric_only) is queued with the observations its solution uses paired,
        and the station it rejected stays unpaired. An unbound one, or one which rejected an observation it
        must use, leaves no trace.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_CANDS | MCMODE_PHASE1)
    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')
    tc = TrajectoryCorrelator(dh, TrajectoryConstraints(), 0.4, enableOSM=False)

    # Unbound, or bound but without the observation it must use
    for traj_id, bound, required in [('T_HELIO', False, None), ('T_REJECT', True, ['o3'])]:
        traj = _boundTraj(traj_id, ['o1', 'o2', 'o3'], bound=bound)
        traj.observations[2].ignore_station = True
        traj.generateFileName = _keepFileName
        assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, \
            matched_obs=_matched(['o1', 'o2', 'o3']), fit_result=('ok', traj), geocentric_only=True, \
            required_obs_ids=required) is False

    assert queueItems(dh.geocentric_dir) == []
    assert not any(dh.observations_db.checkObsPaired(obs_id) for obs_id in ['o1', 'o2', 'o3'])

    # Bound, with the third station rejected by the solution
    traj = _boundTraj('T_BOUND', ['o1', 'o2', 'o3'])
    traj.observations[2].ignore_station = True
    assert tc.solveTrajectory(traj, 10, mcmode=MCMODE_CANDS | MCMODE_PHASE1, \
        matched_obs=_matched(['o1', 'o2', 'o3']), fit_result=('ok', traj), geocentric_only=True) is True

    assert queueItems(dh.geocentric_dir) == [queueName(traj)]
    assert [dh.observations_db.checkObsPaired(obs_id) for obs_id in ['o1', 'o2', 'o3']] == [True, True, False]
    assert dh.trajectory_db.getTrajStatus('T_BOUND') is None

    _closeDatabases(dh)



def testLongPassesLoadAWiderMargin(tmp_path):
    """ With the pairing of long passes, the observations around a time bin are loaded within the wider margin
        it needs, and otherwise, or on a child node or without the simple solutions, within that of the
        normal pairing.
    """

    dh = _makeParent(str(tmp_path), [], mcmode=MCMODE_CANDS | MCMODE_PHASE1)

    dh.geocentric_dir = None
    assert dh.loadMargin(MCMODE_CANDS | MCMODE_PHASE1) == BIN_EDGE_MARGIN

    dh.geocentric_dir = os.path.join(dh.output_dir, 'geocentric')
    assert dh.loadMargin(MCMODE_CANDS | MCMODE_PHASE1) == BIN_EDGE_MARGIN + LONG_PASS_MARGIN
    assert dh.loadMargin(MCMODE_CANDS) == BIN_EDGE_MARGIN

    dh.isRemoteChild = lambda: True
    assert dh.loadMargin(MCMODE_CANDS | MCMODE_PHASE1) == BIN_EDGE_MARGIN

    _closeDatabases(dh)
