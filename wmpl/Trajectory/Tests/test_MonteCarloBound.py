""" Tests of the Monte Carlo uncertainties of the straight-line solver for objects near and below the escape
    velocity. A straight, constant-velocity meteor is observed from three stations, with noise.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MonteCarloBound.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor
import wmpl.Trajectory.Trajectory
from wmpl.Trajectory.Trajectory import monteCarloTrajectory


def _solveWithMonteCarlo(v_init, mc_runs):
    """ Solve a straight meteor of the given velocity with the Monte Carlo uncertainties, sampling the
        initial velocity within its direct-fit uncertainty.

    Arguments:
        v_init: [float] Velocity of the meteor (m/s).
        mc_runs: [int] Number of Monte Carlo runs.

    Return:
        [Trajectory object] Solved trajectory.
    """

    np.random.seed(1)
    traj, _, _ = observeStraightMeteor(seed=20261018, v_init=v_init, estimate_timing_vel=False, \
        monte_carlo=True, mc_runs=mc_runs, mc_cores=1, mc_noise_std=1.0, calc_orbit=True)

    return traj.run()



def testObjectBoundToTheEarthGetsTrajectoryUncertainties():
    """ Check that an object below the escape velocity gets the uncertainties of the trajectory and the
        apparent radiant, and a report which says that it is bound to the Earth.
    """

    traj = _solveWithMonteCarlo(10000.0, 5)
    un = traj.uncertainties

    assert un is not None
    assert traj.orbit.isBound()
    assert (un.x > 0) and (un.v_init > 0) and (un.ra > 0) and (un.v_inf > 0)
    assert un.ra_g is None
    assert un.bound_fraction == 1.0
    assert np.all(np.isfinite(traj.state_vect_cov)) and (traj.state_vect_cov[0, 0] > 0)

    report = traj.saveReport(None, None, uncertainties=un, verbose=False, save_results=False)
    assert "Bound to the Earth (v < v_esc)" in report
    assert "Orbit covariance matrix" not in report



def testMeteorNearTheEscapeVelocityIsFlagged():
    """ Check that a meteor just above the escape velocity, with some Monte Carlo runs below it, keeps its
        heliocentric orbit and is flagged as a possible geocentric solution.
    """

    traj = _solveWithMonteCarlo(11118.0, 10)
    un = traj.uncertainties

    assert (un.ra_g is not None) and (un.ra_g > 0)
    assert 0 < un.bound_fraction < 1
    assert not traj.orbit.isBound()

    report = traj.saveReport(None, None, uncertainties=un, verbose=False, save_results=False)
    assert "Geocentric solution possible: {:.1f}% of MC runs bound".format(100*un.bound_fraction) in report
    assert "Bound to the Earth" not in report



def testBestRunOfAnObjectBoundToTheEarthIsBound():
    """ Check that for an object just below the escape velocity, whose Monte Carlo runs fall on both sides
        of it, the chosen run is bound to the Earth like the nominal solution. The velocity of each run is
        fitted (no drag fit, timing estimated), so the runs are not sampled.
    """

    np.random.seed(1)
    traj, _, _ = observeStraightMeteor(seed=20261018, v_init=11111.2, estimate_timing_vel=True, \
        drag_fit_timing=False, calc_orbit=True)
    traj = traj.run()

    traj_best, un = monteCarloTrajectory(traj, mc_runs=10, mc_cores=1, noise_sigma=1.0, plot_results=False)

    assert traj.orbit.isBound()
    assert 0 < un.bound_fraction < 1
    assert traj_best.orbit.isBound()

    report = traj_best.saveReport(None, None, uncertainties=un, verbose=False, save_results=False)
    assert "Bound to the Earth (v < v_esc)" in report
    assert "Orbit covariance matrix" not in report



def testBoundFractionFollowsARevokedPreAtmosphericCorrection(monkeypatch):
    """ Check that the fraction of the runs below the escape velocity is taken without the pre-atmospheric
        correction when the gate after the Monte Carlo runs revokes it. The draws are made bound only
        without the correction, and the gate always revokes it.
    """

    monkeypatch.setattr(wmpl.Trajectory.Trajectory, 'sampledVelocityBound', lambda traj, rng: (False, True))
    monkeypatch.setattr(wmpl.Trajectory.Trajectory, '_updateDragMCResults', \
        lambda traj, traj_best, mc_traj_list: True)

    np.random.seed(1)
    traj, _, _ = observeStraightMeteor(seed=20261018, v_init=30000.0, estimate_timing_vel=False, \
        calc_orbit=True)
    traj = traj.run()

    _, un = monteCarloTrajectory(traj, mc_runs=5, mc_cores=1, noise_sigma=1.0, plot_results=False)

    assert un.bound_fraction == 1.0
