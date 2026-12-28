""" Tests of the Jacchia parameters a1 and a2, from which the velocity along the track can be computed.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_JacchiaFit.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import scipy.optimize

from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, observeMeteor, observeStraightMeteor
from wmpl.Trajectory.Trajectory import fitJacchiaLagPoints, fitJacchiaVelocity, jacchiaLagFunc, \
    jacchiaVelocityFunc


# Parameters of a meteor which slows down by a few km/s, and of one which is almost stopped
METEOR = dict(v_init=18000.0, azim=120.0, elev=45.0, k_beg=0.01, k_end=0.05, t_vis_beg=2.7, t_vis_end=6.0)
METEOR_STOPPED = dict(METEOR, v_init=25000.0, k_beg=0.3, k_end=1.5, t_vis_beg=2.6, t_vis_end=4.0)



def jacchiaAndDragVelocity(traj):
    """ Compute the velocities during the observations from a1 and a2, and from the drag fit.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        (vel_jacchia, vel_drag): [tuple of ndarrays] Velocities from the first to the last point (m/s).
    """

    time_all = np.hstack([obs.time_data[obs.ignore_list == 0] for obs in traj.observations])
    time_data = np.linspace(np.min(time_all), np.max(time_all), 50)

    return jacchiaVelocityFunc(time_data, traj.jacchia_fit[0], traj.jacchia_fit[1], traj.v_init), \
        np.interp(time_data, traj.drag_timing_fit.time_grid, traj.drag_timing_fit.vel_grid)



def usedLags(traj):
    """ Collect the times and the lags of the used points of all stations.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        (time_all, lag_all): [tuple of ndarrays] Times (s) and lags (m), sorted by time.
    """

    time_all = np.hstack([obs.time_data[obs.ignore_list == 0] for obs in traj.observations])
    lag_all = np.hstack([obs.lag[obs.ignore_list == 0] for obs in traj.observations])
    order = np.argsort(time_all)

    return time_all[order], lag_all[order]



def testVelocityProfileIsRecovered():
    """ Check that the parameters of an exact Jacchia profile are recovered, also if it does not start at 0. """

    for a1, a2, time_beg, duration in [(1.0, 5.0, 0.0, 1.0), (30.0, 2.0, 0.3, 2.0), (0.001, 12.0, 0.0, 1.0)]:

        time_data = time_beg + np.linspace(0.0, duration, 100)
        vel_data = jacchiaVelocityFunc(time_data, a1, a2, 30000.0)

        assert np.allclose(fitJacchiaVelocity(time_data, vel_data, 30000.0), [a1, a2], rtol=1e-3)



def testNoDecelerationGivesZeros():
    """ Check that both parameters are zero for a meteor which does not slow down or speeds up. """

    time_data = np.linspace(0.0, 1.0, 100)

    for vel_data in [30000.0*np.ones(100), 30000.0 + 10.0*time_data]:
        assert np.all(fitJacchiaVelocity(time_data, vel_data, 30000.0) == 0)

    # Solve a meteor with a constant velocity
    traj = observeStraightMeteor()[0].run()
    vel_jacchia, vel_drag = jacchiaAndDragVelocity(traj)
    assert np.max(np.abs(vel_jacchia - vel_drag)) < 50.0



def testLagFitDoesNotStayAtTheStart():
    """ Check that a deceleration at the end of the track is found if the lag is positive before it, where the
        fit which starts with no deceleration stays at zero.
    """

    time_data = np.linspace(0.0, 1.0, 26)
    lag_data = 60.0*np.sin(np.pi*time_data) + jacchiaLagFunc(time_data, 0.1, 7.0)

    # Check that the old start stays without a deceleration
    old_fit, _ = scipy.optimize.curve_fit(jacchiaLagFunc, time_data, lag_data, p0=np.zeros(2))
    assert np.any(old_fit == 0)

    a1, a2 = fitJacchiaLagPoints(time_data, lag_data)
    assert (a1 > 0) and (a2 > 0)

    # The new fit has to be closer to the points
    assert np.std(lag_data - jacchiaLagFunc(time_data, a1, a2)) < 0.8*np.std(lag_data)



def testVelocityFollowsTheDragFit():
    """ Check that a1 and a2 of solved meteors give the velocity of the drag fit, exactly at the end and closely
        before it. From the lag alone, the velocity of the second meteor would be negative at the end.
    """

    for params, tolerance in [(METEOR, 0.15), (METEOR_STOPPED, 0.25)]:

        traj = observeMeteor(DragMeteor(**params), save_results=False).run()
        vel_jacchia, vel_drag = jacchiaAndDragVelocity(traj)
        decel_end = traj.v_init - vel_drag[-1]

        assert decel_end > 1000.0
        assert abs(vel_jacchia[-1] - vel_drag[-1]) < 1.0
        assert np.max(np.abs(vel_jacchia - vel_drag)) < tolerance*decel_end

    time_all, lag_all = usedLags(traj)
    a1, a2 = fitJacchiaLagPoints(time_all, lag_all)
    assert jacchiaVelocityFunc(time_all[-1], a1, a2, traj.v_init) < 0



def testLegacySolverUsesTheLag():
    """ Check that a1 and a2 are fitted to the lag of all stations if there is no drag fit. """

    traj = observeMeteor(DragMeteor(**METEOR), drag_fit_timing=False, save_results=False).run()
    assert traj.drag_timing_fit is None

    assert np.allclose(traj.jacchia_fit, fitJacchiaLagPoints(*usedLags(traj)))
